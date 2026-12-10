# -*- coding: utf-8 -*-
"""Context semantic encoder: optional interaction among context bottleneck cells.

Cropping a larger context and keeping only the cells over the local ROI does
not guarantee that peripheral anatomy is used.  Three modes isolate what the
interaction is worth:

* ``identity``      no extra parameters: the control that tests whether a
                    larger input alone already helps.
* ``large_kernel``  a stack of residual depthwise large-kernel + pointwise
                    blocks; the CNN mixer that matches the parameter count of
                    the attention block when ``num_blocks`` is chosen for it.
* ``global_attention`` variable-length self-attention over all bottleneck
                    tokens (``dynamic_token_attention``).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.asc_unet.dynamic_token_attention import (
    POSITION_ENCODINGS,
    DynamicTokenContextBlock,
    FourierPositionEncoding3D,
    NormalizedXYZPositionEncoding3D,
    build_3d_coordinates,
    tokens_to_volume,
    volume_to_tokens,
)
from models.asc_unet.spatial_metadata import as_meta_list

CONTEXT_MODES = ("identity", "large_kernel", "global_attention")


def make_activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "gelu":
        return nn.GELU()
    if name == "none":
        return nn.Identity()
    raise ValueError(f"unknown activation {name!r}")


class LargeKernelContextBlock(nn.Module):
    """``x + pointwise(act(depthwise(x)))``; starts next to the identity mapping.

    The pointwise layer starts with a small standard deviation, not with exact
    zeros: a zero pointwise layer receives no gradient into the depthwise
    kernel until it has moved, which delays the block exactly when the context
    branch is still uninformative (the fusion residual is initialised the same
    way).
    """

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, activation: str = "relu"):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"large kernel size must be odd, got {kernel_size}")
        padding = dilation * (kernel_size - 1) // 2
        self.depthwise = nn.Conv3d(
            channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation, groups=channels, bias=False
        )
        self.activation = make_activation(activation)
        self.pointwise = nn.Conv3d(channels, channels, kernel_size=1)
        nn.init.kaiming_normal_(self.depthwise.weight, mode="fan_in", nonlinearity="relu")
        nn.init.normal_(self.pointwise.weight, std=1e-3)
        nn.init.zeros_(self.pointwise.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pointwise(self.activation(self.depthwise(x)))


def voxel_valid_to_token_valid(
    valid_mask: torch.Tensor | None, feature_shape, min_valid_fraction: float
) -> torch.Tensor | None:
    """Mark feature cells whose block contains enough real voxels (``[B, N]``).

    ``valid_mask`` is the voxel-level mask of the padded crop.  A cell is kept
    when at least ``min_valid_fraction`` of its voxels are real, so pure
    padding tokens are always dropped.
    """
    if valid_mask is None:
        return None
    valid = valid_mask.to(torch.float32)
    if valid.ndim == 4:
        valid = valid[:, None]
    ratios = [valid.shape[-3 + axis] / feature_shape[axis] for axis in range(3)]
    if len(set(ratios)) != 1 or ratios[0] < 1 or int(ratios[0]) != ratios[0]:
        raise ValueError(
            f"valid mask {tuple(valid_mask.shape)} is not a whole multiple of the feature grid {tuple(feature_shape)}"
        )
    stride = int(ratios[0])
    pad = []
    for axis in range(2, -1, -1):
        pad += [0, feature_shape[axis] * stride - valid.shape[-3 + axis]]
    if any(pad):
        valid = F.pad(valid, pad, mode="constant", value=0.0)
    fraction = F.avg_pool3d(valid, kernel_size=stride, stride=stride)
    return (fraction >= min_valid_fraction - 1e-6).flatten(1)


class ContextSemanticEncoder(nn.Module):
    """Maps ``[B, C, D, H, W]`` context bottleneck features to the same shape."""

    def __init__(
        self,
        channels: int,
        mode: str = "identity",
        num_blocks: int = 1,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        max_context_tokens: int = 2048,
        position_encoding: str = "physical_fourier",
        num_fourier_freqs: int = 64,
        fourier_sigma: float = 64.0,
        dropout: float = 0.0,
        large_kernel_size: int = 5,
        large_kernel_dilation: int = 1,
        large_kernel_activation: str = "relu",
        min_valid_fraction: float = 0.5,
        feature_stride: int = 16,
    ):
        super().__init__()
        if mode not in CONTEXT_MODES:
            raise ValueError(f"unknown context_mode {mode!r}, expected one of {CONTEXT_MODES}")
        if num_blocks < 1:
            raise ValueError("context_block.num_blocks must be >= 1")
        self.mode = mode
        self.channels = channels
        self.max_context_tokens = int(max_context_tokens)
        self.min_valid_fraction = float(min_valid_fraction)
        self.feature_stride = int(feature_stride)
        self.position_encoding = None
        if mode == "identity":
            self.block = nn.Identity()
        elif mode == "large_kernel":
            self.block = nn.Sequential(
                *[
                    LargeKernelContextBlock(channels, large_kernel_size, large_kernel_dilation, large_kernel_activation)
                    for _ in range(num_blocks)
                ]
            )
        else:
            if position_encoding not in POSITION_ENCODINGS:
                raise ValueError(f"unknown position_encoding {position_encoding!r}, expected one of {POSITION_ENCODINGS}")
            if position_encoding == "physical_fourier":
                self.position_encoding = FourierPositionEncoding3D(channels, num_fourier_freqs, fourier_sigma)
            elif position_encoding == "normalized_xyz":
                self.position_encoding = NormalizedXYZPositionEncoding3D(channels)
            self.block = nn.ModuleList(
                [DynamicTokenContextBlock(channels, num_heads, mlp_ratio, dropout) for _ in range(num_blocks)]
            )

    def extra_repr(self) -> str:
        return f"mode={self.mode}, channels={self.channels}, max_context_tokens={self.max_context_tokens}"

    def forward(self, feature, local_meta=None, context_meta=None, valid_mask=None):
        if self.mode != "global_attention":
            return self.block(feature)
        batch = feature.shape[0]
        grid = tuple(feature.shape[-3:])
        num_tokens = grid[0] * grid[1] * grid[2]
        if num_tokens > self.max_context_tokens:
            raise ValueError(
                f"context feature grid {grid} has {num_tokens} tokens, above the token budget "
                f"(context.block.max_tokens={self.max_context_tokens}); use smaller context shapes or raise the budget"
            )
        tokens = volume_to_tokens(feature)
        token_valid = voxel_valid_to_token_valid(valid_mask, grid, self.min_valid_fraction)
        if self.position_encoding is not None:
            if local_meta is None or context_meta is None:
                raise ValueError("the position encoding needs the local and the context metadata")
            tokens = tokens + self._position_embedding(grid, local_meta, context_meta, batch, tokens.dtype)
        for block in self.block:
            tokens = block(tokens, token_valid)
        return tokens_to_volume(tokens, grid)

    def _position_embedding(self, grid, local_meta, context_meta, batch, dtype):
        """Position of every context cell (mm) relative to the centre of the local ROI."""
        local_metas = as_meta_list(local_meta, batch)
        context_metas = as_meta_list(context_meta, batch)
        device = next(self.position_encoding.parameters()).device
        embeddings = []
        for local, context in zip(local_metas, context_metas):
            center = tuple(local.tensor_origin[a] - context.tensor_origin[a] + local.crop_shape[a] / 2 for a in range(3))
            coords = build_3d_coordinates(
                grid, spacing=context.spacing, feature_stride=self.feature_stride, center=center, device=device
            )
            embeddings.append(self.position_encoding(coords).to(dtype))
        # [B, D, H, W, C] -> [B, N, C], in the same token order as ``volume_to_tokens``.
        return torch.stack(embeddings, dim=0).flatten(1, 3)
