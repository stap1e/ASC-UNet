# -*- coding: utf-8 -*-
"""Dynamic-shape 3D U-Net encoder.

Structure and parameter names mirror ``models.model.Encoder`` (the encoder of
``unet_3D_wtcls``): four ``UnetConv3 + MaxPool3d`` stages followed by a
``center`` block, ``feature_channels = [16, 32, 64, 128, 256]``.  The only
additions are (i) explicit padding of arbitrary input shapes to a multiple of
the total stride and (ii) a selectable normalisation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from utils.model_process import UnetConv3, init_weights

NORM_TYPES = ("instance", "group", "batch")


@dataclass(frozen=True)
class PaddingMetadata:
    original_shape: tuple[int, int, int]
    padded_shape: tuple[int, int, int]
    pad_before: tuple[int, int, int]
    pad_after: tuple[int, int, int]
    multiple: tuple[int, int, int]

    @property
    def padding_ratio(self) -> float:
        """Fraction of the padded tensor that is padding."""
        n_orig = torch.tensor(self.original_shape).prod().item()
        n_pad = torch.tensor(self.padded_shape).prod().item()
        return float((n_pad - n_orig) / n_pad)

    @property
    def pad(self) -> tuple[int, ...]:
        """Padding in ``F.pad`` order (W, H, D)."""
        return (
            self.pad_before[2], self.pad_after[2],
            self.pad_before[1], self.pad_after[1],
            self.pad_before[0], self.pad_after[0],
        )


def compute_padding(
    shape: Sequence[int], multiple: Sequence[int] = (16, 16, 16)
) -> PaddingMetadata:
    """Minimal padding that makes ``shape`` divisible by ``multiple``.

    Padding is added on the high-index side of each axis only, so the feature
    grids keep the phase of the unpadded crop origin.
    """
    shape = tuple(int(s) for s in shape)
    multiple = tuple(int(m) for m in multiple)
    if any(m < 1 for m in multiple):
        raise ValueError(f"pad multiple must be >= 1, got {multiple}")
    pad_after = tuple((-s) % m for s, m in zip(shape, multiple))
    return PaddingMetadata(
        original_shape=shape,  # type: ignore[arg-type]
        padded_shape=tuple(s + p for s, p in zip(shape, pad_after)),  # type: ignore[arg-type]
        pad_before=(0, 0, 0),
        pad_after=pad_after,  # type: ignore[arg-type]
        multiple=multiple,  # type: ignore[arg-type]
    )


def pad_to_multiple(
    x: torch.Tensor, multiple: Sequence[int] = (16, 16, 16)
) -> tuple[torch.Tensor, PaddingMetadata, torch.Tensor]:
    """Pad ``[B, C, D, H, W]`` (or ``[B, D, H, W]``) to a multiple of ``multiple``.

    Returns ``(padded_x, padding_metadata, valid_mask)`` where ``valid_mask``
    is a boolean tensor broadcastable to the batch (``[1, 1, *padded]``) that is
    True on real voxels and False on padding.
    """
    if x.ndim not in (4, 5):
        raise ValueError(f"expected a [B, C, D, H, W] or [B, D, H, W] tensor, got {tuple(x.shape)}")
    meta = compute_padding(x.shape[-3:], multiple)
    if any(meta.pad_after):
        padded = torch.nn.functional.pad(x, meta.pad, mode="constant", value=0.0)
    else:
        padded = x
    valid = torch.zeros((1, 1) + meta.padded_shape, dtype=torch.bool, device=x.device)
    valid[..., : meta.original_shape[0], : meta.original_shape[1], : meta.original_shape[2]] = True
    return padded, meta, valid


def make_norm(norm_type: str, channels: int, group_num_groups: int = 8) -> nn.Module:
    if norm_type == "instance":
        return nn.InstanceNorm3d(channels)
    if norm_type == "group":
        if channels % group_num_groups:
            raise ValueError(
                f"group norm needs channels divisible by num_groups, got {channels} and {group_num_groups}"
            )
        return nn.GroupNorm(group_num_groups, channels)
    if norm_type == "batch":
        return nn.BatchNorm3d(channels)
    raise ValueError(f"unknown norm_type {norm_type!r}, expected one of {NORM_TYPES}")


def norm_needs_spatial_statistics(norm_type: str) -> bool:
    """Whether the normaliser needs > 1 spatial element in the input.

    InstanceNorm (without running statistics) and BatchNorm in training mode
    estimate their statistics from the spatial extent of the (single) sample,
    so they fail on a ``1 x 1 x 1`` bottleneck.  GroupNorm only pools channels.
    """
    return norm_type in ("instance", "batch")


class NormedUnetConv3(nn.Module):
    """``UnetConv3`` with a selectable norm; same layout and parameter names."""

    def __init__(self, in_size: int, out_size: int, norm_type: str, group_num_groups: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Sequential(
            nn.Conv3d(in_size, out_size, kernel_size, 1, padding),
            make_norm(norm_type, out_size, group_num_groups),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_size, out_size, kernel_size, 1, padding),
            make_norm(norm_type, out_size, group_num_groups),
            nn.ReLU(inplace=True),
        )
        for m in self.children():
            init_weights(m, init_type="kaiming")

    def forward(self, inputs):
        return self.conv2(self.conv1(inputs))


def make_conv_block(
    in_size: int, out_size: int, norm_type: str = "instance", group_num_groups: int = 8, kernel_size: int = 3
) -> nn.Module:
    """Two ``Conv3d-Norm-ReLU`` layers; the instance-norm block is the repo's ``UnetConv3``."""
    if norm_type not in NORM_TYPES:
        raise ValueError(f"unknown norm_type {norm_type!r}, expected one of {NORM_TYPES}")
    if norm_type == "instance":
        padding = kernel_size // 2
        return UnetConv3(
            in_size, out_size, True, kernel_size=(kernel_size,) * 3, padding_size=(padding,) * 3
        )
    return NormedUnetConv3(in_size, out_size, norm_type, group_num_groups, kernel_size)


class DynamicShapeEncoder3D(nn.Module):
    """U-Net encoder that accepts any spatial shape.

    Input ``[B, C_in, D, H, W]``; output ``[f0, f1, f2, f3, f4]`` with strides
    1, 2, 4, 8, 16 on the padded grid.  With ``variable_shape=False`` the input
    must already be a multiple of ``pad_multiple`` (the fixed-patch baseline);
    otherwise it is padded on the high-index side.

    ``modulate`` is an optional callable ``(feature, stage, spacing) -> feature``
    used by the spacing conditioner.
    """

    def __init__(
        self,
        in_channels: int,
        feature_channels: Sequence[int] = (16, 32, 64, 128, 256),
        norm_type: str = "instance",
        group_num_groups: int = 8,
        pad_multiple: Sequence[int] | None = None,
        variable_shape: bool = True,
        dropout: float = 0.3,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        feature_channels = tuple(int(c) for c in feature_channels)
        if len(feature_channels) != 5:
            raise ValueError(
                f"the U-Net has 4 downsampling stages, expected 5 feature channels, got {feature_channels}"
            )
        if norm_type not in NORM_TYPES:
            raise ValueError(f"unknown norm_type {norm_type!r}, expected one of {NORM_TYPES}")
        self.in_channels = in_channels
        self.feature_channels = feature_channels
        self.norm_type = norm_type
        self.total_stride = 2 ** (len(feature_channels) - 1)
        self.pad_multiple = (
            tuple(int(m) for m in pad_multiple) if pad_multiple is not None else (self.total_stride,) * 3
        )
        self.variable_shape = bool(variable_shape)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        ft = feature_channels
        self.conv1 = make_conv_block(in_channels, ft[0], norm_type, group_num_groups)
        self.maxpool1 = nn.MaxPool3d(kernel_size=(2, 2, 2))
        self.conv2 = make_conv_block(ft[0], ft[1], norm_type, group_num_groups)
        self.maxpool2 = nn.MaxPool3d(kernel_size=(2, 2, 2))
        self.conv3 = make_conv_block(ft[1], ft[2], norm_type, group_num_groups)
        self.maxpool3 = nn.MaxPool3d(kernel_size=(2, 2, 2))
        self.conv4 = make_conv_block(ft[2], ft[3], norm_type, group_num_groups)
        self.maxpool4 = nn.MaxPool3d(kernel_size=(2, 2, 2))
        self.center = make_conv_block(ft[3], ft[4], norm_type, group_num_groups)
        self.dropout = nn.Dropout(p=dropout)

    def _stages(self):
        return [
            (self.conv1, self.maxpool1),
            (self.conv2, self.maxpool2),
            (self.conv3, self.maxpool3),
            (self.conv4, self.maxpool4),
        ]

    def check_input(self, padded_shape: Sequence[int]) -> tuple[int, int, int]:
        """Validate the bottleneck for the configured normalisation.

        A normaliser is never swapped at runtime: an input whose bottleneck has
        a single spatial cell raises for the normalisers that need spatial
        statistics.
        """
        bottleneck = tuple(int(s) // self.total_stride for s in padded_shape)
        if norm_needs_spatial_statistics(self.norm_type) and not (
            self.norm_type == "batch" and not self.training
        ):
            if bottleneck[0] * bottleneck[1] * bottleneck[2] <= 1:
                raise ValueError(
                    f"bottleneck of shape {bottleneck} (padded input {tuple(padded_shape)}) has a single "
                    f"spatial cell, which norm_type={self.norm_type!r} cannot normalise; use a larger input "
                    f"or norm_type='group'"
                )
        return bottleneck  # type: ignore[return-value]

    def forward(self, x: torch.Tensor, modulate=None, spacing: torch.Tensor | None = None, deepest_only: bool = False):
        if not self.variable_shape and any((-s) % m for s, m in zip(x.shape[-3:], self.pad_multiple)):
            raise ValueError(
                f"variable_shape=False expects spatial shapes that are multiples of {self.pad_multiple}, "
                f"got {tuple(x.shape[-3:])}"
            )
        padded, _, _ = pad_to_multiple(x, self.pad_multiple)
        self.check_input(padded.shape[-3:])

        features = []
        out = padded
        for stage, (conv, pool) in enumerate(self._stages()):
            # The stage feature is kept as a skip; only the pooled output flows on.
            feat, out = self._stage(conv, pool, out, stage, modulate, spacing)
            if not deepest_only:
                features.append(feat)
        feat = self.center(out)
        if modulate is not None:
            feat = modulate(feat, len(self._stages()), spacing)
        features.append(self.dropout(feat))
        return features

    def _stage(self, conv, pool, x, stage, modulate, spacing):
        if self.gradient_checkpointing and self.training:
            return checkpoint(
                self._stage_inner, conv, pool, x, stage, modulate, spacing, use_reentrant=False
            )
        return self._stage_inner(conv, pool, x, stage, modulate, spacing)

    @staticmethod
    def _stage_inner(conv, pool, x, stage, modulate, spacing):
        feat = conv(x)
        if modulate is not None:
            feat = modulate(feat, stage, spacing)
        return feat, pool(feat)


__all__ = [
    "NORM_TYPES",
    "DynamicShapeEncoder3D",
    "NormedUnetConv3",
    "PaddingMetadata",
    "compute_padding",
    "make_conv_block",
    "make_norm",
    "norm_needs_spatial_statistics",
    "pad_to_multiple",
]
