# -*- coding: utf-8 -*-
"""Variable-length token attention over a context feature grid.

The bottleneck of a context crop is flattened to ``N = D * H * W`` tokens, so
different context shapes yield different token counts (6^3 = 216, 8^3 = 512,
10^3 = 1000, 12^3 = 1728, ...).  Nothing in this module depends on ``N``:
no fixed position table and no fixed-length fully connected layer.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

POSITION_ENCODINGS = ("none", "normalized_xyz", "physical_fourier")


def build_3d_coordinates(
    shape: Sequence[int],
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    feature_stride: int = 16,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    device=None,
) -> torch.Tensor:
    """Physical position (mm) of every feature-cell centre relative to ``center``.

    ``center`` is a continuous voxel coordinate of the crop tensor (for
    instance the centre of the local ROI expressed in the context crop).  The
    result has shape ``[D, H, W, 3]`` in ``D, H, W`` order.
    """
    axes = [
        feature_stride * torch.arange(int(n), dtype=torch.float32, device=device) + (feature_stride - 1) / 2
        for n in shape
    ]
    coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    offset = torch.tensor(tuple(center), dtype=torch.float32, device=device)
    scale = torch.tensor(tuple(spacing), dtype=torch.float32, device=device)
    return (coords - offset) * scale


def volume_to_tokens(feature: torch.Tensor) -> torch.Tensor:
    """``[B, C, D, H, W] -> [B, N, C]``."""
    return feature.flatten(2).transpose(1, 2)


def tokens_to_volume(tokens: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """``[B, N, C] -> [B, C, D, H, W]``."""
    return tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], *shape)


class FourierPositionEncoding3D(nn.Module):
    """``PE(p) = Linear([sin(2 pi B p), cos(2 pi B p)])`` with fixed random frequencies ``B``.

    ``p`` is a physical coordinate in mm relative to the local ROI centre, so
    no absolute scanner position can be memorised.  The projection starts at
    zero, i.e. the encoding is initially inert and is learned if it is useful.
    """

    def __init__(self, embed_dim: int, num_freqs: int = 64, sigma: float = 64.0):
        super().__init__()
        self.num_freqs = int(num_freqs)
        self.register_buffer("freqs", torch.randn(3, self.num_freqs) / float(sigma))
        self.proj = nn.Linear(6 * self.num_freqs, embed_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        angles = 2 * math.pi * coords[..., None] * self.freqs.to(coords.dtype)
        features = torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(-2)
        return self.proj(features)


class NormalizedXYZPositionEncoding3D(nn.Module):
    """Linear coordinates of the context crop, each axis scaled to ``[-1, 1]``."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.proj = nn.Linear(3, embed_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.proj(coords)


class DynamicTokenContextBlock(nn.Module):
    """Pre-norm transformer block for ``[B, N, C]`` tokens of any length ``N``.

    ``valid_mask`` is ``[B, N]`` with True on real tokens.  Pure padding tokens
    are never attended to; a padding query attends to itself only so that no
    all-masked row produces NaNs.  Attention never crosses the batch axis.
    """

    def __init__(self, embed_dim: int, num_heads: int = 8, mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError(f"embed_dim {embed_dim} is not divisible by num_heads {num_heads}")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = float(dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(embed_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, embed_dim), nn.Dropout(dropout))

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, num_tokens, channels = tokens.shape
        hidden = self.norm1(tokens)
        qkv = self.qkv(hidden).reshape(batch, num_tokens, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]

        attn_mask = None
        if valid_mask is not None:
            allowed = valid_mask[:, None, None, :].to(torch.bool).expand(batch, 1, num_tokens, num_tokens)
            has_key = allowed.any(dim=-1, keepdim=True)
            self_only = torch.eye(num_tokens, dtype=torch.bool, device=tokens.device)[None, None] & ~has_key
            attn_mask = allowed | self_only

        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(batch, num_tokens, channels)
        tokens = tokens + F.dropout(self.proj(out), self.dropout, self.training)
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens


__all__ = [
    "POSITION_ENCODINGS",
    "DynamicTokenContextBlock",
    "FourierPositionEncoding3D",
    "NormalizedXYZPositionEncoding3D",
    "build_3d_coordinates",
    "tokens_to_volume",
    "volume_to_tokens",
]
