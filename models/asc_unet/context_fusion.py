# -*- coding: utf-8 -*-
"""Adaptive context fusion.

Fusion answers a different question than routing.  Once an extra context has
been computed, fusion decides, per spatial position, how much of it to mix into
the local feature.  It is not a conditional-computation mechanism: the context
encoder has already run.  Routing (``context_router``) decides *before* the
context is computed whether it is worth computing.
"""
from __future__ import annotations

import torch
import torch.nn as nn

FUSION_MODES = ("add", "concat", "gated_residual")


class AdaptiveContextFusion3D(nn.Module):
    """Fuse an aligned context feature into a local feature of the same shape.

    Inputs: ``local_feature`` and ``context_feature`` ``[B, C, D, H, W]`` (the
    context feature is already on the local grid) and an optional
    ``context_valid_mask`` broadcastable to the batch.  Output: the fused
    feature and, for ``gated_residual``, the gate map ``A`` in ``[0, 1]``.

    ``gated_residual`` computes
    ``F' = F_l + M * A * R([F_l, W_c F_c, |F_l - W_c F_c|])`` with ``A =
    sigmoid(G(...))``.  The last layer of ``R`` starts close to zero, so the
    fusion starts next to the identity, and ``M = 0`` reproduces the local
    feature exactly.

    ``residual_init_std`` is the standard deviation of that last layer.  An
    exact zero (``0.0``) blocks every gradient into the context branch until the
    layer has moved, so the default is a small non-zero value and the context
    path learns from the first step.

    That alone does not make the context branch take off.  Once the gate ``A``
    is close to 0 the residual branch receives almost no gradient and the fusion
    stays at the local solution.  On the synthetic context task, with a trained
    local U-Net (stage A) and the context branch added afterwards (stage B), the
    branch took off in some runs and in others not, with the same data order and
    only a different dropout realisation.  The mean gate of every step is in the
    diagnostics of :class:`models.asc_unet.losses.ASCSupervisedLoss`
    (``fusion_gate_mean``) and has to be inspected per run.
    """

    def __init__(self, channels: int, mode: str = "gated_residual", gate_channels: int = 1, residual_init_std: float = 1e-3):
        super().__init__()
        if mode not in FUSION_MODES:
            raise ValueError(f"unknown fusion_mode {mode!r}, expected one of {FUSION_MODES}")
        self.mode = mode
        self.channels = channels
        if mode == "add":
            self.context_proj = nn.Conv3d(channels, channels, kernel_size=1)
        elif mode == "concat":
            self.context_proj = nn.Conv3d(2 * channels, channels, kernel_size=1)
        else:
            if gate_channels not in (1, channels):
                raise ValueError(f"gate_channels must be 1 or {channels}, got {gate_channels}")
            hidden = max(channels // 4, 1)
            self.context_proj = nn.Conv3d(channels, channels, kernel_size=1)
            self.gate = nn.Sequential(
                nn.Conv3d(3 * channels, hidden, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv3d(hidden, gate_channels, kernel_size=1),
                nn.Sigmoid(),
            )
            self.residual_proj = nn.Sequential(
                nn.Conv3d(3 * channels, channels, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv3d(channels, channels, kernel_size=1),
            )
            nn.init.normal_(self.residual_proj[-1].weight, std=float(residual_init_std))
            nn.init.zeros_(self.residual_proj[-1].bias)
        self.residual_init_std = float(residual_init_std)

    def extra_repr(self) -> str:
        return f"mode={self.mode}, channels={self.channels}"

    def forward(self, local_feature, context_feature, context_valid_mask=None):
        if context_feature.shape != local_feature.shape:
            raise ValueError(
                f"context feature {tuple(context_feature.shape)} is not aligned to the local feature {tuple(local_feature.shape)}"
            )
        mask = context_valid_mask
        if mask is not None:
            if mask.dtype == torch.bool:
                mask = mask.to(context_feature.dtype)
            if mask.ndim == 4:
                mask = mask[:, None]
        context = context_feature if mask is None else context_feature * mask

        if self.mode == "add":
            return local_feature + self.context_proj(context), None
        if self.mode == "concat":
            return self.context_proj(torch.cat([local_feature, context], dim=1)), None

        projected = self.context_proj(context)
        joint = torch.cat([local_feature, projected, (local_feature - projected).abs()], dim=1)
        gate = self.gate(joint)
        residual = self.residual_proj(joint)
        return local_feature + residual * gate * (1.0 if mask is None else mask), gate


__all__ = ["FUSION_MODES", "AdaptiveContextFusion3D"]
