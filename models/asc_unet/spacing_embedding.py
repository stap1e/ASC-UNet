# -*- coding: utf-8 -*-
"""Spacing-conditioned feature modulation (optional ablation, off by default).

Hypothesis: when voxel spacing varies, the meaning of a feature depends on the
physical size of its receptive field, so conditioning features on the spacing
can help.  The module is independent of the context branch so that both
contributions can be ablated separately.  With a dataset resampled to one
spacing it is not needed.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class SpacingConditioner(nn.Module):
    """``F_l' = (1 + gamma_l(e_s)) * F_l + beta_l(e_s)`` for every encoder stage ``l``.

    ``e_s = MLP(log(spacing / reference_spacing))``.  ``gamma`` and ``beta``
    start at zero, so the module is initially an identity mapping.
    """

    def __init__(self, stage_channels: Sequence[int], reference_spacing: Sequence[float] = (1.0, 1.0, 1.0), hidden_dim: int = 32):
        super().__init__()
        self.reference_spacing = torch.tensor(tuple(reference_spacing), dtype=torch.float32).clamp_min(1e-6)
        self.mlp = nn.Sequential(nn.Linear(3, hidden_dim), nn.ReLU(inplace=True), nn.Linear(hidden_dim, hidden_dim))
        self.gamma = nn.ModuleList([nn.Linear(hidden_dim, int(c)) for c in stage_channels])
        self.beta = nn.ModuleList([nn.Linear(hidden_dim, int(c)) for c in stage_channels])
        for linear in list(self.gamma) + list(self.beta):
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)

    def embed(self, spacing: torch.Tensor) -> torch.Tensor:
        """``[B, 3]`` spacing (mm, D/H/W) -> ``[B, hidden]``."""
        spacing = spacing.to(torch.float32).clamp_min(1e-6)
        return self.mlp(torch.log(spacing / self.reference_spacing.to(spacing.device)))

    def forward(self, feature: torch.Tensor, stage: int, spacing: torch.Tensor) -> torch.Tensor:
        """Modulate ``[B, C_l, D, H, W]`` with ``[B, 3]`` or ``[1, 3]`` spacing."""
        embedding = self.embed(spacing)
        gamma = self.gamma[stage](embedding)[:, :, None, None, None]
        beta = self.beta[stage](embedding)[:, :, None, None, None]
        return feature * (1.0 + gamma.to(feature.dtype)) + beta.to(feature.dtype)


__all__ = ["SpacingConditioner"]
