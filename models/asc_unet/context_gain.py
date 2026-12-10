# -*- coding: utf-8 -*-
"""Context gain: the empirical benefit of an extra context for one local ROI.

Definition (Module H).  With ``e_k(p) = -log P_k(y_p)`` the per-voxel negative
log-likelihood of the local prediction (``k = 0``) and of the candidate
prediction obtained with context ``k``,

    ``g_k(p) = e_0(p) - e_k(p)``

A positive gain means the context improved the prediction at ``p``, a negative
gain means it hurt it.  The sign is always kept: nothing clamps the target at
zero, because "which context does harm" is part of the question.

The gain is an empirical property of one model, in one training state, for one
candidate context.  It is not an estimate of a conditional entropy and not of a
minimal sufficient context.

The gain *predictor* (Module I) only sees information that is available before
any context is computed: the local bottleneck feature, statistics of the local
prediction and geometry-only descriptors of the candidates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

GAIN_WEIGHTINGS = ("uniform", "class_balanced")
_EPS = 1e-8


# --------------------------------------------------------------------------- targets
def valid_voxel_mask(target: torch.Tensor, ignore_index: int = 255, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    """``[B, 1, D, H, W]`` float mask of voxels that carry a usable label."""
    target = target.long()
    if target.ndim == 5:
        target = target[:, 0]
    usable = (target != ignore_index)[:, None]
    if valid_mask is not None:
        mask = valid_mask.to(torch.bool)
        if mask.ndim == 4:
            mask = mask[:, None]
        usable = usable & mask
    return usable.to(torch.float32)


def voxel_nll(
    logits: torch.Tensor, target: torch.Tensor, ignore_index: int = 255, valid_mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-voxel ``-log P(y_p)`` and the valid mask, both ``[B, 1, D, H, W]`` float32.

    Invalid voxels (``ignore_index`` or masked out) get an error of 0 and are
    excluded from every reduction below.
    """
    valid = valid_voxel_mask(target, ignore_index, valid_mask)
    target = target.long()
    if target.ndim == 5:
        target = target[:, 0]
    num_classes = logits.shape[1]
    # Labels outside [0, num_classes) other than ignore_index carry no supervision.
    safe_target = torch.where(
        valid[:, 0] > 0, target, torch.full_like(target, ignore_index)
    ).masked_fill(((target >= num_classes) | (target < 0)) & (target != ignore_index), ignore_index)
    nll = F.cross_entropy(logits.float(), safe_target, reduction="none", ignore_index=ignore_index).unsqueeze(1)
    return nll * valid, valid


def context_gain_map(
    local_logits: torch.Tensor,
    context_logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    ignore_index: int = 255,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Voxel-level gain ``e_0 - e_k`` and the valid mask (``[B, 1, D, H, W]``)."""
    local_error, valid = voxel_nll(local_logits, target, ignore_index, valid_mask)
    context_error, _ = voxel_nll(context_logits, target, ignore_index, valid_mask)
    return (local_error - context_error) * valid, valid


def class_balanced_weights(target: torch.Tensor, valid: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Weight ``1 / n_c`` for every valid voxel of class ``c`` (``[B, 1, D, H, W]``).

    Every class present in the sample (background counted once) receives the
    same total weight, so a large background cannot swamp a small organ.
    GT-derived: only for building the training target, never a router input.
    """
    target = target.long()
    if target.ndim == 5:
        target = target[:, 0]
    batch = target.shape[0]
    labels = target.reshape(batch, -1)
    counts = torch.zeros(batch, num_classes, device=target.device).scatter_add_(1, labels, valid.reshape(batch, -1))
    per_voxel = counts.gather(1, labels).reshape(target.shape).to(torch.float32)
    return torch.where(valid[:, 0] > 0, 1.0 / per_voxel.clamp_min(1.0), torch.zeros_like(per_voxel)).unsqueeze(1)


def boundary_mask(target: torch.Tensor, valid: torch.Tensor, width: int = 2) -> torch.Tensor:
    """Foreground voxels within ``width`` (Chebyshev) of a class boundary."""
    target = target.long()
    if target.ndim == 5:
        target = target[:, 0]
    label = torch.where(valid[:, 0] > 0, target, torch.zeros_like(target)).float().unsqueeze(1)
    kernel = 2 * int(width) + 1
    neighbor_max = F.max_pool3d(label, kernel, stride=1, padding=width)
    neighbor_min = -F.max_pool3d(-label, kernel, stride=1, padding=width)
    boundary = (valid > 0) & (label > 0) & ((neighbor_max != label) | (neighbor_min != label))
    return boundary.float()


def masked_mean(values: torch.Tensor, weights: torch.Tensor, dims=(1, 2, 3, 4)) -> torch.Tensor:
    """Weighted mean over ``dims``; 0 where a sample has no weight."""
    total = weights.sum(dim=dims)
    return torch.where(total > 0, (values * weights).sum(dim=dims) / total.clamp_min(_EPS), torch.zeros_like(total))


@dataclass
class ROIGain:
    """ROI-level gain of one candidate context, one value per sample."""

    gain: torch.Tensor  # [B], weighted with the configured target weighting
    count: torch.Tensor  # [B], number of valid voxels
    gain_all_voxels: torch.Tensor  # [B], diagnostics below are GT-derived
    gain_foreground: torch.Tensor
    gain_background: torch.Tensor
    gain_boundary: torch.Tensor

    def to_dict(self) -> dict:
        return {
            "gain": self.gain,
            "count": self.count,
            "gain_all_voxels": self.gain_all_voxels,
            "gain_foreground": self.gain_foreground,
            "gain_background": self.gain_background,
            "gain_boundary": self.gain_boundary,
        }


def roi_context_gain(
    local_logits: torch.Tensor,
    context_logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    ignore_index: int = 255,
    weighting: str = "uniform",
    boundary_width: int = 2,
) -> ROIGain:
    """``G(Omega) = sum_p m_p w_p g_k(p) / (sum_p m_p w_p + eps)`` for every sample.

    ``weighting`` selects the learned target: ``uniform`` (default, one weight
    per voxel) or ``class_balanced``.  ``gain_all_voxels``, ``gain_foreground``,
    ``gain_background`` and ``gain_boundary`` are recorded for analysis only.
    """
    if weighting not in GAIN_WEIGHTINGS:
        raise ValueError(f"unknown gain target weighting {weighting!r}, expected one of {GAIN_WEIGHTINGS}")
    with torch.no_grad():
        gain, valid = context_gain_map(local_logits, context_logits, target, valid_mask, ignore_index)
        target = target.long()
        if target.ndim == 5:
            target = target[:, 0]
        foreground = valid * (target.unsqueeze(1) > 0)
        background = valid * (target.unsqueeze(1) == 0)
        boundary = boundary_mask(target, valid, boundary_width)
        weights = torch.ones_like(valid) if weighting == "uniform" else class_balanced_weights(target, valid, local_logits.shape[1])
        return ROIGain(
            gain=masked_mean(gain, valid * weights),
            count=valid.sum(dim=(1, 2, 3, 4)),
            gain_all_voxels=masked_mean(gain, valid),
            gain_foreground=masked_mean(gain, foreground),
            gain_background=masked_mean(gain, background),
            gain_boundary=masked_mean(gain, boundary),
        )


def region_gain_map(
    gain: torch.Tensor, valid: torch.Tensor, output_size: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aggregate voxel gains to a region grid with separate numerator and denominator.

    Returns ``(region_gain, region_valid)`` of shape ``[B, 1, *output_size]``.
    A plain average pooling of the error map would let padding leak into the
    regions, so the valid mask is pooled on its own and used as the divisor.
    """
    numerator = F.adaptive_avg_pool3d(gain * valid, tuple(output_size))
    denominator = F.adaptive_avg_pool3d(valid, tuple(output_size))
    region_valid = denominator > _EPS
    region_gain = torch.where(region_valid, numerator / denominator.clamp_min(_EPS), torch.zeros_like(numerator))
    return region_gain, region_valid


# --------------------------------------------------------------------------- predictor
def local_prediction_statistics(
    local_logits: torch.Tensor, grid: Sequence[int], valid_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Entropy, top-1 confidence and top1-top2 margin of the local prediction.

    Computed per voxel and pooled (masked) to the ``grid`` of the bottleneck
    feature; result ``[B, 3, *grid]``.
    """
    with torch.no_grad():
        log_probs = F.log_softmax(local_logits.float(), dim=1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=1, keepdim=True)
        top2 = probs.topk(2, dim=1).values
        confidence = top2[:, :1]
        margin = top2[:, :1] - top2[:, 1:2]
        stats = torch.cat([entropy, confidence, margin], dim=1)
        if valid_mask is None:
            return F.adaptive_avg_pool3d(stats, tuple(grid))
        return masked_adaptive_avg_pool(stats, valid_mask.to(torch.float32), grid)


def masked_adaptive_avg_pool(values: torch.Tensor, weights: torch.Tensor, output_size: Sequence[int]) -> torch.Tensor:
    numerator = F.adaptive_avg_pool3d(values * weights, tuple(output_size))
    denominator = F.adaptive_avg_pool3d(weights, tuple(output_size))
    return numerator / denominator.clamp_min(_EPS)


def masked_global_average_pool(feature: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    """``[B, C, D, H, W] -> [B, C]``; 0 where a sample has no weight."""
    if weights is None:
        return feature.mean(dim=(2, 3, 4))
    if weights.ndim == 4:
        weights = weights[:, None]
    total = weights.sum(dim=(2, 3, 4))
    return (feature * weights).sum(dim=(2, 3, 4)) / total.clamp_min(_EPS)


class ContextGainPredictor(nn.Module):
    """Predicts, from local information only, the gain of every candidate context.

    ``G_hat_k = G_phi(F_l, P_l, e_k)`` where ``F_l`` is the local bottleneck,
    ``P_l`` are statistics of the local prediction and ``e_k = MLP(log(FOV_k /
    FOV_0))`` is a geometry-only candidate embedding.  One shared scoring
    head is applied to every candidate, so the number of candidates can change
    without redefining the output layer.  The output is unbounded (the gain can
    be negative).  With ``detach_input`` the segmentation backbone receives no
    gradient from the gain loss.

    The ROI descriptor is the masked *global average of the raw inputs*, pooled
    before the first non-linearity (Section 14.3).  In an offline check on a
    fixed set of ROIs of the synthetic task (a deterministic target per ROI,
    batch 64, 2000 steps) this head ranked held-out ROIs of one Stage-B model
    correctly for 0.95 of all (context-needed, self-sufficient) pairs and of a
    second model for 0.77, whereas a ReLU projection applied per bottleneck
    cell and averaged afterwards stayed at chance.

    End to end it did not separate the two kinds (Section 26), for two measured
    reasons.  Targets measured on the training cases are about 0 once the
    network has fitted them.  And on cases it never saw, the gain of an ROI
    whose class the ROI does not reveal is about 0 whenever the confident local
    guess happens to be right (60-70% of those ROIs), so their median gain is 0
    and a per-ROI regression converges to about 0 for both kinds.  This is a
    limit of the target on that task, not of this head's capacity.

    ``output_init_std`` is the initial standard deviation of the last layer of
    the head (zero bias).  An exactly zero layer starts every prediction at 0,
    which lets an untrained router fall back on the free action, but it leaves
    the rest of the head without a gradient direction: in the offline check it
    had not separated the two kinds after 2000 steps at learning rate 3e-3.
    The default (0.05, PyTorch's scale for a 128-wide layer) separated them at
    1e-3 and 3e-3.  A learning rate of 1e-2 drove the head to a constant output
    whatever the initialisation.
    """

    def __init__(
        self,
        feature_channels: int,
        hidden_dim: int = 128,
        candidate_embedding_dim: int = 32,
        detach_input: bool = True,
        region_head: bool = False,
        extra_dim: int = 0,
        output_init_std: float = 1e-2,
        pooling: str = "valid",
    ):
        super().__init__()
        if pooling not in ("valid", "foreground"):
            raise ValueError(f"unknown gain pooling {pooling!r}, expected 'valid' or 'foreground'")
        self.hidden_dim = hidden_dim
        self.detach_input = detach_input
        self.pooling = pooling
        # pooled [bottleneck, entropy, confidence, margin] -> ROI descriptor
        self.roi_proj = nn.Sequential(nn.Linear(feature_channels + 3, hidden_dim), nn.ReLU(inplace=True))
        self.candidate_embedding = nn.Sequential(
            nn.Linear(3, candidate_embedding_dim), nn.ReLU(inplace=True), nn.Linear(candidate_embedding_dim, candidate_embedding_dim)
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + candidate_embedding_dim, hidden_dim), nn.ReLU(inplace=True), nn.Linear(hidden_dim, 1)
        )
        nn.init.normal_(self.head[-1].weight, std=float(output_init_std))
        nn.init.zeros_(self.head[-1].bias)
        # optional extra local descriptor (e.g. a spacing embedding), added to the ROI descriptor
        self.extra_proj = None
        if extra_dim > 0:
            self.extra_proj = nn.Linear(extra_dim, hidden_dim)
            nn.init.zeros_(self.extra_proj.weight)
            nn.init.zeros_(self.extra_proj.bias)
        # optional region-level gain map: a per-cell read-out of the same inputs
        self.region_head = None
        self.cell_proj = None
        if region_head:
            self.region_head = nn.Linear(candidate_embedding_dim, hidden_dim)
            nn.init.zeros_(self.region_head.weight)
            nn.init.zeros_(self.region_head.bias)
            self.cell_proj = nn.Sequential(nn.Conv3d(feature_channels + 3, hidden_dim, kernel_size=1), nn.ReLU(inplace=True))

    def forward(
        self,
        local_bottleneck: torch.Tensor,
        local_logits: torch.Tensor,
        local_valid_mask: torch.Tensor | None = None,
        candidate_log_fov_ratio: torch.Tensor | None = None,
        extra_descriptor: torch.Tensor | None = None,
        detach_input: bool | None = None,
    ):
        """Returns ``predicted_gain [B, K]`` (and ``region_gain [B, K, d, h, w]`` with a region head).

        ``extra_descriptor`` is an optional ``[B, E]`` vector such as a spacing
        embedding (the predictor must be built with ``extra_dim=E``).  Everything
        runs in float32 so that small gains keep their precision under AMP.
        """
        if candidate_log_fov_ratio is None:
            raise ValueError("the gain predictor needs geometry-only candidate descriptors (log fov ratio)")
        detach = self.detach_input if detach_input is None else detach_input
        with torch.autocast(device_type=local_bottleneck.device.type, enabled=False):
            feature = local_bottleneck.float().detach() if detach else local_bottleneck.float()
            logits = local_logits.detach() if detach else local_logits
            stats = local_prediction_statistics(logits, feature.shape[-3:], local_valid_mask)
            gain_input = torch.cat([feature, stats], dim=1)
            shape = feature.shape[-3:]
            valid = None
            if local_valid_mask is not None:
                valid = local_valid_mask.to(torch.float32)
                if valid.ndim == 4:
                    valid = valid[:, None]
            weights = None  # fraction of valid voxels of every bottleneck cell; padding then carries no weight
            if valid is not None:
                weights = F.adaptive_avg_pool3d(valid, shape)
            if self.pooling == "foreground":
                # class 0 is the background: average over what the local prediction calls anatomy
                foreground = (logits.argmax(dim=1, keepdim=True) != 0).to(torch.float32)
                if valid is not None:
                    foreground = foreground * valid
                foreground = F.adaptive_avg_pool3d(foreground, shape)
                empty = (foreground.sum(dim=(2, 3, 4), keepdim=True) == 0)
                weights = torch.where(empty, torch.ones_like(foreground) if weights is None else weights, foreground)
            local_descriptor = self.roi_proj(masked_global_average_pool(gain_input, weights))
            if self.extra_proj is not None:
                if extra_descriptor is None:
                    raise ValueError("the gain predictor was built for an extra descriptor but received none")
                local_descriptor = local_descriptor + self.extra_proj(extra_descriptor.float().to(feature.device))
            ratio = candidate_log_fov_ratio.float().to(feature.device)
            if ratio.ndim == 2:
                ratio = ratio.unsqueeze(0)
            embedding = self.candidate_embedding(ratio)
            batch, num_candidates, _ = embedding.shape
            if local_descriptor.shape[0] == 1 and batch > 1:
                local_descriptor = local_descriptor.expand(batch, -1)
            if embedding.shape[0] == 1 and local_descriptor.shape[0] > 1:
                embedding = embedding.expand(local_descriptor.shape[0], -1, -1)
            joint = torch.cat([local_descriptor[:, None].expand(-1, num_candidates, -1), embedding], dim=-1)
            predicted_gain = self.head(joint).squeeze(-1)
            if self.region_head is None:
                return predicted_gain
            weights_k = self.region_head(embedding)
            region_gain = torch.einsum("bkc,bcxyz->bkxyz", weights_k, self.cell_proj(gain_input))
            return predicted_gain, region_gain
