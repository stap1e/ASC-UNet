# -*- coding: utf-8 -*-
"""Adaptive context router.

Routing decides, *before* any context is computed, whether an extra context is
worth its cost for a local ROI:

    U_0 = 0,    U_k = G_hat_k - lambda_c * C_k,    a* = argmax_k U_k

``G_hat_k`` is the predicted gain (``context_gain``) and ``C_k`` the extra cost
of candidate ``k`` relative to the local baseline.  When no extra context has
a positive net benefit the action is 0 (local only); among equal utilities the
cheaper action wins.

Fusion is a different mechanism: it acts after the context encoder has run and
cannot save compute.  Oracle routing uses the *measured* gain, is only an
analysis tool and lives in a separate function (``oracle_evaluation``) that the
deployable path never calls.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

ROUTING_MODES = ("local_only", "fixed_context", "random", "entropy", "learned_gain", "oracle")
COST_MODES = ("relative_voxels", "estimated_flops", "profiled_latency")
_TIE_TOL = 1e-9


# --------------------------------------------------------------------------- costs
@dataclass(frozen=True)
class CostArchitecture:
    """Architecture summary needed to estimate MACs (``cost_mode="estimated_flops"``)."""

    in_channels: int = 1
    num_classes: int = 1
    feature_channels: tuple[int, ...] = (16, 32, 64, 128, 256)
    fusion_mode: str = "gated_residual"
    gate_channels: int = 1
    context_mode: str = "identity"
    context_num_blocks: int = 1
    large_kernel_size: int = 5
    mlp_ratio: float = 2.0
    num_fourier_freqs: int = 64


def _padded(shape: Sequence[int], stride: int = 16) -> tuple[int, int, int]:
    return tuple(int(s) + (-int(s)) % stride for s in shape)  # type: ignore[return-value]


def encoder_macs(shape: Sequence[int], in_channels: int, feature_channels: Sequence[int], stride: int = 16) -> float:
    """Multiply-accumulates of the 4-stage U-Net encoder for an input of ``shape`` (padded)."""
    ft = feature_channels
    spatial = float(math.prod(_padded(shape, stride)))
    macs = 0.0
    for stage in range(4):
        cells = spatial / 8**stage
        mac_in = in_channels if stage == 0 else ft[stage - 1]
        macs += (mac_in * ft[stage] + ft[stage] * ft[stage]) * 27 * cells
    bottleneck = spatial / stride**3
    macs += (ft[3] * ft[4] + ft[4] * ft[4]) * 27 * bottleneck
    return macs


def decoder_macs(shape: Sequence[int], feature_channels: Sequence[int], num_classes: int, stride: int = 16) -> float:
    """MACs of the decoder plus its 1x1 classifier for an input of ``shape`` (padded)."""
    ft = feature_channels
    spatial = float(math.prod(_padded(shape, stride)))
    macs = 0.0
    for level in range(4):  # up_concat(level + 1) produces ft[level] at stride 2^level
        cells = spatial / 8**level
        macs += ((ft[level + 1] + ft[level]) * ft[level] + ft[level] * ft[level]) * 27 * cells
    return macs + ft[0] * num_classes * spatial


def semantic_block_macs(
    shape: Sequence[int],
    channels: int,
    mode: str,
    num_blocks: int = 1,
    large_kernel_size: int = 5,
    mlp_ratio: float = 2.0,
    num_fourier_freqs: int = 64,
    stride: int = 16,
) -> float:
    """Approximate MACs of the context semantic block on the bottleneck grid."""
    if mode == "identity":
        return 0.0
    tokens = float(math.prod(_padded(shape, stride))) / stride**3
    if mode == "large_kernel":
        return num_blocks * tokens * (channels * large_kernel_size**3 + channels * channels)
    # attention: qkv, output projection, QK^T and AV, MLP; plus the Fourier position encoding
    block = tokens * (3 * channels * channels + channels * channels + 2 * channels * channels * mlp_ratio)
    block += 2 * tokens**2 * channels
    return num_blocks * block + tokens * 6 * num_fourier_freqs * channels


def fusion_macs(local_shape: Sequence[int], channels: int, fusion_mode: str = "gated_residual", gate_channels: int = 1) -> float:
    """MACs of one fusion module on the local bottleneck grid."""
    cells = float(math.prod(_padded(local_shape))) / 16**3
    if fusion_mode == "add":
        return cells * channels * channels
    if fusion_mode == "concat":
        return cells * 2 * channels * channels
    hidden = max(channels // 4, 1)
    gate = 3 * channels * hidden + hidden * gate_channels
    return cells * (channels * channels + gate + 3 * channels * channels + channels * channels)


def estimate_candidate_costs(
    local_shape: Sequence[int],
    context_shapes: Sequence[Sequence[int]],
    mode: str = "relative_voxels",
    architecture: CostArchitecture | None = None,
    latency_table: Sequence | None = None,
    baseline_latency: float | None = None,
) -> torch.Tensor:
    """Extra cost ``C_k`` of every candidate relative to the local baseline (``[K]``).

    ``relative_voxels`` (default) is a cheap proxy: the context branch re-runs
    the whole encoder on the context crop, so its cost grows with the context
    volume, ``D_k H_k W_k / D_0 H_0 W_0``, not with the extra voxels alone.  It
    is neither FLOPs nor latency.  ``estimated_flops`` adds MAC estimates of the
    encoder, the semantic block, the fusion and the second decoder pass.
    ``profiled_latency`` uses measured seconds per context shape.
    """
    if mode not in COST_MODES:
        raise ValueError(f"unknown cost_mode {mode!r}, expected one of {COST_MODES}")
    local_volume = float(math.prod(local_shape))
    if mode == "relative_voxels":
        return torch.tensor([float(math.prod(s)) / local_volume for s in context_shapes], dtype=torch.float32)
    if mode == "profiled_latency":
        if not baseline_latency:
            raise ValueError("profiled_latency needs a positive baseline_latency")
        table = {tuple(int(v) for v in entry[0]): float(entry[1]) for entry in (latency_table or [])}
        missing = [tuple(s) for s in context_shapes if tuple(int(v) for v in s) not in table]
        if missing:
            raise ValueError(f"latency_table has no entry for context shape(s) {missing}")
        seconds = [table[tuple(int(v) for v in s)] for s in context_shapes]
        return torch.tensor(seconds, dtype=torch.float32) / float(baseline_latency)
    if architecture is None:
        raise ValueError("estimated_flops needs the architecture summary (CostArchitecture)")
    arch = architecture
    baseline = encoder_macs(local_shape, arch.in_channels, arch.feature_channels) + decoder_macs(
        local_shape, arch.feature_channels, arch.num_classes
    )
    costs = []
    for shape in context_shapes:
        extra = encoder_macs(shape, arch.in_channels, arch.feature_channels)
        extra += semantic_block_macs(
            shape,
            arch.feature_channels[-1],
            arch.context_mode,
            arch.context_num_blocks,
            arch.large_kernel_size,
            arch.mlp_ratio,
            arch.num_fourier_freqs,
        )
        extra += fusion_macs(local_shape, arch.feature_channels[-1], arch.fusion_mode, arch.gate_channels)
        extra += decoder_macs(local_shape, arch.feature_channels, arch.num_classes)
        costs.append(extra / baseline)
    return torch.tensor(costs, dtype=torch.float32)


# --------------------------------------------------------------------------- decisions
def allowed_mask(
    num_candidates: int,
    max_allowed_context: int | None = None,
    allowed_candidate_mask: Sequence[bool] | None = None,
    device=None,
) -> torch.Tensor:
    """``[K]`` flags of the candidates that may be used.

    ``max_allowed_context`` is the highest allowed candidate index (0-based);
    ``None`` or a negative value means no limit.
    """
    allowed = torch.ones(num_candidates, dtype=torch.bool)
    if allowed_candidate_mask is not None:
        if len(allowed_candidate_mask) != num_candidates:
            raise ValueError(
                f"allowed_candidate_mask has {len(allowed_candidate_mask)} flags for {num_candidates} candidates"
            )
        allowed = allowed & torch.tensor(list(allowed_candidate_mask), dtype=torch.bool)
    if max_allowed_context is not None and int(max_allowed_context) >= 0:
        if int(max_allowed_context) >= num_candidates:
            raise ValueError(f"max_allowed_context={max_allowed_context} is out of range for {num_candidates} candidates")
        allowed = allowed & (torch.arange(num_candidates) <= int(max_allowed_context))
    return allowed.to(device)


def utility_from_gain(gain: torch.Tensor, costs: torch.Tensor, cost_weight: float) -> torch.Tensor:
    """``[B, K+1]`` utilities; column 0 is the local-only action with ``U_0 = 0``."""
    gain = gain.float()
    costs = costs.float()
    if costs.ndim == 1:
        costs = costs[None].expand(gain.shape[0], -1)
    return torch.cat([torch.zeros_like(gain[:, :1]), gain - float(cost_weight) * costs], dim=1)


def select_action(utility: torch.Tensor, costs: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """Action with the highest utility among ``allowed``; ties go to the lower cost, then the lower index.

    ``allowed`` is ``[K]`` or ``[B, K]``.
    """
    batch = utility.shape[0]
    candidate_cost = costs.float().flatten()[None].expand(batch, -1)
    full_cost = torch.cat([torch.zeros(batch, 1, device=utility.device), candidate_cost], dim=1)
    allowed = allowed.to(torch.bool)
    if allowed.ndim == 1:
        allowed = allowed[None].expand(batch, -1)
    allowed_full = torch.cat(
        [torch.ones(batch, 1, dtype=torch.bool, device=utility.device), allowed.to(utility.device)], dim=1
    )
    masked = utility.float().masked_fill(~allowed_full, float("-inf"))
    best = masked.max(dim=1, keepdim=True).values
    tied = allowed_full & (masked >= best - _TIE_TOL)
    cheapest = full_cost.masked_fill(~tied, float("inf")).min(dim=1, keepdim=True).values
    tied = tied & (full_cost <= cheapest + _TIE_TOL)
    return tied.to(torch.int64).argmax(dim=1)


def oracle_evaluation(
    actual_gain: torch.Tensor,
    candidate_costs: torch.Tensor,
    cost_weight: float = 0.0,
    minimum_gain: float = 0.0,
    max_allowed_context: int | None = None,
    allowed_candidate_mask: Sequence[bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``argmax_k (G_k - lambda_c C_k)`` from the *measured* gain.  Analysis only.

    Computing ``actual_gain`` needs ground truth.  This is a separate function so
    that ``ASCUNet3D.predict_adaptive`` stays free of labels; its output is never
    a deployable prediction.
    """
    gain = actual_gain.float()
    allowed = allowed_mask(gain.shape[-1], max_allowed_context, allowed_candidate_mask, gain.device)
    utility = utility_from_gain(gain, candidate_costs, cost_weight)
    return select_action(utility, candidate_costs, allowed & (gain >= float(minimum_gain))), utility


def routing_metrics(
    actions: torch.Tensor,
    actual_gain: torch.Tensor,
    candidate_costs: torch.Tensor,
    cost_weight: float = 0.0,
    minimum_gain: float = 0.0,
    max_allowed_context: int | None = None,
    allowed_candidate_mask: Sequence[bool] | None = None,
) -> dict:
    """Routing diagnostics computed with the *measured* validation gain.

    ``oracle_utility_regret`` is ``U(a_oracle) - U(a_selected)`` with ``U``
    built from actual gains, not from predicted ones.
    """
    actions = actions.long()
    gain = actual_gain.float()
    oracle_actions, oracle_utility = oracle_evaluation(
        gain, candidate_costs, cost_weight, minimum_gain, max_allowed_context, allowed_candidate_mask
    )
    utility = utility_from_gain(gain, candidate_costs, cost_weight)
    rows = torch.arange(actions.shape[0], device=actions.device)
    selected = utility[rows, actions]
    selected_gain = torch.where(actions > 0, gain[rows, (actions - 1).clamp_min(0)], torch.zeros_like(selected))
    full_cost = torch.cat([torch.zeros(1, device=gain.device), candidate_costs.float().flatten()])
    return {
        "oracle_action_agreement": (actions == oracle_actions).float().mean(),
        "oracle_utility_regret": (oracle_utility[rows, oracle_actions] - selected).mean(),
        "selected_context_cost": full_cost[actions].mean(),
        "local_only_ratio": (actions == 0).float().mean(),
        "selected_context_distribution": torch.bincount(actions, minlength=gain.shape[-1] + 1).float() / actions.numel(),
        "mean_actual_gain_of_selected": selected_gain.mean(),
        "oracle_actions": oracle_actions,
    }


class AdaptiveContextRouter(nn.Module):
    """Chooses one action per sample from candidate gains, costs and constraints.

    ``routing_mode``: ``local_only`` (always 0), ``fixed_context`` (always one
    candidate), ``random`` (uniform among allowed candidates), ``entropy``
    (uncertainty proxy: the larger the local prediction entropy the larger the
    context), ``learned_gain`` (utility from the predicted gain) and ``oracle``
    (refused here; use :func:`oracle_evaluation`).
    """

    def __init__(
        self,
        routing_mode: str = "learned_gain",
        cost_mode: str = "relative_voxels",
        cost_weight: float = 0.0,
        minimum_gain: float = 0.0,
        max_allowed_context: int | None = None,
        allowed_candidate_mask: Sequence[bool] | None = None,
        fixed_context_index: int | None = None,
        entropy_thresholds: Sequence[float] | None = None,
        num_classes: int | None = None,
        latency_table: Sequence | None = None,
        baseline_latency: float | None = None,
        architecture: CostArchitecture | None = None,
    ):
        super().__init__()
        if routing_mode not in ROUTING_MODES:
            raise ValueError(f"unknown routing_mode {routing_mode!r}, expected one of {ROUTING_MODES}")
        if cost_mode not in COST_MODES:
            raise ValueError(f"unknown cost_mode {cost_mode!r}, expected one of {COST_MODES}")
        if routing_mode == "entropy" and (num_classes is None or num_classes < 2):
            raise ValueError("routing_mode='entropy' needs num_classes >= 2")
        thresholds = None if entropy_thresholds is None else tuple(float(t) for t in entropy_thresholds)
        if thresholds is not None and any(b <= a for a, b in zip(thresholds, thresholds[1:])):
            raise ValueError("entropy_thresholds must be strictly ascending")
        self.routing_mode = routing_mode
        self.cost_mode = cost_mode
        self.cost_weight = float(cost_weight)
        self.minimum_gain = float(minimum_gain)
        self.max_allowed_context = None if max_allowed_context is None else int(max_allowed_context)
        self.allowed_candidate_mask = None if allowed_candidate_mask is None else tuple(bool(v) for v in allowed_candidate_mask)
        self.fixed_context_index = None if fixed_context_index is None else int(fixed_context_index)
        self.entropy_thresholds = thresholds
        self.num_classes = num_classes
        self.latency_table = None if latency_table is None else tuple((tuple(int(v) for v in e[0]), float(e[1])) for e in latency_table)
        self.baseline_latency = baseline_latency
        self.architecture = architecture

    def extra_repr(self) -> str:
        return f"routing_mode={self.routing_mode}, cost_mode={self.cost_mode}, cost_weight={self.cost_weight}"

    def set_architecture(self, architecture: CostArchitecture) -> None:
        self.architecture = architecture

    def allowed(self, num_candidates: int, max_allowed_context: int | None = None) -> torch.Tensor:
        return allowed_mask(
            num_candidates,
            self.max_allowed_context if max_allowed_context is None else int(max_allowed_context),
            self.allowed_candidate_mask,
        )

    def candidate_costs(self, local_shape: Sequence[int], context_shapes: Sequence[Sequence[int]]) -> torch.Tensor:
        return estimate_candidate_costs(
            local_shape, context_shapes, self.cost_mode, self.architecture, self.latency_table, self.baseline_latency
        )

    def route(
        self,
        predicted_gain: torch.Tensor | None = None,
        candidate_costs: torch.Tensor | None = None,
        local_logits: torch.Tensor | None = None,
        local_valid_mask: torch.Tensor | None = None,
        cost_weight: float | None = None,
        minimum_gain: float | None = None,
        max_allowed_context: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns ``(actions [B], utility [B, K+1] or None)``; action 0 is local-only.

        ``cost_weight``, ``minimum_gain`` and ``max_allowed_context`` override the
        configured values for this call only; that is how a cost weight is swept
        on a validation set without touching the checkpoint.
        """
        if self.routing_mode == "oracle":
            raise ValueError(
                "routing_mode='oracle' needs ground truth and is analysis-only; use oracle_evaluation() on measured gains"
            )
        if candidate_costs is None:
            raise ValueError("the router needs candidate_costs (see estimate_candidate_costs)")
        costs = candidate_costs.float().flatten()
        num_candidates = costs.numel()
        allowed = self.allowed(num_candidates, max_allowed_context)

        if self.routing_mode == "learned_gain":
            if predicted_gain is None:
                raise ValueError("routing_mode='learned_gain' needs predicted_gain")
            costs = costs.to(predicted_gain.device)
            if predicted_gain.shape[-1] != num_candidates:
                raise ValueError(f"predicted_gain has {predicted_gain.shape[-1]} candidates but there are {num_candidates} costs")
            hurdle = self.minimum_gain if minimum_gain is None else float(minimum_gain)
            weight = self.cost_weight if cost_weight is None else float(cost_weight)
            utility = utility_from_gain(predicted_gain, costs, weight)
            return select_action(utility, costs, allowed.to(predicted_gain.device) & (predicted_gain.float() >= hurdle)), utility

        if self.routing_mode == "entropy" and local_logits is None:
            raise ValueError("routing_mode='entropy' needs local_logits")
        if predicted_gain is not None:
            batch = predicted_gain.shape[0]
        elif local_logits is not None:
            batch = local_logits.shape[0]
        else:
            raise ValueError("the router needs predicted_gain or local_logits to know the batch size")
        indices = torch.nonzero(allowed).flatten()

        if self.routing_mode == "local_only":
            return torch.zeros(batch, dtype=torch.int64), None
        if self.routing_mode == "fixed_context":
            if indices.numel() == 0:
                raise ValueError("no candidate is allowed")
            if self.fixed_context_index is None or self.fixed_context_index < 0:
                chosen = int(indices[-1])
            else:
                chosen = self.fixed_context_index
                if chosen not in indices.tolist():
                    raise ValueError(f"fixed_context_index={chosen} is not an allowed candidate")
            return torch.full((batch,), chosen + 1, dtype=torch.int64), None
        if self.routing_mode == "random":
            pick = torch.randint(0, indices.numel(), (batch,), generator=generator)
            return indices[pick] + 1, None

        # entropy: uncertainty proxy.  Normalised mean entropy of the local prediction.
        thresholds = self.entropy_thresholds
        if thresholds is None:
            # Uncalibrated default ramp; calibrate on validation entropies before comparing M5 fairly.
            thresholds = tuple(0.1 + 0.4 * i / max(num_candidates - 1, 1) for i in range(num_candidates))
        if len(thresholds) != num_candidates:
            raise ValueError(f"entropy_thresholds has {len(thresholds)} entries for {num_candidates} candidates")
        with torch.no_grad():
            log_probs = F.log_softmax(local_logits.float(), dim=1)
            entropy = -(log_probs.exp() * log_probs).sum(dim=1, keepdim=True)
            weights = torch.ones_like(entropy) if local_valid_mask is None else local_valid_mask.to(entropy.dtype)
            normalized = (entropy * weights).sum(dim=(1, 2, 3, 4)) / weights.sum(dim=(1, 2, 3, 4)).clamp_min(1e-8)
            normalized = normalized / math.log(self.num_classes)
        table = torch.tensor(thresholds, dtype=torch.float32, device=normalized.device)
        exceeded = (normalized[:, None] >= table[None]) & allowed.to(normalized.device)[None]
        # largest candidate index whose threshold is exceeded, -1 if none; actions are 1-based
        rank = torch.arange(num_candidates, device=normalized.device)[None].expand(batch, -1)
        highest = torch.where(exceeded, rank, torch.full_like(rank, -1)).max(dim=1).values
        return (highest + 1).clamp_min(0), None


__all__ = [
    "COST_MODES",
    "ROUTING_MODES",
    "AdaptiveContextRouter",
    "CostArchitecture",
    "allowed_mask",
    "decoder_macs",
    "encoder_macs",
    "estimate_candidate_costs",
    "fusion_macs",
    "oracle_evaluation",
    "routing_metrics",
    "select_action",
    "semantic_block_macs",
    "utility_from_gain",
]
