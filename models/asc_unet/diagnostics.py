# -*- coding: utf-8 -*-
"""Research diagnostics of ASC-U-Net: gain calibration and routing quality.

All routing metrics use the *measured* gain of a validation set.  They are
computed on cases that the gain predictor was not trained on; reporting them on
the training cases would overstate how well the router generalises.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from models.asc_unet.context_router import allowed_mask, select_action, utility_from_gain


def _ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks (ties share a rank)."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start
        while stop + 1 < len(values) and sorted_values[stop + 1] == sorted_values[start]:
            stop += 1
        ranks[order[start : stop + 1]] = (start + stop) / 2.0
        start = stop + 1
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def gain_regression_metrics(predicted, actual, valid=None) -> dict:
    """MAE, RMSE, Spearman correlation, gain sign accuracy, positive precision / recall.

    ``predicted`` and ``actual`` are ``[N, K]``; ``valid`` marks (sample,
    candidate) pairs with a measurable target.
    """
    predicted = np.asarray(torch.as_tensor(predicted).detach().float().cpu()).reshape(-1)
    actual = np.asarray(torch.as_tensor(actual).detach().float().cpu()).reshape(-1)
    if valid is None:
        valid = np.ones_like(actual, dtype=bool)
    else:
        valid = np.asarray(torch.as_tensor(valid).detach().bool().cpu()).reshape(-1)
    predicted, actual = predicted[valid], actual[valid]
    names = ("mae", "rmse", "spearman", "sign_accuracy", "positive_precision", "positive_recall",
             "actual_gain_mean", "actual_gain_std", "actual_positive_ratio")
    if len(actual) == 0:
        return {**{name: float("nan") for name in names}, "num_pairs": 0}
    error = predicted - actual
    predicted_positive, actual_positive = predicted > 0, actual > 0
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "spearman": spearman(predicted, actual),
        "sign_accuracy": float((np.sign(predicted) == np.sign(actual)).mean()),
        "positive_precision": float((actual_positive & predicted_positive).sum() / max(predicted_positive.sum(), 1)),
        "positive_recall": float((actual_positive & predicted_positive).sum() / max(actual_positive.sum(), 1)),
        "actual_gain_mean": float(actual.mean()),
        "actual_gain_std": float(actual.std()),
        "actual_positive_ratio": float(actual_positive.mean()),
        "num_pairs": int(len(actual)),
    }


def gain_target_quantiles(actual, valid=None, quantiles=(0.05, 0.25, 0.5, 0.75, 0.95)) -> dict:
    """Empirical quantiles of the measured gain, to pick a robust loss scale (nats)."""
    values = torch.as_tensor(actual).detach().float().cpu().numpy().reshape(-1)
    if valid is not None:
        values = values[torch.as_tensor(valid).detach().bool().cpu().numpy().reshape(-1)]
    if len(values) == 0:
        return {}
    cuts = np.quantile(values, quantiles)
    return {f"q{int(q * 100):02d}": float(v) for q, v in zip(quantiles, cuts)}


def calibrate_entropy_thresholds(entropies, num_candidates: int, quantiles: Sequence[float] | None = None) -> tuple[float, ...]:
    """Entropy thresholds for routing mode ``entropy`` from validation entropies.

    The default ramp of the router is not calibrated.  This helper places the
    ``K`` thresholds at quantiles of the measured normalised entropy so that
    the actions are used at chosen rates, which makes the M5 comparison fair.
    """
    values = np.sort(np.asarray(torch.as_tensor(entropies).detach().float().cpu()).reshape(-1))
    if len(values) < 2:
        raise ValueError("not enough entropy samples to calibrate thresholds")
    if quantiles is None:
        # quantiles 0.5, 0.75, 0.875, ... -> about half of the ROIs stay local-only and
        # the rest is split across the contexts
        quantiles = tuple(1.0 - 0.5 ** (i + 1) for i in range(num_candidates))
    if len(quantiles) != num_candidates:
        raise ValueError(f"{len(quantiles)} quantiles for {num_candidates} candidates")
    thresholds = tuple(float(np.quantile(values, q)) for q in quantiles)
    return tuple(np.maximum.accumulate(thresholds))


def budget_curve(
    predicted_gain, actual_gain, candidate_costs, cost_weights: Sequence[float], minimum_gain: float = 0.0,
    max_allowed_context: int | None = None,
) -> list[dict]:
    """Routing quality for several cost weights.

    For every weight the router acts on the *predicted* gain and is scored with
    the *measured* one: mean achieved relative cost and mean measured gain of
    the selected action (0 for local-only).  This is the "performance under a
    compute budget" trade-off.
    """
    predicted = torch.as_tensor(predicted_gain).detach().float()
    actual = torch.as_tensor(actual_gain).detach().float()
    costs = torch.as_tensor(candidate_costs).detach().float().flatten()
    allowed = allowed_mask(costs.numel(), max_allowed_context).to(predicted.device)
    rows = torch.arange(predicted.shape[0], device=predicted.device)
    full_cost = torch.cat([torch.zeros(1, device=predicted.device), costs])
    curve = []
    for weight in cost_weights:
        utility = utility_from_gain(predicted, costs, float(weight))
        actions = select_action(utility, costs, allowed[None] & (predicted >= float(minimum_gain)))
        selected_gain = torch.where(actions > 0, actual[rows, (actions - 1).clamp_min(0)], torch.zeros_like(actions, dtype=actual.dtype))
        curve.append(
            {
                "cost_weight": float(weight),
                "mean_relative_cost": float((1.0 + full_cost[actions]).mean()),
                "mean_actual_gain": float(selected_gain.mean()),
                "local_only_ratio": float((actions == 0).float().mean()),
            }
        )
    return curve


class GainDiagnosticsAccumulator:
    """Collects per-batch tensors of one validation pass and reduces them once."""

    def __init__(self):
        self.rows: dict[str, list] = {}

    def update(self, **tensors) -> None:
        for name, value in tensors.items():
            if value is None:
                continue
            self.rows.setdefault(name, []).append(torch.as_tensor(value).detach().float().cpu())

    def __len__(self) -> int:
        return len(self.rows.get("actual_gain", []))

    def concatenated(self) -> dict[str, torch.Tensor]:
        return {name: torch.cat(values, dim=0) for name, values in self.rows.items()}

    def gain_metrics(self, predicted: str = "predicted_gain", actual: str = "actual_gain", valid: str | None = "target_valid") -> dict:
        data = self.concatenated()
        return gain_regression_metrics(
            data[predicted], data[actual], data.get(valid) if valid else None
        )

    def group_means(self, values: str, groups: str) -> dict[str, float]:
        """Mean of ``values`` per group label (e.g. sample kind)."""
        data = self.concatenated()
        labels = data[groups].reshape(-1).tolist()
        stacked = data[values].reshape(data[values].shape[0], -1)
        names = sorted(set(labels), key=str)
        return {str(name): float(stacked[torch.as_tensor(labels) == name].float().mean()) for name in names}


__all__ = [
    "GainDiagnosticsAccumulator",
    "budget_curve",
    "calibrate_entropy_thresholds",
    "gain_regression_metrics",
    "gain_target_quantiles",
    "spearman",
]
