# -*- coding: utf-8 -*-
"""Fully supervised losses of ASC-U-Net.

    L = lambda_local * L_local + lambda_ctx * L_ctx + lambda_gain * L_gain
        + lambda_region_gain * L_region

Every candidate prediction covers exactly the local ROI and is supervised with
the local ground truth.  There is no consistency-only term, no term that forces
a context prediction to be better than the local one, and no term that pushes
the gain to be positive.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.asc_unet.config import GAIN_LOSSES, GAIN_WEIGHTINGS, LossConfig
from models.asc_unet.context_gain import context_gain_map, region_gain_map, roi_context_gain, valid_voxel_mask

_DICE_SMOOTH = 1e-5  # same smoothing as utils.util.DiceLoss


def _voxel_valid(valid: torch.Tensor) -> torch.Tensor:
    """``[B, 1, D, H, W]`` or ``[B, D, H, W]`` mask -> float ``[B, D, H, W]``."""
    return (valid[:, 0] if valid.ndim == 5 else valid).to(torch.float32)


def masked_ce(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, ignore_index: int) -> torch.Tensor:
    """Mean cross-entropy over valid voxels (all voxels of the batch, like ``CrossEntropyLoss``)."""
    valid = _voxel_valid(valid)
    out_of_range = ((target >= logits.shape[1]) | (target < 0)) & (target != ignore_index)
    safe_target = torch.where(valid > 0, target, torch.full_like(target, ignore_index))
    safe_target = safe_target.masked_fill(out_of_range, ignore_index)
    per_voxel = F.cross_entropy(logits.float(), safe_target, reduction="none", ignore_index=ignore_index)
    return (per_voxel * valid).sum() / valid.sum().clamp_min(1.0)


def masked_soft_dice(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Soft Dice averaged over classes; identical to ``utils.util.DiceLoss`` when ``valid`` is all ones."""
    probabilities = torch.softmax(logits.float(), dim=1)
    voxel_valid = _voxel_valid(valid)  # [B, D, H, W]
    valid_values = voxel_valid[:, None].to(probabilities.dtype)
    dims = (0,) + tuple(range(2, probabilities.ndim))
    prediction_sum = (probabilities * valid_values).sum(dim=dims)
    safe_target = torch.where(voxel_valid > 0, target, torch.zeros_like(target))
    flat_target = safe_target.reshape(-1)
    flat_valid = voxel_valid.reshape(-1)
    num_classes = probabilities.shape[1]
    target_sum = probabilities.new_zeros(num_classes).scatter_add(0, flat_target, flat_valid)
    target_probabilities = probabilities.gather(1, safe_target.unsqueeze(1)).squeeze(1)
    intersection = probabilities.new_zeros(num_classes).scatter_add(
        0, flat_target, (target_probabilities * voxel_valid).reshape(-1)
    )
    denominator = prediction_sum + target_sum
    class_loss = 1.0 - (2.0 * intersection + _DICE_SMOOTH) / (denominator + _DICE_SMOOTH)
    # A class absent from both sides is already correct and must not create a NaN or a gradient.
    class_loss = torch.where(denominator > 0, class_loss, torch.zeros_like(class_loss))
    return class_loss.mean()


class MaskedSegmentationLoss(nn.Module):
    """``(ce_weight * CE + dice_weight * Dice) / (ce_weight + dice_weight)`` with valid-mask support.

    With unit weights this is the project's ``(CE + Dice) / 2``.  Voxels with
    ``ignore_index`` or with a zero ``valid_mask`` entry take no part.
    """

    def __init__(self, num_classes: int, ce_weight: float = 1.0, dice_weight: float = 1.0, ignore_index: int = 255):
        super().__init__()
        self.num_classes = int(num_classes)
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.ignore_index = int(ignore_index)

    def forward(self, logits: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor | None = None, return_components: bool = False):
        if logits.shape[1] != self.num_classes:
            raise ValueError(f"expected {self.num_classes} classes, got logits with {logits.shape[1]} channels")
        if logits.shape[-3:] != target.shape[-3:]:
            raise ValueError(f"logits {tuple(logits.shape)} and target {tuple(target.shape)} do not match spatially")
        target = target.long()
        valid = valid_voxel_mask(target, self.ignore_index, valid_mask).to(logits.device)
        ce = masked_ce(logits, target, valid, self.ignore_index)
        dice = masked_soft_dice(logits, target, valid)
        total = (self.ce_weight * ce + self.dice_weight * dice) / (self.ce_weight + self.dice_weight)
        return (total, ce, dice) if return_components else total


def robust_gain_loss(predicted: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, loss_type: str, beta: float) -> torch.Tensor:
    """SmoothL1 (or Huber) regression on the detached gain target, over valid (sample, candidate) pairs."""
    if loss_type not in GAIN_LOSSES:
        raise ValueError(f"unknown gain_loss_type {loss_type!r}, expected one of {GAIN_LOSSES}")
    if loss_type == "smooth_l1":
        per_pair = F.smooth_l1_loss(predicted.float(), target.float(), reduction="none", beta=float(beta))
    else:
        per_pair = F.huber_loss(predicted.float(), target.float(), reduction="none", delta=float(beta))
    weights = valid.to(per_pair.dtype)
    return (per_pair * weights).sum() / weights.sum().clamp_min(1.0)


class ASCSupervisedLoss(nn.Module):
    """Loss for the outputs of ``ASCUNet3D.forward_candidates``.

    ``weights`` overrides the configured stage weights, e.g. ``{"local": 0,
    "context": 0}`` in Stage C where only the gain predictor is trained.
    Everything under ``diagnostics`` is detached and meant for logging.
    """

    def __init__(self, config: LossConfig, num_classes: int, boundary_width: int = 2):
        super().__init__()
        config.validate()
        self.config = config
        self.boundary_width = int(boundary_width)
        self.segmentation = MaskedSegmentationLoss(num_classes, config.ce_weight, config.dice_weight, config.ignore_index)

    def forward(self, outputs: dict, local_label: torch.Tensor, local_valid_mask=None, weights: dict | None = None) -> dict:
        config = self.config
        override = weights or {}
        weight = {
            "local": override.get("local", config.local_weight),
            "context": override.get("context", config.context_weight),
            "context_only": override.get("context_only", config.context_only_weight),
            "gain": override.get("gain", config.gain_weight),
            "region": override.get("region", config.region_gain_weight),
        }
        label = local_label.long()
        predictions = [outputs["local_logits"]] + list(outputs["candidate_logits"])
        for name, logits in zip(["local"] + ["candidate"] * len(outputs["candidate_logits"]), predictions):
            if logits.shape[-3:] != label.shape[-3:]:
                raise ValueError(f"every candidate prediction must cover exactly the local ROI ({name} logits {tuple(logits.shape[-3:])})")
        valid = valid_voxel_mask(
            label, config.ignore_index, local_valid_mask if local_valid_mask is not None else outputs.get("local_valid_mask")
        ).to(outputs["local_logits"].device)

        local_loss, local_ce, local_dice = self.segmentation(outputs["local_logits"], label, valid, return_components=True)
        aux = outputs.get("local_aux")
        if aux:
            local_loss = local_loss + sum(self.segmentation(logits, label, valid) for logits in aux)

        candidate_logits = list(outputs["candidate_logits"])
        context_losses = [self.segmentation(logits, label, valid) for logits in candidate_logits]
        context_aux = outputs.get("context_aux") or []
        if context_aux:
            context_losses = [
                loss + sum(self.segmentation(logits, label, valid) for logits in aux_k)
                for loss, aux_k in zip(context_losses, context_aux)
            ]
        context_loss = torch.stack(context_losses).mean() if context_losses else local_loss.new_zeros(())
        # Auxiliary path: candidates decoded from the aligned context with the local feature zeroed.
        context_only_losses = [
            self.segmentation(logits, label, valid) for logits in (outputs.get("context_only_logits") or [])
        ]
        context_only_loss = torch.stack(context_only_losses).mean() if context_only_losses else local_loss.new_zeros(())

        predicted = outputs.get("predicted_gain")
        region_predicted = None
        if isinstance(predicted, tuple):
            predicted, region_predicted = predicted
        gain_targets = [
            roi_context_gain(
                outputs["local_logits"], logits, label, valid, config.ignore_index,
                config.gain_target_weighting, self.boundary_width,
            )
            for logits in candidate_logits
        ]
        zero = local_loss.new_zeros(())
        actual_gain = torch.stack([t.gain for t in gain_targets], dim=1) if gain_targets else None
        target_valid = torch.stack([t.count > 0 for t in gain_targets], dim=1) if gain_targets else None
        gain_loss, region_loss = zero, zero
        if predicted is not None and actual_gain is not None:
            # The target is measured from predictions, detached: stop-gradient sg(G).
            gain_loss = robust_gain_loss(predicted, actual_gain.detach(), target_valid, config.gain_loss_type, config.gain_huber_beta)
            if region_predicted is not None:
                grid = region_predicted.shape[-3:]
                region_targets, region_valid = [], []
                for logits in candidate_logits:
                    gain_map, _ = context_gain_map(outputs["local_logits"], logits, label, valid, config.ignore_index)
                    region_map, region_ok = region_gain_map(gain_map, valid, grid)
                    region_targets.append(region_map[:, 0])
                    region_valid.append(region_ok[:, 0])
                region_target = torch.stack(region_targets, dim=1)
                region_valid = torch.stack(region_valid, dim=1)
                region_loss = robust_gain_loss(
                    region_predicted, region_target.detach(), region_valid, config.gain_loss_type, config.gain_huber_beta
                )

        total = (
            weight["local"] * local_loss + weight["context"] * context_loss
            + weight["context_only"] * context_only_loss
            + weight["gain"] * gain_loss + weight["region"] * region_loss
        )
        result = {
            "total_loss": total,
            "local_loss": local_loss,
            "context_loss": context_loss,
            "context_only_loss": context_only_loss,
            "gain_loss": gain_loss,
            "region_gain_loss": region_loss,
            "local_ce": local_ce,
            "local_dice": local_dice,
            "context_seg_losses": context_losses,
            "weights": weight,
        }
        result["diagnostics"] = self.diagnostics(outputs, gain_targets, predicted)
        return result

    @staticmethod
    def diagnostics(outputs: dict, gain_targets, predicted) -> dict:
        """Detached tensors: measured / predicted gains, gate statistics, padding ratios."""
        with torch.no_grad():
            diagnostics = {}
            if gain_targets:
                for name in ("gain", "count", "gain_all_voxels", "gain_foreground", "gain_background", "gain_boundary"):
                    diagnostics[name] = torch.stack([getattr(t, name) for t in gain_targets], dim=1)
                positive = (diagnostics["gain"] > 0) & (diagnostics["count"] > 0)
                negative = (diagnostics["gain"] < 0) & (diagnostics["count"] > 0)
                valid_pairs = (diagnostics["count"] > 0).sum()
                diagnostics["positive_gain_ratio"] = positive.sum().float() / valid_pairs.clamp_min(1)
                diagnostics["negative_gain_ratio"] = negative.sum().float() / valid_pairs.clamp_min(1)
            if predicted is not None and not isinstance(predicted, tuple):
                diagnostics["predicted_gain"] = predicted.detach().float()
            # add / concat fusion has no gate: forward_candidates reports None for those candidates
            gates = [gate for gate in (outputs.get("fusion_gates") or []) if gate is not None]
            if gates:
                stacked = torch.stack(gates, dim=1)  # [B, K, 1, d, h, w]
                diagnostics["fusion_gate_mean"] = stacked.mean()
                diagnostics["fusion_gate_std"] = stacked.std()
            if outputs.get("padding_ratio"):
                diagnostics["context_padding_ratio"] = torch.tensor(outputs["padding_ratio"])
            invalid = [meta.invalid_ratio() for metas in outputs.get("context_metas", []) for meta in metas]
            if invalid:
                diagnostics["context_invalid_ratio"] = torch.tensor(invalid).view(len(outputs.get("context_metas", [])), -1).mean(1)
            return diagnostics


__all__ = ["ASCSupervisedLoss", "MaskedSegmentationLoss", "masked_ce", "masked_soft_dice", "robust_gain_loss"]
