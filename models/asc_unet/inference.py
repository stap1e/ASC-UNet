# -*- coding: utf-8 -*-
"""Volume-level inference and analysis for ASC-U-Net.

``sliding_window_adaptive`` is the deployable path: every local window is
routed on its own and only a selected context is cropped and encoded.
Overlapping windows are blended by uniform averaging of the softmax scores,
the same strategy as ``utils.val.evaluate_3d``.

``oracle_volume_evaluate`` is an analysis tool.  It computes every candidate of
every window, measures the gain against ground truth and reports the oracle
routing together with the fixed-context baselines.  Its numbers are upper
bounds for mechanism studies and must never be reported as deployable results.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F

from models.asc_unet.context_gain import roi_context_gain
from models.asc_unet.context_provider import VolumeCropContextProvider
from models.asc_unet.context_router import AdaptiveContextRouter, oracle_evaluation
from models.asc_unet.spatial_metadata import SpatialMetadata


def sliding_window_starts(length: int, patch: int) -> list[int]:
    """Window starts of one axis (same rule as ``utils.val.evaluate_3d``)."""
    count = math.ceil(length / patch)
    overlap = (patch * count - length) // (count - 1) if count > 1 else 0
    stride = patch - overlap
    return [min(i * stride, length - patch) for i in range(count)]


def pad_volume_to_patch(image: torch.Tensor, patch: Sequence[int], fill: float = 0.0) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Centre-pad the last three axes of ``image`` with ``fill`` until each is at least ``patch``."""
    before = [max(patch[a] - image.shape[-3 + a], 0) // 2 for a in range(3)]
    after = [max(patch[a] - image.shape[-3 + a], 0) - before[a] for a in range(3)]
    if any(before) or any(after):
        image = F.pad(image, (before[2], after[2], before[1], after[1], before[0], after[0]), value=fill)
    return image, tuple(before)


def unpad_volume(tensor: torch.Tensor, pad_before: Sequence[int], original_shape: Sequence[int]) -> torch.Tensor:
    """Undo :func:`pad_volume_to_patch` on the last three axes."""
    if not any(pad_before):
        return tensor
    return tensor[
        ...,
        pad_before[0] : pad_before[0] + original_shape[0],
        pad_before[1] : pad_before[1] + original_shape[1],
        pad_before[2] : pad_before[2] + original_shape[2],
    ]


def window_origins(padded_shape: Sequence[int], patch: Sequence[int]) -> list[tuple[int, int, int]]:
    """All sliding-window origins, in ``D, H, W`` order."""
    return [
        (d, h, w)
        for d in sliding_window_starts(padded_shape[0], patch[0])
        for h in sliding_window_starts(padded_shape[1], patch[1])
        for w in sliding_window_starts(padded_shape[2], patch[2])
    ]


def local_windows(image: torch.Tensor, origins, patch, pad_before) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack the windows of ``origins`` and flag the voxels that fall into the padding."""
    windows = torch.stack([image[..., d : d + patch[0], h : h + patch[1], w : w + patch[2]] for d, h, w in origins], dim=0)
    valid = torch.ones(len(origins), 1, *patch, dtype=torch.bool, device=image.device)
    original = tuple(image.shape[-3 + a] - pad_before[a] for a in range(3))
    for axis in range(3):
        starts = torch.tensor([origin[axis] for origin in origins], device=image.device)
        index = starts[:, None] + torch.arange(patch[axis], device=image.device)[None, :]
        inside = (index >= pad_before[axis]) & (index < pad_before[axis] + original[axis])
        shape = [len(origins), 1, 1, 1, 1]
        shape[axis + 2] = patch[axis]
        valid = valid & inside.reshape(shape)
    return windows, valid


def _blend(parts: torch.Tensor, padded_shape, patch, origins) -> torch.Tensor:
    """Uniform average of overlapping softmax maps (count-map blending)."""
    score = torch.zeros(parts.shape[1], *padded_shape, device=parts.device)
    count = torch.zeros(padded_shape, device=parts.device)
    for i, (d, h, w) in enumerate(origins):
        region = (slice(d, d + patch[0]), slice(h, h + patch[1]), slice(w, w + patch[2]))
        score[(...,) + region] += parts[i]
        count[region] += 1
    return score / count.clamp_min(1e-8)


def per_class_dice(prediction: torch.Tensor, label: torch.Tensor, num_classes: int, ignore_index: int = 255) -> torch.Tensor:
    """Foreground Dice per class; ``nan`` where the class is absent from the ground truth."""
    prediction, label = prediction.reshape(-1), label.reshape(-1)
    usable = label != ignore_index
    prediction, label = prediction[usable], label[usable]
    dice = torch.full((num_classes - 1,), float("nan"), device=label.device)
    for class_index in range(1, num_classes):
        target = label == class_index
        if target.any():
            predicted = prediction == class_index
            dice[class_index - 1] = 2.0 * (target & predicted).sum().float() / (target.sum() + predicted.sum() + 1e-7)
    return dice


@torch.no_grad()
def sliding_window_adaptive(
    model,
    image: torch.Tensor,
    local_shape: Sequence[int],
    context_shapes: Sequence[Sequence[int]],
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    cost_weight: float | None = None,
    minimum_gain: float | None = None,
    max_allowed_context: int | None = None,
    affine=None,
    align_stride: int | None = 16,
    chunk_hint: int = 4,
) -> dict:
    """Route every sliding window independently and blend the softmax scores.

    ``image`` is ``[C, D, H, W]`` on the model's device and the model must be in
    eval mode.  Returns ``probs [num_classes, D, H, W]`` in the original frame
    together with the per-window routing records.
    """
    patch = tuple(int(s) for s in local_shape)
    original_shape = tuple(image.shape[-3:])
    image, pad_before = pad_volume_to_patch(image, patch)
    padded_shape = tuple(image.shape[-3:])
    origins = window_origins(padded_shape, patch)
    provider = VolumeCropContextProvider(
        [image], context_shapes, spacing, affine, align_stride, device=image.device, case_ids=["volume"]  # [C, D, H, W]
    )
    scores, actions, predicted = [], [], []
    executed, encoder_calls = 0, 0
    for start in range(0, len(origins), max(1, int(chunk_hint))):
        chunk = origins[start : start + max(1, int(chunk_hint))]
        windows, valid = local_windows(image, chunk, patch, pad_before)
        metas = [SpatialMetadata("volume", padded_shape, origin, patch, spacing) for origin in chunk]
        provider.set_local_rois(metas, volume_index=0)  # every window belongs to the same volume
        result = model.predict_adaptive(
            windows, metas, provider, cost_weight=cost_weight, minimum_gain=minimum_gain,
            max_allowed_context=max_allowed_context, local_valid_mask=valid,
        )
        scores.append(torch.softmax(result["logits"].float(), dim=1))
        actions.append(result["selected_actions"].cpu())
        if result["predicted_gain"] is not None:
            predicted.append(result["predicted_gain"].cpu())
        executed += result["executed_context_count"]
        encoder_calls += result["context_encoder_calls"]
    probs = unpad_volume(_blend(torch.cat(scores, dim=0), padded_shape, patch, origins), pad_before, original_shape)
    return {
        "probs": probs,
        "actions": torch.cat(actions),
        "predicted_gain": torch.cat(predicted) if predicted else None,
        "executed_context_count": executed,
        "context_encoder_calls": encoder_calls,
        "window_origins": origins,
    }


@torch.no_grad()
def oracle_volume_evaluate(
    model,
    image: torch.Tensor,
    label: torch.Tensor,
    local_shape: Sequence[int],
    context_shapes: Sequence[Sequence[int]],
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    candidate_costs: torch.Tensor | None = None,
    cost_weights: Sequence[float] = (0.0,),
    oracle_cost_weight: float = 0.0,
    minimum_gain: float = 0.0,
    ignore_index: int = 255,
    affine=None,
    align_stride: int | None = 16,
    chunk_hint: int = 4,
    entropy_thresholds: Sequence[float] | None = None,
    return_maps: bool = False,
) -> dict:
    """Analysis only (needs ground truth, computes every candidate): not a deployable path.

    Every sliding window computes every candidate (``forward_candidates``); the
    gain of each candidate is measured against ``label``.  The result holds the
    blended prediction maps of the local model, of every fixed candidate, of the
    oracle ``argmax_k (G_k - oracle_cost_weight C_k)`` and of the gain router
    acting on the *predicted* gain for every weight in ``cost_weights``, plus the
    per-window gains needed by ``gain_regression_metrics`` and
    ``routing_metrics`` (``routed_*`` keys need a gain predictor, ``entropy``
    needs ``entropy_thresholds``).

    ``return_maps`` adds the probability maps (``local_probs``,
    ``candidate_probs``, ``routed_probs``); they are large and off by default.
    """
    patch = tuple(int(s) for s in local_shape)
    original_shape = tuple(image.shape[-3:])
    image, pad_before = pad_volume_to_patch(image, patch)
    # Padded label voxels are "unknown", never real background.
    label, _ = pad_volume_to_patch(label[None].float(), patch, fill=float(ignore_index))
    label = label[0].to(torch.int64)
    padded_shape = tuple(image.shape[-3:])
    origins = window_origins(padded_shape, patch)
    provider = VolumeCropContextProvider(
        [image], context_shapes, spacing, affine, align_stride, device=image.device, case_ids=["volume"]  # [C, D, H, W]
    )
    num_classes, num_candidates = model.num_classes, len(context_shapes)
    has_predictor = model.context_gain_predictor is not None
    gain_router = AdaptiveContextRouter("learned_gain") if has_predictor else None
    entropy_router = (
        AdaptiveContextRouter("entropy", entropy_thresholds=entropy_thresholds, num_classes=num_classes)
        if entropy_thresholds is not None else None
    )
    cost_weights = tuple(float(weight) for weight in cost_weights)
    routed_names = [f"routed_{weight:g}" for weight in cost_weights] if gain_router is not None else []
    names = ["local", "oracle"] + [f"candidate_{k}" for k in range(num_candidates)] + routed_names
    if entropy_router:
        names.append("entropy")
    maps = {name: [] for name in names}
    gains, counts, predicted, actions = [], [], [], {"oracle": []}
    if gain_router is not None:
        actions.update({f"routed_{weight:g}": [] for weight in cost_weights})
    if entropy_router:
        actions["entropy"] = []
    entropies = []  # always recorded: they calibrate the thresholds of the entropy router
    for start in range(0, len(origins), max(1, int(chunk_hint))):
        chunk = origins[start : start + max(1, int(chunk_hint))]
        windows, valid = local_windows(image, chunk, patch, pad_before)
        labels = torch.stack([label[d : d + patch[0], h : h + patch[1], w : w + patch[2]] for d, h, w in chunk], dim=0)
        metas = [SpatialMetadata("volume", padded_shape, origin, patch, spacing) for origin in chunk]
        provider.set_local_rois(metas, volume_index=0)  # every window belongs to the same volume
        by_action = [[provider.get_context(i, action) for i in range(len(chunk))] for action in range(1, num_candidates + 1)]
        outputs = model.forward_candidates(
            windows, metas,
            [torch.cat([sample.image for sample in group], dim=0) for group in by_action],
            [[sample.meta for sample in group] for group in by_action],
            valid,
            [torch.cat([sample.valid_mask for sample in group], dim=0) for group in by_action],
            compute_gain=has_predictor,
        )
        measured = [roi_context_gain(outputs["local_logits"], logits, labels, valid, ignore_index) for logits in outputs["candidate_logits"]]
        gain = torch.stack([entry.gain for entry in measured], dim=1)  # [chunk, K], 0 where no label is usable
        count = torch.stack([entry.count for entry in measured], dim=1)
        gains.append(gain.cpu())
        counts.append(count.cpu())
        costs = model.context_router.candidate_costs(patch, context_shapes) if candidate_costs is None else candidate_costs
        oracle_actions, _ = oracle_evaluation(gain, costs, oracle_cost_weight, minimum_gain)
        actions["oracle"].append(oracle_actions.cpu())

        local_probs = torch.softmax(outputs["local_logits"].float(), dim=1)
        candidate_probs = [torch.softmax(logits.float(), dim=1) for logits in outputs["candidate_logits"]]
        maps["local"].append(local_probs)

        def select(chosen):
            blended = local_probs.clone()
            for k, probabilities in enumerate(candidate_probs):
                rows = chosen == k + 1
                blended[rows] = probabilities[rows]
            return blended

        maps["oracle"].append(select(oracle_actions))
        for k, probabilities in enumerate(candidate_probs):
            maps[f"candidate_{k}"].append(probabilities)
        if gain_router is not None:
            predicted_gain = outputs["predicted_gain"]
            predicted.append(predicted_gain.cpu())
            for weight in cost_weights:
                chosen, _ = gain_router.route(predicted_gain, costs, cost_weight=weight, minimum_gain=minimum_gain)
                actions[f"routed_{weight:g}"].append(chosen.cpu())
                maps[f"routed_{weight:g}"].append(select(chosen))
        entropies.append(_normalized_entropy(outputs["local_logits"], valid, num_classes).cpu())
        if entropy_router is not None:
            chosen, _ = entropy_router.route(None, costs, local_logits=outputs["local_logits"], local_valid_mask=valid)
            actions["entropy"].append(chosen.cpu())
            maps["entropy"].append(select(chosen))

    full_label = unpad_volume(label, pad_before, original_shape)
    result = {
        "window_gains": torch.cat(gains),
        "window_counts": torch.cat(counts),
        "predicted_gain": torch.cat(predicted) if predicted else None,
        "window_origins": origins,
    }
    for name, chosen in actions.items():
        result[f"{name}_actions"] = torch.cat(chosen)
    result["window_entropy"] = torch.cat(entropies)
    for name, chunks in maps.items():
        blended = unpad_volume(_blend(torch.cat(chunks, dim=0), padded_shape, patch, origins), pad_before, original_shape)
        result[f"{name}_dice"] = per_class_dice(blended.argmax(dim=0), full_label, num_classes, ignore_index)
        if return_maps:
            result[f"{name}_probs"] = blended
    return result


def _normalized_entropy(local_logits, valid, num_classes) -> torch.Tensor:
    """Mean entropy of the local prediction over the valid voxels of every window, divided by ``ln(num_classes)``."""
    log_probs = F.log_softmax(local_logits.float(), dim=1)
    entropy = -(log_probs.exp() * log_probs).sum(dim=1, keepdim=True)
    weights = torch.ones_like(entropy) if valid is None else valid.to(entropy.dtype)
    normalized = (entropy * weights).sum(dim=(1, 2, 3, 4)) / weights.sum(dim=(1, 2, 3, 4)).clamp_min(1e-8)
    return normalized / math.log(num_classes)


__all__ = [
    "local_windows",
    "oracle_volume_evaluate",
    "pad_volume_to_patch",
    "per_class_dice",
    "sliding_window_adaptive",
    "sliding_window_starts",
    "unpad_volume",
    "window_origins",
]
