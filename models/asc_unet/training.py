# -*- coding: utf-8 -*-
"""Staged training logic of ASC-U-Net.

Stage A  local U-Net supervised training (encoder + decoder only).
Stage B  multi-context supervised training: every candidate prediction gets its
         own ground-truth supervision; no routing is involved.
Stage C  context gain learning: the segmentation modules are frozen and kept in
         eval mode (so that dropout does not jitter the target) and only the
         gain predictor is trained on the measured gain.  The target is only
         informative on cases that network was not fitted on: on its training
         cases the local prediction tends to be right and the measured gain is
         about 0 (seen on the synthetic context task), which teaches the
         predictor that context never pays.  ``training.gain_holdout_cases`` of
         the entry point reserves such cases for this stage.
Stage D  optional joint training of segmentation and gain losses.

Stage E (adaptive inference) updates nothing; see ``ASCUNet3D.predict_adaptive``.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.asc_unet.asc_unet import ASCUNet3D, initialize_from_unet_checkpoint
from models.asc_unet.config import STAGES

STAGE_WEIGHTS = {
    # loss weights per stage; "config" means "take the configured value"
    "A": {"local": 1.0, "context": 0.0, "gain": 0.0, "region": 0.0},
    "B": {"local": 1.0, "context": 1.0, "gain": 0.0, "region": 0.0},
    "C": {"local": 0.0, "context": 0.0, "gain": 1.0, "region": "config"},
    "D": {"local": "config", "context": "config", "gain": "config", "region": "config"},
}


def set_stage(model: ASCUNet3D, stage: str) -> None:
    """Set ``requires_grad`` and train / eval mode of every module for ``stage``.

    Call it again after any ``model.train()``: Stage C must keep the frozen
    segmentation modules in eval mode.
    """
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}, expected one of {STAGES}")
    train_segmentation = stage in ("A", "B", "D")
    # Stage A trains the local encoder and decoder only; the context branch joins in Stage B.
    context_branch = [model.context_semantic_encoder, model.context_fusion] if model.enable_context else []
    for module in model.segmentation_modules():
        trainable = train_segmentation and (module not in context_branch or stage in ("B", "D"))
        for parameter in module.parameters():
            parameter.requires_grad = trainable
        module.train(train_segmentation)
    for module in model.gain_modules():
        for parameter in module.parameters():
            parameter.requires_grad = stage in ("C", "D")
        module.train(stage in ("C", "D"))


def stage_parameters(model: ASCUNet3D, stage: str) -> list[nn.Parameter]:
    set_stage(model, stage)
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def stage_requires_context(stage: str) -> bool:
    return stage in ("B", "C", "D")


def stage_loss_weights(criterion, stage: str) -> dict:
    """Loss weights of ``stage`` with the ``"config"`` placeholders resolved from the criterion."""
    config = criterion.config
    configured = {
        "local": config.local_weight, "context": config.context_weight,
        "gain": config.gain_weight, "region": config.region_gain_weight,
    }
    return {name: configured[name] if value == "config" else value for name, value in STAGE_WEIGHTS[stage].items()}


def stage_step(
    model: ASCUNet3D,
    criterion,
    batch,
    stage: str,
    candidate_indices=None,
) -> dict:
    """One forward pass of ``stage``; returns the loss dictionary of ``criterion``.

    Backward / optimizer step / AMP scaling stay with the caller.  In Stage C the
    candidate predictions are computed without gradients and the predictor is
    called afterwards, so its gradient exists although the backbone is frozen.
    """
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}, expected one of {STAGES}")
    weights = stage_loss_weights(criterion, stage)
    if stage == "A":
        if isinstance(batch, dict):
            image, label, valid = batch["local_image"], batch["local_label"], batch.get("local_valid_mask")
        else:
            (image, label), valid = batch, None
        if model.deep_supervision:
            outputs = {"local_logits": model(image), "candidate_logits": []}
            outputs["local_logits"], outputs["local_aux"] = outputs["local_logits"]
        else:
            outputs = {"local_logits": model(image), "candidate_logits": []}
        return criterion(outputs, label, valid, weights)

    if not model.enable_context:
        raise ValueError(f"stage {stage} needs enable_context=True")
    if isinstance(batch, (tuple, list)):
        raise ValueError(f"stage {stage} needs a nested-context batch (see nested_context_collate_fn)")
    arguments = dict(
        local_image=batch["local_image"],
        local_meta=batch["local_meta"],
        context_images=batch["context_images"],
        context_metas=batch["context_metas"],
        local_valid_mask=batch.get("local_valid_mask"),
        context_valid_masks=batch.get("context_valid_masks"),
        candidate_indices=candidate_indices,
    )
    if stage in ("B", "D"):
        # Stage B trains segmentation only; Stage D adds the gain loss (predictor inputs detached).
        # The auxiliary context-only path is computed only when its loss weight is positive.
        outputs = model.forward_candidates(
            **arguments, compute_gain=stage == "D",
            context_only=criterion.config.context_only_weight > 0,
        )
        return criterion(outputs, batch["local_label"], weights=weights)

    # Stage C: frozen backbone in eval mode, measured gain targets, predictor with gradients.
    with torch.no_grad():
        outputs = model.forward_candidates(**arguments, compute_gain=False, return_features=True)
    outputs.pop("features")
    outputs["predicted_gain"] = model.predict_gain(
        outputs["local_bottleneck"],
        outputs["local_logits"],
        outputs.get("local_valid_mask"),
        outputs["candidate_descriptors"],
        batch["local_meta"],
    )
    return criterion(outputs, batch["local_label"], weights=weights)


__all__ = [
    "STAGE_WEIGHTS",
    "initialize_from_unet_checkpoint",
    "set_stage",
    "stage_loss_weights",
    "stage_parameters",
    "stage_requires_context",
    "stage_step",
]
