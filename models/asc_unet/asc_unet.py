# -*- coding: utf-8 -*-
"""ASC-U-Net: adaptive semantic context learning for 3D medical image segmentation.

A local ROI and nested, larger context crops of the same patient share one
U-Net encoder.  For every candidate context, the context bottleneck feature is
physically aligned to the local grid (``spatial_alignment``), fused into the
local bottleneck with a gated residual (``context_fusion``) and decoded by the
*same* decoder.  All candidate predictions cover exactly the local ROI and are
supervised with its ground truth, which yields a measurable per-ROI context
gain (``context_gain``).  A gain predictor that only sees local information is
trained on that target, and the router (``context_router``) uses it to decide
whether an extra context is worth computing.

Three entry points:

* ``forward(x)``              local U-Net, same interface as ``unet_3D_wtcls``.
* ``forward_candidates(...)`` training / analysis: every candidate is computed.
* ``predict_adaptive(...)``   inference: only the context selected by the
                              router is ever cropped or encoded.

Research question (not a result): do different regions need different amounts
of visual context, and can the network learn that requirement?
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.asc_unet.config import ASCConfig, GainConfig, RouterConfig, SemanticBlockConfig
from models.asc_unet.context_encoder import ContextSemanticEncoder
from models.asc_unet.context_fusion import AdaptiveContextFusion3D
from models.asc_unet.context_gain import ContextGainPredictor
from models.asc_unet.context_provider import ContextProvider
from models.asc_unet.context_router import AdaptiveContextRouter, CostArchitecture
from models.asc_unet.dynamic_decoder import DynamicShapeDecoder3D
from models.asc_unet.dynamic_encoder import DynamicShapeEncoder3D, compute_padding
from models.asc_unet.spatial_alignment import PhysicalSpatialAlignment3D
from models.asc_unet.spatial_metadata import (
    CandidateDescriptors,
    SpatialMetadata,
    as_meta_list,
    build_candidate_descriptors,
    metas_to_spacing,
)
from models.asc_unet.spacing_embedding import SpacingConditioner

DEFAULT_CONTEXT_SHAPES = ((128, 128, 128), (160, 160, 160), (192, 192, 192))
_BACKBONE_PREFIXES = ("encoder.", "decoder.")


def _context_tuple(value) -> tuple[tuple[int, int, int], ...]:
    return tuple(tuple(int(s) for s in shape) for shape in (value or ()))


def default_candidate_log_fov_ratio(local_metas, context_shapes) -> torch.Tensor:
    """``log(FOV_k / FOV_local)`` ``[B, K, 3]`` from the local metadata and candidate shapes."""
    shapes = torch.tensor(_context_tuple(context_shapes), dtype=torch.float64)
    rows = []
    for meta in local_metas:
        local_fov = torch.tensor(meta.physical_fov, dtype=torch.float64)
        rows.append(torch.log(shapes * torch.tensor(meta.spacing, dtype=torch.float64) / local_fov))
    return torch.stack(rows, dim=0).to(torch.float32)


def normalize_valid_mask(valid_mask, batch: int, device=None) -> torch.Tensor | None:
    """Bring a voxel mask to ``[B, 1, D, H, W]`` bool (or return None)."""
    if valid_mask is None:
        return None
    valid = valid_mask.to(torch.bool)
    if valid.ndim == 4:
        valid = valid[:, None]
    if valid.shape[0] == 1 and batch > 1:
        valid = valid.expand(batch, -1, -1, -1, -1)
    return valid.to(device)


def pad_valid_mask(valid_mask, batch: int, padded_shape, device=None) -> torch.Tensor | None:
    """Same as :func:`normalize_valid_mask`, then zero-padded on the high-index side."""
    valid = normalize_valid_mask(valid_mask, batch, device)
    if valid is None:
        return None
    pad = []
    for axis in range(2, -1, -1):
        pad += [0, int(padded_shape[axis]) - valid.shape[-3 + axis]]
    if any(pad):
        valid = F.pad(valid.to(torch.uint8), pad).to(torch.bool)
    return valid


class ASCUNet3D(nn.Module):
    """Variable-shape U-Net with shared-weight context fusion and gain routing.

    ``num_classes`` comes from the dataset.  ``context_shapes`` are the default
    candidate contexts (an experiment setting, not an architectural constant):
    the number of candidates can change at call time because the gain head is
    shared across candidates.  With ``enable_context=False`` the model is the
    plain dynamic-shape U-Net (variants M0 / M1).
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
        feature_channels: Sequence[int] = (16, 32, 64, 128, 256),
        context_shapes=DEFAULT_CONTEXT_SHAPES,
        norm_type: str = "instance",
        fusion_mode: str = "gated_residual",
        fusion_levels: Sequence[int] = (4,),
        context_mode: str = "identity",
        enable_spacing_conditioning: bool = False,
        enable_gain_predictor: bool = True,
        detach_router_input: bool | None = None,
        enable_context: bool = True,
        variable_shape_training: bool = True,
        pad_multiple: Sequence[int] = (16, 16, 16),
        group_num_groups: int = 8,
        gate_channels: int = 1,
        residual_init_std: float = 1e-3,
        dropout: float = 0.3,
        deep_supervision: bool = False,
        gradient_checkpointing: bool = False,
        min_valid_fraction: float = 0.5,
        reference_spacing: Sequence[float] = (1.0, 1.0, 1.0),
        routing: RouterConfig | None = None,
        gain: GainConfig | None = None,
        context_block: SemanticBlockConfig | None = None,
    ):
        super().__init__()
        routing = routing or RouterConfig()
        gain = gain or GainConfig()
        context_block = context_block or SemanticBlockConfig()
        if detach_router_input is not None:
            gain = dataclasses.replace(gain, detach_input=bool(detach_router_input))
        feature_channels = tuple(int(c) for c in feature_channels)
        last = len(feature_channels) - 1
        levels = tuple(sorted(int(level) for level in fusion_levels))
        if not levels or not set(levels) <= {last - 1, last}:
            raise ValueError(f"fusion_levels must be a non-empty subset of ({last - 1}, {last}), got {fusion_levels}")

        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.feature_channels = feature_channels
        self.total_stride = 2**last
        self.enable_context = bool(enable_context)
        self.context_shapes = _context_tuple(context_shapes) if enable_context else ()
        self.fusion_levels = levels
        self.fusion_mode = fusion_mode
        self.gate_channels = int(gate_channels)
        self.residual_init_std = float(residual_init_std)
        self.context_mode = context_mode
        self.context_block_config = context_block
        self.min_valid_fraction = float(min_valid_fraction)
        self.deep_supervision = bool(deep_supervision)
        self.pad_multiple = tuple(int(m) for m in pad_multiple)

        self.encoder = DynamicShapeEncoder3D(
            in_channels, feature_channels, norm_type, group_num_groups, pad_multiple,
            variable_shape_training, dropout, gradient_checkpointing,
        )
        self.decoder = DynamicShapeDecoder3D(num_classes, feature_channels, norm_type, group_num_groups, deep_supervision)
        self.spacing_conditioner = None
        if enable_spacing_conditioning:
            self.spacing_conditioner = SpacingConditioner(feature_channels, reference_spacing)

        # Context branch: one encoder / decoder object is shared, never one copy per context shape.
        self.context_semantic_encoder = None
        self.spatial_aligner = None
        self.context_fusion = None
        self.context_gain_predictor = None
        self.context_router = None
        if self.enable_context:
            if not self.context_shapes:
                raise ValueError("context_shapes must not be empty when enable_context is true")
            self.context_semantic_encoder = ContextSemanticEncoder(
                feature_channels[last], context_mode,
                context_block.num_blocks, context_block.num_heads, context_block.mlp_ratio,
                context_block.max_tokens, context_block.position_encoding, context_block.num_fourier_freqs,
                context_block.fourier_sigma, context_block.dropout, context_block.large_kernel_size,
                context_block.large_kernel_dilation, context_block.large_kernel_activation,
                min_valid_fraction, feature_stride=self.total_stride,
            )
            self.spatial_aligner = PhysicalSpatialAlignment3D(min_valid_fraction)
            self.context_fusion = nn.ModuleDict(
                {
                    str(level): AdaptiveContextFusion3D(feature_channels[level], fusion_mode, gate_channels, residual_init_std)
                    for level in levels
                }
            )
            extra_dim = self.spacing_conditioner.mlp[-1].out_features if self.spacing_conditioner is not None else 0
            if enable_gain_predictor:
                self.context_gain_predictor = ContextGainPredictor(
                    feature_channels[last], gain.hidden_dim, gain.candidate_embedding_dim,
                    gain.detach_input, gain.region_head, extra_dim=extra_dim, output_init_std=gain.output_init_std,
                    pooling=gain.pooling,
                )
            if routing.mode == "learned_gain" and self.context_gain_predictor is None:
                raise ValueError("routing.mode 'learned_gain' needs gain.enabled=True")
            self.context_router = AdaptiveContextRouter(
                routing.mode, routing.cost_mode, routing.cost_weight, routing.minimum_gain,
                routing.max_allowed_context, routing.allowed_candidate_mask, routing.fixed_context_index,
                routing.entropy_thresholds, num_classes, routing.latency_table, routing.baseline_latency,
                architecture=self.cost_architecture(),
            )

    # ------------------------------------------------------------------ construction helpers
    @classmethod
    def from_config(cls, config, num_classes: int) -> "ASCUNet3D":
        """Build from an :class:`ASCConfig` or an experiment config (its ``model`` section)."""
        model = getattr(config, "model", config)
        fusion, context, dynamic = model.fusion, model.context, model.dynamic_shape
        return cls(
            num_classes=num_classes, in_channels=model.in_channels, feature_channels=model.feature_channels,
            context_shapes=model.context_shapes, norm_type=model.norm_type,
            fusion_mode=fusion.mode, fusion_levels=fusion.levels, gate_channels=fusion.gate_channels,
            residual_init_std=fusion.residual_init_std,
            context_mode=context.semantic_mode, enable_context=context.enabled,
            min_valid_fraction=context.min_valid_fraction, context_block=context.block,
            enable_spacing_conditioning=model.spacing.enabled, reference_spacing=model.spacing.reference_spacing,
            enable_gain_predictor=model.gain.enabled, routing=model.routing, gain=model.gain,
            variable_shape_training=dynamic.enabled, pad_multiple=dynamic.pad_multiple,
            group_num_groups=model.group_num_groups, dropout=model.dropout,
            deep_supervision=model.deep_supervision, gradient_checkpointing=model.gradient_checkpointing,
        )

    def cost_architecture(self) -> CostArchitecture:
        block = self.context_block_config
        return CostArchitecture(
            in_channels=self.in_channels, num_classes=self.num_classes, feature_channels=self.feature_channels,
            fusion_mode=self.fusion_mode, gate_channels=self.gate_channels, context_mode=self.context_mode,
            context_num_blocks=block.num_blocks, large_kernel_size=block.large_kernel_size,
            mlp_ratio=block.mlp_ratio, num_fourier_freqs=block.num_fourier_freqs,
        )

    @property
    def classifier(self) -> nn.Conv3d:
        """Same module as ``self.decoder.classifier`` (kept under the original U-Net name)."""
        return self.decoder.classifier

    def segmentation_modules(self) -> list[nn.Module]:
        """Modules trained by the segmentation loss (Stages A, B, D)."""
        modules = [self.encoder, self.decoder]
        if self.enable_context:
            modules += [self.context_semantic_encoder, self.context_fusion]
        if self.spacing_conditioner is not None:
            modules.append(self.spacing_conditioner)
        return modules

    def gain_modules(self) -> list[nn.Module]:
        return [] if self.context_gain_predictor is None else [self.context_gain_predictor]

    def padded_shape(self, shape) -> tuple[int, int, int]:
        return compute_padding(shape, self.pad_multiple).padded_shape

    def _require_context(self, name: str) -> None:
        if not self.enable_context:
            raise ValueError(f"{name}() needs enable_context=True")

    def _spacing(self, local_metas, device) -> torch.Tensor | None:
        if self.spacing_conditioner is None:
            return None
        return metas_to_spacing(local_metas, device)

    def _decode(self, features, shape, return_decoder_features: bool = False):
        output = self.decoder(features, return_decoder_features, self.deep_supervision)
        decoder_feature, aux = None, None
        if self.deep_supervision and return_decoder_features:
            logits, decoder_feature, aux = output
        elif self.deep_supervision:
            logits, aux = output
        elif return_decoder_features:
            logits, decoder_feature = output
        else:
            logits = output
        if logits.shape[-3:] != tuple(shape):
            logits = logits[..., : shape[0], : shape[1], : shape[2]]
        if return_decoder_features:
            return logits, decoder_feature, aux
        return (logits, aux) if aux is not None else logits

    # ------------------------------------------------------------------ context branch
    def _context_features(self, context_image, context_metas, context_valid):
        """Encode a context crop; the valid mask follows the encoder's padding."""
        context_valid = pad_valid_mask(
            context_valid, context_image.shape[0], self.padded_shape(context_image.shape[-3:]), context_image.device
        )
        deepest_only = self.fusion_levels == (len(self.feature_channels) - 1,)
        context_features = self.encoder(
            context_image, self.spacing_conditioner, self._spacing(context_metas, context_image.device), deepest_only
        )
        return context_features, context_valid

    def _align_context(self, context_features, local_metas, context_metas, context_valid, local_shape_hint):
        """Semantic block + physical alignment for every fusion level.

        Returns ``[(level, aligned_feature, aligned_valid_mask), ...]``.
        """
        last = len(self.feature_channels) - 1
        # The context encoder returns either the full feature list or, when only the
        # bottleneck is fused, a single-element list holding that bottleneck.
        bottleneck_only = len(context_features) == 1
        aligned_levels = []
        for level in self.fusion_levels:
            stride = 2**level
            context = context_features[0] if bottleneck_only else context_features[level]
            if level == last and self.context_semantic_encoder is not None:
                context = self.context_semantic_encoder(context, local_metas, context_metas, context_valid)
            aligned, aligned_valid = self.spatial_aligner(
                context, local_metas, context_metas, context_valid, local_stride=stride, context_stride=stride
            )
            if aligned.shape[-3:] != tuple(local_shape_hint[level]):
                raise RuntimeError(
                    f"aligned context grid {tuple(aligned.shape[-3:])} does not match the local grid "
                    f"{tuple(local_shape_hint[level])}"
                )
            aligned_levels.append((level, aligned, aligned_valid))
        return aligned_levels

    def _fuse(self, local_features, aligned_levels, context_only: bool = False):
        """Fuse the aligned context into the local features.

        With ``context_only`` the local feature is replaced by zeros at every
        fusion level, so the fused feature is built from the context alone
        (shallower local skip features are untouched).  That auxiliary path is
        supervised like the normal candidate and gives the context branch a
        first-order gradient from the first step.
        """
        fused = list(local_features)
        gates = {}
        for level, aligned, aligned_valid in aligned_levels:
            local = torch.zeros_like(local_features[level]) if context_only else local_features[level]
            fused[level], gates[level] = self.context_fusion[str(level)](local, aligned, aligned_valid)
        return fused, gates

    def _gain_inputs(self, local_metas, device):
        """Spacing embedding added to the gain predictor's ROI descriptor (None without spacing conditioning)."""
        if self.spacing_conditioner is None:
            return None
        return self.spacing_conditioner.embed(self._spacing(local_metas, device))

    def predict_gain(
        self,
        local_bottleneck,
        local_logits,
        local_valid_mask=None,
        candidate_descriptors=None,
        local_meta=None,
        spacing_embedding=None,
        detach_input=None,
    ):
        """Predicted gain ``[B, K]`` (plus ``[B, K, d, h, w]`` with a region head)."""
        self._require_context("predict_gain")
        if self.context_gain_predictor is None:
            raise ValueError("the model has no gain predictor (gain.enabled=False)")
        ratio = candidate_descriptors.log_fov_ratio if isinstance(candidate_descriptors, CandidateDescriptors) else candidate_descriptors
        if ratio is None:
            raise ValueError("candidate_descriptors (or a [B, K, 3] log fov ratio) is required")
        if spacing_embedding is None and self.context_gain_predictor.extra_proj is not None:
            spacing_embedding = self._gain_inputs(as_meta_list(local_meta, local_logits.shape[0]), local_logits.device)
        return self.context_gain_predictor(
            local_bottleneck, local_logits, local_valid_mask, ratio, spacing_embedding, detach_input
        )

    # ------------------------------------------------------------------ local forward
    def forward(self, x: torch.Tensor, feature_need: bool = False, return_aux: bool = False):
        """Local U-Net: ``[B, C, D, H, W] -> [B, num_classes, D, H, W]`` raw logits.

        ``feature_need=True`` additionally returns the decoder feature (the
        interface of the original U-Net); ``return_aux=True`` the deep-supervision
        logits (``None`` when deep supervision is off).
        """
        spacing = None
        if self.spacing_conditioner is not None:
            # Without metadata the reference spacing is assumed (log ratio 0).
            spacing = self.spacing_conditioner.reference_spacing.to(x.device)[None]
        features = self.encoder(x, self.spacing_conditioner, spacing)
        if feature_need or return_aux:
            logits, decoder_feature, aux = self._decode(features, x.shape[-3:], return_decoder_features=True)
            return (logits, aux) if return_aux else (logits, decoder_feature)
        return self._decode(features, x.shape[-3:])

    # ------------------------------------------------------------------ candidates
    def forward_candidates(
        self,
        local_image,
        local_meta,
        context_images,
        context_metas,
        local_valid_mask=None,
        context_valid_masks=None,
        candidate_indices: Sequence[int] | None = None,
        compute_gain: bool = True,
        context_only: bool = False,
        return_features: bool = False,
    ) -> dict:
        """Local prediction plus one supervised candidate prediction per context.

        ``candidate_indices`` selects a subset of the ``context_images``.  That
        subset is a training-cost control, not routing.  ``compute_gain`` adds
        the predicted gain of the selected candidates.  ``context_only`` adds,
        per candidate, a prediction decoded from the aligned context with the
        local feature zeroed at the fusion levels (auxiliary target, see
        ``_fuse``).  Intermediate features are only returned with
        ``return_features=True``.
        """
        self._require_context("forward_candidates")
        batch = local_image.shape[0]
        shape = tuple(local_image.shape[-3:])
        device = local_image.device
        local_metas = as_meta_list(local_meta, batch)
        if len(context_metas) != len(context_images):
            raise ValueError(f"{len(context_images)} context images but {len(context_metas)} metadata entries")
        if context_valid_masks is None:
            context_valid_masks = [None] * len(context_images)
        indices = list(range(len(context_images))) if candidate_indices is None else [int(k) for k in candidate_indices]
        local_valid = normalize_valid_mask(local_valid_mask, batch, device)

        local_features = self.encoder(local_image, self.spacing_conditioner, self._spacing(local_metas, device))
        local_logits, _, local_aux = self._decode(local_features, shape, return_decoder_features=True)
        candidate_logits, context_only_logits, context_aux, fusion_gates, padding_ratio, candidate_metas = [], [], [], [], [], []
        features = {"local": local_features} if return_features else None
        for k in indices:
            context_image = context_images[k]
            context_metas_k = as_meta_list(context_metas[k], batch)
            context_features, context_valid = self._context_features(context_image, context_metas_k, context_valid_masks[k])
            aligned_levels = self._align_context(context_features, local_metas, context_metas_k, context_valid,
                                                 [f.shape[-3:] for f in local_features])
            fused, gates = self._fuse(local_features, aligned_levels)
            logits_k, _, aux_k = self._decode(fused, shape, return_decoder_features=True)
            candidate_logits.append(logits_k)
            if aux_k is not None:
                context_aux.append(aux_k)
            if context_only:
                fused_only, _ = self._fuse(local_features, aligned_levels, context_only=True)
                context_only_logits.append(self._decode(fused_only, shape))
            fusion_gates.append(gates[self.fusion_levels[-1]])
            padding_ratio.append(float(compute_padding(context_image.shape[-3:], self.pad_multiple).padding_ratio))
            candidate_metas.append(context_metas_k)
            if return_features:
                features[f"context_{k}"] = context_features
                features[f"fused_{k}"] = fused
        candidate_shapes = [tuple(context_images[k].shape[-3:]) for k in indices]
        descriptors = build_candidate_descriptors(local_metas, candidate_metas)
        predicted_gain = None
        if compute_gain and self.context_gain_predictor is not None and indices:
            predicted_gain = self.predict_gain(
                local_features[-1], local_logits, local_valid, descriptors, local_metas,
                self._gain_inputs(local_metas, device),
            )
        outputs = {
            "local_logits": local_logits,
            "candidate_logits": candidate_logits,
            "candidate_indices": indices,
            "candidate_shapes": candidate_shapes,
            "predicted_gain": predicted_gain,
            "candidate_costs": self.context_router.candidate_costs(shape, candidate_shapes) if candidate_shapes else None,
            "fusion_gates": fusion_gates,
            "padding_ratio": padding_ratio,
            "local_valid_mask": local_valid,
            "local_meta": local_metas,
            "context_metas": candidate_metas,
            "candidate_descriptors": descriptors,
        }
        if self.deep_supervision:
            outputs["local_aux"] = local_aux
            outputs["context_aux"] = context_aux
        if context_only:
            outputs["context_only_logits"] = context_only_logits
        if return_features:
            outputs["features"] = features
            outputs["local_features"] = features["local"]  # every level of the local encoder
            outputs["local_bottleneck"] = local_features[-1]
        return outputs

    # ------------------------------------------------------------------ adaptive inference
    def predict_adaptive(
        self,
        local_image,
        local_meta,
        context_provider: ContextProvider,
        candidate_descriptors=None,
        candidate_costs=None,
        cost_weight: float | None = None,
        minimum_gain: float | None = None,
        max_allowed_context: int | None = None,
        local_valid_mask=None,
    ) -> dict:
        """Conditional inference.  This function does not accept labels.

        The order is: local prediction -> gain prediction -> routing -> *only
        then* the selected context is fetched and encoded.  Samples that chose
        the same context are processed as one micro-batch; the output keeps the
        input sample order.
        """
        self._require_context("predict_adaptive")
        if self.context_router.routing_mode == "oracle":
            raise ValueError("oracle routing needs labels and is analysis-only; use oracle_evaluation()")
        batch = local_image.shape[0]
        shape = tuple(local_image.shape[-3:])
        device = local_image.device
        local_metas = as_meta_list(local_meta, batch)
        local_valid = normalize_valid_mask(local_valid_mask, batch, device)
        candidate_shapes = context_provider.candidate_shapes()
        if candidate_costs is None:
            costs = self.context_router.candidate_costs(shape, candidate_shapes)
        else:
            costs = candidate_costs.float().flatten()
        costs = costs.to(device)
        if costs.numel() != len(candidate_shapes):
            raise ValueError(f"{costs.numel()} costs for {len(candidate_shapes)} candidates")

        local_features = self.encoder(local_image, self.spacing_conditioner, self._spacing(local_metas, device))
        local_logits = self._decode(local_features, shape)
        predicted_gain = None
        if self.context_gain_predictor is not None:
            ratio = candidate_descriptors
            if ratio is None:
                ratio = default_candidate_log_fov_ratio(local_metas, candidate_shapes)
            predicted_gain = self.predict_gain(
                local_features[-1], local_logits, local_valid, ratio, local_metas,
                self._gain_inputs(local_metas, device),
            )
        actions, utility = self.context_router.route(
            predicted_gain, costs, local_logits=local_logits, local_valid_mask=local_valid,
            cost_weight=cost_weight, minimum_gain=minimum_gain, max_allowed_context=max_allowed_context,
        )

        final_logits = local_logits.clone()
        fusion_gates: dict[int, torch.Tensor] = {}
        executed_contexts, encoder_calls = 0, 0
        for action in sorted({int(a) for a in actions.tolist()}):
            if action == 0:
                continue
            rows = [i for i in range(batch) if int(actions[i]) == action]
            samples = [context_provider.get_context(i, action) for i in rows]
            # Every ContextSample already carries a leading batch axis of size 1.
            context_image = torch.cat([sample.image.to(device=device, dtype=local_image.dtype) for sample in samples], dim=0)
            masks = [
                torch.ones((1, 1) + tuple(sample.image.shape[-3:]), dtype=torch.bool, device=device)
                if sample.valid_mask is None else sample.valid_mask.to(device=device, dtype=torch.bool)
                for sample in samples
            ]
            context_metas = [sample.meta for sample in samples]
            context_features, context_valid = self._context_features(context_image, context_metas, torch.cat(masks, dim=0))
            local_subset = [feature[rows] for feature in local_features]
            aligned_levels = self._align_context(
                context_features, [local_metas[i] for i in rows], context_metas, context_valid,
                [feature.shape[-3:] for feature in local_subset],
            )
            fused, gates = self._fuse(local_subset, aligned_levels)
            final_logits[rows] = self._decode(fused, shape).to(final_logits.dtype)
            fusion_gates[action] = gates[self.fusion_levels[-1]]
            executed_contexts += len(rows)
            encoder_calls += 1
        actions = actions.to(device)
        # Cost relative to the local baseline (encoder + decoder on the local ROI), which is 1.0.
        full_cost = torch.cat([torch.zeros(1, device=device), costs])
        return {
            "logits": final_logits,
            "local_logits": local_logits,
            "selected_actions": actions,
            "predicted_gain": predicted_gain,
            "candidate_costs": costs,
            "utility": utility,
            "estimated_cost": 1.0 + full_cost[actions],
            "executed_context_count": executed_contexts,
            "context_encoder_calls": encoder_calls,
            "fusion_gates": fusion_gates,
        }

    # ------------------------------------------------------------------ original U-Net weights
    def backbone_state_dict(self) -> dict:
        """Encoder / decoder / classifier weights under the names of ``unet_3D_wtcls``."""
        return {
            (key[len("decoder."):] if key.startswith("decoder.classifier.") else key): value
            for key, value in self.state_dict().items()
            if key.startswith(_BACKBONE_PREFIXES)
        }

    def initialize_from_unet_checkpoint(self, checkpoint, key: str | None = None) -> "CheckpointLoadReport":
        return initialize_from_unet_checkpoint(self, checkpoint, key)


@dataclass(frozen=True)
class CheckpointLoadReport:
    loaded: tuple[str, ...]  # backbone tensors filled from the checkpoint
    missing: tuple[str, ...]  # backbone tensors absent from the checkpoint (empty on success)
    unexpected: tuple[str, ...]  # checkpoint tensors that match nothing (empty on success)
    not_initialized: tuple[str, ...]  # context-branch tensors the checkpoint does not contain

    def summary(self) -> str:
        return (
            f"loaded {len(self.loaded)} backbone tensors, {len(self.not_initialized)} context-branch tensors "
            f"left at their initialisation (e.g. {list(self.not_initialized[:3])})"
        )


def _resolve_state_dict(checkpoint, key: str | None = None) -> dict:
    if isinstance(checkpoint, torch.nn.Module):
        return checkpoint.state_dict()
    if isinstance(checkpoint, (str, Path)):
        checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"cannot read a state dict from {type(checkpoint).__name__}")
    if key is not None:
        if key not in checkpoint:
            raise KeyError(f"checkpoint has no entry {key!r}; available: {list(checkpoint)[:10]}")
        return checkpoint[key]
    for name in ("model", "state_dict", "model_ema"):
        if name in checkpoint and isinstance(checkpoint[name], dict):
            return checkpoint[name]
    return checkpoint


def initialize_from_unet_checkpoint(model: ASCUNet3D, checkpoint, key: str | None = None) -> CheckpointLoadReport:
    """Load encoder / decoder / classifier weights of ``unet_3D_wtcls`` into ``model``.

    ``checkpoint`` is a path, a training checkpoint (``{"model": ...}``), a raw
    state dict or a module; ``key`` selects another entry such as ``model_ema``.
    The call fails loudly when any backbone tensor is missing or any checkpoint
    tensor is unexpected, so a partially loaded backbone cannot go unnoticed.
    Context-branch tensors are reported as not initialised.
    """
    state = _resolve_state_dict(checkpoint, key)
    mapped = {}
    for name, tensor in state.items():
        name = name[len("module."):] if name.startswith("module.") else name
        mapped["decoder." + name if name.startswith("classifier.") else name] = tensor
    target = model.state_dict()
    backbone = [name for name in target if name.startswith(_BACKBONE_PREFIXES)]
    loaded = [name for name in backbone if name in mapped]
    missing = [name for name in backbone if name not in mapped]
    unexpected = [name for name in mapped if name not in target]
    if missing or unexpected:
        raise RuntimeError(
            f"cannot initialise from the U-Net checkpoint: {len(missing)} backbone tensors missing "
            f"(e.g. {missing[:5]}), {len(unexpected)} unexpected (e.g. {unexpected[:5]})"
        )
    wrong_shape = [name for name in loaded if tuple(mapped[name].shape) != tuple(target[name].shape)]
    if wrong_shape:
        raise RuntimeError(f"checkpoint tensors with another shape: {wrong_shape[:5]}")
    model.load_state_dict({**target, **{name: mapped[name] for name in loaded}}, strict=True)
    return CheckpointLoadReport(
        loaded=tuple(loaded), missing=(), unexpected=(),
        not_initialized=tuple(name for name in target if name not in mapped),
    )


__all__ = [
    "ASCUNet3D",
    "CheckpointLoadReport",
    "DEFAULT_CONTEXT_SHAPES",
    "default_candidate_log_fov_ratio",
    "initialize_from_unet_checkpoint",
    "normalize_valid_mask",
    "pad_valid_mask",
]
