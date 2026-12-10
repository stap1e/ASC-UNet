# -*- coding: utf-8 -*-
"""Configuration of ASC-U-Net: one YAML file per model variant (Section 23).

Layout of a variant YAML::

    name: M6_gain_routed
    model:
      in_channels: 1
      feature_channels: [16, 32, 64, 128, 256]
      norm_type: instance
      local_shape: [96, 96, 96]
      context_shapes: [[128, 128, 128], [160, 160, 160], [192, 192, 192]]
      dynamic_shape: {enabled: true, pad_multiple: [16, 16, 16]}
      context: {enabled: true, semantic_mode: identity, block: {...}}
      spacing:  {enabled: false, reference_spacing: [1.0, 1.0, 1.0]}
      fusion:   {mode: gated_residual, levels: [4], gate_channels: 1}
      gain:     {enabled: true, ...}
      routing:  {mode: learned_gain, cost_mode: relative_voxels, cost_weight: 0.0}
    loss: {...}
    training: {...}

Every field is read by the model, the loss or the training entry point, and
parsing rejects unknown keys, so a dead field cannot be introduced silently.
``num_classes`` is not part of the config: it comes from the dataset YAML.

Deliberately not config switches (a single value is legal, so a field would be
dead): the encoder and decoder are always shared between the local and the
context branch, routing always decides per local ROI, and the semantic block is
selected by ``context.semantic_mode`` alone.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from typing import Optional, Union, get_args, get_origin, get_type_hints

import yaml

NORM_TYPES = ("instance", "group", "batch")
CONTEXT_MODES = ("identity", "large_kernel", "global_attention")
FUSION_MODES = ("add", "concat", "gated_residual")
ROUTING_MODES = ("local_only", "fixed_context", "random", "entropy", "learned_gain", "oracle")
COST_MODES = ("relative_voxels", "estimated_flops", "profiled_latency")
POSITION_ENCODINGS = ("none", "normalized_xyz", "physical_fourier")
ACTIVATIONS = ("relu", "gelu", "none")
GAIN_WEIGHTINGS = ("uniform", "class_balanced")
GAIN_LOSSES = ("smooth_l1", "huber")
GAIN_POOLINGS = ("valid", "foreground")
STAGES = ("A", "B", "C", "D")

VARIANT_NAMES = (
    "M0_original_unet",
    "M1_dynamic_shape_unet",
    "M2_shared_context",
    "M3_gated_context",
    "M4_token_context",
    "M4b_cnn_mixer",
    "M5_entropy_routed",
    "M6_gain_routed",
    "M7_oracle",
)


def _normalize(hint, value):
    """Convert parsed YAML/JSON values to the declared config types."""
    if value is None:
        return None
    origin = get_origin(hint)
    if origin is Union:
        inner = [a for a in get_args(hint) if a is not type(None)]
        return _normalize(inner[0], value) if inner else value
    if dataclasses.is_dataclass(hint):
        if not isinstance(value, dict):
            raise ValueError(f"{hint.__name__} must be a mapping, got {type(value).__name__}")
        return hint.from_dict(value)
    if origin is tuple:
        args = get_args(hint)
        if len(args) == 2 and args[1] is Ellipsis:  # variable-length tuple: one element type
            return tuple(_normalize(args[0], v) for v in value)
        if len(args) == len(value):  # fixed-length tuple: one type per position
            return tuple(_normalize(hint_, v) for hint_, v in zip(args, value))
        return tuple(value)
    if hint is bool:
        if isinstance(value, str):
            if value.lower() not in ("true", "false"):
                raise ValueError(f"expected a boolean, got {value!r}")
            return value.lower() == "true"
        return bool(value)
    if hint is int:
        return int(value)
    if hint is float:
        return float(value)
    return value


def _from_dict(cls, data: dict, path: str = ""):
    if not isinstance(data, dict):
        raise ValueError(f"{path or cls.__name__} must be a mapping, got {type(data).__name__}")
    hints = get_type_hints(cls)
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ValueError(f"unknown config key(s) {unknown} in {path or cls.__name__}; allowed: {sorted(names)}")
    kwargs = {}
    for name in data:
        kwargs[name] = _normalize(hints[name], data[name])
    return cls(**kwargs)


class _UniqueKeyLoader(yaml.SafeLoader):
    """``safe_load`` that raises on a duplicated mapping key instead of silently keeping the last one."""


def _construct_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"duplicate key {key!r} in the YAML config (line {key_node.start_mark.line + 1})")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def _strict_yaml_load(text: str):
    return yaml.load(text, Loader=_UniqueKeyLoader)


def _to_plain(value):
    if dataclasses.is_dataclass(value):
        return {f.name: _to_plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, (tuple, list)):
        return [_to_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _to_plain(v) for k, v in value.items()}
    return value


class _ConfigBase:
    @classmethod
    def from_dict(cls, data: dict, path: str = ""):
        return _from_dict(cls, data, path or cls.__name__)

    def to_dict(self) -> dict:
        return _to_plain(self)

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)


def all_config_fields(config, prefix: str = "") -> list[tuple[str, str]]:
    """``[(field name, "group.field")]`` of a nested config, for the "every field is used" test."""
    found = []
    for entry in fields(config):
        value = getattr(config, entry.name)
        path = f"{prefix}{entry.name}"
        if dataclasses.is_dataclass(value):
            found.extend(all_config_fields(value, path + "."))
        else:
            found.append((entry.name, path))
    return found


# --------------------------------------------------------------------------- model
@dataclass(frozen=True)
class DynamicShapeConfig(_ConfigBase):
    """Input shapes are padded to a multiple of ``pad_multiple`` and cropped back."""

    enabled: bool = True  # False: fixed-patch baseline, inputs must already be multiples of pad_multiple
    pad_multiple: tuple[int, int, int] = (16, 16, 16)


@dataclass(frozen=True)
class SemanticBlockConfig(_ConfigBase):
    """Parameters of the context semantic block; ``context.semantic_mode`` selects which are used."""

    num_blocks: int = 1  # attention blocks, or large-kernel blocks
    num_heads: int = 8  # global_attention
    mlp_ratio: float = 2.0  # global_attention
    max_tokens: int = 2048  # global_attention: hard token budget, larger contexts are rejected
    position_encoding: str = "physical_fourier"  # none | normalized_xyz | physical_fourier
    num_fourier_freqs: int = 64  # frequencies per axis for physical_fourier
    fourier_sigma: float = 64.0  # mm; frequencies are drawn from N(0, 1 / sigma^2)
    dropout: float = 0.0
    large_kernel_size: int = 5  # large_kernel: depthwise kernel
    large_kernel_dilation: int = 1  # large_kernel: depthwise dilation
    large_kernel_activation: str = "relu"  # large_kernel: relu | gelu | none


@dataclass(frozen=True)
class ContextConfig(_ConfigBase):
    """The context branch (shared encoder, semantic block, alignment, fusion)."""

    enabled: bool = True  # False: plain dynamic-shape U-Net (M0 / M1)
    semantic_mode: str = "identity"  # identity | large_kernel | global_attention
    min_valid_fraction: float = 0.5  # an aligned cell is valid with at least this fraction of real voxels
    block: SemanticBlockConfig = field(default_factory=SemanticBlockConfig)


@dataclass(frozen=True)
class SpacingConfig(_ConfigBase):
    """Spacing-conditioned modulation of the encoder (independent of the context branch)."""

    enabled: bool = False
    reference_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class FusionConfig(_ConfigBase):
    mode: str = "gated_residual"  # add | concat | gated_residual
    levels: tuple[int, ...] = (4,)  # encoder levels that receive context, a subset of (3, 4)
    gate_channels: int = 1  # gated_residual: 1 (one gate per position) or feature_channels[level]
    # std of the last layer of the fusion residual; 0.0 is an exact zero-initialisation
    residual_init_std: float = 1e-3


@dataclass(frozen=True)
class GainConfig(_ConfigBase):
    """Context gain predictor (``context_gain.ContextGainPredictor``)."""

    enabled: bool = True
    hidden_dim: int = 128
    candidate_embedding_dim: int = 32
    detach_input: bool = True  # stop-gradient from the gain loss into the segmentation backbone
    region_head: bool = False  # also predict a region-level gain map (needs loss.region_gain_weight > 0)
    # std of the last-layer weights of the gain head (zero bias).  0.0 makes every prediction start
    # at exactly 0, but that head learned much slower on the synthetic context task (Section 26);
    # 0.05 is PyTorch's default scale for a 128-wide layer and was the most robust choice across learning rates.
    output_init_std: float = 0.05
    # ROI descriptor: "valid" averages over the valid voxels; "foreground" over the voxels the local prediction
    # does not call background (falling back to the valid voxels when there are none).  On the synthetic task
    # "foreground" did not make the ROI kind easier to identify (linear probe 0.69 against 0.80 test accuracy)
    pooling: str = "valid"


@dataclass(frozen=True)
class RouterConfig(_ConfigBase):
    """Adaptive context router (``context_router.AdaptiveContextRouter``)."""

    mode: str = "learned_gain"  # local_only | fixed_context | random | entropy | learned_gain | oracle
    cost_mode: str = "relative_voxels"  # relative_voxels | estimated_flops | profiled_latency
    cost_weight: float = 0.0  # lambda_c; 0.0 does not penalise compute and is not a tuned value
    minimum_gain: float = 0.0  # hurdle on the predicted gain of an extra context
    max_allowed_context: Optional[int] = None  # highest allowed candidate index (0-based)
    allowed_candidate_mask: Optional[tuple[bool, ...]] = None  # per-candidate allow flags
    fixed_context_index: Optional[int] = None  # fixed_context mode: candidate index, -1 or None = largest
    entropy_thresholds: Optional[tuple[float, ...]] = None  # entropy mode, ascending, one per candidate
    # profiled_latency: measured seconds of one context branch per context shape, and of the local baseline.
    latency_table: Optional[tuple[tuple[tuple[int, int, int], float], ...]] = None
    baseline_latency: Optional[float] = None


@dataclass(frozen=True)
class ASCConfig(_ConfigBase):
    """Architecture of :class:`models.asc_unet.ASCUNet3D`."""

    in_channels: int = 1
    feature_channels: tuple[int, ...] = (16, 32, 64, 128, 256)
    norm_type: str = "instance"  # instance | group | batch
    group_num_groups: int = 8  # group norm only
    dropout: float = 0.3  # dropout on the bottleneck, as in the original U-Net
    deep_supervision: bool = False  # extra decoder outputs; off by default
    gradient_checkpointing: bool = False
    local_shape: tuple[int, int, int] = (96, 96, 96)  # local ROI: default experiment setting, not a constraint
    context_shapes: tuple[tuple[int, int, int], ...] = ((128, 128, 128), (160, 160, 160), (192, 192, 192))
    dynamic_shape: DynamicShapeConfig = field(default_factory=DynamicShapeConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    spacing: SpacingConfig = field(default_factory=SpacingConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    gain: GainConfig = field(default_factory=GainConfig)
    routing: RouterConfig = field(default_factory=RouterConfig)

    def validate(self) -> None:
        if self.norm_type not in NORM_TYPES:
            raise ValueError(f"model.norm_type must be one of {NORM_TYPES}, got {self.norm_type!r}")
        if self.gain.pooling not in GAIN_POOLINGS:
            raise ValueError(f"model.gain.pooling must be one of {GAIN_POOLINGS}, got {self.gain.pooling!r}")
        if len(self.feature_channels) != 5 or any(c <= 0 for c in self.feature_channels):
            raise ValueError(f"model.feature_channels needs 5 positive channels, got {self.feature_channels}")
        for shape in (self.local_shape, self.dynamic_shape.pad_multiple) + self.context_shapes:
            if len(shape) != 3 or any(int(s) <= 0 for s in shape):
                raise ValueError(f"shapes must be positive (D, H, W) triples, got {shape}")
        if any(s % m for s, m in zip(self.local_shape, self.dynamic_shape.pad_multiple)):
            raise ValueError(
                f"local_shape {self.local_shape} should be a multiple of pad_multiple {self.dynamic_shape.pad_multiple}"
            )
        for shape in self.context_shapes:
            if any(c < l for c, l in zip(shape, self.local_shape)):
                raise ValueError(f"context shape {shape} does not contain the local shape {self.local_shape}")
        levels = tuple(sorted(int(level) for level in self.fusion.levels))
        if not levels or not set(levels) <= {3, 4}:
            raise ValueError(f"model.fusion.levels must be a non-empty subset of (3, 4), got {self.fusion.levels}")
        if self.fusion.mode not in FUSION_MODES:
            raise ValueError(f"model.fusion.mode must be one of {FUSION_MODES}, got {self.fusion.mode!r}")
        block = self.context.block
        if self.context.semantic_mode not in CONTEXT_MODES:
            raise ValueError(f"model.context.semantic_mode must be one of {CONTEXT_MODES}, got {self.context.semantic_mode!r}")
        if block.position_encoding not in POSITION_ENCODINGS:
            raise ValueError(f"context.block.position_encoding must be one of {POSITION_ENCODINGS}")
        if block.large_kernel_activation not in ACTIVATIONS:
            raise ValueError(f"context.block.large_kernel_activation must be one of {ACTIVATIONS}")
        routing = self.routing
        if routing.mode not in ROUTING_MODES:
            raise ValueError(f"model.routing.mode must be one of {ROUTING_MODES}, got {routing.mode!r}")
        if routing.cost_mode not in COST_MODES:
            raise ValueError(f"model.routing.cost_mode must be one of {COST_MODES}, got {routing.cost_mode!r}")
        if self.context.enabled:
            if not self.context_shapes:
                raise ValueError("model.context_shapes must not be empty when context is enabled")
            if routing.cost_mode == "profiled_latency":
                if not routing.latency_table or not routing.baseline_latency:
                    raise ValueError("profiled_latency needs routing.latency_table and routing.baseline_latency")
                missing = [s for s in self.context_shapes if tuple(s) not in {e[0] for e in routing.latency_table}]
                if missing:
                    raise ValueError(f"routing.latency_table has no entry for context shape(s) {missing}")
        if routing.mode == "learned_gain" and not (self.context.enabled and self.gain.enabled):
            raise ValueError("routing.mode 'learned_gain' needs context.enabled and gain.enabled")
        if routing.mode == "oracle" and not self.context.enabled:
            raise ValueError("routing.mode 'oracle' needs context.enabled")
        if routing.allowed_candidate_mask is not None and len(routing.allowed_candidate_mask) != len(self.context_shapes):
            raise ValueError("routing.allowed_candidate_mask must have one flag per context shape")
        if routing.entropy_thresholds is not None and len(routing.entropy_thresholds) != len(self.context_shapes):
            raise ValueError("routing.entropy_thresholds must have one threshold per context shape")
        if not 0 <= self.context.min_valid_fraction <= 1:
            raise ValueError("context.min_valid_fraction must be in [0, 1]")


# --------------------------------------------------------------------------- loss
@dataclass(frozen=True)
class LossConfig(_ConfigBase):
    """Weights of the fully supervised ASC loss."""

    ignore_index: int = 255
    ce_weight: float = 1.0
    dice_weight: float = 1.0
    local_weight: float = 1.0  # lambda_local
    context_weight: float = 1.0  # lambda_ctx
    # Auxiliary target (default off = exactly the loss of Section 19): also supervise the
    # candidate decoded from the aligned context alone, local feature zeroed at the
    # fusion levels.  It gives the context branch a first-order gradient from the
    # first step; without it the gated fusion can settle on the local solution.
    context_only_weight: float = 0.0
    gain_weight: float = 0.1  # lambda_gain (initial setting, not a validated optimum)
    region_gain_weight: float = 0.0  # lambda_region_gain
    gain_target_weighting: str = "uniform"  # uniform | class_balanced (GT-derived, training target only)
    gain_loss_type: str = "smooth_l1"  # smooth_l1 | huber
    gain_huber_beta: float = 0.1  # beta of SmoothL1, delta of Huber

    def validate(self) -> None:
        if self.gain_target_weighting not in GAIN_WEIGHTINGS:
            raise ValueError(f"loss.gain_target_weighting must be one of {GAIN_WEIGHTINGS}")
        if self.gain_loss_type not in GAIN_LOSSES:
            raise ValueError(f"loss.gain_loss_type must be one of {GAIN_LOSSES}")


# --------------------------------------------------------------------------- training
@dataclass(frozen=True)
class TrainingConfig(_ConfigBase):
    """Stage schedule and optimisation.  Stages A, B and C form the default pipeline; D is optional."""

    stage_a_epochs: int = 0  # local U-Net supervised training
    stage_b_epochs: int = 0  # multi-context supervised training
    stage_c_epochs: int = 0  # context gain learning (segmentation frozen)
    stage_d_epochs: int = 0  # optional joint training
    batch_size: Optional[int] = None  # None -> batch_size of the dataset YAML
    lr: Optional[float] = None  # segmentation stages; None -> lr of the dataset YAML
    gain_lr: float = 1e-3  # gain predictor (stages C and D); 0.01 drove the head to a constant output on the synthetic task
    weight_decay: float = 0.001
    amp: bool = True
    num_contexts_per_step: int = 1  # candidates evaluated per Stage-B/D step (training cost control only)
    gradient_accumulation_steps: int = 1
    batch_shapes: Optional[tuple[tuple[int, int, int], ...]] = None  # variable-shape crops of Stage A (M1)
    # iterations per epoch of every stage; None = one pass over the labeled cases
    # (20 cases and batch 4 would be 5 iterations per epoch)
    iters_per_epoch: Optional[int] = None
    # labeled cases reserved for the gain targets of Stage C.  They are left out of Stages A, B and D, so that
    # the targets are measured on cases the segmentation has not been fitted on.  0 (the schedule of Section 20)
    # measures them on the training cases themselves: once the network fits those, their gains shrink towards 0
    # and the predictor underestimates the gain on unseen cases (seen on the synthetic context task).
    gain_holdout_cases: int = 0
    random_flip: bool = False  # consistent flips of the whole volume before nested cropping
    num_workers: int = 4
    val_cost_weights: tuple[float, ...] = (0.0, 0.002, 0.005, 0.01, 0.02)  # routing cost weights swept on validation

    def validate(self) -> None:
        if any(e < 0 for e in self.stage_epochs().values()):
            raise ValueError("stage epochs must be non-negative")
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError("training.batch_size must be >= 1")
        if self.lr is not None and self.lr <= 0:
            raise ValueError("training.lr must be positive")
        if self.num_contexts_per_step < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("num_contexts_per_step and gradient_accumulation_steps must be >= 1")
        if not self.val_cost_weights:
            raise ValueError("training.val_cost_weights must not be empty")
        if self.batch_shapes is not None and not self.batch_shapes:
            raise ValueError("training.batch_shapes must not be empty when it is given")
        if self.iters_per_epoch is not None and self.iters_per_epoch < 1:
            raise ValueError("training.iters_per_epoch must be >= 1")
        if self.gain_holdout_cases < 0:
            raise ValueError("training.gain_holdout_cases must be >= 0")

    def stage_epochs(self) -> dict[str, int]:
        return {"A": self.stage_a_epochs, "B": self.stage_b_epochs, "C": self.stage_c_epochs, "D": self.stage_d_epochs}

    def stages(self) -> tuple[str, ...]:
        """Stages with at least one epoch, in execution order."""
        return tuple(s for s in STAGES if self.stage_epochs()[s] > 0)


# --------------------------------------------------------------------------- experiment
@dataclass(frozen=True)
class ASCExperimentConfig(_ConfigBase):
    """Top-level experiment config: one YAML file per model variant."""

    name: str = "asc_unet"
    model: ASCConfig = field(default_factory=ASCConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def validate(self) -> None:
        self.model.validate()
        self.loss.validate()
        self.training.validate()
        if self.loss.region_gain_weight > 0 and not (self.model.context.enabled and self.model.gain.region_head):
            raise ValueError("loss.region_gain_weight > 0 needs context.enabled and gain.region_head")
        if self.loss.context_only_weight > 0 and not self.model.context.enabled:
            raise ValueError("loss.context_only_weight > 0 needs context.enabled")
        if self.model.routing.mode in ("entropy", "learned_gain", "oracle", "random") and not self.model.context.enabled:
            raise ValueError(f"routing.mode {self.model.routing.mode!r} needs context.enabled; use 'local_only' for M0/M1")
        if self.model.gain.enabled and not self.model.context.enabled:
            raise ValueError("gain.enabled needs context.enabled")

    @classmethod
    def from_yaml(cls, path) -> "ASCExperimentConfig":
        with open(path, "r", encoding="utf-8") as handle:
            data = _strict_yaml_load(handle.read()) or {}
        return cls.from_dict(data)

    def save_yaml(self, path) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(self.to_dict(), handle, sort_keys=False)
