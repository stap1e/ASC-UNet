# -*- coding: utf-8 -*-
"""ASC-U-Net: adaptive semantic context learning for 3D medical image segmentation.

Core chain: variable-shape input -> shared CNN encoder -> physically aligned
context feature -> gated residual fusion -> shared decoder -> supervised
candidate prediction -> measured context gain -> learned context gain -> true
conditional context routing.

Usage::

    from models.asc_unet import ASCUNet3D, ASCSupervisedLoss, InMemoryContextProvider

    model = ASCUNet3D(num_classes=NUM_CLASSES, feature_channels=(16, 32, 64, 128, 256))
    logits = model(image)                                    # local U-Net (Stage A)
    outputs = model.forward_candidates(local_image, local_meta, context_images, context_metas)
    loss = criterion(outputs, local_label, local_valid_mask)  # Stages B / D
    result = model.predict_adaptive(local_image, local_meta, context_provider)  # Stage E

A runnable end-to-end example on a synthetic context-dependent task is
``scripts/asc_unet_example.py``; the training entry point is ``methods/asc_unet.py``.
"""
from models.asc_unet.asc_unet import (
    ASCUNet3D,
    CheckpointLoadReport,
    DEFAULT_CONTEXT_SHAPES,
    default_candidate_log_fov_ratio,
    initialize_from_unet_checkpoint,
    normalize_valid_mask,
    pad_valid_mask,
)
from models.asc_unet.config import (
    ACTIVATIONS,
    ASCConfig,
    ASCExperimentConfig,
    COST_MODES,
    CONTEXT_MODES,
    ContextConfig,
    DynamicShapeConfig,
    FusionConfig,
    FUSION_MODES,
    GAIN_LOSSES,
    GAIN_POOLINGS,
    GAIN_WEIGHTINGS,
    GainConfig,
    LossConfig,
    NORM_TYPES,
    POSITION_ENCODINGS,
    ROUTING_MODES,
    RouterConfig,
    STAGES,
    SemanticBlockConfig,
    SpacingConfig,
    TrainingConfig,
    VARIANT_NAMES,
    all_config_fields,
)
from models.asc_unet.context_encoder import ContextSemanticEncoder, LargeKernelContextBlock, voxel_valid_to_token_valid
from models.asc_unet.context_fusion import AdaptiveContextFusion3D
from models.asc_unet.context_gain import (
    ROIGain,
    ContextGainPredictor,
    boundary_mask,
    class_balanced_weights,
    context_gain_map,
    local_prediction_statistics,
    masked_adaptive_avg_pool,
    masked_global_average_pool,
    region_gain_map,
    roi_context_gain,
    valid_voxel_mask,
    voxel_nll,
)
from models.asc_unet.context_provider import (
    ContextProvider,
    ContextSample,
    InMemoryContextProvider,
    VolumeCropContextProvider,
    crop_bounds,
    crop_with_padding,
)
from models.asc_unet.context_router import (
    AdaptiveContextRouter,
    CostArchitecture,
    allowed_mask,
    decoder_macs,
    encoder_macs,
    estimate_candidate_costs,
    fusion_macs,
    oracle_evaluation,
    routing_metrics,
    select_action,
    semantic_block_macs,
    utility_from_gain,
)
from models.asc_unet.diagnostics import (
    GainDiagnosticsAccumulator,
    budget_curve,
    calibrate_entropy_thresholds,
    gain_regression_metrics,
    gain_target_quantiles,
    spearman,
)
from models.asc_unet.dynamic_decoder import DynamicShapeDecoder3D, UnetUp3
from models.asc_unet.dynamic_encoder import (
    DynamicShapeEncoder3D,
    NormedUnetConv3,
    PaddingMetadata,
    compute_padding,
    make_conv_block,
    make_norm,
    norm_needs_spatial_statistics,
    pad_to_multiple,
)
from models.asc_unet.dynamic_token_attention import (
    DynamicTokenContextBlock,
    FourierPositionEncoding3D,
    NormalizedXYZPositionEncoding3D,
    build_3d_coordinates,
    tokens_to_volume,
    volume_to_tokens,
)
from models.asc_unet.inference import (
    local_windows,
    oracle_volume_evaluate,
    pad_volume_to_patch,
    per_class_dice,
    sliding_window_adaptive,
    sliding_window_starts,
    unpad_volume,
    window_origins,
)
from models.asc_unet.losses import ASCSupervisedLoss, MaskedSegmentationLoss, masked_ce, masked_soft_dice, robust_gain_loss
from models.asc_unet.nested_context_sampler import (
    EpochBatchSampler,
    NestedContextCropDataset,
    NestedContextH5Dataset,
    NestedContextSampler,
    RepeatedPassBatchSampler,
    ShapeCodedCropDataset,
    crop_numpy_with_padding,
    local_batch_from_nested,
    nested_context_collate_fn,
)
from models.asc_unet.spatial_alignment import PhysicalSpatialAlignment3D, local_grid_shape
from models.asc_unet.spatial_metadata import (
    CandidateDescriptors,
    SpatialMetadata,
    affine_from_nibabel,
    as_meta_list,
    build_candidate_descriptors,
    crop_affine,
    flip_affine,
    metas_to_spacing,
    nest_context_origin,
)
from models.asc_unet.spacing_embedding import SpacingConditioner
from models.asc_unet.synthetic import (
    SyntheticContextDataset,
    SyntheticNestedBatcher,
    make_context_dependent_volume,
    object_class_accuracy,
)
from models.asc_unet.training import STAGE_WEIGHTS, set_stage, stage_loss_weights, stage_parameters, stage_requires_context, stage_step

__all__ = sorted(name for name in dir() if not name.startswith("_") and name != "annotations")
