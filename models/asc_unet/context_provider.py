# -*- coding: utf-8 -*-
"""Lazy context providers.

A provider hands out a context crop only when the router asks for it, which is
what makes ``ASCUNet3D.predict_adaptive`` a real conditional computation: with
action 0 nothing is cropped, moved to the GPU or encoded.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import torch

from models.asc_unet.spatial_metadata import SpatialMetadata, crop_affine, nest_context_origin


@dataclass
class ContextSample:
    """One context crop: image ``[1, C, D, H, W]``, its metadata and voxel valid mask ``[1, 1, D, H, W]``."""

    image: torch.Tensor
    meta: SpatialMetadata
    valid_mask: torch.Tensor | None = None


def crop_bounds(origin: Sequence[int], shape: Sequence[int], array_shape: Sequence[int]):
    """Source and destination slices of a crop that may stick out of an array (last three axes)."""
    source, destination = [], []
    for axis in range(3):
        low, high = int(origin[axis]), int(origin[axis]) + int(shape[axis])
        size = int(array_shape[axis])
        src_lo, src_hi = max(low, 0), min(high, size)
        dst_lo, dst_hi = src_lo - low, src_hi - low
        source.append(slice(src_lo, src_hi))
        destination.append(slice(dst_lo, dst_hi))
    return tuple(source), tuple(destination)


def crop_with_padding(array: torch.Tensor, origin: Sequence[int], shape: Sequence[int], fill: float = 0.0):
    """Crop ``shape`` at ``origin`` (may be negative or out of range) from ``[C, D, H, W]``.

    Voxels outside the array are set to ``fill``; the returned mask is True on
    real voxels.  Padding is never turned into a real background label: callers
    use ``fill=ignore_index`` for label crops.
    """
    source, destination = crop_bounds(origin, shape, array.shape[-3:])
    crop = torch.full(array.shape[:-3] + tuple(int(s) for s in shape), float(fill), dtype=array.dtype, device=array.device)
    valid = torch.zeros((1, 1) + tuple(int(s) for s in shape), dtype=torch.bool, device=array.device)
    if all(s.stop > s.start for s in source):
        crop[(...,) + destination] = array[(...,) + source]
        valid[(...,) + destination] = True
    return crop, valid


class ContextProvider(ABC):
    """Interface used by adaptive inference.  ``action`` is 1-based; 0 never reaches a provider."""

    def __init__(self):
        self.calls = 0
        self.calls_by_action: dict[int, int] = {}

    @abstractmethod
    def num_candidates(self) -> int: ...

    @abstractmethod
    def candidate_shapes(self) -> list[tuple[int, int, int]]:
        """Spatial shape of every candidate context, in action order (action = index + 1)."""

    @abstractmethod
    def _get_context(self, sample_index: int, action: int) -> ContextSample: ...

    def get_context(self, sample_index: int, action: int) -> ContextSample:
        if not 1 <= int(action) <= self.num_candidates():
            raise ValueError(f"action {action} is out of range for {self.num_candidates()} candidates")
        self.calls += 1
        self.calls_by_action[int(action)] = self.calls_by_action.get(int(action), 0) + 1
        return self._get_context(int(sample_index), int(action))

    def reset_counters(self) -> None:
        self.calls = 0
        self.calls_by_action = {}


class InMemoryContextProvider(ContextProvider):
    """Serves pre-extracted context crops (unit tests, cached training samples)."""

    def __init__(self, context_images: Sequence[torch.Tensor], context_metas, context_valid_masks=None, device=None):
        super().__init__()
        if not context_images:
            raise ValueError("InMemoryContextProvider needs at least one context")
        self.context_images = list(context_images)
        self.context_metas = [list(m) if isinstance(m, (list, tuple)) else [m] * self.context_images[0].shape[0] for m in context_metas]
        if len(self.context_metas) != len(self.context_images):
            raise ValueError("one metadata list per candidate is required")
        self.context_valid_masks = list(context_valid_masks) if context_valid_masks is not None else [None] * len(self.context_images)
        self.device = device

    def num_candidates(self) -> int:
        return len(self.context_images)

    def candidate_shapes(self) -> list[tuple[int, int, int]]:
        return [tuple(image.shape[-3:]) for image in self.context_images]

    def _get_context(self, sample_index: int, action: int) -> ContextSample:
        index = action - 1
        image = self.context_images[index][sample_index : sample_index + 1]
        valid = self.context_valid_masks[index]
        if valid is not None:
            valid = valid[sample_index : sample_index + 1]
        if self.device is not None:
            image = image.to(self.device)
            valid = valid.to(self.device) if valid is not None else None
        meta = self.context_metas[index][sample_index]
        return ContextSample(image, meta.to(image.device) if meta.affine is not None else meta, valid)


class VolumeCropContextProvider(ContextProvider):
    """Crops nested contexts from full volumes around the current local ROIs.

    ``volumes`` is ``[B, C, D, H, W]`` or a sequence of ``[C, D, H, W]``
    tensors; they stay where they are (CPU or GPU) and only the selected crop
    is moved to ``device``.  ``set_local_rois`` declares the local ROIs of the
    current batch before routing; every local window of a sliding-window
    inference is routed independently.
    """

    def __init__(
        self,
        volumes,
        context_shapes: Sequence[Sequence[int]],
        spacing: Sequence[float] = (1.0, 1.0, 1.0),
        affine=None,
        align_stride: int | None = 16,
        device=None,
        case_ids: Sequence[str] | None = None,
    ):
        super().__init__()
        if isinstance(volumes, torch.Tensor):
            if volumes.ndim != 5:
                raise ValueError(f"volumes must be [B, C, D, H, W], got {tuple(volumes.shape)}")
            self.volumes = list(volumes.unbind(0))
        else:
            self.volumes = [v for v in volumes]
        if not self.volumes:
            raise ValueError("VolumeCropContextProvider needs at least one volume")
        if any(volume.ndim != 4 for volume in self.volumes):
            raise ValueError("volumes must be [C, D, H, W] (or one [B, C, D, H, W] tensor)")
        self.context_shapes = [tuple(int(s) for s in shape) for shape in context_shapes]
        if not self.context_shapes:
            raise ValueError("VolumeCropContextProvider needs at least one context shape")
        self.spacing = tuple(float(s) for s in spacing)
        if affine is None:
            self.affines = [None] * len(self.volumes)
        elif isinstance(affine, torch.Tensor) and affine.ndim == 2:
            self.affines = [affine] * len(self.volumes)
        else:
            self.affines = list(affine)
        self.align_stride = align_stride
        self.device = device
        self.case_ids = list(case_ids) if case_ids is not None else [f"case{i}" for i in range(len(self.volumes))]
        self.local_metas: list[SpatialMetadata] | None = None
        self.volume_of_sample: list[int] = []

    def num_candidates(self) -> int:
        return len(self.context_shapes)

    def candidate_shapes(self) -> list[tuple[int, int, int]]:
        return list(self.context_shapes)

    def set_local_rois(self, local_metas: Sequence[SpatialMetadata], volume_index=None) -> None:
        """Declare the local ROIs of the batch that is about to be routed.

        By default sample ``i`` is a ROI of volume ``i``.  In a sliding-window
        inference every window belongs to the same volume: pass
        ``volume_index=0`` (or one volume index per ROI).
        """
        self.local_metas = list(local_metas)
        if volume_index is None:
            if len(self.local_metas) > len(self.volumes):
                raise ValueError(f"{len(self.local_metas)} local ROIs for {len(self.volumes)} volumes")
            self.volume_of_sample = list(range(len(self.local_metas)))
        elif isinstance(volume_index, int):
            self.volume_of_sample = [int(volume_index)] * len(self.local_metas)
        else:
            if len(volume_index) != len(self.local_metas):
                raise ValueError("one volume index per local ROI is needed")
            self.volume_of_sample = [int(v) for v in volume_index]

    def _get_context(self, sample_index: int, action: int) -> ContextSample:
        if self.local_metas is None:
            raise RuntimeError("call set_local_rois() before get_context()")
        local = self.local_metas[sample_index]
        index = self.volume_of_sample[sample_index]
        shape = self.context_shapes[action - 1]
        origin = nest_context_origin(local.crop_origin, local.crop_shape, shape, self.align_stride)
        volume = self.volumes[index]
        image, valid = crop_with_padding(volume, origin, shape)
        meta = SpatialMetadata(
            case_id=self.case_ids[index],
            original_shape=tuple(volume.shape[-3:]),
            crop_origin=origin,
            crop_shape=shape,
            spacing=self.spacing,
            affine=crop_affine(self.affines[index], origin),
        )
        if self.device is not None:
            image, valid = image.to(self.device), valid.to(self.device)
            meta = meta.to(self.device)
        return ContextSample(image[None], meta, valid)


__all__ = [
    "ContextProvider",
    "ContextSample",
    "InMemoryContextProvider",
    "VolumeCropContextProvider",
    "crop_bounds",
    "crop_with_padding",
]
