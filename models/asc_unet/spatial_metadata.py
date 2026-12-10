# -*- coding: utf-8 -*-
"""Spatial metadata for the crops that enter ASC-U-Net.

Conventions
-----------
* Every spatial axis is in ``D, H, W`` order, i.e. PyTorch tensor order.
* ``crop_origin`` is the full-image voxel index of the crop's first tensor
  voxel.  It may be negative when the crop sticks out of the image; those
  voxels are zero-filled and flagged by a valid mask, never by a real label.
* ``pad_before`` / ``pad_after`` are extra voxels appended around the crop by
  the model (dynamic-shape padding).  A feature grid is tied to the origin of
  the *padded* tensor, so the effective origin is ``crop_origin - pad_before``.
* ``affine`` is a 4x4 matrix mapping crop-tensor voxel coordinates
  ``(d, h, w, 1)`` (after ``pad_before``) to world coordinates ``(x, y, z, 1)``.
  When the source array is stored in another axis order it has to be converted
  explicitly with :func:`affine_from_nibabel`; nothing here assumes that the
  NIfTI axes already equal ``D, H, W``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Sequence

import numpy as np
import torch

Index3 = tuple[int, int, int]


def _as_int3(value: Sequence[int], name: str) -> Index3:
    seq = tuple(int(v) for v in value)
    if len(seq) != 3:
        raise ValueError(f"{name} must have 3 entries (D, H, W), got {value!r}")
    return seq  # type: ignore[return-value]


def _as_float3(value: Sequence[float], name: str) -> tuple[float, float, float]:
    seq = tuple(float(v) for v in value)
    if len(seq) != 3:
        raise ValueError(f"{name} must have 3 entries (D, H, W), got {value!r}")
    return seq  # type: ignore[return-value]


def round_half_up(x: float) -> int:
    return int(np.floor(x + 0.5))


def nest_context_origin(
    local_origin: Sequence[int],
    local_shape: Sequence[int],
    context_shape: Sequence[int],
    align_stride: int | None = 16,
) -> Index3:
    """Origin of a context crop that encloses the local crop.

    The context is centred on the local crop, i.e. the per-axis difference of
    the origins is ``(context - local) / 2``.  With ``align_stride`` the
    difference is additionally snapped to the nearest multiple of the encoder's
    total downsampling stride (ties round up), which puts both crops on the same
    feature-grid phase.  A snapped context is then off-centre by less than half
    a stride; the explicit origin stored in the metadata keeps the alignment
    exact either way.
    """
    local_shape = _as_int3(local_shape, "local_shape")
    context_shape = _as_int3(context_shape, "context_shape")
    origin = []
    for axis in range(3):
        half = (context_shape[axis] - local_shape[axis]) / 2.0
        if context_shape[axis] < local_shape[axis]:
            raise ValueError(
                f"context shape {context_shape} is smaller than local shape {local_shape} on axis {axis}"
            )
        if align_stride:
            stride = int(align_stride)
            diff = round_half_up(half / stride) * stride
        else:
            diff = int(np.floor(half))
        # The local crop must stay inside the context crop.
        diff = min(max(diff, 0), context_shape[axis] - local_shape[axis])
        origin.append(int(local_origin[axis]) - diff)
    return tuple(origin)  # type: ignore[return-value]


def crop_affine(volume_affine, origin: Sequence[int]) -> torch.Tensor | None:
    """Voxel->world affine of a crop whose first voxel is at ``origin``."""
    if volume_affine is None:
        return None
    affine = torch.as_tensor(np.asarray(volume_affine), dtype=torch.float64).reshape(4, 4)
    translation = torch.eye(4, dtype=torch.float64)
    translation[:3, 3] = torch.tensor(_as_int3(origin, "origin"), dtype=torch.float64)
    return affine @ translation


def flip_affine(affine, axis: int, size: int) -> torch.Tensor | None:
    """Affine after flipping tensor axis ``axis`` (of length ``size``)."""
    if affine is None:
        return None
    affine = torch.as_tensor(np.asarray(affine), dtype=torch.float64).reshape(4, 4)
    flip = torch.eye(4, dtype=torch.float64)
    flip[axis, axis] = -1.0
    flip[axis, 3] = float(size - 1)
    return affine @ flip


def affine_from_nibabel(nib_image, axis_permutation: Sequence[int] | None = None) -> torch.Tensor:
    """4x4 voxel->world affine of a tensor array, in ``D, H, W`` order.

    ``nib_image`` is any object exposing ``.affine`` (the native voxel->RAS
    matrix of its data array), e.g. a ``nibabel.Nifti1Image``.  When the tensor
    is the native array, the matrix can be used as it is.  When the tensor was
    built by permuting axes, pass ``axis_permutation=(i, j, k)`` meaning that
    tensor axis ``D`` is native axis ``i``, ``H`` is ``j`` and ``W`` is ``k``
    (a tensor index ``(d, h, w)`` is native index ``(h, w, d)`` for
    ``(2, 0, 1)``); the affine is then composed with that permutation instead of
    silently assuming matching axis orders.
    """
    native = torch.as_tensor(np.asarray(nib_image.affine), dtype=torch.float64).reshape(4, 4)
    if axis_permutation is None:
        return native
    perm = tuple(int(a) for a in axis_permutation)
    if sorted(perm) != [0, 1, 2]:
        raise ValueError(f"axis_permutation must be a permutation of (0, 1, 2), got {perm}")
    permutation = torch.zeros(4, 4, dtype=torch.float64)
    for tensor_axis, native_axis in enumerate(perm):
        permutation[native_axis, tensor_axis] = 1.0
    permutation[3, 3] = 1.0
    return native @ permutation


@dataclass
class SpatialMetadata:
    """Geometry of one crop in full-image voxel space (see module docstring)."""

    case_id: str
    original_shape: tuple[int, int, int]
    crop_origin: tuple[int, int, int]
    crop_shape: tuple[int, int, int]
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
    affine: torch.Tensor | None = None
    pad_before: tuple[int, int, int] = (0, 0, 0)
    pad_after: tuple[int, int, int] = (0, 0, 0)

    def __post_init__(self):
        self.original_shape = _as_int3(self.original_shape, "original_shape")
        self.crop_origin = _as_int3(self.crop_origin, "crop_origin")
        self.crop_shape = _as_int3(self.crop_shape, "crop_shape")
        self.spacing = _as_float3(self.spacing, "spacing")
        self.pad_before = _as_int3(self.pad_before, "pad_before")
        self.pad_after = _as_int3(self.pad_after, "pad_after")
        if any(s <= 0 for s in self.crop_shape):
            raise ValueError(f"crop_shape must be positive, got {self.crop_shape}")
        if self.affine is not None:
            self.affine = torch.as_tensor(np.asarray(self.affine), dtype=torch.float64).reshape(4, 4)

    # ------------------------------------------------------------------ geometry
    @property
    def padded_shape(self) -> Index3:
        return tuple(  # type: ignore[return-value]
            self.crop_shape[a] + self.pad_before[a] + self.pad_after[a] for a in range(3)
        )

    @property
    def tensor_origin(self) -> Index3:
        """Full-image index of the first voxel of the padded tensor."""
        return tuple(self.crop_origin[a] - self.pad_before[a] for a in range(3)  # type: ignore[return-value]
        )

    @property
    def physical_fov(self) -> tuple[float, float, float]:
        """Physical extent (mm) of the unpadded crop along D, H, W."""
        return tuple(self.crop_shape[a] * self.spacing[a] for a in range(3))  # type: ignore[return-value]

    @property
    def center_voxel(self) -> tuple[float, float, float]:
        return tuple(self.crop_origin[a] + self.crop_shape[a] / 2.0 for a in range(3))  # type: ignore[return-value]

    def valid_bounds(self) -> tuple[tuple[int, int], ...]:
        """Crop-tensor index ranges that fall inside the original image."""
        return tuple(  # type: ignore[return-value]
            (-self.crop_origin[a], self.original_shape[a] - self.crop_origin[a]) for a in range(3)
        )

    def invalid_ratio(self) -> float:
        """Fraction of crop voxels that lie outside the original image."""
        inside = 1.0
        for axis in range(3):
            lo, hi = self.valid_bounds()[axis]
            inside *= max(0, min(hi, self.crop_shape[axis]) - max(lo, 0)) / self.crop_shape[axis]
        return 1.0 - inside

    def voxel_to_world(self) -> torch.Tensor:
        """4x4 crop-tensor (after ``pad_before``) voxel -> world matrix.

        Without an ``affine`` the index space itself is used as the physical
        frame (``world = tensor index * spacing``), which is exact for the
        default same-spacing, same-orientation setting.
        """
        if self.affine is not None:
            affine = torch.as_tensor(self.affine, dtype=torch.float64).reshape(4, 4).clone()
            shift = torch.eye(4, dtype=torch.float64)
            shift[:3, 3] = -torch.tensor(self.pad_before, dtype=torch.float64)
            return affine @ shift
        affine = torch.eye(4, dtype=torch.float64)
        affine[0, 0], affine[1, 1], affine[2, 2] = self.spacing
        affine[:3, 3] = torch.tensor(self.tensor_origin, dtype=torch.float64) * torch.tensor(
            self.spacing, dtype=torch.float64
        )
        return affine

    # ------------------------------------------------------------------ helpers
    def with_padding(
        self, pad_before: Sequence[int] | None = None, pad_after: Sequence[int] | None = None
    ) -> "SpatialMetadata":
        return replace(
            self,
            pad_before=self.pad_before if pad_before is None else _as_int3(pad_before, "pad_before"),
            pad_after=self.pad_after if pad_after is None else _as_int3(pad_after, "pad_after"),
        )

    def to(self, device) -> "SpatialMetadata":
        if self.affine is not None:
            self.affine = self.affine.to(device)
        return self

    def __repr__(self) -> str:
        return (
            f"SpatialMetadata(case_id={self.case_id!r}, shape={self.crop_shape}, "
            f"origin={self.crop_origin}, spacing={self.spacing}, pad=({self.pad_before}, {self.pad_after}))"
        )


def as_meta_list(metas, batch_size: int) -> list[SpatialMetadata]:
    """Accept a single metadata object or a per-sample sequence."""
    if isinstance(metas, SpatialMetadata):
        return [metas] * batch_size
    metas = list(metas)
    if len(metas) != batch_size:
        raise ValueError(f"expected {batch_size} metadata entries, got {len(metas)}")
    return metas


def metas_to_spacing(
    metas: Iterable[SpatialMetadata], device=None, dtype=torch.float32
) -> torch.Tensor:
    """Stack the per-sample spacings into a ``[B, 3]`` tensor."""
    return torch.tensor([tuple(m.spacing) for m in metas], dtype=dtype, device=device)


@dataclass(frozen=True)
class CandidateDescriptors:
    """Geometry-only description of the candidate contexts of one batch.

    These descriptors are derived from crop shapes and spacings only.  They
    never contain image features of a context that has not been computed.
    """

    context_shape: torch.Tensor  # [B, K, 3]
    context_fov: torch.Tensor  # [B, K, 3] physical extent (mm)
    log_fov_ratio: torch.Tensor  # [B, K, 3] log(fov_k / fov_local)

    @property
    def num_candidates(self) -> int:
        return self.context_shape.shape[-2]

    def to(self, device, dtype=torch.float32) -> "CandidateDescriptors":
        return CandidateDescriptors(
            context_shape=self.context_shape.to(device),
            context_fov=self.context_fov.to(device=device, dtype=dtype),
            log_fov_ratio=self.log_fov_ratio.to(device=device, dtype=dtype),
        )


def build_candidate_descriptors(
    local_metas: Iterable[SpatialMetadata], context_metas: Iterable[Iterable[SpatialMetadata]]
) -> CandidateDescriptors:
    """Build :class:`CandidateDescriptors` from per-candidate metadata lists.

    ``local_metas`` has ``B`` entries and ``context_metas`` is a sequence of
    ``K`` such lists (candidate-major), so the result is ``[B, K, ...]``.
    """
    local_metas = list(local_metas)
    candidates = [list(m) for m in context_metas]
    batch = len(local_metas)
    shapes, fovs, ratios = [], [], []
    for metas in candidates:
        if len(metas) != batch:
            raise ValueError(f"candidate metadata list has {len(metas)} entries, expected {batch}")
        shape = torch.tensor([tuple(m.crop_shape) for m in metas], dtype=torch.float64)
        fov = torch.tensor([tuple(m.physical_fov) for m in metas], dtype=torch.float64)
        local_fov = torch.tensor([tuple(m.physical_fov) for m in local_metas], dtype=torch.float64)
        shapes.append(shape)
        fovs.append(fov)
        ratios.append(torch.log(fov / local_fov))
    return CandidateDescriptors(
        context_shape=torch.stack(shapes, dim=1),
        context_fov=torch.stack(fovs, dim=1),
        log_fov_ratio=torch.stack(ratios, dim=1),
    )
