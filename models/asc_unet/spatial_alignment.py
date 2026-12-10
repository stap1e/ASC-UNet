# -*- coding: utf-8 -*-
"""Physical spatial alignment of context features onto the local feature grid.

Resizing a whole context feature map to the local grid is wrong: it would map
anatomy outside the local ROI into the ROI.  Instead, for every cell of the
local feature grid the physical position of its receptive-field centre is
computed and looked up in the context feature grid.

For a feature grid with cumulative stride ``S`` (kernel-2 / stride-2 pooling
whose grid starts at the tensor origin) the centre of cell ``u`` is at tensor
voxel ``S * u + (S - 1) / 2``.  Mapping that position into the context tensor
gives the continuous context cell index ``u_c``; ``grid_sample`` then performs
a trilinear lookup there (``align_corners=False`` uses ``g = 2 (u + 0.5) / N - 1``).
The mapping between the two crops is a 4x4 affine built from the metadata, so
it is exact for any origin offset, for different spacings and for an explicit
voxel->world affine.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.asc_unet.spatial_metadata import SpatialMetadata, as_meta_list

_ALIGN_TOL = 1e-4


def local_grid_shape(meta: SpatialMetadata, stride: int) -> tuple[int, int, int]:
    """Spatial size of the feature grid of ``meta`` at the given stride."""
    return tuple(-(-s // stride) for s in meta.padded_shape)  # type: ignore[return-value]


class PhysicalSpatialAlignment3D(nn.Module):
    """Align ``[B, C, Dc, Hc, Wc]`` context features to the local feature grid.

    Inputs: ``context_feature`` on the context crop's feature grid,
    ``local_metas`` / ``context_metas`` (one :class:`SpatialMetadata` per
    sample) and an optional voxel-level ``context_valid_mask``
    (``[B, 1, Dc*S, Hc*S, Wc*S]``, 1 on real image voxels).
    Output: ``(aligned_feature, aligned_valid_mask)`` with the local grid's
    spatial size; the mask marks cells whose context position is backed by
    enough real voxels.
    """

    def __init__(self, min_valid_fraction: float = 0.5):
        super().__init__()
        if not 0.0 <= min_valid_fraction <= 1.0:
            raise ValueError(f"min_valid_fraction must be in [0, 1], got {min_valid_fraction}")
        self.min_valid_fraction = float(min_valid_fraction)

    def forward(
        self,
        context_feature: torch.Tensor,
        local_metas,
        context_metas,
        context_valid_mask: torch.Tensor | None = None,
        local_stride: int = 16,
        context_stride: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if context_feature.ndim != 5:
            raise ValueError(f"expected a [B, C, D, H, W] context feature, got {tuple(context_feature.shape)}")
        batch = context_feature.shape[0]
        local_metas = as_meta_list(local_metas, batch)
        context_metas = as_meta_list(context_metas, batch)
        device, dtype = context_feature.device, context_feature.dtype
        context_grid = tuple(context_feature.shape[-3:])

        # Local-tensor voxel -> context-tensor voxel, one affine per sample.
        maps = torch.stack(
            [torch.linalg.inv(cm.voxel_to_world()) @ lm.voxel_to_world() for lm, cm in zip(local_metas, context_metas)]
        ).to(device=device, dtype=torch.float64)
        grids = [local_grid_shape(m, local_stride) for m in local_metas]
        if any(g != grids[0] for g in grids):
            raise ValueError(f"local feature grids differ inside the batch: {grids}")
        grid = grids[0]

        with torch.no_grad():
            cells = self._context_cell_coords(maps, grid, local_stride, context_stride)
            fraction = self._valid_fraction(context_valid_mask, context_grid, context_stride, batch)
            shifts = self._integer_shifts(cells, grid, context_grid)
            sampling_grid = None if shifts is not None else self._sampling_grid(cells, context_grid)
        # The lookups stay inside the autograd graph so that gradients reach the context feature.
        if shifts is not None:
            aligned, fraction_aligned = self._slice(context_feature, fraction, shifts, grid)
        else:
            aligned = F.grid_sample(
                context_feature, sampling_grid.to(dtype), mode="bilinear", padding_mode="zeros", align_corners=False
            )
            fraction_aligned = (
                F.grid_sample(
                    fraction, sampling_grid.to(fraction.dtype), mode="bilinear", padding_mode="zeros", align_corners=False
                )
                if fraction is not None
                else None
            )
        if fraction_aligned is not None:
            aligned_valid = fraction_aligned >= self.min_valid_fraction - 1e-6
        else:
            aligned_valid = torch.ones((batch, 1) + grid, dtype=torch.bool, device=device)
        return aligned, aligned_valid

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _context_cell_coords(maps: torch.Tensor, grid, local_stride: int, context_stride: int) -> torch.Tensor:
        """Continuous context cell index of every local cell centre, ``[B, D, H, W, 3]``."""
        axes = [
            local_stride * torch.arange(n, dtype=torch.float64, device=maps.device) + (local_stride - 1) / 2
            for n in grid
        ]
        centres = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
        mapped = torch.einsum("bij,dhwj->bdhwi", maps[:, :3, :3], centres) + maps[:, :3, 3][:, None, None, None, :]
        return (mapped - (context_stride - 1) / 2) / context_stride

    @staticmethod
    def _sampling_grid(cells: torch.Tensor, context_grid) -> torch.Tensor:
        """Normalised ``grid_sample`` grid; the last axis is ordered ``x, y, z = W, H, D``."""
        size = torch.tensor(context_grid, dtype=torch.float64, device=cells.device)
        normalized = 2.0 * (cells + 0.5) / size - 1.0
        return torch.stack([normalized[..., 2], normalized[..., 1], normalized[..., 0]], dim=-1)

    @staticmethod
    def _integer_shifts(cells: torch.Tensor, grid, context_grid):
        """Integer per-sample shifts if every local cell lands exactly on a context cell."""
        shifts = cells[:, 0, 0, 0, :]
        rounded = shifts.round()
        if ((shifts - rounded).abs() > _ALIGN_TOL).any():
            return None
        index = torch.stack(
            torch.meshgrid(*[torch.arange(n, dtype=torch.float64, device=cells.device) for n in grid], indexing="ij"),
            dim=-1,
        )
        if ((cells - (rounded[:, None, None, None, :] + index)).abs() > _ALIGN_TOL).any():
            return None
        starts = rounded.long()
        extent = torch.tensor(grid, device=cells.device)
        limit = torch.tensor(context_grid, device=cells.device)
        if ((starts < 0).any() or (starts + extent > limit).any()):
            return None
        return [tuple(int(v) for v in row) for row in starts.tolist()]

    @staticmethod
    def _slice(feature: torch.Tensor, fraction: torch.Tensor | None, shifts, grid):
        d, h, w = grid
        views = []
        for b, (d0, h0, w0) in enumerate(shifts):
            views.append(feature[b, :, d0 : d0 + d, h0 : h0 + h, w0 : w0 + w])
        aligned = torch.stack(views, dim=0)
        if fraction is None:
            return aligned, None
        views = []
        for b, (d0, h0, w0) in enumerate(shifts):
            views.append(fraction[b, :, d0 : d0 + d, h0 : h0 + h, w0 : w0 + w])
        return aligned, torch.stack(views, dim=0)

    @staticmethod
    def _valid_fraction(valid_mask: torch.Tensor | None, context_grid, context_stride: int, batch: int):
        """Fraction of real voxels inside every context feature cell (``[B, 1, Dc, Hc, Wc]``)."""
        if valid_mask is None:
            return None
        valid = valid_mask.to(torch.float32)
        if valid.ndim == 4:
            valid = valid[:, None]
        if valid.shape[1] != 1:
            raise ValueError(f"valid mask must have a single channel, got {tuple(valid.shape)}")
        if valid.shape[0] == 1 and batch > 1:
            valid = valid.expand(batch, -1, -1, -1, -1)
        needed = tuple(n * context_stride for n in context_grid)
        pad = []
        for axis in range(2, -1, -1):
            pad += [0, needed[axis] - valid.shape[-3 + axis]]
        if any(pad):
            valid = F.pad(valid, pad, mode="constant", value=0.0)
        return F.avg_pool3d(valid, kernel_size=context_stride, stride=context_stride)


__all__ = ["PhysicalSpatialAlignment3D", "local_grid_shape"]
