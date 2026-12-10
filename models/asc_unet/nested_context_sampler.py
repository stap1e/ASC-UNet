# -*- coding: utf-8 -*-
"""Nested context sampling.

A nested sample is one local ROI plus larger context crops of the same volume
that all contain the ROI:

    local_image  subset of  context_1  subset of  context_2  subset of ...

All crops share one spacing and one voxel grid (no resizing), the ROI centre
is the same in every context, and the origin differences are snapped to the
encoder stride so that the feature grids share their phase.  Spatial
augmentation is applied to the *whole volume* before cropping, so every crop of
a sample stays consistent; nonlinear deformations are not supported.

Layout of the repository's HDF5 data: ``<base_dir>/labeled_h5/<id>.h5`` with
datasets ``image`` and ``label`` (``D, H, W``) and one id per line in the split
files (``train_l.txt``, ``val.txt``).
"""
from __future__ import annotations

import os
import zlib
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import BatchSampler, Dataset

from models.asc_unet.context_provider import crop_bounds
from models.asc_unet.spatial_metadata import SpatialMetadata, crop_affine, flip_affine, nest_context_origin


def crop_numpy_with_padding(array: np.ndarray, origin: Sequence[int], shape: Sequence[int], fill: float = 0.0):
    """Crop ``shape`` at ``origin`` from a ``[D, H, W]`` array; outside voxels get ``fill``.

    Returns ``(crop, valid)`` where ``valid`` is True on real voxels.  For a
    label crop pass ``fill=ignore_label`` so that padding is never a real class.
    """
    source, destination = crop_bounds(origin, shape, array.shape)
    crop = np.full(tuple(int(s) for s in shape), fill, dtype=array.dtype)
    valid = np.zeros(tuple(int(s) for s in shape), dtype=bool)
    if all(s.stop > s.start for s in source):
        crop[destination] = array[source]
        valid[destination] = True
    return crop, valid


class NestedContextSampler:
    """Builds nested crops of one volume (all spatial axes in ``D, H, W`` order)."""

    def __init__(
        self,
        local_shape: Sequence[int],
        context_shapes: Sequence[Sequence[int]],
        spacing: Sequence[float] = (1.0, 1.0, 1.0),
        align_stride: int | None = 16,
        ignore_label: int = 255,
        random_flip: bool = False,
    ):
        self.local_shape = tuple(int(s) for s in local_shape)
        self.context_shapes = [tuple(int(s) for s in shape) for shape in context_shapes]
        for shape in self.context_shapes:
            if any(c < l for c, l in zip(shape, self.local_shape)):
                raise ValueError(f"context shape {shape} does not contain the local shape {self.local_shape}")
        self.spacing = tuple(float(s) for s in spacing)
        self.align_stride = align_stride
        self.ignore_label = int(ignore_label)
        self.random_flip = bool(random_flip)

    def local_origin(self, volume_shape: Sequence[int], rng: np.random.Generator) -> tuple[int, int, int]:
        """Random ROI origin; a volume thinner than the ROI is centred (negative origin, flagged invalid)."""
        origins = []
        for axis in range(3):
            excess = int(volume_shape[axis]) - self.local_shape[axis]
            origins.append(int(rng.integers(0, excess + 1)) if excess >= 0 else excess // 2)
        return tuple(origins)  # type: ignore[return-value]

    def context_origins(self, local_origin: Sequence[int]) -> list[tuple[int, int, int]]:
        return [
            nest_context_origin(local_origin, self.local_shape, shape, self.align_stride) for shape in self.context_shapes
        ]

    def sample(
        self,
        image: np.ndarray,
        label: np.ndarray | None = None,
        case_id: str = "case",
        rng: np.random.Generator | None = None,
        affine=None,
        context_indices: Sequence[int] | None = None,
        local_origin: Sequence[int] | None = None,
        return_context: bool = True,
    ) -> dict:
        """Return one nested sample (tensors plus :class:`SpatialMetadata` for every crop).

        With ``return_context=False`` only the local ROI is extracted and the
        result is the plain ``(image, label)`` pair used by Stage A.
        """
        rng = rng if rng is not None else np.random.default_rng()
        image = np.asarray(image)
        volume_shape = tuple(int(s) for s in image.shape)
        flips = [bool(rng.integers(0, 2)) for _ in range(3)] if self.random_flip else [False] * 3
        for axis in (2, 1, 0):
            if flips[axis]:
                image = np.ascontiguousarray(np.flip(image, axis=axis))
                if label is not None:
                    label = np.ascontiguousarray(np.flip(label, axis=axis))
                affine = flip_affine(affine, axis, volume_shape[axis])
        origin = self.local_origin(volume_shape, rng) if local_origin is None else tuple(int(v) for v in local_origin)
        if label is None and return_context:
            raise ValueError("nested samples need the label of the local ROI")
        has_label = label is not None

        local_image, local_valid = crop_numpy_with_padding(image, origin, self.local_shape, fill=0.0)
        local_meta = SpatialMetadata(case_id, volume_shape, origin, self.local_shape, self.spacing, crop_affine(affine, origin))
        if not return_context:
            local_label, _ = crop_numpy_with_padding(label, origin, self.local_shape, fill=self.ignore_label)
            return _image_tensor(local_image), torch.from_numpy(local_label.astype(np.int64))

        sample = {
            "case_id": case_id,
            "local_image": _image_tensor(local_image),
            "local_valid_mask": torch.from_numpy(local_valid)[None],
            "local_meta": local_meta,
            "context_images": [],
            "context_metas": [],
            "context_valid_masks": [],
        }
        if has_label:
            local_label, _ = crop_numpy_with_padding(label, origin, self.local_shape, fill=self.ignore_label)
            sample["local_label"] = torch.from_numpy(local_label.astype(np.int64))
        indices = list(range(len(self.context_shapes))) if context_indices is None else [int(k) for k in context_indices]
        for k in indices:
            context_origin = nest_context_origin(origin, self.local_shape, self.context_shapes[k], self.align_stride)
            context_image, context_valid = crop_numpy_with_padding(image, context_origin, self.context_shapes[k], fill=0.0)
            sample["context_images"].append(_image_tensor(context_image))
            sample["context_valid_masks"].append(torch.from_numpy(context_valid)[None])
            sample["context_metas"].append(
                SpatialMetadata(
                    case_id, volume_shape, context_origin, self.context_shapes[k], self.spacing,
                    crop_affine(affine, context_origin),
                )
            )
        return sample


def _image_tensor(crop: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(crop, dtype=np.float32))[None]


def nested_context_collate_fn(batch: Sequence[dict]) -> dict:
    """Stack a batch of nested samples.

    Tensor fields become batch tensors; ``context_images`` / ``context_metas`` /
    ``context_valid_masks`` stay candidate-major lists (one entry per context
    shape, because different shapes cannot be stacked together).
    """
    if not batch:
        raise ValueError("cannot collate an empty batch")
    sample = batch[0]
    out = {}
    for key in ("local_image", "local_label", "local_valid_mask"):
        if key in sample:
            out[key] = torch.stack([item[key] for item in batch], dim=0)
    out["local_meta"] = [item["local_meta"] for item in batch]
    if "case_id" in sample:
        out["case_id"] = [item["case_id"] for item in batch]
    num_contexts = len(sample.get("context_images", []))
    out["context_images"] = [torch.stack([item["context_images"][k] for item in batch], dim=0) for k in range(num_contexts)]
    out["context_metas"] = [[item["context_metas"][k] for item in batch] for k in range(num_contexts)]
    out["context_valid_masks"] = [torch.stack([item["context_valid_masks"][k] for item in batch], dim=0) for k in range(num_contexts)]
    return out


def _read_ids(ids) -> list[str]:
    if isinstance(ids, (str, os.PathLike)):
        with open(ids, "r", encoding="utf-8") as handle:
            return [line.strip() for line in handle if line.strip()]
    return [str(item) for item in ids]


def local_batch_from_nested(batch: dict):
    """``(image, label)`` of the local ROIs of a nested batch."""
    return batch["local_image"], batch["local_label"]


class NestedContextCropDataset(Dataset):
    """Nested crops of in-memory volumes (synthetic data, tests)."""

    def __init__(
        self,
        volumes: Sequence[np.ndarray],
        labels: Sequence[np.ndarray] | None,
        sampler: NestedContextSampler,
        case_ids: Sequence[str] | None = None,
        affines=None,
        return_context: bool = True,
        context_indices: Sequence[int] | None = None,
    ):
        self.volumes = list(volumes)
        self.labels = list(labels) if labels is not None else None
        if len(self.volumes) != len(self.labels or self.volumes):
            raise ValueError("volumes and labels must have the same length")
        self.sampler = sampler
        self.case_ids = list(case_ids) if case_ids is not None else [f"case{i}" for i in range(len(self.volumes))]
        self.affines = list(affines) if affines is not None else [None] * len(self.volumes)
        self.return_context = bool(return_context)
        self.context_indices = None if context_indices is None else list(context_indices)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.volumes)

    def __getitem__(self, index: int):
        index = int(index) % len(self.volumes)
        rng = np.random.default_rng([index, self.epoch])
        return self.sampler.sample(
            self.volumes[index],
            None if self.labels is None else self.labels[index],
            case_id=self.case_ids[index],
            rng=rng,
            affine=self.affines[index],
            context_indices=self.context_indices,
            return_context=self.return_context,
        )


class NestedContextH5Dataset(Dataset):
    """Nested crops of the repository's HDF5 volumes.

    ``ids`` is a split file (``train_l.txt`` / ``val.txt``) or a list of ids.
    With ``return_context=False`` the dataset yields ``(image, label)`` local
    crops for Stage A; otherwise a nested sample collated by
    :func:`nested_context_collate_fn`.
    """

    def __init__(
        self,
        base_dir: str,
        ids,
        local_shape: Sequence[int],
        context_shapes: Sequence[Sequence[int]] = (),
        spacing: Sequence[float] = (1.0, 1.0, 1.0),
        align_stride: int | None = 16,
        ignore_label: int = 255,
        random_flip: bool = False,
        max_cases: int | None = None,
        return_context: bool = True,
    ):
        import h5py  # local import: keeps the model package importable without h5py

        self._h5py = h5py
        self.base_dir = base_dir
        self.ids = _read_ids(ids)
        if max_cases is not None:
            self.ids = self.ids[: int(max_cases)]
        if not self.ids:
            raise ValueError(f"no case ids for {base_dir}")
        self.sampler = NestedContextSampler(local_shape, context_shapes, spacing, align_stride, ignore_label, random_flip)
        self.return_context = bool(return_context)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index):
        """``index`` is a case position, or ``(case position, draw)`` from :class:`RepeatedPassBatchSampler`.

        ``draw`` tells repeated passes of one epoch apart, so that a case that is
        met again still yields a fresh crop.
        """
        draw = 0
        if isinstance(index, (tuple, list)):
            index, draw = index
        index = int(index) % len(self.ids)
        case_id = self.ids[index]
        path = os.path.join(self.base_dir, "labeled_h5", f"{case_id}.h5")
        with self._h5py.File(path, "r") as handle:
            image = np.asarray(handle["image"][()], dtype=np.float32)
            label = np.asarray(handle["label"][()])
        return self.sampler.sample(
            image, label, case_id=case_id,
            # Stable per-case seed (str hash() is randomised per process); `epoch` must be
            # advanced in the main process with non-persistent DataLoader workers.
            rng=np.random.default_rng([index, self.epoch, draw, zlib.crc32(case_id.encode("utf-8"))]),
            return_context=self.return_context,
        )


class ShapeCodedCropDataset(Dataset):
    """Stage-A crops whose shape is drawn per batch (M1, dynamic-shape training).

    The network is unchanged; only the training data shows several spatial
    sizes.  The dataset index encodes ``(epoch, batch position, slot)`` and both
    the shuffle and the shape are pure functions of that index, so DataLoader
    workers and prefetching can never mix two shapes inside one batch.
    """

    def __init__(
        self,
        volumes: Sequence[np.ndarray],
        labels: Sequence[np.ndarray],
        batch_shapes: Sequence[Sequence[int]],
        batch_size: int,
        base_dir: str | None = None,
        ids=None,
        ignore_label: int = 255,
        seed: int = 0,
        max_cases: int | None = None,
    ):
        self.batch_shapes = [tuple(int(s) for s in shape) for shape in batch_shapes]
        if not self.batch_shapes:
            raise ValueError("batch_shapes must not be empty")
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.ignore_label = int(ignore_label)
        self.base_dir = base_dir
        self.in_memory = base_dir is None
        if self.in_memory:
            self.volumes = list(volumes)
            self.labels = list(labels)
        else:
            import h5py

            self._h5py = h5py
            self.ids = _read_ids(ids)
            if max_cases is not None:
                self.ids = self.ids[: int(max_cases)]
            self.volumes = self.labels = None
        self.num_samples = len(self.volumes) if self.in_memory else len(self.ids)
        self.num_batches = self.num_samples // self.batch_size
        if self.num_batches == 0:
            raise ValueError("batch_size is larger than the number of training cases")

    def __len__(self) -> int:
        return self.num_batches * self.batch_size

    def _load(self, index: int):
        if self.in_memory:
            return self.volumes[index], self.labels[index]
        case_id = self.ids[index]
        with self._h5py.File(os.path.join(self.base_dir, "labeled_h5", f"{case_id}.h5"), "r") as handle:
            image = np.asarray(handle["image"][()], dtype=np.float32)
            label = np.asarray(handle["label"][()])
        return image, label

    def __getitem__(self, index: int):
        span = self.num_batches * self.batch_size
        epoch, rest = divmod(int(index), span)
        position, slot = divmod(rest, self.batch_size)
        order = np.random.default_rng([self.seed, epoch]).permutation(self.num_samples)
        shape = self.batch_shapes[int(np.random.default_rng([self.seed, epoch, position]).integers(len(self.batch_shapes)))]
        image, label = self._load(int(order[position * self.batch_size + slot]))
        rng = np.random.default_rng([self.seed, epoch, position, slot])
        origin = NestedContextSampler(shape, ()).local_origin(image.shape, rng)  # a local-only sampler
        crop, _ = crop_numpy_with_padding(image, origin, shape, 0.0)
        mask, _ = crop_numpy_with_padding(label, origin, shape, self.ignore_label)
        return _image_tensor(crop), torch.from_numpy(mask.astype(np.int64))  # [1, D, H, W], [D, H, W]


class EpochBatchSampler(BatchSampler):
    """Shuffles whole index blocks per epoch; the dataset decodes the epoch from each index.

    The sampler runs in the main process, so ``epoch`` advances there even with
    persistent workers.
    """

    def __init__(self, dataset: ShapeCodedCropDataset, iters_per_epoch: int | None = None):
        self.dataset = dataset
        self.epoch = 0
        # more iterations than one pass: the pass counter in the index keeps every pass freshly shuffled
        self.iters = dataset.num_batches if iters_per_epoch is None else int(iters_per_epoch)
        self.passes = -(-self.iters // dataset.num_batches)
        super().__init__(sampler=range(len(dataset)), batch_size=dataset.batch_size, drop_last=True)

    def __iter__(self):
        for position in range(self.iters):
            draw, in_pass = divmod(position, self.dataset.num_batches)
            base = ((self.epoch * self.passes + draw) * self.dataset.num_batches + in_pass) * self.dataset.batch_size
            yield [base + slot for slot in range(self.dataset.batch_size)]
        self.epoch += 1

    def __len__(self) -> int:
        return self.iters


class RepeatedPassBatchSampler(BatchSampler):
    """``iters_per_epoch`` batches of ``batch_size`` cases for a dataset with one item per case.

    One pass is a shuffled order of all the cases (the last batch of a pass
    wraps around to the start of that order, so no case is left out).  Further
    passes of the same epoch repeat the cases with a new ``draw``.  The batches
    contain ``(case position, draw)`` pairs, which :class:`NestedContextH5Dataset`
    reads; a plain integer index means ``draw = 0``.
    """

    def __init__(self, num_samples: int, batch_size: int, iters_per_epoch: int, seed: int = 0):
        if batch_size > num_samples:
            raise ValueError("batch_size is larger than the number of training cases")
        if iters_per_epoch < 1:
            raise ValueError("iters_per_epoch must be >= 1")
        self.num_samples, self.batch_size, self.iters, self.seed = int(num_samples), int(batch_size), int(iters_per_epoch), int(seed)
        self.per_pass = -(-self.num_samples // self.batch_size)
        self.epoch = 0
        super().__init__(sampler=range(num_samples), batch_size=batch_size, drop_last=True)

    def __iter__(self):
        orders = {}
        for position in range(self.iters):
            draw, in_pass = divmod(position, self.per_pass)
            if draw not in orders:
                orders[draw] = np.random.default_rng([self.seed, self.epoch, draw]).permutation(self.num_samples)
            order, start = orders[draw], in_pass * self.batch_size
            yield [(int(order[(start + slot) % self.num_samples]), draw) for slot in range(self.batch_size)]
        self.epoch += 1

    def __len__(self) -> int:
        return self.iters


__all__ = [
    "EpochBatchSampler",
    "RepeatedPassBatchSampler",
    "NestedContextCropDataset",
    "NestedContextH5Dataset",
    "NestedContextSampler",
    "ShapeCodedCropDataset",
    "crop_numpy_with_padding",
    "local_batch_from_nested",
    "nested_context_collate_fn",
]
