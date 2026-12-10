# -*- coding: utf-8 -*-
"""Synthetic context-dependent segmentation task (mechanism check, not a benchmark).

Two foreground classes share an *identical* local appearance inside the local
ROI: same object shape distribution, same intensity distribution, same noise.
The class is decided only by a remote marker elsewhere in the volume, outside
the ROI box and at least ``SLAB_MARGIN`` voxels away from it (more than the
training jitter, so the cue never enters a jittered ROI):

    bright marker  ->  class 1        dark marker  ->  class 2

Two cues are available (``marker``): ``"slab"``, a bright / dark slab next to
the ROI, and ``"sphere"``, a small bright / dark sphere anywhere else in the
volume.  In the staged training run for this implementation (Stage A 1500
steps, then Stage B 1500 steps, small channels, gated residual fusion) the slab
cue reached the held-out ROIs in about half of the runs (9 of 16 across seeds
and scripts; gain +0.06 to +0.19 nats/voxel on ROIs that need the context,
about 0 on the others) and the sphere cue in none of 4.  A run that does not
take off closes its gate and keeps a gain of 0, and two runs of the same seed
ended differently, so the gate has to be inspected per run.
``scripts/asc_unet_example.py --train`` measures it again.

The ROI position and the marker position are randomised and independent of the
class, the classes are balanced, and the train / test volumes are generated
independently.  A model that only sees the ROI cannot be better than chance on
the object class; a model that really reads the periphery can.

A second sample kind, ``self_sufficient``, makes the object contrast itself
reveal the class (high contrast = class 1, low contrast = class 2).  There the
local ROI already carries the answer and the context gain is about zero
(measured +0.00 to +0.03 nats/voxel), which is the control for the gain
predictor.  On this task that predictor did not tell the two kinds apart: the
local prediction on a context-needed object is a confident guess (confidence
0.98) that is right or wrong at random, so the gain of such an ROI is about 0
in 60-70% of the cases and its median is 0.

The task shows whether the context branch can transport peripheral
information.  It does not replace experiments on real medical images.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

SAMPLE_KINDS = ("context_needed", "self_sufficient")
MARKERS = ("slab", "sphere")
# The object fills several percent of the ROI, so that "the object is not detected
# at all" (seen with radius 4-6) is not confounded with "the context is not used".
OBJECT_RADIUS = (7.0, 10.0)
MARKER_INTENSITY = 3.0
SPHERE_RADIUS = 4
SLAB_THICKNESS = 6
# Gap between the cue and the ROI box.  Training jitters the ROI by a couple of
# voxels, and the cue must stay outside the ROI even then (no class leakage).
SLAB_MARGIN = 3
AMBIGUOUS_CONTRAST = (1.6, 2.4)  # context_needed: the same distribution for both classes
CLEAR_CONTRAST = {1: (2.8, 3.2), 2: (0.6, 1.0)}  # self_sufficient kind: class -> object contrast
NOISE_STD = 0.15


def _ellipsoid_mask(shape, center, radii) -> np.ndarray:
    axes = [np.arange(n, dtype=np.float32) for n in shape]
    grid = np.meshgrid(*axes, indexing="ij", sparse=True)
    distance = sum(((grid[a] - center[a]) / radii[a]) ** 2 for a in range(3))
    return distance <= 1.0


def slab_sides(local_origin, local_shape, volume_shape) -> list[tuple[int, int]]:
    """Sides of the ROI box next to which a slab fits into the volume, ``SLAB_MARGIN`` voxels off the box."""
    sides = []
    for axis in range(3):
        if local_origin[axis] - SLAB_THICKNESS - SLAB_MARGIN >= 0:
            sides.append((axis, -1))
        if local_origin[axis] + local_shape[axis] + SLAB_THICKNESS + SLAB_MARGIN <= volume_shape[axis]:
            sides.append((axis, 1))
    return sides


def make_context_dependent_volume(
    rng: np.random.Generator,
    volume_shape: Sequence[int] = (64, 64, 64),
    local_shape: Sequence[int] = (32, 32, 32),
    kind: str = "context_needed",
    local_origin: Sequence[int] | None = None,
    marker: str = "slab",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Returns ``(image [D, H, W] float32, label [D, H, W] int64, info)``.

    Labels: 0 background, 1 / 2 the two object classes.  The local ROI (see
    ``info["local_origin"]``) always lies inside the volume and contains the
    whole object.  With ``local_origin=None`` the ROI position is drawn
    uniformly (for a slab marker: uniformly among the positions that leave room
    for the slab on at least one side).
    """
    if kind not in SAMPLE_KINDS:
        raise ValueError(f"unknown sample kind {kind!r}, expected one of {SAMPLE_KINDS}")
    if marker not in MARKERS:
        raise ValueError(f"unknown marker {marker!r}, expected one of {MARKERS}")
    volume_shape = tuple(int(s) for s in volume_shape)
    local_shape = tuple(int(s) for s in local_shape)

    if local_origin is None:
        clearance = SLAB_THICKNESS + SLAB_MARGIN
        if marker == "slab" and not any(v - l >= clearance for v, l in zip(volume_shape, local_shape)):
            raise ValueError(f"no room for a {SLAB_THICKNESS}-voxel slab outside a {local_shape} ROI in a {volume_shape} volume")
        local_origin = tuple(int(rng.integers(0, v - l + 1)) for v, l in zip(volume_shape, local_shape))
        while marker == "slab" and not slab_sides(local_origin, local_shape, volume_shape):
            local_origin = tuple(int(rng.integers(0, v - l + 1)) for v, l in zip(volume_shape, local_shape))
    local_origin = tuple(int(v) for v in local_origin)
    if any(o < 0 or o + l > v for o, l, v in zip(local_origin, local_shape, volume_shape)):
        raise ValueError(f"local ROI at {local_origin} of shape {local_shape} leaves the volume {volume_shape}")

    label_class = int(rng.integers(1, 3))
    max_radius = int(OBJECT_RADIUS[1])
    center = tuple(
        local_origin[a] + int(rng.integers(max_radius + 2, local_shape[a] - max_radius - 1)) for a in range(3)
    )
    radii = tuple(float(rng.uniform(*OBJECT_RADIUS)) for _ in range(3))
    contrast = float(rng.uniform(*(AMBIGUOUS_CONTRAST if kind == "context_needed" else CLEAR_CONTRAST[label_class])))

    image = rng.normal(0.0, NOISE_STD, volume_shape).astype(np.float32)
    label = np.zeros(volume_shape, dtype=np.int64)
    object_mask = _ellipsoid_mask(volume_shape, center, radii)
    image[object_mask] += contrast
    label[object_mask] = label_class
    intensity = MARKER_INTENSITY if label_class == 1 else -MARKER_INTENSITY

    marker_center = None
    if marker == "slab":
        sides = slab_sides(local_origin, local_shape, volume_shape)
        if not sides:
            raise ValueError(f"no room for a {SLAB_THICKNESS}-voxel slab next to the local ROI at {local_origin}")
        axis, direction = sides[int(rng.integers(0, len(sides)))]
        start = (local_origin[axis] - SLAB_THICKNESS - SLAB_MARGIN if direction < 0
                 else local_origin[axis] + local_shape[axis] + SLAB_MARGIN)
        slab = [slice(0, volume_shape[a]) for a in range(3)]
        slab[axis] = slice(start, start + SLAB_THICKNESS)
        image[tuple(slab)] += intensity
    else:
        for _ in range(200):
            candidate = tuple(int(rng.integers(SPHERE_RADIUS + 1, n - SPHERE_RADIUS)) for n in volume_shape)
            clear_of_roi = any(
                candidate[a] + SPHERE_RADIUS + SLAB_THICKNESS <= local_origin[a]
                or candidate[a] - SPHERE_RADIUS - SLAB_THICKNESS >= local_origin[a] + local_shape[a]
                for a in range(3)
            )
            if clear_of_roi:
                marker_center = candidate
                break
        if marker_center is None:
            raise ValueError("no room for a remote marker: enlarge the volume or shrink the local ROI")
        image[_ellipsoid_mask(volume_shape, marker_center, (SPHERE_RADIUS,) * 3)] += intensity
    info = {
        "kind": kind,
        "label_class": label_class,
        "local_origin": local_origin,
        "local_shape": local_shape,
        "contrast": contrast,
        "marker": marker,
        "marker_center": marker_center,
    }
    return image, label, info


def object_class_accuracy(logits, label, ignore_index: int = 255) -> float:
    """Fraction of ground-truth object voxels whose predicted class is correct (chance level 0.5).

    0.0 therefore means "the object was not detected at all": every object voxel
    was called something else, the same as for a prediction of pure background.
    """
    import torch

    with torch.no_grad():
        prediction = logits.detach().float().argmax(dim=1)
        foreground = (label > 0) & (label != ignore_index)
        if foreground.sum() == 0:
            return float("nan")
        return float((prediction == label)[foreground].float().mean())


class SyntheticContextDataset:
    """Pre-generated volumes of the toy task, for :class:`NestedContextCropDataset`."""

    def __init__(
        self,
        num_samples: int,
        volume_shape: Sequence[int] = (64, 64, 64),
        local_shape: Sequence[int] = (32, 32, 32),
        kind: str = "context_needed",
        self_sufficient_fraction: float = 0.0,
        marker: str = "slab",
        seed: int = 0,
    ):
        """``self_sufficient_fraction`` mixes in ROIs whose object contrast reveals the class.

        ``marker``: ``"slab"`` (a cue next to the ROI, learned in a small budget) or
        ``"sphere"`` (a small cue anywhere in the volume, much harder).
        """
        rng = np.random.default_rng(seed)
        self.volumes, self.labels, self.infos = [], [], []
        for _ in range(int(num_samples)):
            sample_kind = kind
            if 0.0 < self_sufficient_fraction < 1.0:
                sample_kind = "self_sufficient" if rng.random() < self_sufficient_fraction else "context_needed"
            elif self_sufficient_fraction >= 1.0:
                sample_kind = "self_sufficient"
            image, label, info = make_context_dependent_volume(rng, volume_shape, local_shape, sample_kind, marker=marker)
            self.volumes.append(image)
            self.labels.append(label)
            self.infos.append(info)
        self.volume_shape = tuple(int(s) for s in volume_shape)
        self.local_shape = tuple(int(s) for s in local_shape)


class SyntheticNestedBatcher:
    """Nested batches whose local ROI is the ROI the object was generated in.

    With ``jitter`` the ROI origin is shifted by a few voxels (the object stays
    inside); the context crop is nested around it by :class:`NestedContextSampler`.
    """

    def __init__(
        self,
        dataset: SyntheticContextDataset,
        context_shapes: Sequence[Sequence[int]],
        spacing: Sequence[float] = (1.0, 1.0, 1.0),
        jitter: int = 2,
        seed: int = 0,
    ):
        from models.asc_unet.nested_context_sampler import NestedContextSampler

        self.dataset = dataset
        self.sampler = NestedContextSampler(dataset.local_shape, context_shapes, spacing)
        self.jitter = int(jitter)
        self.rng = np.random.default_rng(seed)

    def sample(self, index: int, rng: np.random.Generator, jitter: int | None = None) -> dict:
        data = self.dataset
        origin = list(data.infos[index]["local_origin"])
        shift = self.jitter if jitter is None else int(jitter)
        if shift:
            origin = [o + int(rng.integers(-shift, shift + 1)) for o in origin]
            origin = [min(max(o, 0), v - l) for o, v, l in zip(origin, data.volume_shape, data.local_shape)]
        return self.sampler.sample(data.volumes[index], data.labels[index], case_id=f"case{index}", rng=rng, local_origin=origin)

    def batch(self, indices, jitter: int | None = None) -> dict:
        from models.asc_unet.nested_context_sampler import nested_context_collate_fn

        rng = np.random.default_rng([int(indices[0]), int(self.rng.integers(2**31))])
        return nested_context_collate_fn([self.sample(int(i), rng, jitter) for i in indices])


__all__ = [
    "MARKERS",
    "SAMPLE_KINDS",
    "SyntheticContextDataset",
    "SyntheticNestedBatcher",
    "make_context_dependent_volume",
    "object_class_accuracy",
]
