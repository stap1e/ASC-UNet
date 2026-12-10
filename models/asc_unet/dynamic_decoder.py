# -*- coding: utf-8 -*-
"""Dynamic-shape 3D U-Net decoder.

Same layout and parameter names as ``models.model.Decoder_wtcls`` plus the
``classifier`` of ``unet_3D_wtcls``.  The only change is that every upsampling
step resizes to the spatial size of its skip feature instead of relying on a
fixed ``scale_factor=2``, so inputs that were padded to a multiple of the total
stride are restored exactly.  The module returns raw logits.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.asc_unet.dynamic_encoder import NORM_TYPES, make_conv_block


class UnetUp3(nn.Module):
    """Upsample ``x`` to the size of ``skip``, concatenate and refine."""

    def __init__(self, in_size: int, out_size: int, norm_type: str = "instance", group_num_groups: int = 8):
        super().__init__()
        self.conv = make_conv_block(in_size + out_size, out_size, norm_type, group_num_groups)

    def forward(self, skip: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-3:], mode="trilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class DynamicShapeDecoder3D(nn.Module):
    """U-Net decoder for ``[f0, f1, f2, f3, f4]`` features of any spatial shape.

    ``forward`` returns ``[B, num_classes, D, H, W]`` raw logits (never a
    softmax).  Deep supervision heads are only created when requested.
    """

    def __init__(
        self,
        num_classes: int,
        feature_channels: Sequence[int] = (16, 32, 64, 128, 256),
        norm_type: str = "instance",
        group_num_groups: int = 8,
        deep_supervision: bool = False,
    ):
        super().__init__()
        if norm_type not in NORM_TYPES:
            raise ValueError(f"unknown norm_type {norm_type!r}, expected one of {NORM_TYPES}")
        ft = tuple(int(c) for c in feature_channels)
        if len(ft) != 5:
            raise ValueError(f"expected 5 feature channels, got {ft}")
        self.num_classes = num_classes
        self.feature_channels = ft
        self.deep_supervision = deep_supervision
        self.up_concat4 = UnetUp3(ft[4], ft[3], norm_type, group_num_groups)
        self.up_concat3 = UnetUp3(ft[3], ft[2], norm_type, group_num_groups)
        self.up_concat2 = UnetUp3(ft[2], ft[1], norm_type, group_num_groups)
        self.up_concat1 = UnetUp3(ft[1], ft[0], norm_type, group_num_groups)
        self.classifier = nn.Conv3d(ft[0], num_classes, kernel_size=1)
        if deep_supervision:
            self.aux_cls_1 = nn.Conv3d(ft[1], num_classes, kernel_size=1)
            self.aux_cls_2 = nn.Conv3d(ft[2], num_classes, kernel_size=1)

    def forward(
        self,
        features: Sequence[torch.Tensor],
        return_decoder_features: bool = False,
        return_aux: bool | None = None,
    ):
        if len(features) != 5:
            raise ValueError(f"expected 5 encoder features, got {len(features)}")
        conv1, conv2, conv3, conv4, center = features
        up4 = self.up_concat4(conv4, center)
        up3 = self.up_concat3(conv3, up4)
        up2 = self.up_concat2(conv2, up3)
        up1 = self.up_concat1(conv1, up2)
        logits = self.classifier(up1)

        return_aux = self.deep_supervision if return_aux is None else return_aux
        if return_aux:
            size = logits.shape[-3:]
            aux = [
                F.interpolate(self.aux_cls_1(up2), size=size, mode="trilinear", align_corners=False),
                F.interpolate(self.aux_cls_2(up3), size=size, mode="trilinear", align_corners=False),
            ]
            if return_decoder_features:
                return logits, up1, aux
            return logits, aux
        if return_decoder_features:
            return logits, up1
        return logits


__all__ = ["DynamicShapeDecoder3D", "UnetUp3"]
