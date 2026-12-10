"""Model and loss construction for whole-tumor segmentation."""

from __future__ import annotations

import torch
from monai.losses import DiceLoss
from monai.networks.nets import UNet


def build_unet(in_channels: int) -> UNet:
    return UNet(
        spatial_dims=2,
        in_channels=in_channels,
        out_channels=1,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        norm="INSTANCE",
    )


class DiceBCELoss(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dice = DiceLoss(sigmoid=True, include_background=True)
        self.bce = torch.nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.dice(logits, target) + self.bce(logits, target)
