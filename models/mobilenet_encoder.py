import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_large

from .blocks import ASPPModule, FeaturePyramidPooling, ReverseCBAM


class MobileNetV3Encoder(nn.Module):
    """
    Modified MobileNetV3 encoder for 3D MFA.

    Uses the torchvision MobileNetV3-Large backbone for lightweight 2D
    feature extraction, then applies Reverse CBAM, ASPP, and FPP modules
    for multi-scale attention-based enhancement.
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 96):
        super().__init__()
        self.out_channels = out_channels

        backbone = mobilenet_v3_large(weights=None)
        # Use layers 0-10: output 80 channels at 1/16 spatial resolution.
        self.backbone = nn.Sequential(*list(backbone.features.children())[:11])

        if in_channels != 3:
            stem = self.backbone[0][0]
            self.backbone[0][0] = nn.Conv2d(
                in_channels,
                stem.out_channels,
                kernel_size=stem.kernel_size,
                stride=stem.stride,
                padding=stem.padding,
                bias=False,
            )

        backbone_channels = 80
        self.project = nn.Sequential(
            nn.Conv2d(backbone_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Hardswish(inplace=True),
        )

        self.rcbam = ReverseCBAM(out_channels)
        self.aspp = ASPPModule(out_channels, out_channels)
        self.fpp = FeaturePyramidPooling(out_channels, out_channels)

        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Hardswish(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.project(x)
        x = self.rcbam(x)
        x = self.aspp(x)
        x = self.fpp(x)
        return self.refine(x)
