import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBlock3D


class UNet3DDecoder(nn.Module):
    """Decoder path of standard 3D U-Net for final spine segmentation."""

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 32,
        num_classes: int = 1,
        dropout: float = 0.3,
    ):
        super().__init__()

        c1 = base_channels * 4
        c2 = base_channels * 2
        c3 = base_channels

        self.enc1 = ConvBlock3D(in_channels, c1, dropout=dropout)
        self.pool1 = nn.MaxPool3d(2)

        self.enc2 = ConvBlock3D(c1, c2, dropout=dropout)
        self.pool2 = nn.MaxPool3d(2)

        self.bottleneck = ConvBlock3D(c2, c3, dropout=dropout)

        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(c2 + c2, c2, dropout=dropout)

        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(c1 + c1, c1, dropout=dropout)

        self.up0 = nn.ConvTranspose3d(c1, c3, kernel_size=2, stride=2)
        self.dec0 = ConvBlock3D(c3 + in_channels, c3, dropout=dropout)

        self.head = nn.Conv3d(c3, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]
        skip = x

        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        b = self.bottleneck(p2)

        d2 = self.up2(b)
        d2 = self._match_spatial(d2, e2)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self._match_spatial(d1, e1)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        d0 = self.up0(d1)
        d0 = self._match_spatial(d0, skip)
        d0 = self.dec0(torch.cat([d0, skip], dim=1))

        out = self.head(d0)
        return self._match_spatial(out, input_size)

    @staticmethod
    def _match_spatial(x: torch.Tensor, reference) -> torch.Tensor:
        if isinstance(reference, torch.Tensor):
            target_size = reference.shape[2:]
        else:
            target_size = tuple(reference)

        if x.shape[2:] == target_size:
            return x
        return F.interpolate(x, size=target_size, mode="trilinear", align_corners=False)
