import torch
import torch.nn as nn
import torch.nn.functional as F

from .mobilenet_encoder import MobileNetV3Encoder
from .unet3d_decoder import UNet3DDecoder


class MFA3D(nn.Module):
    """
    3D Multi-Feature Attention (MFA) model for spine segmentation.

    Three separate MobileNetV3 encoders extract enhanced features from
    axial, coronal, and sagittal 2D slices. Feature maps are concatenated
    into a 3D volume and decoded with a 3D U-Net decoder.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 1,
        encoder_out_channels: int = 96,
        decoder_base_channels: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.encoder_out_channels = encoder_out_channels

        self.axial_encoder = MobileNetV3Encoder(in_channels, encoder_out_channels)
        self.coronal_encoder = MobileNetV3Encoder(in_channels, encoder_out_channels)
        self.sagittal_encoder = MobileNetV3Encoder(in_channels, encoder_out_channels)

        fused_channels = encoder_out_channels * 3
        self.fusion = nn.Sequential(
            nn.Conv3d(fused_channels, fused_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(fused_channels),
            nn.ReLU(inplace=True),
        )

        self.decoder = UNet3DDecoder(
            in_channels=fused_channels,
            base_channels=decoder_base_channels,
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, D, H, W) CT volume
        Returns:
            logits: (B, num_classes, D, H, W)
        """
        axial = self._encode_view(x, view="axial", encoder=self.axial_encoder)
        coronal = self._encode_view(x, view="coronal", encoder=self.coronal_encoder)
        sagittal = self._encode_view(x, view="sagittal", encoder=self.sagittal_encoder)

        fused = torch.cat([axial, coronal, sagittal], dim=1)
        fused = self.fusion(fused)
        return self.decoder(fused)

    def _encode_view(
        self,
        volume: torch.Tensor,
        view: str,
        encoder: MobileNetV3Encoder,
    ) -> torch.Tensor:
        b, c, d, h, w = volume.shape

        if view == "axial":
            slices = volume.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
            features = encoder(slices)
            _, fc, fh, fw = features.shape
            features = features.view(b, d, fc, fh, fw).permute(0, 2, 1, 3, 4)
            target_size = (d, h, w)

        elif view == "coronal":
            slices = volume.permute(0, 3, 1, 2, 4).reshape(b * h, c, d, w)
            features = encoder(slices)
            _, fc, fd, fw = features.shape
            features = features.view(b, h, fc, fd, fw).permute(0, 2, 3, 1, 4)
            target_size = (d, h, w)

        elif view == "sagittal":
            slices = volume.permute(0, 4, 1, 2, 3).reshape(b * w, c, d, h)
            features = encoder(slices)
            _, fc, fd, fh = features.shape
            features = features.view(b, w, fc, fd, fh).permute(0, 2, 3, 4, 1)
            target_size = (d, h, w)
        else:
            raise ValueError(f"Unknown view: {view}")

        return F.interpolate(features, size=target_size, mode="trilinear", align_corners=False)
