import torch
import torch.nn as nn


class DiceBCELoss(nn.Module):
    """Combined Dice and binary cross-entropy loss for segmentation."""

    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5, eps: float = 1e-8):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.eps = eps
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        targets = targets.float()

        intersection = (probs * targets).sum(dim=(2, 3, 4))
        union = probs.sum(dim=(2, 3, 4)) + targets.sum(dim=(2, 3, 4))
        dice = 1.0 - ((2.0 * intersection + self.eps) / (union + self.eps)).mean()

        bce = self.bce(logits, targets)
        return self.dice_weight * dice + self.bce_weight * bce
