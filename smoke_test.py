"""Quick sanity check for model, loss, and metrics."""

import torch

from models import MFA3D
from models.pruning import count_parameters
from utils.losses import DiceBCELoss
from utils.metrics import dice_coefficient, iou_score, precision_recall


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MFA3D().to(device)
    criterion = DiceBCELoss()

    x = torch.randn(1, 1, 8, 64, 64, device=device)
    y = torch.randint(0, 2, (1, 1, 8, 64, 64), device=device).float()

    logits = model(x)
    loss = criterion(logits, y)

    dice = dice_coefficient(logits, y)
    iou = iou_score(logits, y)
    precision, recall = precision_recall(logits, y)

    print(f"Device: {device}")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"Output shape: {tuple(logits.shape)}")
    print(f"Loss: {loss.item():.4f}")
    print(f"Dice: {dice:.4f} | IoU: {iou:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f}")
    print("Smoke test passed.")


if __name__ == "__main__":
    main()
