import argparse

import torch
import yaml
from tqdm import tqdm

from data.verse_dataset import VerSeDataset
from models import MFA3D
from utils.metrics import assd, dice_coefficient, iou_score, mssd, precision_recall


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate 3D MFA on a test set")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    test_dir = args.test_dir or data_cfg.get("test_dir", data_cfg["val_dir"])
    device = torch.device(
        args.device or train_cfg["device"] if torch.cuda.is_available() else "cpu"
    )

    dataset = VerSeDataset(
        test_dir,
        depth=data_cfg["depth"],
        image_size=data_cfg["image_size"],
        hu_clamp=tuple(data_cfg["hu_clamp"]),
        normalize_range=tuple(data_cfg["normalize_range"]),
        target_spacing=tuple(data_cfg.get("target_spacing", [1.0, 1.0, 1.0])),
        augment=False,
    )

    model = MFA3D(
        in_channels=model_cfg["in_channels"],
        num_classes=model_cfg["num_classes"],
        encoder_out_channels=model_cfg["encoder_out_channels"],
        decoder_base_channels=model_cfg["decoder_base_channels"],
        dropout=model_cfg["dropout"],
    ).to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dice_scores = []
    iou_scores = []
    precisions = []
    recalls = []
    assd_scores = []
    mssd_scores = []

    with torch.no_grad():
        for sample in tqdm(dataset, desc="Evaluating"):
            image = sample["image"].unsqueeze(0).to(device)
            mask = sample["mask"].unsqueeze(0).to(device)

            logits = model(image)

            dice_scores.append(dice_coefficient(logits, mask))
            iou_scores.append(iou_score(logits, mask))
            precision, recall = precision_recall(logits, mask)
            precisions.append(precision)
            recalls.append(recall)
            assd_scores.append(assd(logits, mask))
            mssd_scores.append(mssd(logits, mask))

    n = max(len(dice_scores), 1)
    print("\nEvaluation Results")
    print("-" * 40)
    print(f"Dice (DCS): {sum(dice_scores) / n:.4f}")
    print(f"IoU:        {sum(iou_scores) / n:.4f}")
    print(f"Precision:  {sum(precisions) / n:.4f}")
    print(f"Recall:     {sum(recalls) / n:.4f}")
    print(f"ASSD:       {sum(assd_scores) / n:.4f}")
    print(f"MSSD:       {sum(mssd_scores) / n:.4f}")


if __name__ == "__main__":
    main()
