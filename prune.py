"""
Apply multi-stage network pruning to a trained 3D MFA model.

Usage:
  python prune.py --checkpoint checkpoints/best_model.pth --config config.yaml
"""

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.verse_dataset import VerSeDataset
from models import MFA3D
from models.pruning import DistillationLoss, count_parameters, prune_pipeline
from utils.losses import DiceBCELoss
from utils.metrics import dice_coefficient


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="Prune a trained 3D MFA model")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--train-dir", type=str, default=None)
    parser.add_argument("--output", type=str, default="checkpoints/pruned_model.pth")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def build_model(config: dict, device: torch.device) -> MFA3D:
    model_cfg = config["model"]
    return MFA3D(
        in_channels=model_cfg["in_channels"],
        num_classes=model_cfg["num_classes"],
        encoder_out_channels=model_cfg["encoder_out_channels"],
        decoder_base_channels=model_cfg["decoder_base_channels"],
        dropout=model_cfg["dropout"],
    ).to(device)


def main():
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config["data"]
    train_cfg = config["training"]
    prune_cfg = config.get("pruning", {})

    device = torch.device(
        args.device or train_cfg["device"] if torch.cuda.is_available() else "cpu"
    )

    teacher = build_model(config, device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    teacher.load_state_dict(checkpoint["model_state_dict"])
    teacher.eval()

    train_dir = args.train_dir or data_cfg["train_dir"]
    dataset = VerSeDataset(
        train_dir,
        depth=data_cfg["depth"],
        image_size=data_cfg["image_size"],
        hu_clamp=tuple(data_cfg["hu_clamp"]),
        normalize_range=tuple(data_cfg["normalize_range"]),
        target_spacing=tuple(data_cfg.get("target_spacing", [1.0, 1.0, 1.0])),
        augment=False,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    task_loss = DiceBCELoss()
    distill_loss = DistillationLoss(
        task_loss,
        lambda_distill=prune_cfg.get("lambda_distill", 0.5),
    )

    def fine_tune_fn(model, epochs=5, lr_scale=0.1):
        optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg["learning_rate"] * lr_scale)
        model.train()
        for _ in range(epochs):
            for batch in loader:
                images = batch["image"].to(device)
                masks = batch["mask"].to(device)
                optimizer.zero_grad()
                student_logits = model(images)
                teacher_logits = teacher(images)
                loss = distill_loss(student_logits, teacher_logits, masks)
                loss.backward()
                optimizer.step()

    student, stats = prune_pipeline(
        teacher,
        train_fn=fine_tune_fn,
        layer_prune_ratio=prune_cfg.get("layer_prune_ratio", 0.2),
        iterative_steps=prune_cfg.get("iterative_steps", 2),
        iterative_ratio=prune_cfg.get("iterative_ratio", 0.1),
        dynamic_prune_ratio=prune_cfg.get("dynamic_prune_ratio", 0.1),
        distill_epochs=prune_cfg.get("distill_epochs", 10),
    )

    distill_epochs = prune_cfg.get("distill_epochs", 10)
    optimizer = torch.optim.Adam(student.parameters(), lr=train_cfg["learning_rate"] * 0.1)
    student.train()
    for epoch in tqdm(range(distill_epochs), desc="Knowledge distillation"):
        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            optimizer.zero_grad()
            student_logits = student(images)
            with torch.no_grad():
                teacher_logits = teacher(images)
            loss = distill_loss(student_logits, teacher_logits, masks)
            loss.backward()
            optimizer.step()

    student.eval()
    dice_scores = []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            logits = student(images)
            dice_scores.append(dice_coefficient(logits, masks))

    stats["post_distill_dice"] = sum(dice_scores) / max(len(dice_scores), 1)
    stats["teacher_params"] = count_parameters(teacher)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": student.state_dict(),
            "pruning_stats": stats,
            "config": config,
            "teacher_checkpoint": args.checkpoint,
        },
        output_path,
    )

    print("\nPruning complete")
    print(json.dumps(stats, indent=2))
    print(f"Saved pruned model to {output_path}")


if __name__ == "__main__":
    main()
