import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from data.verse_dataset import create_dataloaders
from models import MFA3D
from utils.losses import DiceBCELoss
from utils.metrics import dice_coefficient, iou_score, precision_recall


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="Train 3D MFA for spine segmentation")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--train-dir", type=str, default=None)
    parser.add_argument("--val-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    return parser.parse_args()


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    dice_scores = []
    iou_scores = []
    precisions = []
    recalls = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            logits = model(images)
            loss = criterion(logits, masks)
            total_loss += loss.item()

            dice_scores.append(dice_coefficient(logits, masks))
            iou_scores.append(iou_score(logits, masks))
            precision, recall = precision_recall(logits, masks)
            precisions.append(precision)
            recalls.append(recall)

    n = max(len(loader), 1)
    return {
        "loss": total_loss / n,
        "dice": sum(dice_scores) / max(len(dice_scores), 1),
        "iou": sum(iou_scores) / max(len(iou_scores), 1),
        "precision": sum(precisions) / max(len(precisions), 1),
        "recall": sum(recalls) / max(len(recalls), 1),
    }


def train():
    args = parse_args()
    config = load_config(args.config)

    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    aug_cfg = config["augmentation"]

    train_dir = args.train_dir or data_cfg["train_dir"]
    val_dir = args.val_dir or data_cfg.get("val_dir")
    epochs = args.epochs or train_cfg["epochs"]
    batch_size = args.batch_size or train_cfg["batch_size"]
    lr = args.lr or train_cfg["learning_rate"]
    device_name = args.device or train_cfg["device"]
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")

    save_dir = Path(train_cfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = create_dataloaders(
        train_dir=train_dir,
        val_dir=val_dir,
        batch_size=batch_size,
        num_workers=train_cfg["num_workers"],
        depth=data_cfg["depth"],
        image_size=data_cfg["image_size"],
        hu_clamp=tuple(data_cfg["hu_clamp"]),
        normalize_range=tuple(data_cfg["normalize_range"]),
        target_spacing=tuple(data_cfg.get("target_spacing", [1.0, 1.0, 1.0])),
        augment=aug_cfg["enabled"],
    )

    model = MFA3D(
        in_channels=model_cfg["in_channels"],
        num_classes=model_cfg["num_classes"],
        encoder_out_channels=model_cfg["encoder_out_channels"],
        decoder_base_channels=model_cfg["decoder_base_channels"],
        dropout=model_cfg["dropout"],
    ).to(device)

    criterion = DiceBCELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=train_cfg.get("weight_decay", 0.0),
    )

    scheduler = None
    sched_cfg = train_cfg.get("scheduler", {})
    if sched_cfg.get("enabled", False):
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            patience=sched_cfg.get("patience", 10),
            factor=sched_cfg.get("factor", 0.5),
            min_lr=sched_cfg.get("min_lr", 1e-5),
        )

    start_epoch = 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resumed from epoch {checkpoint['epoch']}")

    writer = SummaryWriter(log_dir=train_cfg["log_dir"])

    best_dice = 0.0
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

        for batch in progress:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / max(len(train_loader), 1)
        writer.add_scalar("train/loss", avg_loss, epoch)

        if val_loader is not None:
            metrics = validate(model, val_loader, criterion, device)
            writer.add_scalar("val/loss", metrics["loss"], epoch)
            writer.add_scalar("val/dice", metrics["dice"], epoch)
            writer.add_scalar("val/iou", metrics["iou"], epoch)
            writer.add_scalar("val/precision", metrics["precision"], epoch)
            writer.add_scalar("val/recall", metrics["recall"], epoch)

            if scheduler is not None:
                scheduler.step(metrics["loss"])

            print(
                f"Epoch {epoch}: train_loss={avg_loss:.4f} | "
                f"val_dice={metrics['dice']:.4f} | "
                f"val_iou={metrics['iou']:.4f} | "
                f"val_precision={metrics['precision']:.4f} | "
                f"val_recall={metrics['recall']:.4f}"
            )

            if metrics["dice"] > best_dice:
                best_dice = metrics["dice"]
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_dice": best_dice,
                        "config": config,
                    },
                    save_dir / "best_model.pth",
                )
        else:
            print(f"Epoch {epoch}: train_loss={avg_loss:.4f}")

        if epoch % train_cfg.get("save_every", 25) == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                },
                save_dir / f"checkpoint_epoch_{epoch}.pth",
            )

    writer.close()
    print(f"Training complete. Checkpoints saved to {save_dir}")


if __name__ == "__main__":
    train()
