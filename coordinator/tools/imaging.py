from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
import yaml
from scipy.ndimage import zoom

from models import MFA3D
from utils.metrics import assd, dice_coefficient, iou_score, mssd, precision_recall
from utils.preprocessing import preprocess_ct_volume, preprocess_mask

from .base import ImagingTool, ToolResult


def _load_config(config: dict[str, Any] | str) -> dict[str, Any]:
    if isinstance(config, str):
        with open(config, "r", encoding="utf-8") as handle:
            return yaml.safe_load(handle)
    return config


def _resolve_device(config: dict[str, Any], device: str | None = None) -> torch.device:
    train_cfg = config.get("training", {})
    requested = device or train_cfg.get("device", "cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _load_model(config: dict[str, Any], checkpoint: str, device: torch.device) -> MFA3D:
    model_cfg = config["model"]
    model = MFA3D(
        in_channels=model_cfg["in_channels"],
        num_classes=model_cfg["num_classes"],
        encoder_out_channels=model_cfg["encoder_out_channels"],
        decoder_base_channels=model_cfg["decoder_base_channels"],
        dropout=model_cfg["dropout"],
    ).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


class PrepareDatasetTool(ImagingTool):
    name = "prepare_dataset"
    description = (
        "Split raw VerSe CT/segmentation pairs into train, validation, and test folders."
    )
    parameters = {
        "type": "object",
        "properties": {
            "raw_dir": {"type": "string", "description": "Directory with raw VerSe cases"},
            "output_dir": {"type": "string", "description": "Output root directory"},
            "train_ratio": {"type": "number", "description": "Training split ratio"},
            "val_ratio": {"type": "number", "description": "Validation split ratio"},
            "seed": {"type": "integer", "description": "Random seed for shuffling"},
        },
        "required": ["raw_dir"],
    }

    def run(self, config: dict[str, Any], **kwargs: Any) -> ToolResult:
        raw_dir = Path(kwargs["raw_dir"])
        output_dir = Path(kwargs.get("output_dir", config["data"].get("train_dir", "data").rsplit("/", 1)[0] or "data"))
        train_ratio = float(kwargs.get("train_ratio", config["data"].get("train_split", 0.8)))
        val_ratio = float(kwargs.get("val_ratio", 0.1))
        seed = int(kwargs.get("seed", 42))

        ct_files = sorted(raw_dir.rglob("*_ct.nii*"))
        pairs: list[tuple[Path, Path]] = []
        for ct in ct_files:
            seg = ct.with_name(ct.name.replace("_ct", "_seg"))
            if seg.exists():
                pairs.append((ct, seg))

        if not pairs:
            return ToolResult(
                success=False,
                error=f"No CT/segmentation pairs found under {raw_dir}",
            )

        random.seed(seed)
        random.shuffle(pairs)

        n = len(pairs)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        splits = {
            "train": pairs[:n_train],
            "val": pairs[n_train : n_train + n_val],
            "test": pairs[n_train + n_val :],
        }

        split_counts: dict[str, int] = {}
        for split_name, split_pairs in splits.items():
            split_dir = output_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            for ct_path, seg_path in split_pairs:
                case_name = ct_path.parent.name if ct_path.parent != raw_dir else ct_path.stem
                case_dir = split_dir / case_name
                case_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ct_path, case_dir / ct_path.name)
                shutil.copy2(seg_path, case_dir / seg_path.name)
            split_counts[split_name] = len(split_pairs)

        return ToolResult(
            success=True,
            message=f"Prepared {n} cases in {output_dir}",
            output={
                "output_dir": str(output_dir),
                "train_dir": str(output_dir / "train"),
                "val_dir": str(output_dir / "val"),
                "test_dir": str(output_dir / "test"),
                "counts": split_counts,
            },
        )


class PreprocessCTTool(ImagingTool):
    name = "preprocess_ct"
    description = "Preprocess a CT NIfTI volume (resample, smooth, clamp HU, resize, normalize)."
    parameters = {
        "type": "object",
        "properties": {
            "input": {"type": "string", "description": "Path to input CT NIfTI"},
            "output": {"type": "string", "description": "Path to save preprocessed NIfTI"},
        },
        "required": ["input", "output"],
    }

    def run(self, config: dict[str, Any], **kwargs: Any) -> ToolResult:
        config = _load_config(config)
        data_cfg = config["data"]
        input_path = Path(kwargs["input"])
        output_path = Path(kwargs["output"])

        nii = nib.load(str(input_path))
        volume = preprocess_ct_volume(
            np.asarray(nii.dataobj, dtype=np.float32),
            target_shape=(data_cfg["depth"], data_cfg["image_size"], data_cfg["image_size"]),
            hu_clamp=tuple(data_cfg["hu_clamp"]),
            normalize_range=tuple(data_cfg["normalize_range"]),
            affine=nii.affine,
            target_spacing=tuple(data_cfg.get("target_spacing", [1.0, 1.0, 1.0])),
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(volume.astype(np.float32), nii.affine), str(output_path))

        return ToolResult(
            success=True,
            message=f"Preprocessed CT saved to {output_path}",
            output={
                "input": str(input_path),
                "output": str(output_path),
                "shape": list(volume.shape),
            },
        )


class SegmentSpineTool(ImagingTool):
    name = "segment_spine"
    description = "Run 3D MFA spine segmentation on a CT NIfTI volume and save a binary mask."
    parameters = {
        "type": "object",
        "properties": {
            "input": {"type": "string", "description": "Path to input CT NIfTI"},
            "output": {"type": "string", "description": "Path to save predicted mask NIfTI"},
            "checkpoint": {"type": "string", "description": "Path to trained model checkpoint"},
            "threshold": {"type": "number", "description": "Sigmoid threshold for binarization"},
            "device": {"type": "string", "description": "Compute device (cuda or cpu)"},
        },
        "required": ["input", "output", "checkpoint"],
    }

    def run(self, config: dict[str, Any], **kwargs: Any) -> ToolResult:
        config = _load_config(config)
        data_cfg = config["data"]
        input_path = Path(kwargs["input"])
        output_path = Path(kwargs["output"])
        checkpoint = kwargs["checkpoint"]
        threshold = float(kwargs.get("threshold", 0.5))
        device = _resolve_device(config, kwargs.get("device"))

        nii = nib.load(str(input_path))
        original_shape = np.asarray(nii.dataobj).shape
        affine = nii.affine

        volume = preprocess_ct_volume(
            np.asarray(nii.dataobj, dtype=np.float32),
            target_shape=(data_cfg["depth"], data_cfg["image_size"], data_cfg["image_size"]),
            hu_clamp=tuple(data_cfg["hu_clamp"]),
            normalize_range=tuple(data_cfg["normalize_range"]),
            affine=affine,
            target_spacing=tuple(data_cfg.get("target_spacing", [1.0, 1.0, 1.0])),
        )

        model = _load_model(config, checkpoint, device)
        tensor = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            pred = (torch.sigmoid(logits) > threshold).float().cpu().numpy()[0, 0]

        zoom_factors = [original / predicted for original, predicted in zip(original_shape, pred.shape)]
        pred_resized = zoom(pred, zoom_factors, order=0)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(pred_resized.astype(np.uint8), affine), str(output_path))

        return ToolResult(
            success=True,
            message=f"Segmentation saved to {output_path}",
            output={
                "input": str(input_path),
                "output": str(output_path),
                "checkpoint": checkpoint,
                "original_shape": list(original_shape),
            },
        )


class EvaluateModelTool(ImagingTool):
    name = "evaluate_model"
    description = (
        "Evaluate a trained 3D MFA model on a test directory and report segmentation metrics."
    )
    parameters = {
        "type": "object",
        "properties": {
            "checkpoint": {"type": "string", "description": "Path to trained model checkpoint"},
            "test_dir": {"type": "string", "description": "Directory with test CT/seg pairs"},
            "device": {"type": "string", "description": "Compute device (cuda or cpu)"},
        },
        "required": ["checkpoint"],
    }

    def run(self, config: dict[str, Any], **kwargs: Any) -> ToolResult:
        from data.verse_dataset import VerSeDataset

        config = _load_config(config)
        data_cfg = config["data"]
        checkpoint = kwargs["checkpoint"]
        test_dir = kwargs.get("test_dir", data_cfg.get("test_dir", data_cfg["val_dir"]))
        device = _resolve_device(config, kwargs.get("device"))

        dataset = VerSeDataset(
            test_dir,
            depth=data_cfg["depth"],
            image_size=data_cfg["image_size"],
            hu_clamp=tuple(data_cfg["hu_clamp"]),
            normalize_range=tuple(data_cfg["normalize_range"]),
            target_spacing=tuple(data_cfg.get("target_spacing", [1.0, 1.0, 1.0])),
            augment=False,
        )

        model = _load_model(config, checkpoint, device)

        dice_scores: list[float] = []
        iou_scores: list[float] = []
        precisions: list[float] = []
        recalls: list[float] = []
        assd_scores: list[float] = []
        mssd_scores: list[float] = []

        with torch.no_grad():
            for sample in dataset:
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
        metrics = {
            "dice": sum(dice_scores) / n,
            "iou": sum(iou_scores) / n,
            "precision": sum(precisions) / n,
            "recall": sum(recalls) / n,
            "assd": sum(assd_scores) / n,
            "mssd": sum(mssd_scores) / n,
            "num_cases": len(dice_scores),
        }

        return ToolResult(
            success=True,
            message="Evaluation complete",
            output={"test_dir": test_dir, "checkpoint": checkpoint, "metrics": metrics},
        )


class TrainModelTool(ImagingTool):
    name = "train_model"
    description = "Train the 3D MFA spine segmentation model on prepared train/val data."
    parameters = {
        "type": "object",
        "properties": {
            "train_dir": {"type": "string", "description": "Training data directory"},
            "val_dir": {"type": "string", "description": "Validation data directory"},
            "epochs": {"type": "integer", "description": "Number of training epochs"},
            "batch_size": {"type": "integer", "description": "Batch size"},
            "learning_rate": {"type": "number", "description": "Adam learning rate"},
            "device": {"type": "string", "description": "Compute device (cuda or cpu)"},
            "resume": {"type": "string", "description": "Optional checkpoint to resume from"},
        },
        "required": [],
    }

    def run(self, config: dict[str, Any], **kwargs: Any) -> ToolResult:
        import subprocess
        import sys

        config = _load_config(config)
        data_cfg = config["data"]
        train_cfg = config["training"]

        cmd = [
            sys.executable,
            "train.py",
            "--config",
            kwargs.get("config_path", "config.yaml"),
            "--train-dir",
            kwargs.get("train_dir", data_cfg["train_dir"]),
        ]

        val_dir = kwargs.get("val_dir", data_cfg.get("val_dir"))
        if val_dir:
            cmd.extend(["--val-dir", val_dir])
        if kwargs.get("epochs"):
            cmd.extend(["--epochs", str(kwargs["epochs"])])
        elif train_cfg.get("epochs"):
            cmd.extend(["--epochs", str(train_cfg["epochs"])])
        if kwargs.get("batch_size"):
            cmd.extend(["--batch-size", str(kwargs["batch_size"])])
        if kwargs.get("learning_rate"):
            cmd.extend(["--lr", str(kwargs["learning_rate"])])
        if kwargs.get("device"):
            cmd.extend(["--device", kwargs["device"]])
        if kwargs.get("resume"):
            cmd.extend(["--resume", kwargs["resume"]])

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            return ToolResult(
                success=False,
                error=result.stderr or result.stdout or "Training failed",
            )

        save_dir = train_cfg.get("save_dir", "checkpoints")
        return ToolResult(
            success=True,
            message="Training complete",
            output={
                "train_dir": kwargs.get("train_dir", data_cfg["train_dir"]),
                "val_dir": val_dir,
                "checkpoint": str(Path(save_dir) / "best_model.pth"),
                "stdout": result.stdout[-2000:],
            },
        )


class PruneModelTool(ImagingTool):
    name = "prune_model"
    description = "Apply multi-stage network pruning to compress a trained 3D MFA model."
    parameters = {
        "type": "object",
        "properties": {
            "checkpoint": {"type": "string", "description": "Teacher model checkpoint"},
            "train_dir": {"type": "string", "description": "Training data for fine-tuning"},
            "output": {"type": "string", "description": "Output path for pruned checkpoint"},
            "device": {"type": "string", "description": "Compute device (cuda or cpu)"},
        },
        "required": ["checkpoint"],
    }

    def run(self, config: dict[str, Any], **kwargs: Any) -> ToolResult:
        import subprocess
        import sys

        config = _load_config(config)
        data_cfg = config["data"]
        checkpoint = kwargs["checkpoint"]
        output = kwargs.get("output", "checkpoints/pruned_model.pth")

        cmd = [
            sys.executable,
            "prune.py",
            "--config",
            kwargs.get("config_path", "config.yaml"),
            "--checkpoint",
            checkpoint,
            "--output",
            output,
            "--train-dir",
            kwargs.get("train_dir", data_cfg["train_dir"]),
        ]
        if kwargs.get("device"):
            cmd.extend(["--device", kwargs["device"]])

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            return ToolResult(
                success=False,
                error=result.stderr or result.stdout or "Pruning failed",
            )

        return ToolResult(
            success=True,
            message=f"Pruned model saved to {output}",
            output={"checkpoint": checkpoint, "output": output, "stdout": result.stdout[-2000:]},
        )
