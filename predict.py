import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import yaml

from models import MFA3D
from utils.preprocessing import preprocess_ct_volume


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="Run 3D MFA inference on a CT volume")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--input", type=str, required=True, help="Path to input CT NIfTI file")
    parser.add_argument("--output", type=str, required=True, help="Path to save predicted mask NIfTI")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    device = torch.device(
        args.device or train_cfg["device"] if torch.cuda.is_available() else "cpu"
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

    nii = nib.load(args.input)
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

    tensor = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        pred = (torch.sigmoid(logits) > args.threshold).float().cpu().numpy()[0, 0]

    from scipy.ndimage import zoom

    zoom_factors = [o / p for o, p in zip(original_shape, pred.shape)]
    pred_resized = zoom(pred, zoom_factors, order=0)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(pred_resized.astype(np.uint8), affine), str(output_path))
    print(f"Saved prediction to {output_path}")


if __name__ == "__main__":
    main()
