"""
Split raw VerSe NIfTI data into train/val/test folders (80/10/10 by default).

Expected raw layout (example):
  raw/
    sub-verse001/
      sub-verse001_ct.nii.gz
      sub-verse001_seg.nii.gz
"""

import argparse
import random
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare VerSe dataset splits")
    parser.add_argument("--raw-dir", type=str, required=True, help="Directory with raw VerSe cases")
    parser.add_argument("--output-dir", type=str, default="data", help="Output root directory")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def find_case_pairs(raw_dir: Path) -> list[tuple[Path, Path]]:
    ct_files = sorted(raw_dir.rglob("*_ct.nii*"))
    pairs = []
    for ct in ct_files:
        seg = ct.with_name(ct.name.replace("_ct", "_seg"))
        if seg.exists():
            pairs.append((ct, seg))
    return pairs


def main():
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)

    pairs = find_case_pairs(raw_dir)
    if not pairs:
        raise FileNotFoundError(f"No CT/seg pairs found under {raw_dir}")

    random.seed(args.seed)
    random.shuffle(pairs)

    n = len(pairs)
    n_train = int(n * args.train_ratio)
    n_val = int(n * args.val_ratio)

    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train : n_train + n_val],
        "test": pairs[n_train + n_val :],
    }

    for split_name, split_pairs in splits.items():
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        for ct_path, seg_path in split_pairs:
            case_name = ct_path.parent.name if ct_path.parent != raw_dir else ct_path.stem
            case_dir = split_dir / case_name
            case_dir.mkdir(parents=True, exist_ok=True)

            shutil.copy2(ct_path, case_dir / ct_path.name)
            shutil.copy2(seg_path, case_dir / seg_path.name)

        print(f"{split_name}: {len(split_pairs)} cases -> {split_dir}")

    print(f"Prepared {n} cases in {output_dir}")


if __name__ == "__main__":
    main()
