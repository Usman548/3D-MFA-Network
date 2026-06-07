# 3D MFA

Official PyTorch implementation of **3D Multi-Feature Attention (MFA)** for automatic spine segmentation from computed tomography (CT) images.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

---

## Overview

Spine segmentation is challenging due to complex anatomy and imaging variability. **3D MFA** is a lightweight encoder–decoder model that combines:

- **MobileNetV3** — efficient 2D feature extraction from axial, coronal, and sagittal views
- **Reverse CBAM** — spatial-then-channel attention for feature enhancement
- **ASPP** — atrous spatial pyramid pooling for multi-scale context
- **FPP** — feature pyramid pooling across multiple resolutions
- **3D U-Net decoder** — volumetric spine mask prediction
- **Multi-stage pruning** — optional model compression for low-resource deployment

**Paper:** [3D MFA: An automated 3D Multi-Feature Attention based approach for spine segmentation using a multi-stage network pruning](https://doi.org/10.1016/j.compbiomed.2024.109526)  
*Computers in Biology and Medicine, 2025*

---

## Architecture

```
3D CT Volume
    ├── Axial slices    → MobileNetV3 + RCBAM + ASPP + FPP → features
    ├── Coronal slices  → MobileNetV3 + RCBAM + ASPP + FPP → features
    └── Sagittal slices → MobileNetV3 + RCBAM + ASPP + FPP → features
                              ↓
                    Concatenate → 3D Feature Map
                              ↓
                    3D U-Net Decoder
                              ↓
                    Segmented Spine Mask
```

---

## Requirements

- Python 3.10+
- PyTorch 2.0+
- CUDA-capable GPU (recommended for training)

```bash
pip install -r requirements.txt
```

---

## Installation

```bash
git clone https://github.com/<your-username>/3D-MFA.git
cd 3D-MFA
pip install -r requirements.txt
python smoke_test.py
```

---

## Dataset

This project uses the [**VerSe**](https://osf.io/t98fz/) benchmark (VerSe'19 and VerSe'20). Download the dataset and organize paired CT/segmentation files:

```
raw/
├── sub-verse001/
│   ├── sub-verse001_ct.nii.gz
│   └── sub-verse001_seg.nii.gz
└── ...
```

Split into train/val/test (default 80/10/10):

```bash
python prepare_data.py --raw-dir raw --output-dir data
```

---

## Project Structure

```
3D-MFA/
├── config.yaml
├── train.py
├── predict.py
├── evaluate.py
├── prune.py
├── prepare_data.py
├── smoke_test.py
├── requirements.txt
├── models/
│   ├── blocks.py            # RCBAM, FPP, ASPP, 3D blocks
│   ├── mobilenet_encoder.py # MobileNetV3 encoder
│   ├── unet3d_decoder.py    # 3D U-Net decoder
│   ├── mfa_model.py         # Full 3D MFA model
│   └── pruning.py           # Multi-stage pruning utilities
├── data/
│   └── verse_dataset.py
└── utils/
    ├── preprocessing.py
    ├── metrics.py
    └── losses.py
```

---

## Usage

### Training

```bash
python train.py --config config.yaml --train-dir data/train --val-dir data/val
```

Optional arguments:

```bash
python train.py \
  --config config.yaml \
  --train-dir data/train \
  --val-dir data/val \
  --epochs 100 \
  --batch-size 16 \
  --lr 0.001 \
  --device cuda
```

Resume from checkpoint:

```bash
python train.py --resume checkpoints/checkpoint_epoch_50.pth
```

### Inference

```bash
python predict.py \
  --checkpoint checkpoints/best_model.pth \
  --input path/to/ct.nii.gz \
  --output path/to/prediction.nii.gz
```

### Evaluation

```bash
python evaluate.py \
  --checkpoint checkpoints/best_model.pth \
  --test-dir data/test
```

Metrics: **Dice (DCS)**, **IoU**, **Precision**, **Recall**, **ASSD**, **MSSD**.

### Multi-stage Pruning

```bash
python prune.py \
  --checkpoint checkpoints/best_model.pth \
  --train-dir data/train \
  --output checkpoints/pruned_model.pth
```

---

## Configuration

Key hyperparameters from the paper (`config.yaml`):

| Parameter | Value | Description |
|-----------|-------|-------------|
| `image_size` | 224 | In-plane slice resolution |
| `depth` | 64 | Slices per volume |
| `hu_clamp` | [200, 1000] | Bone tissue HU clipping |
| `normalize_range` | [200, 1000] | Best normalization range |
| `target_spacing` | [1, 1, 1] | Isotropic 1 mm resampling |
| `learning_rate` | 0.001 | Adam optimizer |
| `epochs` | 100 | Training epochs |
| `batch_size` | 16 | Batch size |
| `dropout` | 0.3 | Dropout regularization |

Reduce `data.depth` or `data.image_size` if you run out of GPU memory.

---

## Results

Reported performance with data augmentation (from the paper):

| Dataset | DCS (%) | IoU (%) |
|---------|---------|---------|
| VerSe'20 | 96.52 | 95.84 |
| VerSe'19 | 94.64 | 93.69 |
| CTSpine1K | 95.27 | 95.04 |

Processing speed: ~1.5 s per volume.

---

## Preprocessing Pipeline

1. Resample to 1 mm isotropic voxel spacing
2. Gaussian smoothing
3. HU clamping to `[200, 1000]`
4. Resize to `224 × 224` in-plane, depth `64`
5. Normalize to `[0, 1]`
6. Data augmentation: flip, rotation, scaling, intensity shift, elastic deformation

---

## Citation

```bibtex
@article{saeed2025mfa,
  title   = {3D {MFA}: An automated 3D Multi-Feature Attention based approach for spine segmentation using a multi-stage network pruning},
  author  = {Saeed, Muhammad Usman and Bin, Wang and Sheng, Jinfang and Saleem, Salman},
  journal = {Computers in Biology and Medicine},
  volume  = {185},
  pages   = {109526},
  year    = {2025},
  publisher = {Elsevier},
  doi     = {10.1016/j.compbiomed.2024.109526}
}
```

---

## Authors

- Muhammad Usman Saeed — Central South University, China
- Wang Bin — Central South University, China *(Corresponding author)*
- Jinfang Sheng — Central South University, China
- Salman Saleem — King Khalid University, Saudi Arabia

---

## License

This project is provided for academic and research use. Please cite the paper if you use this code.
