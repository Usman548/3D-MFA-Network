import numpy as np
import torch
from scipy.ndimage import distance_transform_edt


def _to_numpy_binary(pred: torch.Tensor | np.ndarray, threshold: float = 0.5) -> np.ndarray:
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if pred.ndim == 5:
        pred = pred[0]
    if pred.ndim == 4:
        pred = pred[0]
    if pred.max() > 1.0 or pred.min() < 0.0:
        pred = 1.0 / (1.0 + np.exp(-pred))
    return (pred > threshold).astype(np.uint8)


def dice_coefficient(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-8,
) -> float:
    pred_bin = torch.sigmoid(pred) if pred.dtype.is_floating_point else pred.float()
    pred_bin = (pred_bin > threshold).float()
    target = target.float()

    intersection = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum()
    return float((2.0 * intersection + eps) / (union + eps))


def iou_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-8,
) -> float:
    pred_bin = (torch.sigmoid(pred) > threshold).float()
    target = target.float()

    intersection = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum() - intersection
    return float((intersection + eps) / (union + eps))


def precision_recall(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-8,
) -> tuple[float, float]:
    pred_bin = (torch.sigmoid(pred) > threshold).float()
    target = target.float()

    tp = (pred_bin * target).sum()
    fp = (pred_bin * (1 - target)).sum()
    fn = ((1 - pred_bin) * target).sum()

    precision = float((tp + eps) / (tp + fp + eps))
    recall = float((tp + eps) / (tp + fn + eps))
    return precision, recall


def ndimage_binary_erode(mask: np.ndarray) -> np.ndarray:
    from scipy.ndimage import binary_erosion

    return binary_erosion(mask, iterations=1)


def _surface_distances(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    if pred.sum() == 0 or target.sum() == 0:
        return np.array([np.inf])

    pred_border = pred ^ ndimage_binary_erode(pred)
    target_border = target ^ ndimage_binary_erode(target)

    if pred_border.sum() == 0 or target_border.sum() == 0:
        return np.array([np.inf])

    dt_target = distance_transform_edt(~target_border)
    dt_pred = distance_transform_edt(~pred_border)
    return np.concatenate([dt_target[pred_border > 0], dt_pred[target_border > 0]])


def assd(pred: torch.Tensor | np.ndarray, target: torch.Tensor | np.ndarray, threshold: float = 0.5) -> float:
    pred_bin = _to_numpy_binary(pred, threshold)
    target_bin = _to_numpy_binary(target, threshold)
    distances = _surface_distances(pred_bin, target_bin)
    if np.isinf(distances).all():
        return float("inf")
    return float(np.mean(distances[np.isfinite(distances)]))


def mssd(pred: torch.Tensor | np.ndarray, target: torch.Tensor | np.ndarray, threshold: float = 0.5) -> float:
    pred_bin = _to_numpy_binary(pred, threshold)
    target_bin = _to_numpy_binary(target, threshold)
    distances = _surface_distances(pred_bin, target_bin)
    if np.isinf(distances).all():
        return float("inf")
    return float(np.max(distances[np.isfinite(distances)]))
