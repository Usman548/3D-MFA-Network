import numpy as np
from scipy import ndimage


def clamp_hu(volume: np.ndarray, hu_range: tuple[float, float] = (200, 1000)) -> np.ndarray:
    return np.clip(volume, hu_range[0], hu_range[1])


def normalize_ct(
    volume: np.ndarray,
    norm_range: tuple[float, float] = (200, 1000),
) -> np.ndarray:
    """Rescale Hounsfield units to [0, 1] using the paper's best range."""
    low, high = norm_range
    volume = np.clip(volume, low, high)
    return (volume - low) / (high - low + 1e-8)


def smooth_volume(volume: np.ndarray, sigma: float = 0.5) -> np.ndarray:
    return ndimage.gaussian_filter(volume, sigma=sigma)


def resample_to_spacing(
    volume: np.ndarray,
    affine: np.ndarray | None,
    target_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    order: int = 1,
) -> np.ndarray:
    """Resample volume to isotropic 1 mm voxel spacing when affine is available."""
    if affine is None:
        return volume

    current_spacing = np.abs(np.diag(affine)[:3])
    current_spacing[current_spacing == 0] = 1.0
    zoom_factors = current_spacing / np.array(target_spacing)
    return ndimage.zoom(volume, zoom=zoom_factors, order=order)


def resize_volume(
    volume: np.ndarray,
    target_shape: tuple[int, int, int],
    order: int = 1,
) -> np.ndarray:
    zoom_factors = [t / s for t, s in zip(target_shape, volume.shape)]
    return ndimage.zoom(volume, zoom=zoom_factors, order=order)


def preprocess_ct_volume(
    volume: np.ndarray,
    target_shape: tuple[int, int, int] = (64, 224, 224),
    hu_clamp: tuple[float, float] = (200, 1000),
    normalize_range: tuple[float, float] = (200, 1000),
    smooth: bool = True,
    affine: np.ndarray | None = None,
    target_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    volume = volume.astype(np.float32)
    volume = resample_to_spacing(volume, affine, target_spacing=target_spacing)
    if smooth:
        volume = smooth_volume(volume)
    volume = clamp_hu(volume, hu_clamp)
    volume = resize_volume(volume, target_shape, order=1)
    volume = normalize_ct(volume, normalize_range)
    return volume.astype(np.float32)


def preprocess_mask(
    mask: np.ndarray,
    target_shape: tuple[int, int, int] = (64, 224, 224),
    affine: np.ndarray | None = None,
    target_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    mask = resample_to_spacing(mask.astype(np.float32), affine, target_spacing=target_spacing, order=0)
    mask = resize_volume(mask, target_shape, order=0)
    return (mask > 0).astype(np.float32)
