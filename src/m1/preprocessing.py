"""From-scratch image preprocessing primitives and pipeline for Milestone 1.

Milestone 1 Owner: Hussein Khaled Hussein (2201055)

All spatial filters, histogram computation, contrast enhancement, intensity
normalisation, and image resizing are implemented purely with NumPy so every
step is transparent and free of OpenCV/scikit-image shortcuts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image


# %% [Block 0] Internal Helpers, Image I/O, and Colour Conversions
# ---------------------------------------------------------------------------
def _to_float32(image: np.ndarray) -> np.ndarray:
    """Convert an image array to float32 without modifying its numeric scale."""
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (H, W) or 3D (H, W, C) image, got shape {arr.shape}.")
    return arr.astype(np.float32, copy=False)


def _to_uint8_clipped(image: np.ndarray) -> np.ndarray:
    """Clip an array to [0, 255] and convert to uint8."""
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _apply_channelwise(
    image: np.ndarray,
    fn_2d: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Apply a 2D single-channel operation independently to 2D or 3D images."""
    if image.ndim == 2:
        return fn_2d(image)
    channels = [fn_2d(image[:, :, c]) for c in range(image.shape[2])]
    return np.stack(channels, axis=2)


def _pad_edge_2d(channel: np.ndarray, pad_h: int, pad_w: int) -> np.ndarray:
    """Pad a 2D channel by replicating edge pixels to avoid dark border artifacts."""
    return np.pad(channel, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Load an image from disk as an RGB uint8 NumPy array of shape (H, W, 3)."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB (H, W, 3) image to grayscale (H, W) using BT.601 weights.

    Preserves the numeric scale of the input (e.g., [0, 255] or [0, 1]).
    If a 2D array is passed, returns a float32 copy unchanged.
    """
    arr = _to_float32(image)
    if arr.ndim == 2:
        return arr.copy()
    if arr.shape[2] != 3:
        raise ValueError(f"Expected 3 RGB channels for grayscale conversion, got {arr.shape[2]}.")
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return np.tensordot(arr, weights, axes=([2], [0])).astype(np.float32)


def to_hsv(image: np.ndarray) -> np.ndarray:
    """Convert an RGB uint8 (or [0, 255] float) image to HSV uint8 via PIL.

    Allowed by project specification (library conversion to HSV).
    Channels returned are H, S, V each scaled to uint8 [0, 255].
    """
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {arr.shape}.")
    rgb_u8 = arr if arr.dtype == np.uint8 else _to_uint8_clipped(arr)
    return np.asarray(Image.fromarray(rgb_u8, mode="RGB").convert("HSV"), dtype=np.uint8)


# %% [Block 1] Resizing from Scratch (Bilinear & Nearest-Neighbour)
# ---------------------------------------------------------------------------
def resize_image(
    image: np.ndarray,
    target_size: tuple[int, int] | int,
    method: str = "bilinear",
) -> np.ndarray:
    """Resize a 2D or 3D image from scratch using pure NumPy interpolation.

    Args:
        image: Input array of shape (H, W) or (H, W, C).
        target_size: Either integer S for (S, S) or (target_h, target_w).
        method: 'bilinear' (default, smooth) or 'nearest'.

    Returns:
        Resized float32 array with shape (target_h, target_w[, C]).
    """
    arr = _to_float32(image)
    if isinstance(target_size, int):
        target_h, target_w = target_size, target_size
    else:
        target_h, target_w = target_size

    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target_size must be positive, got {(target_h, target_w)}.")

    src_h, src_w = arr.shape[:2]
    if src_h == target_h and src_w == target_w:
        return arr.copy()

    # Map output pixel centers to continuous source pixel coordinates
    y_coords = (np.arange(target_h, dtype=np.float32) + 0.5) * (src_h / target_h) - 0.5
    x_coords = (np.arange(target_w, dtype=np.float32) + 0.5) * (src_w / target_w) - 0.5
    y_coords = np.clip(y_coords, 0.0, float(src_h - 1))
    x_coords = np.clip(x_coords, 0.0, float(src_w - 1))

    if method == "nearest":
        y_idx = np.rint(y_coords).astype(np.intp)
        x_idx = np.rint(x_coords).astype(np.intp)
        return arr[y_idx[:, None], x_idx[None, :]].astype(np.float32, copy=False)

    if method != "bilinear":
        raise ValueError(f"Unknown resize method '{method}'. Use 'bilinear' or 'nearest'.")

    y0 = np.floor(y_coords).astype(np.intp)
    x0 = np.floor(x_coords).astype(np.intp)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)

    wy = (y_coords - y0)[:, None]
    wx = (x_coords - x0)[None, :]
    if arr.ndim == 3:
        wy = wy[:, :, None]
        wx = wx[:, :, None]

    top_left = arr[y0[:, None], x0[None, :]]
    top_right = arr[y0[:, None], x1[None, :]]
    bot_left = arr[y1[:, None], x0[None, :]]
    bot_right = arr[y1[:, None], x1[None, :]]

    top = top_left * (1.0 - wx) + top_right * wx
    bottom = bot_left * (1.0 - wx) + bot_right * wx
    return (top * (1.0 - wy) + bottom * wy).astype(np.float32)


# %% [Block 2] Spatial Filtering from Scratch (Mean, Gaussian, Median)
# ---------------------------------------------------------------------------
def _validate_odd_kernel_size(kernel_size: int) -> None:
    """Ensure filter kernel size is a positive odd integer."""
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}.")


def convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Perform 2D spatial convolution on a 2D or 3D image using pure NumPy.

    Flips the kernel in both axes (true convolution) and applies edge padding
    so output spatial dimensions match the input image.
    """
    arr = _to_float32(image)
    k = np.asarray(kernel, dtype=np.float32)
    if k.ndim != 2 or k.shape[0] % 2 == 0 or k.shape[1] % 2 == 0:
        raise ValueError(f"Expected 2D kernel with odd dimensions, got shape {k.shape}.")

    kh, kw = k.shape
    pad_h, pad_w = kh // 2, kw // 2
    # Flip kernel along both axes for mathematical 2D convolution
    k_flipped = k[::-1, ::-1]

    def _convolve_channel(channel: np.ndarray) -> np.ndarray:
        padded = _pad_edge_2d(channel, pad_h, pad_w)
        windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
        return np.einsum("ijhw,hw->ij", windows, k_flipped, optimize=True).astype(np.float32)

    return _apply_channelwise(arr, _convolve_channel)


def mean_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Apply a box (mean) smoothing filter of size kernel_size x kernel_size."""
    _validate_odd_kernel_size(kernel_size)
    kernel = np.full((kernel_size, kernel_size), 1.0 / (kernel_size * kernel_size), dtype=np.float32)
    return convolve2d(image, kernel)


def gaussian_kernel(kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Build a normalized 2D Gaussian kernel G(x, y) = exp(-(x^2 + y^2) / (2 * sigma^2))."""
    _validate_odd_kernel_size(kernel_size)
    if sigma <= 0.0:
        raise ValueError(f"sigma must be positive, got {sigma}.")

    radius = kernel_size // 2
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    return kernel.astype(np.float32)


def gaussian_filter(image: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Apply a 2D Gaussian smoothing filter from scratch."""
    kernel = gaussian_kernel(kernel_size=kernel_size, sigma=sigma)
    return convolve2d(image, kernel)


def median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Apply a non-linear median filter from scratch to suppress impulse noise."""
    _validate_odd_kernel_size(kernel_size)
    arr = _to_float32(image)
    pad = kernel_size // 2

    def _median_channel(channel: np.ndarray) -> np.ndarray:
        padded = _pad_edge_2d(channel, pad, pad)
        windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel_size, kernel_size))
        return np.median(windows, axis=(-2, -1)).astype(np.float32)

    return _apply_channelwise(arr, _median_channel)


# %% [Block 3] Custom Histogram, Contrast Stretching, and Histogram Equalisation
# ---------------------------------------------------------------------------
def compute_histogram(
    values: np.ndarray,
    num_bins: int = 256,
    value_range: tuple[float, float] = (0.0, 255.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a frequency histogram from scratch without np.histogram or cv2.calcHist.

    Args:
        values: Input array of any shape (flattened internally).
        num_bins: Number of equal-width bins.
        value_range: (vmin, vmax) inclusive intensity bounds.

    Returns:
        counts: 1D integer array of shape (num_bins,).
        bin_edges: 1D float32 array of shape (num_bins + 1,).
    """
    if num_bins <= 0:
        raise ValueError(f"num_bins must be positive, got {num_bins}.")
    vmin, vmax = float(value_range[0]), float(value_range[1])
    if vmax <= vmin:
        raise ValueError(f"Invalid value_range {value_range}; vmax must exceed vmin.")

    flat = np.asarray(values, dtype=np.float64).ravel()
    bin_edges = np.linspace(vmin, vmax, num_bins + 1, dtype=np.float32)

    # Map values linearly to bin indices [0, num_bins - 1]; floor(i * 256 / 255) == i for i in 0..254
    scaled = (flat - vmin) / (vmax - vmin) * num_bins
    bin_indices = np.clip(np.floor(scaled).astype(np.int64), 0, num_bins - 1)
    counts = np.bincount(bin_indices, minlength=num_bins).astype(np.int64)
    return counts, bin_edges


def _percentile_from_histogram(
    counts: np.ndarray,
    bin_edges: np.ndarray,
    percentile: float,
) -> float:
    """Estimate an intensity percentile from our custom histogram CDF."""
    cdf = np.cumsum(counts)
    total = int(cdf[-1])
    if total == 0:
        return float(bin_edges[0])
    target_rank = (percentile / 100.0) * total
    bin_idx = int(np.searchsorted(cdf, target_rank, side="left"))
    bin_idx = min(bin_idx, len(counts) - 1)
    return float(bin_edges[bin_idx])


def contrast_stretch(
    image: np.ndarray,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
) -> np.ndarray:
    """Linearly stretch pixel intensities between percentile bounds from our histogram.

    Expects pixel values in [0, 255] and returns float32 in [0, 255].
    """
    if not 0.0 <= low_percentile < high_percentile <= 100.0:
        raise ValueError(
            f"Percentiles must satisfy 0 <= low < high <= 100, got ({low_percentile}, {high_percentile})."
        )
    arr = np.clip(_to_float32(image), 0.0, 255.0)

    def _stretch_channel(channel: np.ndarray) -> np.ndarray:
        counts, edges = compute_histogram(channel, num_bins=256, value_range=(0.0, 255.0))
        p_low = _percentile_from_histogram(counts, edges, low_percentile)
        p_high = _percentile_from_histogram(counts, edges, high_percentile)
        if p_high <= p_low:
            return channel.copy()
        stretched = (channel - p_low) / (p_high - p_low) * 255.0
        return np.clip(stretched, 0.0, 255.0).astype(np.float32)

    return _apply_channelwise(arr, _stretch_channel)


def _equalize_channel_2d(channel: np.ndarray) -> np.ndarray:
    """Equalize a single 2D [0, 255] channel using our custom histogram and CDF."""
    counts, _ = compute_histogram(channel, num_bins=256, value_range=(0.0, 255.0))
    cdf = np.cumsum(counts)
    non_zero = cdf[cdf > 0]
    if non_zero.size == 0 or int(cdf[-1]) == int(non_zero[0]):
        return np.clip(channel, 0.0, 255.0).astype(np.float32)

    cdf_min = int(non_zero[0])
    denom = int(cdf[-1]) - cdf_min
    lut = np.rint((cdf - cdf_min) / denom * 255.0).clip(0, 255).astype(np.float32)

    pixel_idx = np.clip(np.rint(channel).astype(np.int64), 0, 255)
    return lut[pixel_idx]


def histogram_equalization(image: np.ndarray, preserve_color: bool = True) -> np.ndarray:
    """Apply histogram equalisation using our custom histogram and CDF mapping.

    Args:
        image: 2D grayscale or 3D RGB array in [0, 255].
        preserve_color: When True on RGB images, equalizes only the V (brightness)
            channel in HSV space and converts back to RGB so fur colours stay natural.
            When False, equalizes R, G, and B channels independently.

    Returns:
        Equalized float32 image in [0, 255].
    """
    arr = np.clip(_to_float32(image), 0.0, 255.0)
    if arr.ndim == 2:
        return _equalize_channel_2d(arr)

    if not preserve_color:
        return _apply_channelwise(arr, _equalize_channel_2d)

    hsv = to_hsv(_to_uint8_clipped(arr)).copy()
    v_eq = _equalize_channel_2d(hsv[:, :, 2].astype(np.float32))
    hsv[:, :, 2] = _to_uint8_clipped(v_eq)
    rgb_back = np.asarray(Image.fromarray(hsv, mode="HSV").convert("RGB"), dtype=np.float32)
    return rgb_back


# %% [Block 4] Per-Image Intensity Normalisation
# ---------------------------------------------------------------------------
def normalize_image(
    image: np.ndarray,
    method: str = "zscore",
    per_channel: bool = False,
    eps: float = 1e-8,
) -> np.ndarray:
    """Normalize intensity values per image without dataset-wide statistics.

    Args:
        image: Input 2D or 3D array.
        method:
            - 'zscore': zero mean and unit standard deviation per image (or channel).
            - 'minmax': linearly rescale to [0.0, 1.0].
            - 'unit': divide by 255.0 (maps [0, 255] to [0.0, 1.0]).
            - 'none': return float32 copy unchanged.
        per_channel: Compute mean/std or min/max per channel instead of globally.
        eps: Numerical guard against division by zero on constant images.
    """
    arr = _to_float32(image)
    key = method.lower()

    if key == "none":
        return arr.copy()
    if key == "unit":
        return (arr / 255.0).astype(np.float32)

    axis = (0, 1) if (per_channel and arr.ndim == 3) else None

    if key == "minmax":
        vmin = arr.min(axis=axis, keepdims=True)
        vmax = arr.max(axis=axis, keepdims=True)
        span = vmax - vmin
        safe_span = np.where(span > eps, span, 1.0)
        normalized = np.where(span > eps, (arr - vmin) / safe_span, 0.0)
        return normalized.astype(np.float32)

    if key == "zscore":
        mean = arr.mean(axis=axis, keepdims=True)
        std = arr.std(axis=axis, keepdims=True)
        safe_std = np.where(std > eps, std, 1.0)
        normalized = np.where(std > eps, (arr - mean) / safe_std, 0.0)
        return normalized.astype(np.float32)

    raise ValueError(
        f"Unknown normalisation method '{method}'. Expected 'zscore', 'minmax', 'unit', or 'none'."
    )


# %% [Block 5] Configurable Preprocessing Pipeline
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration defining one preprocessing ablation setting."""

    name: str = "baseline_128"
    size: int = 128
    filter_type: str = "none"         # 'none' | 'mean' | 'gaussian' | 'median'
    filter_kernel_size: int = 3
    gaussian_sigma: float = 1.0
    contrast_method: str = "none"     # 'none' | 'stretch' | 'hist_eq'
    norm_method: str = "none"         # 'none' | 'unit' | 'minmax' | 'zscore'
    preserve_color: bool = True


def preprocess_image(image: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    """Run the full from-scratch preprocessing pipeline on one RGB or grayscale image."""
    out = resize_image(image, target_size=config.size, method="bilinear")

    filter_key = config.filter_type.lower()
    if filter_key == "mean":
        out = mean_filter(out, kernel_size=config.filter_kernel_size)
    elif filter_key == "gaussian":
        out = gaussian_filter(
            out,
            kernel_size=config.filter_kernel_size,
            sigma=config.gaussian_sigma,
        )
    elif filter_key == "median":
        out = median_filter(out, kernel_size=config.filter_kernel_size)
    elif filter_key != "none":
        raise ValueError(f"Unknown filter_type '{config.filter_type}'.")

    contrast_key = config.contrast_method.lower()
    if contrast_key == "stretch":
        out = contrast_stretch(out)
    elif contrast_key == "hist_eq":
        out = histogram_equalization(out, preserve_color=config.preserve_color)
    elif contrast_key != "none":
        raise ValueError(f"Unknown contrast_method '{config.contrast_method}'.")

    return normalize_image(out, method=config.norm_method)


def get_ablation_configs() -> list[PreprocessingConfig]:
    """Return one-change-at-a-time preprocessing configs matching Table 1.1."""
    return [
        PreprocessingConfig(name="baseline_128", size=128),
        PreprocessingConfig(name="filter_mean_3x3", size=128, filter_type="mean", filter_kernel_size=3),
        PreprocessingConfig(
            name="filter_gaussian_5x5",
            size=128,
            filter_type="gaussian",
            filter_kernel_size=5,
            gaussian_sigma=1.0,
        ),
        PreprocessingConfig(name="filter_median_3x3", size=128, filter_type="median", filter_kernel_size=3),
        PreprocessingConfig(name="contrast_stretch", size=128, contrast_method="stretch"),
        PreprocessingConfig(name="contrast_hist_eq", size=128, contrast_method="hist_eq"),
        PreprocessingConfig(name="norm_minmax", size=128, norm_method="minmax"),
        PreprocessingConfig(name="norm_zscore", size=128, norm_method="zscore"),
        PreprocessingConfig(name="size_96", size=96),
        PreprocessingConfig(name="size_64", size=64),
    ]
