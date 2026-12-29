"""From-scratch Family A (Colour) descriptors for Milestone 1.

Milestone 1 Owner: Hussein Khaled Hussein (2201055)

Extracts:
    1. Per-channel colour moments (mean, std, skewness, excess kurtosis) for RGB & HSV.
    2. L1-normalised histogram per RGB channel.
    3. L1-normalised Hue histogram from HSV space.

All moment and histogram computations reuse pure-NumPy implementations (no cv2/skimage/scipy).
"""

from __future__ import annotations

import numpy as np

from src.m1.preprocessing import compute_histogram, to_hsv

DEFAULT_RGB_BINS: int = 16
DEFAULT_HUE_BINS: int = 36
MOMENT_NAMES: tuple[str, ...] = ("mean", "std", "skewness", "kurtosis")


# %% [Block 1] Input Validation and Scale-Safe RGB / HSV Preparation
# ---------------------------------------------------------------------------
def _prepare_rgb_and_hsv(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate an RGB image and produce float32 moments array, [0, 255] RGB, and uint8 HSV.

    Handles uint8 [0, 255], normalized float [0, 1], float [0, 255], and z-scored inputs
    safely without clipping valid normalized features to zero during HSV conversion.
    """
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {arr.shape}.")

    rgb_float = arr.astype(np.float32, copy=False)
    if not np.isfinite(rgb_float).all():
        raise ValueError("Input image contains NaN or Inf values.")

    if arr.dtype == np.uint8:
        rgb_255 = rgb_float
    else:
        vmin = float(rgb_float.min())
        vmax = float(rgb_float.max())
        if vmin >= -1e-5 and vmax <= 1.0 + 1e-5:
            rgb_255 = np.clip(rgb_float, 0.0, 1.0) * 255.0
        elif vmin >= -1e-5 and vmax <= 255.0 + 1e-3:
            rgb_255 = np.clip(rgb_float, 0.0, 255.0)
        else:
            span = vmax - vmin
            if span > 1e-8:
                rgb_255 = (rgb_float - vmin) / span * 255.0
            else:
                rgb_255 = np.zeros_like(rgb_float, dtype=np.float32)

    rgb_u8 = np.clip(np.rint(rgb_255), 0, 255).astype(np.uint8)
    hsv_u8 = to_hsv(rgb_u8)
    return rgb_float, rgb_255.astype(np.float32, copy=False), hsv_u8


# %% [Block 2] Colour Moments (Mean, Std, Skewness, Excess Kurtosis)
# ---------------------------------------------------------------------------
def compute_channel_moments(channel: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Compute [mean, std, skewness, excess_kurtosis] for one 2D channel from scratch.

    Uses Fisher's excess kurtosis (mu_4 / sigma^4 - 3) so a Gaussian has kurtosis 0.
    Returns 0 for skewness and kurtosis when std <= eps (constant channel).
    """
    flat = np.asarray(channel, dtype=np.float64).ravel()
    if flat.size == 0:
        raise ValueError("Cannot compute moments on an empty channel.")

    mean = float(flat.mean())
    centered = flat - mean
    std = float(np.sqrt(np.mean(centered ** 2)))

    if std <= eps:
        return np.array([mean, 0.0, 0.0, 0.0], dtype=np.float32)

    standardized = centered / std
    skewness = float(np.mean(standardized ** 3))
    kurtosis = float(np.mean(standardized ** 4) - 3.0)
    return np.array([mean, std, skewness, kurtosis], dtype=np.float32)


def extract_color_moments(image: np.ndarray) -> np.ndarray:
    """Extract 24 colour moments: 4 statistics x (R, G, B, H, S, V)."""
    rgb_float, _, hsv_u8 = _prepare_rgb_and_hsv(image)
    hsv_float = hsv_u8.astype(np.float32)

    moments: list[np.ndarray] = []
    for ch in range(3):
        moments.append(compute_channel_moments(rgb_float[:, :, ch]))
    for ch in range(3):
        moments.append(compute_channel_moments(hsv_float[:, :, ch]))
    return np.concatenate(moments).astype(np.float32, copy=False)


# %% [Block 3] L1-Normalised RGB and Hue Histograms
# ---------------------------------------------------------------------------
def _l1_normalize_histogram(counts: np.ndarray) -> np.ndarray:
    """Convert raw bin counts into a probability distribution summing to 1.0."""
    hist = counts.astype(np.float32)
    total = float(hist.sum())
    if total > 0.0:
        hist /= total
    return hist


def extract_rgb_histograms(
    image: np.ndarray,
    num_bins: int = DEFAULT_RGB_BINS,
) -> np.ndarray:
    """Extract concatenated L1-normalised histograms for R, G, and B channels."""
    if num_bins <= 0:
        raise ValueError(f"num_bins must be positive, got {num_bins}.")

    _, rgb_255, _ = _prepare_rgb_and_hsv(image)
    hists: list[np.ndarray] = []
    for ch in range(3):
        counts, _ = compute_histogram(
            rgb_255[:, :, ch],
            num_bins=num_bins,
            value_range=(0.0, 255.0),
        )
        hists.append(_l1_normalize_histogram(counts))
    return np.concatenate(hists).astype(np.float32, copy=False)


def extract_hue_histogram(
    image: np.ndarray,
    num_bins: int = DEFAULT_HUE_BINS,
) -> np.ndarray:
    """Extract an L1-normalised Hue histogram from the HSV H-channel [0, 255]."""
    if num_bins <= 0:
        raise ValueError(f"num_bins must be positive, got {num_bins}.")

    _, _, hsv_u8 = _prepare_rgb_and_hsv(image)
    counts, _ = compute_histogram(
        hsv_u8[:, :, 0],
        num_bins=num_bins,
        value_range=(0.0, 255.0),
    )
    return _l1_normalize_histogram(counts)


# %% [Block 4] Full Family A Feature Vector & Metadata Specs
# ---------------------------------------------------------------------------
def extract_color_features(
    image: np.ndarray,
    rgb_bins: int = DEFAULT_RGB_BINS,
    hue_bins: int = DEFAULT_HUE_BINS,
) -> np.ndarray:
    """Extract the full Family A colour descriptor as a finite 1D float32 vector.

    Default dimension (rgb_bins=16, hue_bins=36):
        24 (RGB+HSV moments) + 48 (RGB histograms) + 36 (Hue histogram) = 108 features.
    """
    moments = extract_color_moments(image)
    rgb_hist = extract_rgb_histograms(image, num_bins=rgb_bins)
    hue_hist = extract_hue_histogram(image, num_bins=hue_bins)

    features = np.concatenate([moments, rgb_hist, hue_hist]).astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        raise RuntimeError("Color feature extraction produced NaN or Inf values.")
    return features


def get_color_feature_specs(
    rgb_bins: int = DEFAULT_RGB_BINS,
    hue_bins: int = DEFAULT_HUE_BINS,
) -> list[dict[str, str]]:
    """Return ordered per-column metadata entries for the Feature Dictionary JSON."""
    specs: list[dict[str, str]] = []
    for space, channels in (("RGB", ("R", "G", "B")), ("HSV", ("H", "S", "V"))):
        for ch_name in channels:
            for stat in MOMENT_NAMES:
                specs.append(
                    {
                        "name": f"color_{space.lower()}_{ch_name.lower()}_{stat}",
                        "how_computed": f"{stat} of {space} channel {ch_name}",
                    }
                )

    for ch_name in ("R", "G", "B"):
        for b in range(rgb_bins):
            specs.append(
                {
                    "name": f"color_rgb_{ch_name.lower()}_hist_bin_{b}",
                    "how_computed": (
                        f"L1-normalised RGB {ch_name}-channel histogram bin {b}/{rgb_bins}"
                    ),
                }
            )

    for b in range(hue_bins):
        specs.append(
            {
                "name": f"color_hue_hist_bin_{b}",
                "how_computed": f"L1-normalised HSV Hue histogram bin {b}/{hue_bins}",
            }
        )
    return specs
