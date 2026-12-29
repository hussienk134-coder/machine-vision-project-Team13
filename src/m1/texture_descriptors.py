"""From-scratch Family B (Texture) descriptors for Milestone 1.

Milestone 1 Owner: Yassin Hussein Mustafa (2200843)

Extracts:
    1. Uniform Local Binary Patterns (LBP) histograms — both global and over a spatial grid.
    2. Gray-Level Co-occurrence Matrix (GLCM) statistics (contrast, homogeneity, energy,
       correlation, entropy) across configurable distances and angles.

All computations are implemented purely with NumPy (no skimage/cv2 descriptor shortcuts).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from src.m1.preprocessing import to_grayscale

DEFAULT_LBP_RADIUS: float = 1.0
DEFAULT_LBP_NEIGHBORS: int = 8
DEFAULT_LBP_GRID: tuple[int, int] = (4, 4)

DEFAULT_GLCM_LEVELS: int = 32
DEFAULT_GLCM_DISTANCES: tuple[int, ...] = (1, 2)
DEFAULT_GLCM_ANGLES: tuple[int, ...] = (0, 45, 90, 135)
GLCM_PROPERTY_NAMES: tuple[str, ...] = (
    "contrast",
    "homogeneity",
    "energy",
    "correlation",
    "entropy",
)

_ANGLE_OFFSETS: dict[int, tuple[int, int]] = {
    0: (0, 1),
    45: (-1, 1),
    90: (-1, 0),
    135: (-1, -1),
}


# %% [Block 1] Grayscale Preparation and Safe Quantisation
# ---------------------------------------------------------------------------
def _prepare_grayscale(image: np.ndarray) -> np.ndarray:
    """Validate an image and return a finite 2D float32 grayscale array."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        gray = arr.astype(np.float32, copy=False)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        gray = to_grayscale(arr)
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (H, W, 3) image, got shape {arr.shape}.")

    if not np.isfinite(gray).all():
        raise ValueError("Input image contains NaN or Inf values.")
    return gray


def _quantize_grayscale(gray: np.ndarray, levels: int = DEFAULT_GLCM_LEVELS) -> np.ndarray:
    """Quantize a 2D grayscale image into integer levels [0, levels - 1] for GLCM."""
    if levels < 2:
        raise ValueError(f"GLCM levels must be >= 2, got {levels}.")

    vmin = float(gray.min())
    vmax = float(gray.max())

    if vmin >= -1e-5 and vmax <= 1.0 + 1e-5:
        normed = np.clip(gray, 0.0, 1.0)
    elif vmin >= -1e-5 and vmax <= 255.0 + 1e-3:
        normed = np.clip(gray, 0.0, 255.0) / 255.0
    else:
        span = vmax - vmin
        normed = (gray - vmin) / span if span > 1e-8 else np.zeros_like(gray)

    return np.clip(np.floor(normed * levels).astype(np.int32), 0, levels - 1)


# %% [Block 2] Uniform Local Binary Patterns (LBP) from Scratch
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _build_uniform_lbp_lut(neighbors: int = DEFAULT_LBP_NEIGHBORS) -> np.ndarray:
    """Build a lookup table mapping raw circular LBP codes to uniform bin indices.

    A pattern is uniform if it has <= 2 bitwise 0/1 circular transitions.
    For 8 neighbours: 58 uniform codes -> bins 0..57, all 198 non-uniform -> bin 58 (59 bins total).
    """
    if neighbors <= 0 or neighbors > 16:
        raise ValueError(f"neighbors must be in 1..16, got {neighbors}.")

    num_codes = 1 << neighbors
    lut = np.empty(num_codes, dtype=np.int32)
    non_uniform_bin = neighbors * (neighbors - 1) + 2

    next_uniform_idx = 0
    for code in range(num_codes):
        transitions = 0
        for p in range(neighbors):
            bit_cur = (code >> p) & 1
            bit_nxt = (code >> ((p + 1) % neighbors)) & 1
            if bit_cur != bit_nxt:
                transitions += 1
        if transitions <= 2:
            lut[code] = next_uniform_idx
            next_uniform_idx += 1
        else:
            lut[code] = non_uniform_bin

    return lut


def compute_lbp_map(
    image: np.ndarray,
    radius: float = DEFAULT_LBP_RADIUS,
    neighbors: int = DEFAULT_LBP_NEIGHBORS,
) -> np.ndarray:
    """Compute the 2D uniform LBP code map (values in 0..num_bins-1) from scratch.

    Uses bilinear interpolation on edge-padded grayscale intensities for circular sampling.
    """
    if radius <= 0.0:
        raise ValueError(f"radius must be positive, got {radius}.")

    gray = _prepare_grayscale(image)
    height, width = gray.shape
    pad = int(np.ceil(radius)) + 1
    padded = np.pad(gray, ((pad, pad), (pad, pad)), mode="edge")

    base_y = np.arange(height, dtype=np.float32)[:, None] + pad
    base_x = np.arange(width, dtype=np.float32)[None, :] + pad

    codes = np.zeros((height, width), dtype=np.int32)
    for p in range(neighbors):
        theta = 2.0 * np.pi * p / neighbors
        dy = -float(radius * np.sin(theta))
        dx = float(radius * np.cos(theta))

        sy = base_y + dy
        sx = base_x + dx

        y0 = np.floor(sy).astype(np.intp)
        x0 = np.floor(sx).astype(np.intp)
        y1 = y0 + 1
        x1 = x0 + 1

        wy = sy - y0
        wx = sx - x0

        top = padded[y0, x0] * (1.0 - wx) + padded[y0, x1] * wx
        bottom = padded[y1, x0] * (1.0 - wx) + padded[y1, x1] * wx
        neighbor_vals = top * (1.0 - wy) + bottom * wy

        # Tolerance -1e-6 prevents float32 interpolation rounding noise on flat regions
        bit = (neighbor_vals >= gray - 1e-6).astype(np.int32)
        codes |= bit << p

    lut = _build_uniform_lbp_lut(neighbors)
    return lut[codes]


def _normalized_lbp_histogram(region: np.ndarray, num_bins: int) -> np.ndarray:
    """Compute an L1-normalised histogram over a 2D LBP code region."""
    counts = np.bincount(region.ravel(), minlength=num_bins).astype(np.float32)
    total = float(counts.sum())
    if total > 0.0:
        counts /= total
    return counts


def extract_lbp_features(
    image: np.ndarray,
    radius: float = DEFAULT_LBP_RADIUS,
    neighbors: int = DEFAULT_LBP_NEIGHBORS,
    grid_shape: tuple[int, int] = DEFAULT_LBP_GRID,
) -> np.ndarray:
    """Extract global + spatial-grid L1-normalised Uniform LBP histograms.

    Default settings (radius=1, neighbors=8, grid=(4, 4)):
        59 (global) + 16 * 59 (4x4 grid) = 1,003 features.
    """
    grid_rows, grid_cols = grid_shape
    if grid_rows <= 0 or grid_cols <= 0:
        raise ValueError(f"grid_shape must have positive dimensions, got {grid_shape}.")

    lbp_map = compute_lbp_map(image, radius=radius, neighbors=neighbors)
    num_bins = neighbors * (neighbors - 1) + 3

    histograms: list[np.ndarray] = [_normalized_lbp_histogram(lbp_map, num_bins)]
    for row_band in np.array_split(lbp_map, grid_rows, axis=0):
        for cell in np.array_split(row_band, grid_cols, axis=1):
            histograms.append(_normalized_lbp_histogram(cell, num_bins))

    features = np.concatenate(histograms).astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        raise RuntimeError("LBP feature extraction produced NaN or Inf values.")
    return features


# %% [Block 3] Gray-Level Co-occurrence Matrix (GLCM) & Haralick Statistics
# ---------------------------------------------------------------------------
def compute_glcm(
    quantized: np.ndarray,
    distance: int,
    angle_deg: int,
    levels: int = DEFAULT_GLCM_LEVELS,
) -> np.ndarray:
    """Compute a symmetric, probability-normalised GLCM for one (distance, angle) pair."""
    if distance <= 0:
        raise ValueError(f"distance must be positive, got {distance}.")
    if angle_deg not in _ANGLE_OFFSETS:
        raise ValueError(f"Unsupported angle {angle_deg}. Expected one of {tuple(_ANGLE_OFFSETS)}.")

    height, width = quantized.shape
    unit_dy, unit_dx = _ANGLE_OFFSETS[angle_deg]
    dy = unit_dy * distance
    dx = unit_dx * distance

    if abs(dy) >= height or abs(dx) >= width:
        raise ValueError(
            f"GLCM distance {distance} exceeds image dimensions {(height, width)}."
        )

    src_r = slice(max(0, -dy), height - max(0, dy))
    dst_r = slice(max(0, dy), height - max(0, -dy))
    src_c = slice(max(0, -dx), width - max(0, dx))
    dst_c = slice(max(0, dx), width - max(0, -dx))

    src_vals = quantized[src_r, src_c].ravel()
    dst_vals = quantized[dst_r, dst_c].ravel()

    pair_idx = src_vals * levels + dst_vals
    co_matrix = np.bincount(pair_idx, minlength=levels * levels).reshape(levels, levels)
    sym_matrix = (co_matrix + co_matrix.T).astype(np.float64)

    total = float(sym_matrix.sum())
    if total > 0.0:
        sym_matrix /= total
    return sym_matrix


def compute_glcm_properties(glcm: np.ndarray) -> np.ndarray:
    """Compute [contrast, homogeneity, energy, correlation, entropy] from a normalised GLCM."""
    levels = glcm.shape[0]
    p = np.asarray(glcm, dtype=np.float64)
    idx_i, idx_j = np.meshgrid(
        np.arange(levels, dtype=np.float64),
        np.arange(levels, dtype=np.float64),
        indexing="ij",
    )

    diff_sq = (idx_i - idx_j) ** 2
    contrast = float(np.sum(diff_sq * p))
    homogeneity = float(np.sum(p / (1.0 + diff_sq)))
    energy = float(np.sqrt(np.sum(p ** 2)))

    mu_i = float(np.sum(idx_i * p))
    mu_j = float(np.sum(idx_j * p))
    sigma_i = float(np.sqrt(np.sum(((idx_i - mu_i) ** 2) * p)))
    sigma_j = float(np.sqrt(np.sum(((idx_j - mu_j) ** 2) * p)))

    if sigma_i * sigma_j <= 1e-12:
        correlation = 1.0
    else:
        correlation = float(np.sum((idx_i - mu_i) * (idx_j - mu_j) * p) / (sigma_i * sigma_j))

    non_zero = p[p > 0.0]
    entropy = float(-np.sum(non_zero * np.log2(non_zero)))

    return np.array([contrast, homogeneity, energy, correlation, entropy], dtype=np.float32)


def extract_glcm_features(
    image: np.ndarray,
    distances: tuple[int, ...] = DEFAULT_GLCM_DISTANCES,
    angles: tuple[int, ...] = DEFAULT_GLCM_ANGLES,
    levels: int = DEFAULT_GLCM_LEVELS,
) -> np.ndarray:
    """Extract concatenated GLCM statistics across all (distance, angle) pairs.

    Default settings (distances=(1, 2), angles=(0, 45, 90, 135), 5 properties):
        2 * 4 * 5 = 40 features.
    """
    gray = _prepare_grayscale(image)
    quantized = _quantize_grayscale(gray, levels=levels)

    props: list[np.ndarray] = []
    for dist in distances:
        for angle in angles:
            glcm = compute_glcm(quantized, distance=dist, angle_deg=angle, levels=levels)
            props.append(compute_glcm_properties(glcm))

    features = np.concatenate(props).astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        raise RuntimeError("GLCM feature extraction produced NaN or Inf values.")
    return features


# %% [Block 4] Full Family B Feature Vector & Metadata Specs
# ---------------------------------------------------------------------------
def extract_texture_features(
    image: np.ndarray,
    lbp_radius: float = DEFAULT_LBP_RADIUS,
    lbp_neighbors: int = DEFAULT_LBP_NEIGHBORS,
    lbp_grid: tuple[int, int] = DEFAULT_LBP_GRID,
    glcm_distances: tuple[int, ...] = DEFAULT_GLCM_DISTANCES,
    glcm_angles: tuple[int, ...] = DEFAULT_GLCM_ANGLES,
    glcm_levels: int = DEFAULT_GLCM_LEVELS,
) -> np.ndarray:
    """Extract combined Family B texture descriptor (Uniform LBP + GLCM).

    Default dimension: 1,003 (LBP) + 40 (GLCM) = 1,043 float32 features.
    """
    lbp_feats = extract_lbp_features(
        image,
        radius=lbp_radius,
        neighbors=lbp_neighbors,
        grid_shape=lbp_grid,
    )
    glcm_feats = extract_glcm_features(
        image,
        distances=glcm_distances,
        angles=glcm_angles,
        levels=glcm_levels,
    )
    return np.concatenate([lbp_feats, glcm_feats]).astype(np.float32, copy=False)


def get_lbp_feature_specs(
    radius: float = DEFAULT_LBP_RADIUS,
    neighbors: int = DEFAULT_LBP_NEIGHBORS,
    grid_shape: tuple[int, int] = DEFAULT_LBP_GRID,
) -> list[dict[str, str]]:
    """Return ordered metadata entries for Uniform LBP columns."""
    num_bins = neighbors * (neighbors - 1) + 3
    specs: list[dict[str, str]] = [
        {
            "name": f"lbp_global_bin_{b}",
            "how_computed": (
                f"Global L1-normalised Uniform LBP bin {b}/{num_bins} "
                f"(R={radius}, P={neighbors})"
            ),
        }
        for b in range(num_bins)
    ]

    grid_rows, grid_cols = grid_shape
    for r in range(grid_rows):
        for c in range(grid_cols):
            for b in range(num_bins):
                specs.append(
                    {
                        "name": f"lbp_grid_{r}_{c}_bin_{b}",
                        "how_computed": (
                            f"Grid ({r},{c}) of {grid_rows}x{grid_cols} L1-normalised "
                            f"Uniform LBP bin {b}/{num_bins} (R={radius}, P={neighbors})"
                        ),
                    }
                )
    return specs


def get_glcm_feature_specs(
    distances: tuple[int, ...] = DEFAULT_GLCM_DISTANCES,
    angles: tuple[int, ...] = DEFAULT_GLCM_ANGLES,
    levels: int = DEFAULT_GLCM_LEVELS,
) -> list[dict[str, str]]:
    """Return ordered metadata entries for GLCM statistic columns."""
    specs: list[dict[str, str]] = []
    for dist in distances:
        for angle in angles:
            for prop in GLCM_PROPERTY_NAMES:
                specs.append(
                    {
                        "name": f"glcm_d{dist}_a{angle}_{prop}",
                        "how_computed": (
                            f"GLCM {prop} at distance={dist}, angle={angle} deg, levels={levels}"
                        ),
                    }
                )
    return specs


def get_texture_feature_specs(
    lbp_radius: float = DEFAULT_LBP_RADIUS,
    lbp_neighbors: int = DEFAULT_LBP_NEIGHBORS,
    lbp_grid: tuple[int, int] = DEFAULT_LBP_GRID,
    glcm_distances: tuple[int, ...] = DEFAULT_GLCM_DISTANCES,
    glcm_angles: tuple[int, ...] = DEFAULT_GLCM_ANGLES,
    glcm_levels: int = DEFAULT_GLCM_LEVELS,
) -> list[dict[str, str]]:
    """Return combined metadata entries for all Family B texture columns."""
    return get_lbp_feature_specs(
        radius=lbp_radius,
        neighbors=lbp_neighbors,
        grid_shape=lbp_grid,
    ) + get_glcm_feature_specs(
        distances=glcm_distances,
        angles=glcm_angles,
        levels=glcm_levels,
    )
