"""From-scratch Family C (Gradients / Shape) descriptors for Milestone 1.

Milestone 1 Owner: Tarek Elsayed Mohamed Elsawy (2200651)

Implements Histogram of Oriented Gradients (HOG) purely with NumPy:
    1. Finite-difference image gradients (Gx, Gy), magnitude, and unsigned orientation [0, 180).
    2. Spatial cell orientation histograms with soft bilinear angle voting.
    3. Overlapping 2x2 block L2 normalisation (standard HOG).
    4. Spatially pooled, lower-dimensional Pooled HOG.

No ready-made descriptor shortcuts (e.g. skimage.feature.hog / cv2.HOGDescriptor) are used.
"""

from __future__ import annotations

import numpy as np

from src.m1.preprocessing import to_grayscale

DEFAULT_HOG_CELL_SIZE: tuple[int, int] = (16, 16)
DEFAULT_HOG_BLOCK_SIZE: tuple[int, int] = (2, 2)
DEFAULT_HOG_NBINS: int = 9
DEFAULT_POOLED_HOG_GRID: tuple[int, int] = (3, 3)


# %% [Block 1] Grayscale Preparation and Image Gradients (Gx, Gy, Mag, Angle)
# ---------------------------------------------------------------------------
def _to_finite_grayscale(image: np.ndarray) -> np.ndarray:
    """Validate and convert a 2D or 3D RGB image to finite float32 grayscale."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        gray = arr.astype(np.float32, copy=False)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        gray = to_grayscale(arr)
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (H, W, 3) image, got shape {arr.shape}.")

    if gray.shape[0] < 2 or gray.shape[1] < 2:
        raise ValueError(f"Image must be at least 2x2 for gradients, got shape {gray.shape}.")
    if not np.isfinite(gray).all():
        raise ValueError("Input image contains NaN or Inf values.")
    return gray


def compute_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute central-difference gradients (gx, gy), magnitude, and unsigned angle [0, 180).

    Uses [-1, 0, 1] central differences on interior pixels and one-sided differences at borders.
    """
    gray = _to_finite_grayscale(image)
    gx = np.empty_like(gray, dtype=np.float32)
    gy = np.empty_like(gray, dtype=np.float32)

    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gx[:, 0] = gray[:, 1] - gray[:, 0]
    gx[:, -1] = gray[:, -1] - gray[:, -2]

    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    gy[0, :] = gray[1, :] - gray[0, :]
    gy[-1, :] = gray[-1, :] - gray[-2, :]

    magnitude = np.hypot(gx, gy).astype(np.float32)
    orientation = (np.rad2deg(np.arctan2(gy, gx)) % 180.0).astype(np.float32)
    return gx, gy, magnitude, orientation


# %% [Block 2] Cell Orientation Histograms (Soft Bilinear Angle Voting)
# ---------------------------------------------------------------------------
def compute_hog_cells(
    image: np.ndarray,
    cell_size: tuple[int, int] = DEFAULT_HOG_CELL_SIZE,
    nbins: int = DEFAULT_HOG_NBINS,
) -> np.ndarray:
    """Aggregate gradient magnitudes into spatial cell histograms of shape (ny, nx, nbins).

    Each pixel's gradient magnitude splits linearly between its two closest orientation bin
    centers (soft voting) to prevent abrupt quantization jumps at bin boundaries.
    """
    cell_h, cell_w = cell_size
    if cell_h <= 0 or cell_w <= 0 or nbins <= 0:
        raise ValueError(f"cell_size and nbins must be positive, got {cell_size}, {nbins}.")

    _, _, magnitude, orientation = compute_gradients(image)
    height, width = magnitude.shape
    n_cells_y = height // cell_h
    n_cells_x = width // cell_w
    if n_cells_y == 0 or n_cells_x == 0:
        raise ValueError(
            f"Image shape {(height, width)} is smaller than cell_size {cell_size}."
        )

    used_h = n_cells_y * cell_h
    used_w = n_cells_x * cell_w
    mag = magnitude[:used_h, :used_w]
    ang = orientation[:used_h, :used_w]

    bin_width = 180.0 / float(nbins)
    coord = ang / bin_width - 0.5
    b0_floor = np.floor(coord).astype(np.int32)
    w1 = (coord - b0_floor).astype(np.float32)
    w0 = 1.0 - w1

    b0 = b0_floor % nbins
    b1 = (b0 + 1) % nbins

    mag_w0 = (mag * w0).reshape(n_cells_y, cell_h, n_cells_x, cell_w).transpose(0, 2, 1, 3)
    mag_w1 = (mag * w1).reshape(n_cells_y, cell_h, n_cells_x, cell_w).transpose(0, 2, 1, 3)
    b0_cells = b0.reshape(n_cells_y, cell_h, n_cells_x, cell_w).transpose(0, 2, 1, 3)
    b1_cells = b1.reshape(n_cells_y, cell_h, n_cells_x, cell_w).transpose(0, 2, 1, 3)

    cell_hists = np.zeros((n_cells_y, n_cells_x, nbins), dtype=np.float32)
    for bin_idx in range(nbins):
        contrib = np.where(b0_cells == bin_idx, mag_w0, 0.0) + np.where(
            b1_cells == bin_idx, mag_w1, 0.0
        )
        cell_hists[:, :, bin_idx] = contrib.sum(axis=(-2, -1))

    return cell_hists


# %% [Block 3] Overlapping 2x2 Block L2 Normalisation (Standard HOG)
# ---------------------------------------------------------------------------
def compute_hog_blocks(
    image: np.ndarray,
    cell_size: tuple[int, int] = DEFAULT_HOG_CELL_SIZE,
    block_size: tuple[int, int] = DEFAULT_HOG_BLOCK_SIZE,
    nbins: int = DEFAULT_HOG_NBINS,
    eps: float = 1e-5,
) -> np.ndarray:
    """Group cells into overlapping blocks and apply L2 normalisation per block.

    Returns a 3D array of shape (n_blocks_y, n_blocks_x, block_h * block_w * nbins).
    For 128x128 with cell=(16, 16), block=(2, 2), nbins=9 -> shape (7, 7, 36).
    """
    block_h, block_w = block_size
    if block_h <= 0 or block_w <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}.")

    cell_hists = compute_hog_cells(image, cell_size=cell_size, nbins=nbins)
    n_cells_y, n_cells_x, _ = cell_hists.shape
    if n_cells_y < block_h or n_cells_x < block_w:
        raise ValueError(
            f"Cell grid {(n_cells_y, n_cells_x)} is smaller than block_size {block_size}."
        )

    # sliding_window_view over axes (0, 1) yields (by, bx, nbins, block_h, block_w)
    windows = np.lib.stride_tricks.sliding_window_view(cell_hists, (block_h, block_w), axis=(0, 1))
    blocks = windows.transpose(0, 1, 3, 4, 2).reshape(
        n_cells_y - block_h + 1,
        n_cells_x - block_w + 1,
        block_h * block_w * nbins,
    )

    l2_norm = np.sqrt(np.sum(blocks ** 2, axis=-1, keepdims=True) + eps ** 2)
    return (blocks / l2_norm).astype(np.float32)


def extract_hog_features(
    image: np.ndarray,
    cell_size: tuple[int, int] = DEFAULT_HOG_CELL_SIZE,
    block_size: tuple[int, int] = DEFAULT_HOG_BLOCK_SIZE,
    nbins: int = DEFAULT_HOG_NBINS,
) -> np.ndarray:
    """Extract flattened L2-normalised HOG feature vector as finite 1D float32.

    Default on 128x128 image: 7 * 7 * (2 * 2 * 9) = 1,764 features.
    """
    blocks = compute_hog_blocks(
        image,
        cell_size=cell_size,
        block_size=block_size,
        nbins=nbins,
    )
    features = blocks.ravel().astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        raise RuntimeError("HOG feature extraction produced NaN or Inf values.")
    return features


# %% [Block 4] Pooled HOG (Lower-Dimensional) & Metadata Specs
# ---------------------------------------------------------------------------
def extract_pooled_hog_features(
    image: np.ndarray,
    cell_size: tuple[int, int] = DEFAULT_HOG_CELL_SIZE,
    block_size: tuple[int, int] = DEFAULT_HOG_BLOCK_SIZE,
    nbins: int = DEFAULT_HOG_NBINS,
    pool_grid: tuple[int, int] = DEFAULT_POOLED_HOG_GRID,
    eps: float = 1e-5,
) -> np.ndarray:
    """Extract a compact Pooled HOG by spatially averaging normalised blocks into pool_grid.

    Default pool_grid=(3, 3) reduces 128x128 HOG from 1,764 dims down to 3 * 3 * 36 = 324 dims,
    followed by global L2 normalisation. Output dimension stays fixed across 128/96/64 sizes.
    """
    pool_rows, pool_cols = pool_grid
    if pool_rows <= 0 or pool_cols <= 0:
        raise ValueError(f"pool_grid must be positive, got {pool_grid}.")

    blocks = compute_hog_blocks(
        image,
        cell_size=cell_size,
        block_size=block_size,
        nbins=nbins,
    )
    if blocks.shape[0] < pool_rows or blocks.shape[1] < pool_cols:
        raise ValueError(
            f"Block grid {blocks.shape[:2]} is smaller than pool_grid {pool_grid}."
        )

    pooled_cells: list[np.ndarray] = []
    for row_band in np.array_split(blocks, pool_rows, axis=0):
        for patch in np.array_split(row_band, pool_cols, axis=1):
            pooled_cells.append(patch.mean(axis=(0, 1)))

    pooled = np.concatenate(pooled_cells).astype(np.float32, copy=False)
    norm = float(np.sqrt(np.sum(pooled ** 2) + eps ** 2))
    features = (pooled / norm).astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        raise RuntimeError("Pooled HOG feature extraction produced NaN or Inf values.")
    return features


def get_hog_feature_specs(
    image_shape: tuple[int, int] = (128, 128),
    cell_size: tuple[int, int] = DEFAULT_HOG_CELL_SIZE,
    block_size: tuple[int, int] = DEFAULT_HOG_BLOCK_SIZE,
    nbins: int = DEFAULT_HOG_NBINS,
) -> list[dict[str, str]]:
    """Return ordered metadata entries for standard HOG columns at image_shape."""
    n_cells_y = image_shape[0] // cell_size[0]
    n_cells_x = image_shape[1] // cell_size[1]
    n_blocks_y = n_cells_y - block_size[0] + 1
    n_blocks_x = n_cells_x - block_size[1] + 1
    cells_per_block = block_size[0] * block_size[1]

    specs: list[dict[str, str]] = []
    for by in range(n_blocks_y):
        for bx in range(n_blocks_x):
            for c in range(cells_per_block):
                for b in range(nbins):
                    specs.append(
                        {
                            "name": f"hog_b{by}_{bx}_c{c}_bin{b}",
                            "how_computed": (
                                f"L2-normalised HOG block ({by},{bx}), cell {c}, "
                                f"orientation bin {b}/{nbins} (cell={cell_size}, block={block_size})"
                            ),
                        }
                    )
    return specs


def get_pooled_hog_feature_specs(
    cell_size: tuple[int, int] = DEFAULT_HOG_CELL_SIZE,
    block_size: tuple[int, int] = DEFAULT_HOG_BLOCK_SIZE,
    nbins: int = DEFAULT_HOG_NBINS,
    pool_grid: tuple[int, int] = DEFAULT_POOLED_HOG_GRID,
) -> list[dict[str, str]]:
    """Return ordered metadata entries for Pooled HOG columns."""
    block_dim = block_size[0] * block_size[1] * nbins
    specs: list[dict[str, str]] = []
    for r in range(pool_grid[0]):
        for c in range(pool_grid[1]):
            for d in range(block_dim):
                specs.append(
                    {
                        "name": f"pooled_hog_p{r}_{c}_d{d}",
                        "how_computed": (
                            f"Spatially pooled ({pool_grid}) & L2-normalised HOG region ({r},{c}), "
                            f"block component {d}/{block_dim} (cell={cell_size}, block={block_size})"
                        ),
                    }
                )
    return specs
