"""Unit and integration tests for src.m1.preprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import OXFORD_PET_DIR, RAW_DATA_DIR, SPLITS_DIR
from src.m1.preprocessing import (
    PreprocessingConfig,
    compute_histogram,
    contrast_stretch,
    convolve2d,
    gaussian_filter,
    gaussian_kernel,
    get_ablation_configs,
    histogram_equalization,
    load_rgb_image,
    mean_filter,
    median_filter,
    normalize_image,
    preprocess_image,
    resize_image,
    to_grayscale,
    to_hsv,
)
from src.splits import load_split


def test_resize_image_shapes_and_constant_preservation() -> None:
    """Verify from-scratch bilinear and nearest resizing shapes and edge safety."""
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)

    for size in (128, 96, 64):
        resized = resize_image(img, target_size=size, method="bilinear")
        assert resized.shape == (size, size, 3)
        assert resized.dtype == np.float32
        assert np.isfinite(resized).all()

    constant = np.full((50, 70, 3), 123.0, dtype=np.float32)
    for method in ("bilinear", "nearest"):
        out = resize_image(constant, target_size=(32, 48), method=method)
        assert out.shape == (32, 48, 3)
        np.testing.assert_allclose(out, 123.0, atol=1e-4)

    gray = np.arange(16, dtype=np.float32).reshape(4, 4)
    gray_small = resize_image(gray, target_size=2, method="nearest")
    assert gray_small.shape == (2, 2)

    with pytest.raises(ValueError, match="target_size"):
        resize_image(img, target_size=0)
    with pytest.raises(ValueError, match="Unknown resize method"):
        resize_image(img, target_size=32, method="bicubic")


def test_spatial_filters_mathematical_properties() -> None:
    """Verify 2D convolution, mean, Gaussian, and median filter behaviour."""
    rng = np.random.default_rng(42)
    img = rng.integers(20, 220, size=(32, 32, 3), dtype=np.uint8).astype(np.float32)

    # Delta kernel convolution must act as identity
    delta = np.zeros((3, 3), dtype=np.float32)
    delta[1, 1] = 1.0
    np.testing.assert_allclose(convolve2d(img, delta), img, atol=1e-5)

    # Mean filter preserves constant image and reduces noise variance
    const = np.full((16, 16), 77.0, dtype=np.float32)
    np.testing.assert_allclose(mean_filter(const, kernel_size=3), const, atol=1e-5)
    assert mean_filter(img, kernel_size=3).std() < img.std()

    # Gaussian kernel normalization and symmetry
    gk = gaussian_kernel(kernel_size=5, sigma=1.2)
    assert gk.shape == (5, 5)
    assert gk.sum() == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(gk, gk.T, atol=1e-6)
    assert gk[2, 2] > gk[0, 0]
    assert gaussian_filter(img, kernel_size=5, sigma=1.2).std() < img.std()

    # Median filter eliminates single-pixel salt impulse completely
    noisy = np.full((11, 11), 15.0, dtype=np.float32)
    noisy[5, 5] = 255.0
    cleaned = median_filter(noisy, kernel_size=3)
    np.testing.assert_allclose(cleaned, 15.0, atol=1e-6)

    with pytest.raises(ValueError, match="positive odd integer"):
        mean_filter(img, kernel_size=4)


def test_compute_histogram_matches_numpy_reference() -> None:
    """Verify custom histogram counts match numpy.histogram exactly on uint8 data."""
    rng = np.random.default_rng(42)
    vals = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)

    counts, edges = compute_histogram(vals, num_bins=256, value_range=(0.0, 255.0))
    ref_counts, _ = np.histogram(vals, bins=256, range=(0, 256))

    assert counts.shape == (256,)
    assert edges.shape == (257,)
    assert int(counts.sum()) == vals.size
    np.testing.assert_array_equal(counts, ref_counts)


def test_contrast_stretch_and_histogram_equalization() -> None:
    """Verify contrast enhancement expands narrow ranges and handles constant images."""
    rng = np.random.default_rng(42)
    narrow_gray = rng.integers(90, 130, size=(48, 48), dtype=np.uint8).astype(np.float32)

    stretched = contrast_stretch(narrow_gray, low_percentile=2.0, high_percentile=98.0)
    assert stretched.dtype == np.float32
    assert stretched.min() <= 5.0
    assert stretched.max() >= 250.0
    assert stretched.std() > narrow_gray.std()

    eq_gray = histogram_equalization(narrow_gray)
    assert eq_gray.dtype == np.float32
    assert eq_gray.min() == pytest.approx(0.0, abs=1e-4)
    assert eq_gray.max() == pytest.approx(255.0, abs=1e-4)
    assert eq_gray.std() > narrow_gray.std()

    narrow_rgb = rng.integers(80, 140, size=(32, 32, 3), dtype=np.uint8)
    eq_rgb = histogram_equalization(narrow_rgb, preserve_color=True)
    assert eq_rgb.shape == (32, 32, 3)
    assert eq_rgb.dtype == np.float32
    assert np.isfinite(eq_rgb).all()

    # Constant image edge case must never produce NaN/Inf
    flat = np.full((16, 16, 3), 100.0, dtype=np.float32)
    assert np.isfinite(contrast_stretch(flat)).all()
    assert np.isfinite(histogram_equalization(flat)).all()


def test_normalize_image_and_color_conversions() -> None:
    """Verify per-image z-score, min-max, unit scaling, grayscale, and HSV."""
    rng = np.random.default_rng(42)
    img = rng.integers(10, 240, size=(32, 32, 3), dtype=np.uint8)

    z = normalize_image(img, method="zscore")
    assert z.dtype == np.float32
    assert z.mean() == pytest.approx(0.0, abs=1e-5)
    assert z.std() == pytest.approx(1.0, abs=1e-5)

    mm = normalize_image(img, method="minmax")
    assert mm.min() == pytest.approx(0.0, abs=1e-6)
    assert mm.max() == pytest.approx(1.0, abs=1e-6)

    unit = normalize_image(img, method="unit")
    np.testing.assert_allclose(unit, img.astype(np.float32) / 255.0, atol=1e-6)

    # Constant image guard
    const = np.full((12, 12, 3), 42.0, dtype=np.float32)
    np.testing.assert_array_equal(normalize_image(const, method="zscore"), 0.0)
    np.testing.assert_array_equal(normalize_image(const, method="minmax"), 0.0)

    gray = to_grayscale(img)
    assert gray.shape == (32, 32)
    assert gray.dtype == np.float32

    hsv = to_hsv(img)
    assert hsv.shape == (32, 32, 3)
    assert hsv.dtype == np.uint8


def test_ablation_pipeline_on_sample_image() -> None:
    """Verify all Table 1.1 ablation configs run cleanly on a sample image."""
    if OXFORD_PET_DIR.is_dir() and (SPLITS_DIR / "train.csv").is_file():
        train_df = load_split("train", splits_dir=SPLITS_DIR, raw_dir=RAW_DATA_DIR, resolve_paths=True)
        sample_img = load_rgb_image(train_df.iloc[0]["abs_image_path"])
    else:
        rng = np.random.default_rng(42)
        sample_img = rng.integers(0, 256, size=(180, 240, 3), dtype=np.uint8)

    configs = get_ablation_configs()
    assert len(configs) == 10

    for cfg in configs:
        out = preprocess_image(sample_img, cfg)
        assert isinstance(cfg, PreprocessingConfig)
        assert out.shape == (cfg.size, cfg.size, 3)
        assert out.dtype == np.float32
        assert np.isfinite(out).all()
