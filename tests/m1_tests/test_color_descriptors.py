"""Unit and integration tests for src.m1.color_descriptors."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from src.config import OXFORD_PET_DIR, RAW_DATA_DIR, SPLITS_DIR
from src.m1.color_descriptors import (
    DEFAULT_HUE_BINS,
    DEFAULT_RGB_BINS,
    compute_channel_moments,
    extract_color_features,
    extract_color_moments,
    extract_hue_histogram,
    extract_rgb_histograms,
    get_color_feature_specs,
)
from src.m1.preprocessing import PreprocessingConfig, load_rgb_image, preprocess_image
from src.splits import load_split


def test_compute_channel_moments_matches_scipy_and_constant_guard() -> None:
    """Verify from-scratch moments match SciPy reference and guard constant channels."""
    rng = np.random.default_rng(42)
    channel = rng.normal(loc=110.0, scale=25.0, size=(64, 64)).astype(np.float32)

    moments = compute_channel_moments(channel)
    assert moments.shape == (4,)
    assert moments.dtype == np.float32

    assert moments[0] == pytest.approx(float(np.mean(channel)), rel=1e-5)
    assert moments[1] == pytest.approx(float(np.std(channel)), rel=1e-5)
    assert moments[2] == pytest.approx(float(stats.skew(channel.ravel())), abs=1e-4)
    assert moments[3] == pytest.approx(float(stats.kurtosis(channel.ravel(), fisher=True)), abs=1e-4)

    constant = np.full((16, 16), 73.0, dtype=np.float32)
    np.testing.assert_allclose(compute_channel_moments(constant), [73.0, 0.0, 0.0, 0.0])


def test_rgb_and_hue_histograms_normalization_and_pure_red() -> None:
    """Verify L1 normalisation, bin mapping on pure red, and resolution invariance."""
    pure_red = np.zeros((64, 64, 3), dtype=np.uint8)
    pure_red[:, :, 0] = 255

    rgb_hist = extract_rgb_histograms(pure_red, num_bins=16)
    assert rgb_hist.shape == (48,)
    assert rgb_hist.dtype == np.float32
    # Each of the 3 channels sums to 1.0
    assert rgb_hist[:16].sum() == pytest.approx(1.0, abs=1e-6)
    assert rgb_hist[16:32].sum() == pytest.approx(1.0, abs=1e-6)
    assert rgb_hist[32:48].sum() == pytest.approx(1.0, abs=1e-6)
    assert rgb_hist[15] == pytest.approx(1.0, abs=1e-6)  # R=255 -> last R bin
    assert rgb_hist[16] == pytest.approx(1.0, abs=1e-6)  # G=0   -> first G bin
    assert rgb_hist[32] == pytest.approx(1.0, abs=1e-6)  # B=0   -> first B bin

    hue_hist = extract_hue_histogram(pure_red, num_bins=36)
    assert hue_hist.shape == (36,)
    assert hue_hist.sum() == pytest.approx(1.0, abs=1e-6)
    assert hue_hist[0] == pytest.approx(1.0, abs=1e-6)    # Pure red has Hue=0

    # Resolution invariance on constant image
    pure_red_small = np.zeros((32, 32, 3), dtype=np.uint8)
    pure_red_small[:, :, 0] = 255
    np.testing.assert_allclose(
        extract_rgb_histograms(pure_red, num_bins=16),
        extract_rgb_histograms(pure_red_small, num_bins=16),
    )


def test_extract_color_features_shape_specs_and_preprocessing_scales() -> None:
    """Verify full 108-D output, metadata count match, and scale-safe handling."""
    rng = np.random.default_rng(42)
    img_u8 = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)

    vec_u8 = extract_color_features(img_u8)
    expected_dim = 24 + 3 * DEFAULT_RGB_BINS + DEFAULT_HUE_BINS
    assert expected_dim == 108
    assert vec_u8.shape == (expected_dim,)
    assert vec_u8.dtype == np.float32
    assert np.isfinite(vec_u8).all()

    specs = get_color_feature_specs()
    assert len(specs) == expected_dim
    assert len({item["name"] for item in specs}) == expected_dim

    # Also verify compatibility with [0, 1] minmax and z-scored images
    for norm in ("unit", "minmax", "zscore"):
        cfg = PreprocessingConfig(name=f"test_{norm}", size=64, norm_method=norm)
        pre_img = preprocess_image(img_u8, cfg)
        vec = extract_color_features(pre_img)
        assert vec.shape == (expected_dim,)
        assert vec.dtype == np.float32
        assert np.isfinite(vec).all()

    # Scaling [0, 255] -> [0, 1] must preserve Hue histogram exactly
    hue_from_u8 = extract_hue_histogram(img_u8)
    hue_from_unit = extract_hue_histogram(img_u8.astype(np.float32) / 255.0)
    np.testing.assert_allclose(hue_from_u8, hue_from_unit, atol=1e-6)


def test_color_moments_dimension_and_real_pet_samples() -> None:
    """Verify brightness ordering on deterministic images and valid extraction on real pets."""
    dark = np.full((24, 24, 3), 20, dtype=np.uint8)
    bright = np.full((24, 24, 3), 220, dtype=np.uint8)
    dark_feat = extract_color_features(dark)
    bright_feat = extract_color_features(bright)
    assert dark_feat.shape == (108,)
    assert bright_feat[20] > dark_feat[20]  # Index 20 = HSV-V mean

    if OXFORD_PET_DIR.is_dir() and (SPLITS_DIR / "train.csv").is_file():
        train_df = load_split("train", splits_dir=SPLITS_DIR, raw_dir=RAW_DATA_DIR, resolve_paths=True)
        bombay_path = train_df[train_df["breed"] == "Bombay"].iloc[0]["abs_image_path"]
        samoyed_path = train_df[train_df["breed"] == "Samoyed"].iloc[0]["abs_image_path"]

        bombay_feat = extract_color_features(load_rgb_image(bombay_path))
        samoyed_feat = extract_color_features(load_rgb_image(samoyed_path))

        assert bombay_feat.shape == (108,)
        assert samoyed_feat.shape == (108,)
        assert np.isfinite(bombay_feat).all() and np.isfinite(samoyed_feat).all()
        assert not np.allclose(bombay_feat, samoyed_feat)
