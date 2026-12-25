"""Unit and integration tests for src.m1.hog_descriptors."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import OXFORD_PET_DIR, RAW_DATA_DIR, SPLITS_DIR
from src.m1.hog_descriptors import (
    compute_gradients,
    compute_hog_blocks,
    compute_hog_cells,
    extract_hog_features,
    extract_pooled_hog_features,
    get_hog_feature_specs,
    get_pooled_hog_feature_specs,
)
from src.m1.preprocessing import PreprocessingConfig, load_rgb_image, preprocess_image
from src.splits import load_split


def test_compute_gradients_analytical_directions() -> None:
    """Verify horizontal, vertical, and diagonal gradient magnitudes and angles."""
    yy, xx = np.mgrid[0:32, 0:32].astype(np.float32)

    gx_h, gy_h, mag_h, ang_h = compute_gradients(xx * 5.0)
    np.testing.assert_allclose(gx_h[:, 1:-1], 10.0, atol=1e-5)
    np.testing.assert_allclose(gy_h, 0.0, atol=1e-5)
    np.testing.assert_allclose(mag_h[:, 1:-1], 10.0, atol=1e-5)
    np.testing.assert_allclose(ang_h[:, 1:-1], 0.0, atol=1e-4)

    gx_v, gy_v, mag_v, ang_v = compute_gradients(yy * 5.0)
    np.testing.assert_allclose(gx_v, 0.0, atol=1e-5)
    np.testing.assert_allclose(gy_v[1:-1, :], 10.0, atol=1e-5)
    np.testing.assert_allclose(ang_v[1:-1, :], 90.0, atol=1e-4)

    _, _, _, ang_d = compute_gradients((xx + yy) * 5.0)
    np.testing.assert_allclose(ang_d[1:-1, 1:-1], 45.0, atol=1e-4)


def test_hog_cell_energy_conservation_and_block_l2_norm() -> None:
    """Verify soft orientation voting conserves gradient energy and blocks are L2-normalised."""
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)

    _, _, mag, _ = compute_gradients(img)
    cells = compute_hog_cells(img, cell_size=(16, 16), nbins=9)
    assert cells.shape == (4, 4, 9)
    assert float(cells.sum()) == pytest.approx(float(mag.sum()), rel=1e-5)

    blocks = compute_hog_blocks(img, cell_size=(16, 16), block_size=(2, 2), nbins=9)
    assert blocks.shape == (3, 3, 36)
    block_norms = np.linalg.norm(blocks, axis=-1)
    np.testing.assert_allclose(block_norms, 1.0, atol=1e-4)

    # Constant image must produce exact zeros without NaN
    flat = np.full((64, 64, 3), 100.0, dtype=np.float32)
    flat_hog = extract_hog_features(flat)
    flat_pooled = extract_pooled_hog_features(flat)
    assert np.all(flat_hog == 0.0)
    assert np.all(flat_pooled == 0.0)


def test_hog_and_pooled_hog_dimensions_invariance_and_specs() -> None:
    """Verify dimensions across 128/96/64, affine lighting invariance, and metadata alignment."""
    rng = np.random.default_rng(42)
    img_128 = rng.integers(10, 120, size=(128, 128, 3), dtype=np.uint8)
    img_96 = rng.integers(10, 120, size=(96, 96, 3), dtype=np.uint8)
    img_64 = rng.integers(10, 120, size=(64, 64, 3), dtype=np.uint8)

    assert extract_hog_features(img_128).shape == (1764,)
    assert extract_hog_features(img_96).shape == (900,)
    assert extract_hog_features(img_64).shape == (324,)

    # Pooled HOG stays constant at 324 dims across all three resolutions
    for im in (img_128, img_96, img_64):
        pooled = extract_pooled_hog_features(im)
        assert pooled.shape == (324,)
        assert pooled.dtype == np.float32
        assert np.linalg.norm(pooled) == pytest.approx(1.0, abs=1e-4)

    # Affine brightness shift I -> 2.5*I + 30 cancels under gradient + L2 block norm
    hog_orig = extract_hog_features(img_128)
    hog_bright = extract_hog_features(img_128.astype(np.float32) * 2.5 + 30.0)
    np.testing.assert_allclose(hog_orig, hog_bright, atol=1e-4)

    hog_specs = get_hog_feature_specs((128, 128))
    pooled_specs = get_pooled_hog_feature_specs()
    assert len(hog_specs) == 1764
    assert len(pooled_specs) == 324
    assert len({s["name"] for s in hog_specs}) == 1764
    assert len({s["name"] for s in pooled_specs}) == 324

    for norm in ("unit", "minmax", "zscore"):
        pre = preprocess_image(img_128, PreprocessingConfig(name=norm, size=128, norm_method=norm))
        assert extract_hog_features(pre).shape == (1764,)
        assert extract_pooled_hog_features(pre).shape == (324,)


def test_hog_on_real_pet_images() -> None:
    """Verify HOG and Pooled HOG run cleanly on real Oxford-IIIT Pet breeds."""
    if OXFORD_PET_DIR.is_dir() and (SPLITS_DIR / "train.csv").is_file():
        train_df = load_split("train", splits_dir=SPLITS_DIR, raw_dir=RAW_DATA_DIR, resolve_paths=True)
        ab_path = train_df[train_df["breed"] == "Abyssinian"].iloc[0]["abs_image_path"]
        sc_path = train_df[train_df["breed"] == "Scottish Terrier"].iloc[0]["abs_image_path"]

        ab_img = preprocess_image(load_rgb_image(ab_path), PreprocessingConfig(size=128))
        sc_img = preprocess_image(load_rgb_image(sc_path), PreprocessingConfig(size=128))

        ab_hog = extract_hog_features(ab_img)
        sc_hog = extract_hog_features(sc_img)
        assert ab_hog.shape == (1764,) and sc_hog.shape == (1764,)
        assert np.isfinite(ab_hog).all() and np.isfinite(sc_hog).all()
        assert not np.allclose(ab_hog, sc_hog)
