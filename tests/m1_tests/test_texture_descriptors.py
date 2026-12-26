"""Unit and integration tests for src.m1.texture_descriptors."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import OXFORD_PET_DIR, RAW_DATA_DIR, SPLITS_DIR
from src.m1.preprocessing import PreprocessingConfig, load_rgb_image, preprocess_image
from src.m1.texture_descriptors import (
    _build_uniform_lbp_lut,
    compute_glcm,
    compute_glcm_properties,
    compute_lbp_map,
    extract_glcm_features,
    extract_lbp_features,
    extract_texture_features,
    get_glcm_feature_specs,
    get_lbp_feature_specs,
    get_texture_feature_specs,
)
from src.splits import load_split


def test_uniform_lbp_lut_structure() -> None:
    """Verify 8-neighbor LUT maps 58 uniform patterns to 0..57 and 198 non-uniform to 58."""
    lut = _build_uniform_lbp_lut(neighbors=8)
    assert lut.shape == (256,)
    assert set(np.unique(lut).tolist()) == set(range(59))
    assert int((lut < 58).sum()) == 58
    assert int((lut == 58).sum()) == 198


def test_lbp_constant_image_and_monotonic_illumination_invariance() -> None:
    """Verify flat-region stability and invariance to positive affine lighting shifts."""
    flat = np.full((32, 32), 120.0, dtype=np.float32)
    flat_map = compute_lbp_map(flat)
    assert flat_map.shape == (32, 32)
    assert np.unique(flat_map).size == 1

    flat_vec = extract_lbp_features(flat, grid_shape=(4, 4))
    assert flat_vec.shape == (1003,)
    assert flat_vec.dtype == np.float32
    # 1 global + 16 cells = 17 regions, each L1-normalised to 1.0
    assert flat_vec.sum() == pytest.approx(17.0, abs=1e-5)
    assert flat_vec[:59].max() == pytest.approx(1.0, abs=1e-6)

    rng = np.random.default_rng(42)
    textured = rng.integers(10, 120, size=(64, 64, 3), dtype=np.uint8)
    brighter = textured.astype(np.float32) * 1.5 + 20.0

    np.testing.assert_array_equal(compute_lbp_map(textured), compute_lbp_map(brighter))
    np.testing.assert_allclose(extract_lbp_features(textured), extract_lbp_features(brighter), atol=1e-6)


def test_glcm_analytical_properties_uniform_and_checkerboard() -> None:
    """Verify GLCM matrix and all 5 Haralick properties against exact analytical math."""
    uniform = np.full((8, 8), 5, dtype=np.int32)
    glcm_u = compute_glcm(uniform, distance=1, angle_deg=0, levels=8)
    assert glcm_u.sum() == pytest.approx(1.0, abs=1e-10)
    assert glcm_u[5, 5] == pytest.approx(1.0, abs=1e-10)

    props_u = compute_glcm_properties(glcm_u)
    np.testing.assert_allclose(props_u, [0.0, 1.0, 1.0, 1.0, 0.0], atol=1e-5)

    # Binary 0/1 alternating rows -> every horizontal pair (d=1, angle=0) is (0, 1) or (1, 0)
    checker = np.tile([[0, 1], [1, 0]], (4, 4)).astype(np.int32)
    glcm_c = compute_glcm(checker, distance=1, angle_deg=0, levels=2)
    assert glcm_c[0, 1] == pytest.approx(0.5, abs=1e-10)
    assert glcm_c[1, 0] == pytest.approx(0.5, abs=1e-10)

    props_c = compute_glcm_properties(glcm_c)
    # contrast=1.0, homogeneity=1/(1+1)=0.5, energy=sqrt(0.5^2+0.5^2)=sqrt(0.5), corr=-1.0, entropy=1.0
    expected_c = np.array([1.0, 0.5, np.sqrt(0.5), -1.0, 1.0], dtype=np.float32)
    np.testing.assert_allclose(props_c, expected_c, atol=1e-5)


def test_texture_features_dimensions_specs_and_scales() -> None:
    """Verify LBP (1003), GLCM (40), combined (1043), specs alignment, and scale safety."""
    rng = np.random.default_rng(42)
    img_u8 = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)

    lbp = extract_lbp_features(img_u8)
    glcm = extract_glcm_features(img_u8)
    tex = extract_texture_features(img_u8)

    assert lbp.shape == (1003,)
    assert glcm.shape == (40,)
    assert tex.shape == (1043,)
    assert tex.dtype == np.float32
    assert np.isfinite(tex).all()
    np.testing.assert_allclose(tex, np.concatenate([lbp, glcm]))

    lbp_specs = get_lbp_feature_specs()
    glcm_specs = get_glcm_feature_specs()
    tex_specs = get_texture_feature_specs()
    assert len(lbp_specs) == 1003
    assert len(glcm_specs) == 40
    assert len(tex_specs) == 1043
    assert len({item["name"] for item in tex_specs}) == 1043

    for norm in ("unit", "minmax", "zscore"):
        pre = preprocess_image(img_u8, PreprocessingConfig(name=norm, size=64, norm_method=norm))
        vec = extract_texture_features(pre)
        assert vec.shape == (1043,)
        assert vec.dtype == np.float32
        assert np.isfinite(vec).all()


def test_texture_features_on_real_pet_images() -> None:
    """Verify texture extraction runs cleanly on real Oxford-IIIT Pet images."""
    if OXFORD_PET_DIR.is_dir() and (SPLITS_DIR / "train.csv").is_file():
        train_df = load_split("train", splits_dir=SPLITS_DIR, raw_dir=RAW_DATA_DIR, resolve_paths=True)
        bengal_path = train_df[train_df["breed"] == "Bengal"].iloc[0]["abs_image_path"]
        bombay_path = train_df[train_df["breed"] == "Bombay"].iloc[0]["abs_image_path"]

        bengal_tex = extract_texture_features(load_rgb_image(bengal_path))
        bombay_tex = extract_texture_features(load_rgb_image(bombay_path))

        assert bengal_tex.shape == (1043,) and bombay_tex.shape == (1043,)
        assert np.isfinite(bengal_tex).all() and np.isfinite(bombay_tex).all()
        assert not np.allclose(bengal_tex, bombay_tex)
