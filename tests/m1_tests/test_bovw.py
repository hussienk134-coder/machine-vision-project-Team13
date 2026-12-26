"""Unit and integration tests for src.m1.bovw."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.config import M1_FEATURES_DIR
from src.m1.bovw import (
    BOVW_METADATA_JSON,
    encode_bovw_histogram,
    encode_dataset_bovw,
    extract_sift_descriptors,
    fit_visual_vocabulary,
    get_bovw_feature_specs,
    load_cached_bovw_features,
    save_sift_keypoints_figure,
    subsample_descriptors,
)


def test_sift_extraction_and_empty_keypoint_guard() -> None:
    """Verify SIFT returns 128-D descriptors on textured image and empty array on flat image."""
    flat = np.full((64, 64, 3), 128, dtype=np.uint8)
    kps_flat, desc_flat = extract_sift_descriptors(flat)
    assert len(kps_flat) == 0
    assert desc_flat.shape == (0, 128)
    assert desc_flat.dtype == np.float32

    # High-contrast checkerboard with corners yields SIFT keypoints
    yy, xx = np.mgrid[0:128, 0:128]
    checker = (((xx // 16) + (yy // 16)) % 2 * 255).astype(np.uint8)
    kps, desc = extract_sift_descriptors(checker)
    assert len(kps) > 0
    assert desc.ndim == 2 and desc.shape[1] == 128
    assert desc.dtype == np.float32


def test_subsample_kmeans_and_l1_encoding(tmp_path: Path) -> None:
    """Verify <=200 subsampling cap, deterministic KMeans, and L1 histogram encoding."""
    rng = np.random.default_rng(42)
    desc_list = [
        rng.normal(size=(350, 128)).astype(np.float32),  # exceeds 200 cap
        rng.normal(size=(80, 128)).astype(np.float32),   # below 200 cap
        np.empty((0, 128), dtype=np.float32),            # zero keypoints edge case
    ]

    pool = subsample_descriptors(desc_list, max_per_image=200, seed=42)
    assert pool.shape == (280, 128)

    centroids = fit_visual_vocabulary(pool, vocab_size=16, seed=42)
    assert centroids.shape == (16, 128)

    h_nonempty = encode_bovw_histogram(desc_list[0], centroids)
    assert h_nonempty.shape == (16,)
    assert h_nonempty.dtype == np.float32
    assert h_nonempty.sum() == pytest.approx(1.0, abs=1e-6)

    h_empty = encode_bovw_histogram(desc_list[2], centroids)
    np.testing.assert_array_equal(h_empty, np.zeros(16, dtype=np.float32))

    mat, _ = encode_dataset_bovw(desc_list, centroids)
    assert mat.shape == (3, 16)
    assert np.isfinite(mat).all()

    specs = get_bovw_feature_specs(16)
    assert len(specs) == 16
    assert len({s["name"] for s in specs}) == 16

    # Smoke test keypoint figure generation
    img_paths = []
    for i in range(2):
        p = tmp_path / f"img_{i}.jpg"
        Image.fromarray(rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)).save(p)
        img_paths.append(p)
    fig_path = save_sift_keypoints_figure(img_paths, ["A", "B"], output_path=tmp_path / "kp.png")
    assert fig_path.is_file() and fig_path.stat().st_size > 0


def test_cached_bovw_files_if_present() -> None:
    """Verify cached BoVW matrices when already generated in features/."""
    expected = {"train": 2944, "val": 736, "test": 3669}
    if not BOVW_METADATA_JSON.is_file() or not all(
        (M1_FEATURES_DIR / f"bovw_{s}.npy").is_file() for s in expected
    ):
        pytest.skip("BoVW features not cached on disk yet.")

    with BOVW_METADATA_JSON.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)
    vocab_k = int(meta["chosen_vocab_size"])
    assert vocab_k in (100, 200, 500)

    for split_name, rows in expected.items():
        mat = load_cached_bovw_features(split_name, features_dir=M1_FEATURES_DIR)
        assert mat.shape == (rows, vocab_k)
        assert mat.dtype == np.float32
        assert np.isfinite(mat).all()
