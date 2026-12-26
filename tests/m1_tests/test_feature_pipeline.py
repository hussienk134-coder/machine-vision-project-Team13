"""Unit and integration tests for src.m1.feature_pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.config import FEATURE_DICT_JSON, M1_FEATURES_DIR
from src.m1.feature_pipeline import (
    AVAILABLE_FEATURE_SETS,
    build_feature_dictionary,
    load_all_splits_for_feature_set,
    load_feature_dictionary,
    load_feature_set,
    run_feature_pipeline,
)
from src.m1.preprocessing import PreprocessingConfig


def _write_mini_splits(tmp_path: Path) -> tuple[Path, Path]:
    """Create tiny synthetic splits and pre-cached backbone/bovw files for pipeline unit test."""
    raw_dir = tmp_path / "raw"
    splits_dir = tmp_path / "splits"
    img_dir = raw_dir / "oxford-iiit-pet" / "images"
    mask_dir = raw_dir / "oxford-iiit-pet" / "annotations" / "trimaps"
    img_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    splits_dir.mkdir(parents=True)

    import pandas as pd

    rng = np.random.default_rng(42)
    counts = {"train": 6, "val": 3, "test": 4}
    for split_name, n in counts.items():
        rows = []
        for idx in range(n):
            img_id = f"{split_name}_{idx}"
            img_file = img_dir / f"{img_id}.jpg"
            mask_file = mask_dir / f"{img_id}.png"
            Image.fromarray(rng.integers(0, 256, size=(80, 80, 3), dtype=np.uint8)).save(img_file)
            Image.fromarray(np.ones((80, 80), dtype=np.uint8)).save(mask_file)
            rows.append(
                {
                    "image_id": img_id,
                    "image_path": f"oxford-iiit-pet/images/{img_id}.jpg",
                    "mask_path": f"oxford-iiit-pet/annotations/trimaps/{img_id}.png",
                    "label": idx % 3,
                    "breed": f"Breed_{idx % 3}",
                    "binary_label": 0,
                    "species": "Cat",
                }
            )
        pd.DataFrame(rows).to_csv(splits_dir / f"{split_name}.csv", index=False)
    return raw_dir, splits_dir


def test_build_feature_dictionary_schema_and_ranges() -> None:
    """Verify Feature Dictionary JSON schema contains all 6 required fields and contiguous indices."""
    cfg = PreprocessingConfig(name="size_64", size=64)
    fdict = build_feature_dictionary(preproc_config=cfg, backbone_dim=768, bovw_vocab_size=100)

    assert fdict["total_features"] == 2667
    cols = fdict["columns"]
    assert len(cols) == 2667
    assert [c["index"] for c in cols] == list(range(2667))
    assert len({c["name"] for c in cols}) == 2667

    required_keys = {
        "index",
        "name",
        "method",
        "how_computed",
        "preprocessing_used",
        "resolution",
    }
    for col in (cols[0], cols[1798], cols[1799], cols[2566], cols[2567], cols[-1]):
        assert required_keys.issubset(col.keys())

    assert fdict["method_ranges"]["handcrafted"] == [0, 1799]
    assert fdict["method_ranges"]["backbone"] == [1799, 2567]
    assert fdict["method_ranges"]["bovw"] == [2567, 2667]
    assert fdict["method_ranges"]["all"] == [0, 2667]


def test_run_feature_pipeline_end_to_end_on_synthetic_splits(tmp_path: Path) -> None:
    """Verify Handcrafted caching, ALL fusion, JSON dictionary, and load_feature_set."""
    raw_dir, splits_dir = _write_mini_splits(tmp_path)
    features_dir = tmp_path / "features"
    features_dir.mkdir(parents=True)

    rng = np.random.default_rng(42)
    for split_name, n in (("train", 6), ("val", 3), ("test", 4)):
        np.save(features_dir / f"backbone_{split_name}.npy", rng.normal(size=(n, 16)).astype(np.float32))
        np.save(features_dir / f"bovw_{split_name}.npy", rng.random(size=(n, 10)).astype(np.float32))

    cfg = PreprocessingConfig(name="size_64", size=64)
    fdict = run_feature_pipeline(
        features_dir=features_dir,
        splits_dir=splits_dir,
        raw_dir=raw_dir,
        preproc_config=cfg,
        max_workers=1,
        overwrite=True,
    )

    assert fdict["total_features"] == 1799 + 16 + 10
    assert (features_dir / "feature_dictionary.json").is_file()

    for fs in AVAILABLE_FEATURE_SETS:
        X_tr, y_tr, X_va, y_va, X_te, y_te = load_all_splits_for_feature_set(
            fs, features_dir=features_dir
        )
        assert X_tr.shape[0] == 6 and len(y_tr) == 6
        assert X_va.shape[0] == 3 and len(y_va) == 3
        assert X_te.shape[0] == 4 and len(y_te) == 4
        assert X_tr.dtype == np.float32
        assert np.isfinite(X_tr).all()

    X_col, _ = load_feature_set("colour", "train", features_dir=features_dir)
    X_hc, _ = load_feature_set("handcrafted", "train", features_dir=features_dir)
    np.testing.assert_allclose(X_col, X_hc[:, :108])


def test_cached_full_feature_pipeline_if_present() -> None:
    """Verify full dataset cached ALL matrices and feature_dictionary.json when generated."""
    if not FEATURE_DICT_JSON.is_file() or not (M1_FEATURES_DIR / "all_train.npy").is_file():
        pytest.skip("Full feature pipeline outputs not generated yet.")

    fdict = load_feature_dictionary(M1_FEATURES_DIR)
    assert fdict["total_features"] == 2667
    assert len(fdict["columns"]) == 2667

    for split_name, expected_n in (("train", 2944), ("val", 736), ("test", 3669)):
        X_all, y = load_feature_set("all", split_name, features_dir=M1_FEATURES_DIR)
        assert X_all.shape == (expected_n, 2667)
        assert y.shape == (expected_n,)
        assert np.isfinite(X_all).all()
