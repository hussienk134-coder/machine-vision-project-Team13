"""Unit and integration tests for src.config and src.splits."""

from __future__ import annotations

import json
import random

import numpy as np
import pandas as pd
import pytest

from src.config import (
    BREED_NAMES,
    BREED_TO_IDX,
    IDX_TO_BREED,
    NUM_CLASSES,
    OXFORD_PET_DIR,
    RAW_DATA_DIR,
    SEED,
    SPLITS_DIR,
    SPLITS_SUMMARY_JSON,
    TEST_SPLIT_CSV,
    TRAIN_RATIO,
    TRAIN_SPLIT_CSV,
    VAL_RATIO,
    VAL_SPLIT_CSV,
    set_seed,
)
from src.splits import (
    SPLIT_COLUMNS,
    create_stratified_splits,
    load_split,
    validate_splits,
)


def _make_synthetic_df(samples_per_class: int = 10, prefix: str = "tv") -> pd.DataFrame:
    """Create a synthetic manifest covering all 37 breeds for unit testing."""
    rows = []
    for label, breed in enumerate(BREED_NAMES):
        binary_label = 0 if label % 2 == 0 else 1
        species = "Cat" if binary_label == 0 else "Dog"
        for idx in range(samples_per_class):
            image_id = f"{prefix}_{breed.replace(' ', '_')}_{idx}"
            rows.append(
                {
                    "image_id": image_id,
                    "image_path": f"oxford-iiit-pet/images/{image_id}.jpg",
                    "mask_path": f"oxford-iiit-pet/annotations/trimaps/{image_id}.png",
                    "label": label,
                    "breed": breed,
                    "binary_label": binary_label,
                    "species": species,
                }
            )
    return pd.DataFrame(rows, columns=list(SPLIT_COLUMNS))


def test_config_constants_and_seed() -> None:
    """Verify central configuration constants and deterministic seeding."""
    assert SEED == 42
    assert NUM_CLASSES == 37
    assert len(BREED_NAMES) == NUM_CLASSES
    assert len(set(BREED_NAMES)) == NUM_CLASSES
    assert TRAIN_RATIO + VAL_RATIO == pytest.approx(1.0)
    assert all(IDX_TO_BREED[BREED_TO_IDX[b]] == b for b in BREED_NAMES)

    set_seed(SEED)
    seq_a = [random.random(), float(np.random.rand())]
    set_seed(SEED)
    seq_b = [random.random(), float(np.random.rand())]
    assert seq_a == seq_b


def test_create_stratified_splits_is_deterministic_and_disjoint() -> None:
    """Verify stratified splitting preserves class balance and determinism."""
    trainval_df = _make_synthetic_df(samples_per_class=10, prefix="tv")
    test_df = _make_synthetic_df(samples_per_class=5, prefix="te")

    train_a, val_a = create_stratified_splits(trainval_df, val_ratio=0.20, seed=SEED)
    train_b, val_b = create_stratified_splits(trainval_df, val_ratio=0.20, seed=SEED)

    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(val_a, val_b)

    assert len(train_a) == 37 * 8
    assert len(val_a) == 37 * 2
    assert (train_a["label"].value_counts() == 8).all()
    assert (val_a["label"].value_counts() == 2).all()

    summary = validate_splits(train_a, val_a, test_df, check_files=False)
    assert summary["overlap_counts"] == {"train_val": 0, "train_test": 0, "val_test": 0}


def test_validate_splits_detects_leakage_and_corruption() -> None:
    """Verify validate_splits raises errors on overlap, missing classes, or bad labels."""
    trainval_df = _make_synthetic_df(samples_per_class=10, prefix="tv")
    test_df = _make_synthetic_df(samples_per_class=5, prefix="te")
    train_df, val_df = create_stratified_splits(trainval_df, val_ratio=0.20, seed=SEED)

    leaked_val = pd.concat([val_df, train_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="overlap"):
        validate_splits(train_df, leaked_val, test_df, check_files=False)

    missing_class_val = val_df[val_df["label"] != 0].reset_index(drop=True)
    with pytest.raises(ValueError, match="does not cover all"):
        validate_splits(train_df, missing_class_val, test_df, check_files=False)

    bad_breed_train = train_df.copy()
    bad_breed_train.loc[0, "breed"] = "Wrong Breed"
    with pytest.raises(ValueError, match="inconsistent label-to-breed"):
        validate_splits(bad_breed_train, val_df, test_df, check_files=False)


def test_saved_split_manifests_exist_and_are_leakage_free() -> None:
    """Verify generated CSV/JSON splits on disk match exact counts and zero overlap."""
    assert TRAIN_SPLIT_CSV.is_file()
    assert VAL_SPLIT_CSV.is_file()
    assert TEST_SPLIT_CSV.is_file()
    assert SPLITS_SUMMARY_JSON.is_file()

    train_df = load_split("train", splits_dir=SPLITS_DIR, raw_dir=RAW_DATA_DIR, resolve_paths=True)
    val_df = load_split("val", splits_dir=SPLITS_DIR, raw_dir=RAW_DATA_DIR, resolve_paths=True)
    test_df = load_split("test", splits_dir=SPLITS_DIR, raw_dir=RAW_DATA_DIR, resolve_paths=True)

    assert len(train_df) == 2944
    assert len(val_df) == 736
    assert len(test_df) == 3669
    assert len(train_df) + len(val_df) + len(test_df) == 7349

    # Ensure stored manifest paths are relative and portable across machines
    for df in (train_df, val_df, test_df):
        assert not df["image_path"].str.contains(":", regex=False).any()
        assert not df["image_path"].str.startswith("/").any()
        assert not df["mask_path"].str.contains(":", regex=False).any()

    raw_train = train_df[list(SPLIT_COLUMNS)]
    raw_val = val_df[list(SPLIT_COLUMNS)]
    raw_test = test_df[list(SPLIT_COLUMNS)]

    check_raw = OXFORD_PET_DIR.is_dir()
    summary = validate_splits(raw_train, raw_val, raw_test, raw_dir=RAW_DATA_DIR, check_files=check_raw)
    assert summary["total_images"] == 7349

    with SPLITS_SUMMARY_JSON.open("r", encoding="utf-8") as fh:
        saved_summary = json.load(fh)
    assert saved_summary["splits"]["train"]["count"] == 2944
    assert saved_summary["splits"]["val"]["count"] == 736
    assert saved_summary["splits"]["test"]["count"] == 3669

    if check_raw:
        assert train_df["abs_image_path"].map(lambda p: p.is_file()).all()
        assert val_df["abs_mask_path"].map(lambda p: p.is_file()).all()
        assert test_df["abs_image_path"].map(lambda p: p.is_file()).all()
