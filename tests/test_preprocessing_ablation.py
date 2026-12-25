"""Unit and integration tests for src.m1.preprocessing_ablation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.m1.color_descriptors import extract_color_features
from src.m1.hog_descriptors import extract_hog_features, extract_pooled_hog_features
from src.m1.preprocessing import PreprocessingConfig
from src.m1.preprocessing_ablation import (
    extract_all_handcrafted_features,
    evaluate_preprocessing_ablation,
    load_winning_preprocessing_config,
    save_ablation_outputs,
)
from src.m1.texture_descriptors import extract_glcm_features, extract_lbp_features


def test_extract_all_handcrafted_matches_individual_concatenation() -> None:
    """Verify fast bundled handcrafted extractor matches individual functions bit-for-bit."""
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)

    bundled = extract_all_handcrafted_features(img)
    naive = np.concatenate(
        [
            extract_color_features(img),
            extract_lbp_features(img),
            extract_glcm_features(img),
            extract_hog_features(img),
            extract_pooled_hog_features(img),
        ]
    ).astype(np.float32)

    assert bundled.shape == (3239,)
    assert bundled.dtype == np.float32
    np.testing.assert_allclose(bundled, naive, atol=1e-6)


def test_evaluate_ablation_and_save_outputs_on_synthetic_dataset(tmp_path: Path) -> None:
    """Verify Table 1.1 evaluation, CSV/JSON persistence, and Required Figures on mini dataset."""
    rng = np.random.default_rng(42)
    rows_train = []
    rows_val = []

    yy, xx = np.mgrid[0:64, 0:64]
    patterns = [
        (xx // 8) % 2,          # vertical bars (0 or 1)
        (yy // 8) % 2,          # horizontal bars
        ((xx // 4) + (yy // 4)) % 2,  # checkerboard
    ]
    for cls_idx in range(3):
        base_color = np.array([cls_idx * 90 + 30, 220 - cls_idx * 80, 120], dtype=np.int16)
        pat = patterns[cls_idx][:, :, None] * 80
        for idx in range(4):
            arr = np.clip(base_color + pat + rng.integers(-5, 6, size=(64, 64, 3)), 0, 255).astype(np.uint8)
            img_path = tmp_path / f"tr_{cls_idx}_{idx}.jpg"
            Image.fromarray(arr).save(img_path)
            rows_train.append({"abs_image_path": img_path, "label": cls_idx})

        for idx in range(2):
            arr = np.clip(base_color + pat + rng.integers(-5, 6, size=(64, 64, 3)), 0, 255).astype(np.uint8)
            img_path = tmp_path / f"va_{cls_idx}_{idx}.jpg"
            Image.fromarray(arr).save(img_path)
            rows_val.append({"abs_image_path": img_path, "label": cls_idx})

    import pandas as pd

    train_df = pd.DataFrame(rows_train)
    val_df = pd.DataFrame(rows_val)
    configs = [
        PreprocessingConfig(name="baseline_128", size=128),
        PreprocessingConfig(name="size_64", size=64),
    ]

    results_df, winner_cfg = evaluate_preprocessing_ablation(
        train_df,
        val_df,
        configs=configs,
        max_workers=1,
        timing_samples=4,
        num_classes=3,
    )

    assert len(results_df) == 2
    assert results_df["feature_count"].tolist() == [3239, 1799]
    assert int(results_df["is_winner"].sum()) == 1
    assert results_df["val_accuracy"].max() >= 0.8

    table_csv = tmp_path / "table_1_1.csv"
    winner_json = tmp_path / "winner.json"
    fig1 = tmp_path / "fig1.png"
    fig2 = tmp_path / "fig2.png"

    sample_img = np.asarray(Image.open(train_df.iloc[0]["abs_image_path"]), dtype=np.uint8)
    save_ablation_outputs(
        results_df,
        winner_cfg,
        sample_image=sample_img,
        table_path=table_csv,
        winner_path=winner_json,
        fig_examples_path=fig1,
        fig_acc_path=fig2,
        configs=configs,
    )

    assert table_csv.is_file()
    assert winner_json.is_file()
    assert fig1.is_file() and fig1.stat().st_size > 0
    assert fig2.is_file() and fig2.stat().st_size > 0

    loaded_cfg = load_winning_preprocessing_config(winner_json)
    assert loaded_cfg == winner_cfg
    with winner_json.open("r", encoding="utf-8") as fh:
        assert json.load(fh)["winning_config"]["name"] == winner_cfg.name
