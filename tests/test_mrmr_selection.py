"""Unit and integration tests for src.m1.mrmr_selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.m1.feature_pipeline import build_feature_dictionary
from src.m1.mrmr_selection import (
    MRMR_SELECTED_JSON,
    fit_mrmr_on_train,
    get_mrmr_library_info,
    load_mrmr_results,
    run_mrmr_val_selection,
    save_mrmr_val_figure,
)
from src.m1.preprocessing import PreprocessingConfig


def test_mrmr_library_info_and_synthetic_selection() -> None:
    """Verify mRMR selects informative features over noisy ones on synthetic data."""
    info = get_mrmr_library_info()
    assert info["package"] == "mrmr_selection"
    assert info["version"] == "0.2.8"
    assert "Ratio" in info["combination_rule"]

    rng = np.random.default_rng(42)
    y_train = np.repeat(np.arange(4), 30).astype(np.int64)
    X_train = rng.normal(scale=1.0, size=(120, 20)).astype(np.float32)
    # Inject 3 strongly class-informative features at indices 2, 7, 15
    X_train[:, 2] = y_train * 5.0 + rng.normal(scale=0.1, size=120)
    X_train[:, 7] = (y_train % 2) * 5.0 + rng.normal(scale=0.1, size=120)
    X_train[:, 15] = (y_train >= 2).astype(np.float32) * 5.0 + rng.normal(scale=0.1, size=120)

    names = [f"feat_{i}" for i in range(20)]
    res = fit_mrmr_on_train(X_train, y_train, feature_names=names, k=5, n_jobs=1)

    assert res["k"] == 5
    assert len(res["selected_indices"]) == 5
    assert len(set(res["selected_indices"])) == 5
    # The strongly informative features must be prioritized in top 5
    assert {2, 7, 15}.issubset(set(res["selected_indices"]))


def test_run_mrmr_val_selection_and_figure(tmp_path: Path) -> None:
    """Verify VAL evaluation, method counting against feature_dictionary, and plotting."""
    cfg = PreprocessingConfig(name="size_64", size=64)
    fdict = build_feature_dictionary(preproc_config=cfg, backbone_dim=10, bovw_vocab_size=5)
    total_d = fdict["total_features"]  # 1799 + 10 + 5 = 1814

    rng = np.random.default_rng(42)
    y_tr = np.repeat(np.arange(3), 20).astype(np.int64)
    y_va = np.repeat(np.arange(3), 10).astype(np.int64)
    X_tr = rng.normal(size=(60, total_d)).astype(np.float32)
    X_va = rng.normal(size=(30, total_d)).astype(np.float32)

    # Inject signal into backbone columns [1799, 1800, 1801]
    for offset in range(3):
        X_tr[:, 1799 + offset] = y_tr * 4.0 + rng.normal(scale=0.2, size=60)
        X_va[:, 1799 + offset] = y_va * 4.0 + rng.normal(scale=0.2, size=30)

    res = run_mrmr_val_selection(
        X_tr,
        y_tr,
        X_va,
        y_va,
        feature_dict=fdict,
        k_values=(3, 6),
        knn_k=3,
        knn_metric="euclidean",
        num_classes=3,
        n_jobs=1,
    )
    assert res["chosen_k"] in (3, 6)
    assert len(res["trials"]) == 2
    assert sum(res["trials"][0]["counts_per_method"].values()) == 3
    assert res["trials"][0]["counts_per_method"]["backbone"] >= 1
    assert res["trials"][0]["val_accuracy"] >= 0.85

    fig_file = save_mrmr_val_figure(res, output_path=tmp_path / "mrmr_fig.png")
    assert fig_file.is_file() and fig_file.stat().st_size > 0


def test_saved_mrmr_results_if_present() -> None:
    """Verify saved mRMR JSON results when generated on full dataset."""
    if not MRMR_SELECTED_JSON.is_file():
        pytest.skip("mRMR results not generated yet.")

    res = load_mrmr_results(MRMR_SELECTED_JSON)
    assert res["chosen_k"] in (20, 50, 100)
    assert [t["k"] for t in res["trials"]] == [20, 50, 100]
    for t in res["trials"]:
        assert len(t["selected_indices"]) == t["k"]
        assert sum(t["counts_per_method"].values()) == t["k"]
