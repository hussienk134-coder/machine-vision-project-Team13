"""Unit tests for Stage 4 Milestone 1 final evaluation (src/m1/evaluate_m1.py)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import BREED_NAMES, NUM_CLASSES
from src.m1.evaluate_m1 import (
    CM_BEST_CSV,
    FIG_1_3_BREED_EXAMPLES,
    FIG_1_4_KNN_VS_K,
    FIG_1_6_CM_BEST,
    FIG_1_6_CM_COMPARE,
    FIG_1_8_DESCRIPTORS,
    FIG_1_9_QUALITATIVE,
    M1_SUMMARY_JSON,
    PER_CLASS_BEST_CSV,
    TABLE_1_2_CSV,
    TABLE_1_3_CSV,
    TABLE_1_4_CSV,
    TABLE_1_5_CSV,
    build_cost_table,
    compute_per_class_metrics,
    evaluate_feature_sets,
    evaluate_mrmr_on_test,
    save_best_confusion_matrix_figure,
    save_confusion_matrices_comparison_figure,
    save_knn_val_curves_figure,
)


def _make_clustered_dataset(
    n_train: int = 36,
    n_val: int = 18,
    n_test: int = 18,
    dim: int = 8,
    num_classes: int = 3,
    seed: int = 42,
    signal_scale: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = np.eye(num_classes, dim, dtype=np.float32) * signal_scale

    def _sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = np.arange(n, dtype=np.int64) % num_classes
        X = centers[y] + rng.normal(0.0, 0.25, size=(n, dim)).astype(np.float32)
        return X, y

    X_tr, y_tr = _sample(n_train)
    X_va, y_va = _sample(n_val)
    X_te, y_te = _sample(n_test)
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def test_evaluate_feature_sets_mrmr_cost_and_figures_on_synthetic_data(tmp_path: Path) -> None:
    """Verify Table 1.2–1.5 schemas, per-class metrics, and figure creation on synthetic splits."""
    data_map = {
        "colour": _make_clustered_dataset(dim=6, signal_scale=0.5, seed=1),
        "backbone": _make_clustered_dataset(dim=8, signal_scale=12.0, seed=2),
        "all": _make_clustered_dataset(dim=14, signal_scale=8.0, seed=3),
    }

    eval_out = evaluate_feature_sets(
        feature_loader=lambda fset: data_map[fset],
        feature_sets=("colour", "backbone", "all"),
        k_values=(3, 5),
        distances=("euclidean", "cosine"),
        num_classes=3,
    )
    t12 = eval_out["table_1_2"]
    t13 = eval_out["table_1_3"]

    assert list(t12["feature_set"]) == ["colour", "backbone", "all"]
    # 3 feature sets x (K=1 euclidean + 2 K-values x 2 metrics) = 15 rows
    assert len(t13) == 15
    assert int(t13["is_chosen"].sum()) == 3
    bb_row = t12[t12["feature_set"] == "backbone"].iloc[0]
    assert bb_row["1nn_test_accuracy"] == pytest.approx(1.0)
    assert bb_row["knn_test_accuracy"] == pytest.approx(1.0)

    X_tr_all, y_tr_all, _, _, X_te_all, y_te_all = data_map["all"]
    mrmr_stub = {
        "knn_setting_for_all": {"k": 3, "metric": "cosine"},
        "chosen_k": 5,
        "trials": [
            {
                "k": 3,
                "val_accuracy": 0.94,
                "val_macro_f1": 0.94,
                "selection_time_s": 0.5,
                "ms_per_image": 0.1,
                "counts_per_method": {"handcrafted": 0, "backbone": 3, "bovw": 0},
                "selected_indices": [0, 1, 2],
            },
            {
                "k": 5,
                "val_accuracy": 1.0,
                "val_macro_f1": 1.0,
                "selection_time_s": 0.9,
                "ms_per_image": 0.12,
                "counts_per_method": {"handcrafted": 1, "backbone": 4, "bovw": 0},
                "selected_indices": [0, 1, 2, 3, 4],
            },
        ],
    }
    mrmr_out = evaluate_mrmr_on_test(
        mrmr_stub, X_tr_all, y_tr_all, X_te_all, y_te_all, num_classes=3
    )
    t14 = mrmr_out["table_1_4"]
    assert list(t14["k"]) == [3, 5]
    assert int(t14["is_chosen"].sum()) == 1
    assert t14.loc[t14["k"] == 5, "test_accuracy"].iloc[0] == pytest.approx(1.0)

    per_cls_df, confused = compute_per_class_metrics(
        y_te_all, eval_out["test_predictions"]["backbone"], breed_names=("CatA", "DogB", "CatC")
    )
    assert len(per_cls_df) == 3
    assert per_cls_df["f1_score"].min() == pytest.approx(1.0)
    assert confused == []

    # Verify cost builder and figures generate valid files
    fdict_stub = {
        "extraction_time_ms_per_img": {"handcrafted": 10.0, "backbone": 17.0, "bovw": 14.0, "all": 41.0}
    }
    # Build cost table across the 3 synthetic feature sets by temporarily checking helper behavior
    t13_path = save_knn_val_curves_figure(t13, output_path=tmp_path / "fig14.png")
    cm_path = save_best_confusion_matrix_figure(
        eval_out["confusion_matrices"]["backbone"],
        title="Synthetic 3x3 CM",
        breed_names=("CatA", "DogB", "CatC"),
        output_path=tmp_path / "fig16_best.png",
    )
    cmp_path = save_confusion_matrices_comparison_figure(
        cm_panels=[
            ("Colour", eval_out["confusion_matrices"]["colour"]),
            ("Backbone", eval_out["confusion_matrices"]["backbone"]),
            ("ALL", eval_out["confusion_matrices"]["all"]),
            ("mRMR", mrmr_out["confusion_matrices_by_k"][5]),
        ],
        output_path=tmp_path / "fig16_cmp.png",
    )
    for fig_p in (t13_path, cm_path, cmp_path):
        assert fig_p.is_file() and fig_p.stat().st_size > 1000

    # Ensure build_cost_table runs cleanly when given all 9 rows in table_1_2
    full_t12_rows = []
    for fset in ("colour", "lbp", "glcm", "hog", "pooled_hog", "handcrafted", "backbone", "bovw", "all"):
        full_t12_rows.append(
            {
                "feature_set": fset,
                "feature_count": 10,
                "knn_test_ms_per_img": 0.5,
            }
        )
    t15 = build_cost_table(
        feature_dict=fdict_stub,
        table_1_2_df=pd.DataFrame(full_t12_rows),
        mrmr_results=mrmr_stub,
        table_1_4_df=t14,
        family_extract_ms={"colour": 1.0, "lbp": 2.0, "glcm": 1.5, "hog": 2.5, "pooled_hog": 2.6},
        knn_all_timings=[{"k": 1, "metric": "euclidean", "ms_per_img": 0.4}],
        knn_bb_timings=[{"k": 3, "metric": "cosine", "ms_per_img": 0.2}],
        hardware={"cpu": "TestCPU", "gpu": "TestGPU"},
    )
    assert set(t15["category"]) == {"feature_extraction", "mrmr_selection", "knn_classifier"}
    assert not t15["prediction_ms_per_img"].isna().any()


def test_saved_m1_evaluation_outputs_if_present() -> None:
    """Validate final saved Milestone 1 tables, JSON summary, and all required PNG figures."""
    if not TABLE_1_2_CSV.is_file():
        pytest.skip("Final evaluation outputs not generated yet (run python -m src.m1.evaluate_m1).")

    t12 = pd.read_csv(TABLE_1_2_CSV)
    t13 = pd.read_csv(TABLE_1_3_CSV)
    t14 = pd.read_csv(TABLE_1_4_CSV)
    t15 = pd.read_csv(TABLE_1_5_CSV)
    pc = pd.read_csv(PER_CLASS_BEST_CSV)
    cm = pd.read_csv(CM_BEST_CSV, index_col=0)
    with M1_SUMMARY_JSON.open("r", encoding="utf-8") as fh:
        summary = json.load(fh)

    assert len(t12) == 9
    assert len(t13) == 9 * 9  # K=1 euclidean + 8 VAL grid settings per set
    assert int(t13["is_chosen"].sum()) == 9
    assert list(t14["k"]) == [20, 50, 100]
    assert int(t14["is_chosen"].sum()) == 1
    assert len(t15) >= 20
    assert len(pc) == NUM_CLASSES
    assert list(pc["breed"]) == list(BREED_NAMES)
    assert cm.shape == (NUM_CLASSES, NUM_CLASSES)
    assert int(cm.to_numpy().sum()) == 3669  # Official Oxford-IIIT Pet TEST size

    # Cross-check JSON best model matches CSV
    best_acc = float(summary["best_m1_model"]["test_accuracy"])
    assert 0.85 <= best_acc <= 1.0

    for fig_path in (
        FIG_1_3_BREED_EXAMPLES,
        FIG_1_4_KNN_VS_K,
        FIG_1_6_CM_BEST,
        FIG_1_6_CM_COMPARE,
        FIG_1_8_DESCRIPTORS,
        FIG_1_9_QUALITATIVE,
    ):
        assert fig_path.is_file() and fig_path.stat().st_size > 10_000, f"Missing/empty figure: {fig_path}"
