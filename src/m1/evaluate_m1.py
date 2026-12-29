"""Stage 4 Final Evaluation of Milestone 1 (Tables 1.2–1.5, Confusion Matrices & Figures).

Milestone 1 Owner: Yasmine Ahmad Fergany (2200797)

Strictly enforces the anti-data-leakage protocol:
    - All hyperparameters (preprocessing, BoVW vocab k, mRMR k, K-NN K & metric) were
      selected using VAL only.
    - This script runs a single final evaluation on the locked TEST split for:
        * Table 1.2: 1-NN (Euclidean) and VAL-tuned K-NN across all 9 feature sets.
        * Table 1.3: Full K-NN VAL grid search + single TEST evaluation of chosen settings.
        * Table 1.4: mRMR k in {20, 50, 100} on VAL & TEST using ALL's chosen K-NN setting.
        * Table 1.5: Computational cost (extraction ms/img, memory MB, mRMR time, K-NN ms/img, hardware).
        * Per-class precision/recall/F1, 37x37 confusion matrices, and all required report figures.
"""

from __future__ import annotations

import json
from pathlib import Path
import platform
import time
from typing import Any, Callable, Sequence

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    BACKBONE_IMAGE_SIZE,
    BREED_NAMES,
    M1_FEATURES_DIR,
    M1_FIGURES_DIR,
    KNN_DISTANCES,
    KNN_K_VALUES,
    NUM_CLASSES,
    RAW_DATA_DIR,
    SEED,
    SPLITS_DIR,
    M1_TABLES_DIR,
    ensure_project_dirs,
    set_seed,
)
from src.m1.color_descriptors import (
    extract_color_features,
    extract_hue_histogram,
    extract_rgb_histograms,
)
from src.m1.feature_pipeline import (
    AVAILABLE_FEATURE_SETS,
    load_all_splits_for_feature_set,
    load_feature_dictionary,
    load_feature_set,
)
from src.m1.hog_descriptors import (
    compute_gradients,
    compute_hog_cells,
    extract_hog_features,
    extract_pooled_hog_features,
)
from src.m1.knn import (
    NearestNeighbourClassifier,
    StandardScalerNP,
    compute_accuracy,
    compute_confusion_matrix,
    compute_distance_matrix,
    compute_macro_f1,
    grid_search_knn,
    predict_from_distance_matrix,
)
from src.m1.mrmr_selection import MRMR_SELECTED_JSON, load_mrmr_results
from src.m1.preprocessing import PreprocessingConfig, load_rgb_image, preprocess_image
from src.m1.preprocessing_ablation import load_winning_preprocessing_config
from src.m1.texture_descriptors import (
    compute_lbp_map,
    extract_glcm_features,
    extract_lbp_features,
)
from src.splits import load_split

TABLE_1_2_CSV: Path = M1_TABLES_DIR / "table_1_2_feature_sets.csv"
TABLE_1_3_CSV: Path = M1_TABLES_DIR / "table_1_3_knn_grid.csv"
TABLE_1_4_CSV: Path = M1_TABLES_DIR / "table_1_4_mrmr.csv"
TABLE_1_5_CSV: Path = M1_TABLES_DIR / "table_1_5_cost.csv"
PER_CLASS_BEST_CSV: Path = M1_TABLES_DIR / "per_class_metrics_best_test.csv"
M1_SUMMARY_JSON: Path = M1_TABLES_DIR / "m1_evaluation_summary.json"
CM_BEST_CSV: Path = M1_TABLES_DIR / "cm_best_m1_test.csv"

FIG_1_3_BREED_EXAMPLES: Path = M1_FIGURES_DIR / "fig_1_3_handcrafted_breed_examples.png"
FIG_1_4_KNN_VS_K: Path = M1_FIGURES_DIR / "fig_1_4_knn_val_accuracy_vs_k.png"
FIG_1_6_CM_BEST: Path = M1_FIGURES_DIR / "fig_1_6_confusion_matrix_backbone_knn.png"
FIG_1_6_CM_COMPARE: Path = M1_FIGURES_DIR / "fig_1_6_confusion_matrices_comparison.png"
FIG_1_8_DESCRIPTORS: Path = M1_FIGURES_DIR / "fig_1_8_hog_lbp_keypoint_examples.png"
FIG_1_9_QUALITATIVE: Path = M1_FIGURES_DIR / "fig_1_9_test_correct_and_misclassified.png"

FeatureLoader = Callable[
    [str],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]


# %% [Block 1] Feature Sets 1-NN, K-NN VAL Grid, and Single TEST Evaluation (Tables 1.2 & 1.3)
# ---------------------------------------------------------------------------
def evaluate_feature_sets(
    feature_loader: FeatureLoader,
    feature_sets: Sequence[str] = AVAILABLE_FEATURE_SETS,
    k_values: Sequence[int] = KNN_K_VALUES,
    distances: Sequence[str] = KNN_DISTANCES,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Evaluate 1-NN (Euclidean) and VAL-tuned K-NN across feature sets; run TEST once."""
    table_1_2_rows: list[dict[str, Any]] = []
    table_1_3_rows: list[dict[str, Any]] = []
    confusion_matrices: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}
    per_set_knn_meta: dict[str, dict[str, Any]] = {}

    for fset in feature_sets:
        X_tr, y_tr, X_va, y_va, X_te, y_te = feature_loader(fset)
        dim = int(X_tr.shape[1])

        # 1. Pure-feature 1-NN Euclidean baseline (no hyperparameter tuning)
        clf_1nn = NearestNeighbourClassifier(k=1, metric="euclidean", standardize=True).fit(
            X_tr, y_tr
        )
        t0 = time.perf_counter()
        pred_1nn_val = clf_1nn.predict(X_va)
        val_1nn_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        pred_1nn_test = clf_1nn.predict(X_te)
        test_1nn_s = time.perf_counter() - t0

        acc_1nn_val = compute_accuracy(y_va, pred_1nn_val)
        f1_1nn_val = compute_macro_f1(y_va, pred_1nn_val, num_classes=num_classes)
        acc_1nn_test = compute_accuracy(y_te, pred_1nn_test)
        f1_1nn_test = compute_macro_f1(y_te, pred_1nn_test, num_classes=num_classes)

        # 2. K-NN grid search strictly on VAL
        gs = grid_search_knn(
            X_tr,
            y_tr,
            X_va,
            y_va,
            k_values=k_values,
            distances=distances,
            standardize=True,
            num_classes=num_classes,
        )
        chosen_k = int(gs["best"]["k"])
        chosen_metric = str(gs["best"]["metric"])
        knn_val_acc = float(gs["best"]["val_accuracy"])
        knn_val_f1 = float(gs["best"]["val_macro_f1"])

        # 3. Single locked TEST evaluation for the VAL-chosen K-NN setting
        clf_knn = NearestNeighbourClassifier(
            k=chosen_k, metric=chosen_metric, standardize=True
        ).fit(X_tr, y_tr)
        t0 = time.perf_counter()
        pred_knn_test = clf_knn.predict(X_te)
        test_knn_s = time.perf_counter() - t0

        knn_test_acc = compute_accuracy(y_te, pred_knn_test)
        knn_test_f1 = compute_macro_f1(y_te, pred_knn_test, num_classes=num_classes)
        cm_test = compute_confusion_matrix(y_te, pred_knn_test, num_classes=num_classes)

        confusion_matrices[fset] = cm_test
        test_predictions[fset] = pred_knn_test

        # Best Euclidean vs Cosine on VAL for distance comparison analysis
        euc_trials = [t for t in gs["trials"] if t["metric"] == "euclidean"]
        cos_trials = [t for t in gs["trials"] if t["metric"] == "cosine"]
        best_euc = max(euc_trials, key=lambda t: (t["val_accuracy"], t["val_macro_f1"]))
        best_cos = max(cos_trials, key=lambda t: (t["val_accuracy"], t["val_macro_f1"]))
        per_set_knn_meta[fset] = {
            "chosen_k": chosen_k,
            "chosen_metric": chosen_metric,
            "best_euclidean_k": int(best_euc["k"]),
            "best_euclidean_val_acc": float(best_euc["val_accuracy"]),
            "best_cosine_k": int(best_cos["k"]),
            "best_cosine_val_acc": float(best_cos["val_accuracy"]),
            "cosine_minus_euclidean_val": float(best_cos["val_accuracy"] - best_euc["val_accuracy"]),
            "knn_test_ms_per_img": round(test_knn_s * 1000.0 / len(y_te), 4),
        }

        table_1_2_rows.append(
            {
                "feature_set": fset,
                "feature_count": dim,
                "1nn_val_accuracy": round(acc_1nn_val, 6),
                "1nn_val_macro_f1": round(f1_1nn_val, 6),
                "1nn_test_accuracy": round(acc_1nn_test, 6),
                "1nn_test_macro_f1": round(f1_1nn_test, 6),
                "knn_chosen_k": chosen_k,
                "knn_chosen_metric": chosen_metric,
                "knn_val_accuracy": round(knn_val_acc, 6),
                "knn_val_macro_f1": round(knn_val_f1, 6),
                "knn_test_accuracy": round(knn_test_acc, 6),
                "knn_test_macro_f1": round(knn_test_f1, 6),
                "1nn_val_ms_per_img": round(val_1nn_s * 1000.0 / len(y_va), 4),
                "1nn_test_ms_per_img": round(test_1nn_s * 1000.0 / len(y_te), 4),
                "knn_test_ms_per_img": round(test_knn_s * 1000.0 / len(y_te), 4),
            }
        )

        # Include K=1 Euclidean plus all VAL grid trials into Table 1.3
        table_1_3_rows.append(
            {
                "feature_set": fset,
                "feature_count": dim,
                "k": 1,
                "metric": "euclidean",
                "val_accuracy": round(acc_1nn_val, 6),
                "val_macro_f1": round(f1_1nn_val, 6),
                "is_chosen": False,
                "test_accuracy_once": round(acc_1nn_test, 6),
                "test_macro_f1_once": round(f1_1nn_test, 6),
            }
        )
        for tr in gs["trials"]:
            is_best = int(tr["k"]) == chosen_k and str(tr["metric"]) == chosen_metric
            table_1_3_rows.append(
                {
                    "feature_set": fset,
                    "feature_count": dim,
                    "k": int(tr["k"]),
                    "metric": str(tr["metric"]),
                    "val_accuracy": round(float(tr["val_accuracy"]), 6),
                    "val_macro_f1": round(float(tr["val_macro_f1"]), 6),
                    "is_chosen": is_best,
                    "test_accuracy_once": round(knn_test_acc, 6) if is_best else np.nan,
                    "test_macro_f1_once": round(knn_test_f1, 6) if is_best else np.nan,
                }
            )

        print(
            f"[{fset:<11} D={dim:>4}] 1-NN VAL={acc_1nn_val * 100:5.2f}% TEST={acc_1nn_test * 100:5.2f}% | "
            f"K-NN (K={chosen_k:>2}, {chosen_metric:<9}) VAL={knn_val_acc * 100:5.2f}% "
            f"TEST={knn_test_acc * 100:5.2f}% (F1={knn_test_f1:.4f})",
            flush=True,
        )

    return {
        "table_1_2": pd.DataFrame(table_1_2_rows),
        "table_1_3": pd.DataFrame(table_1_3_rows),
        "confusion_matrices": confusion_matrices,
        "test_predictions": test_predictions,
        "per_set_knn_meta": per_set_knn_meta,
    }


# %% [Block 2] mRMR Final TEST Evaluation & Cost Breakdown (Tables 1.4 & 1.5)
# ---------------------------------------------------------------------------
def evaluate_mrmr_on_test(
    mrmr_results: dict[str, Any],
    X_train_all: np.ndarray,
    y_train: np.ndarray,
    X_test_all: np.ndarray,
    y_test: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Evaluate TRAIN-selected mRMR subsets (k in {20, 50, 100}) ONCE on locked TEST."""
    knn_k = int(mrmr_results["knn_setting_for_all"]["k"])
    knn_metric = str(mrmr_results["knn_setting_for_all"]["metric"])
    chosen_k = int(mrmr_results["chosen_k"])

    rows: list[dict[str, Any]] = []
    test_preds_by_k: dict[int, np.ndarray] = {}
    cms_by_k: dict[int, np.ndarray] = {}

    for tr in mrmr_results["trials"]:
        k_sub = int(tr["k"])
        idx = [int(i) for i in tr["selected_indices"]]

        # Original feature values of TRAIN-selected columns, standardised cleanly on TRAIN
        clf = NearestNeighbourClassifier(
            k=knn_k, metric=knn_metric, standardize=True
        ).fit(X_train_all[:, idx], y_train)
        t0 = time.perf_counter()
        y_pred_test = clf.predict(X_test_all[:, idx])
        test_pred_s = time.perf_counter() - t0

        test_acc = compute_accuracy(y_test, y_pred_test)
        test_f1 = compute_macro_f1(y_test, y_pred_test, num_classes=num_classes)
        cm = compute_confusion_matrix(y_test, y_pred_test, num_classes=num_classes)
        test_preds_by_k[k_sub] = y_pred_test
        cms_by_k[k_sub] = cm

        counts_m = tr["counts_per_method"]
        rows.append(
            {
                "k": k_sub,
                "is_chosen": k_sub == chosen_k,
                "knn_k": knn_k,
                "knn_metric": knn_metric,
                "val_accuracy": round(float(tr["val_accuracy"]), 6),
                "val_macro_f1": round(float(tr["val_macro_f1"]), 6),
                "test_accuracy": round(test_acc, 6),
                "test_macro_f1": round(test_f1, 6),
                "selection_time_s": round(float(tr["selection_time_s"]), 4),
                "val_ms_per_img": round(float(tr["ms_per_image"]), 4),
                "test_ms_per_img": round(test_pred_s * 1000.0 / len(y_test), 4),
                "selected_handcrafted": int(counts_m.get("handcrafted", 0)),
                "selected_backbone": int(counts_m.get("backbone", 0)),
                "selected_bovw": int(counts_m.get("bovw", 0)),
            }
        )
        print(
            f"[mRMR k={k_sub:>3}] VAL={float(tr['val_accuracy']) * 100:5.2f}% | "
            f"TEST={test_acc * 100:5.2f}% (F1={test_f1:.4f}) | select={float(tr['selection_time_s']):5.2f}s",
            flush=True,
        )

    return {
        "table_1_4": pd.DataFrame(rows),
        "test_predictions_by_k": test_preds_by_k,
        "confusion_matrices_by_k": cms_by_k,
    }


def get_hardware_summary() -> dict[str, str]:
    """Inspect CPU and CUDA GPU names for honest Table 1.5 cost reporting."""
    cpu_name = platform.processor() or platform.machine() or "CPU"
    gpu_name = "None"
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = str(torch.cuda.get_device_name(0))
    except ImportError:
        pass
    return {"cpu": cpu_name, "gpu": gpu_name}


def measure_handcrafted_family_timings(
    image_paths: Sequence[Path | str],
    preproc_config: PreprocessingConfig,
) -> dict[str, float]:
    """Measure per-image extraction latency (ms/img) for each handcrafted sub-family."""
    if not image_paths:
        raise ValueError("image_paths must not be empty.")
    prep_imgs = [preprocess_image(load_rgb_image(p), preproc_config) for p in image_paths]
    extractors: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "colour": extract_color_features,
        "lbp": extract_lbp_features,
        "glcm": extract_glcm_features,
        "hog": extract_hog_features,
        "pooled_hog": extract_pooled_hog_features,
    }
    timings: dict[str, float] = {}
    n_imgs = float(len(prep_imgs))
    for name, fn in extractors.items():
        t0 = time.perf_counter()
        for img in prep_imgs:
            fn(img)
        timings[name] = round((time.perf_counter() - t0) * 1000.0 / n_imgs, 4)
    return timings


def time_knn_across_k(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    k_values: Sequence[int] = (1, 3, 5, 9, 15),
    metric: str = "cosine",
) -> list[dict[str, Any]]:
    """Measure end-to-end K-NN prediction latency (ms/img) at each K on TEST."""
    scaler = StandardScalerNP().fit(X_train)
    X_tr_s = scaler.transform(X_train)
    X_te_s = scaler.transform(X_test)
    rows: list[dict[str, Any]] = []
    n_test = float(len(y_test))
    for k in k_values:
        # K=1 baseline always uses Euclidean per Milestone 1 Table 1.2/1.3 spec
        use_metric = "euclidean" if int(k) == 1 else metric
        t0 = time.perf_counter()
        for start in range(0, len(X_te_s), 256):
            batch = X_te_s[start : start + 256]
            dmat = compute_distance_matrix(batch, X_tr_s, metric=use_metric)
            predict_from_distance_matrix(dmat, y_train, k=int(k))
        elapsed_s = time.perf_counter() - t0
        rows.append(
            {
                "k": int(k),
                "metric": use_metric,
                "ms_per_img": round(elapsed_s * 1000.0 / n_test, 4),
            }
        )
    return rows


def build_cost_table(
    feature_dict: dict[str, Any],
    table_1_2_df: pd.DataFrame,
    mrmr_results: dict[str, Any],
    table_1_4_df: pd.DataFrame,
    family_extract_ms: dict[str, float],
    knn_all_timings: list[dict[str, Any]],
    knn_bb_timings: list[dict[str, Any]],
    hardware: dict[str, str],
) -> pd.DataFrame:
    """Assemble Table 1.5 comparing extraction, mRMR selection, and K-NN prediction costs."""
    cpu_label = f"CPU ({hardware['cpu']})"
    gpu_label = f"GPU ({hardware['gpu']})" if hardware["gpu"] != "None" else cpu_label

    # Cached split memory (float32 MB across TRAIN+VAL+TEST combined = 7,349 images)
    total_images = 7349
    method_extract_ms = feature_dict["extraction_time_ms_per_img"]
    t12_lookup = table_1_2_df.set_index("feature_set").to_dict("index")

    rows: list[dict[str, Any]] = []
    for fset in AVAILABLE_FEATURE_SETS:
        dim = int(t12_lookup[fset]["feature_count"])
        mem_mb = round(total_images * dim * 4.0 / (1024.0 ** 2), 2)
        if fset in family_extract_ms:
            ext_ms = family_extract_ms[fset]
            hw = cpu_label
        elif fset == "backbone":
            ext_ms = float(method_extract_ms["backbone"])
            hw = gpu_label
        else:
            ext_ms = float(method_extract_ms.get(fset, 0.0))
            hw = f"{cpu_label} + {gpu_label}" if fset == "all" else cpu_label

        rows.append(
            {
                "category": "feature_extraction",
                "item": fset,
                "feature_dim": dim,
                "extraction_ms_per_img": round(ext_ms, 4),
                "memory_mb_all_splits": mem_mb,
                "selection_time_s": np.nan,
                "prediction_ms_per_img": float(t12_lookup[fset]["knn_test_ms_per_img"]),
                "hardware": hw,
            }
        )

    t14_lookup = table_1_4_df.set_index("k").to_dict("index")
    for tr in mrmr_results["trials"]:
        k_sub = int(tr["k"])
        mem_mb = round(total_images * k_sub * 4.0 / (1024.0 ** 2), 3)
        rows.append(
            {
                "category": "mrmr_selection",
                "item": f"mrmr_k={k_sub}",
                "feature_dim": k_sub,
                "extraction_ms_per_img": float(method_extract_ms["all"]),
                "memory_mb_all_splits": mem_mb,
                "selection_time_s": round(float(tr["selection_time_s"]), 4),
                "prediction_ms_per_img": float(t14_lookup[k_sub]["test_ms_per_img"]),
                "hardware": cpu_label,
            }
        )

    for tag, dim, timing_list in (
        ("knn_all", int(t12_lookup["all"]["feature_count"]), knn_all_timings),
        ("knn_backbone", int(t12_lookup["backbone"]["feature_count"]), knn_bb_timings),
    ):
        mem_mb = round(total_images * dim * 4.0 / (1024.0 ** 2), 2)
        for entry in timing_list:
            rows.append(
                {
                    "category": "knn_classifier",
                    "item": f"{tag}_K={entry['k']}_{entry['metric']}",
                    "feature_dim": dim,
                    "extraction_ms_per_img": np.nan,
                    "memory_mb_all_splits": mem_mb,
                    "selection_time_s": np.nan,
                    "prediction_ms_per_img": float(entry["ms_per_img"]),
                    "hardware": cpu_label,
                }
            )

    return pd.DataFrame(rows)


# %% [Block 3] Per-Class Breed Metrics & Top Confused Pairs Analysis
# ---------------------------------------------------------------------------
def compute_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    breed_names: Sequence[str] = BREED_NAMES,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Compute per-breed precision/recall/F1 and top off-diagonal confused breed pairs."""
    num_classes = len(breed_names)
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)

    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted_total = cm.sum(axis=0).astype(np.float64)
    fp = predicted_total - tp
    fn = support - tp

    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0.0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0.0)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0.0,
    )

    per_class_rows: list[dict[str, Any]] = []
    for idx, bname in enumerate(breed_names):
        per_class_rows.append(
            {
                "class_idx": idx,
                "breed": bname,
                "support": int(support[idx]),
                "correct": int(tp[idx]),
                "precision": round(float(precision[idx]), 4),
                "recall": round(float(recall[idx]), 4),
                "f1_score": round(float(f1[idx]), 4),
            }
        )

    confused: list[dict[str, Any]] = []
    for r in range(num_classes):
        for c in range(num_classes):
            if r == c or cm[r, c] == 0:
                continue
            confused.append(
                {
                    "true_breed": breed_names[r],
                    "predicted_breed": breed_names[c],
                    "count": int(cm[r, c]),
                    "true_support": int(support[r]),
                    "error_rate_pct": round(float(cm[r, c]) * 100.0 / max(1.0, float(support[r])), 2),
                }
            )
    confused.sort(key=lambda d: (-d["count"], -d["error_rate_pct"]))
    return pd.DataFrame(per_class_rows), confused[:10]


# %% [Block 4] Report Figures & Qualitative Analysis Visualisations
# ---------------------------------------------------------------------------
def save_knn_val_curves_figure(
    table_1_3_df: pd.DataFrame,
    output_path: Path = FIG_1_4_KNN_VS_K,
) -> Path:
    """Plot VAL accuracy vs K for every feature set under Euclidean and Cosine distances."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), sharey=True)

    fsets = list(dict.fromkeys(table_1_3_df["feature_set"].tolist()))
    colors = plt.cm.tab10(np.linspace(0.0, 0.9, len(fsets)))

    for color, fset in zip(colors, fsets):
        sub = table_1_3_df[table_1_3_df["feature_set"] == fset]
        euc = sub[sub["metric"] == "euclidean"].sort_values("k")
        cos = sub[sub["metric"] == "cosine"].sort_values("k")
        lw = 2.4 if fset in ("backbone", "all", "handcrafted", "bovw") else 1.5
        alpha = 1.0 if fset in ("backbone", "all", "handcrafted", "bovw") else 0.78

        ax1.plot(
            euc["k"],
            euc["val_accuracy"] * 100.0,
            marker="o",
            linewidth=lw,
            alpha=alpha,
            color=color,
            label=fset,
        )
        ax2.plot(
            cos["k"],
            cos["val_accuracy"] * 100.0,
            marker="s",
            linewidth=lw,
            alpha=alpha,
            color=color,
            label=fset,
        )

    ax1.set_title("Euclidean Distance (K = 1, 3, 5, 9, 15)")
    ax1.set_xlabel("Number of Neighbours (K)")
    ax1.set_ylabel("VAL Accuracy (%)")
    ax1.set_xticks([1, 3, 5, 9, 15])
    ax1.grid(True, alpha=0.3)

    ax2.set_title("Cosine Distance (K = 3, 5, 9, 15)")
    ax2.set_xlabel("Number of Neighbours (K)")
    ax2.set_xticks([3, 5, 9, 15])
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9, title="Feature Set")

    fig.suptitle("K-NN VAL Accuracy Across All 9 Feature Sets", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_best_confusion_matrix_figure(
    cm: np.ndarray,
    title: str,
    breed_names: Sequence[str] = BREED_NAMES,
    output_path: Path = FIG_1_6_CM_BEST,
) -> Path:
    """Plot a full 37x37 row-normalised Confusion Matrix heatmap with breed labels."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm.astype(np.float64) / row_sums

    fig, ax = plt.subplots(figsize=(13.5, 11.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
    cbar.set_label("Row-Normalised Recall", fontsize=10)

    n_cls = len(breed_names)
    ax.set_xticks(np.arange(n_cls))
    ax.set_yticks(np.arange(n_cls))
    ax.set_xticklabels(breed_names, rotation=65, ha="right", fontsize=7.5)
    ax.set_yticklabels(breed_names, fontsize=7.5)
    ax.set_xlabel("Predicted Breed")
    ax.set_ylabel("True Breed")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    # Annotate counts >= 3 on the 37x37 grid for readability without visual clutter
    for r in range(n_cls):
        for c in range(n_cls):
            val = int(cm[r, c])
            if val >= 3:
                txt_color = "white" if cm_norm[r, c] > 0.52 else "#111111"
                ax.text(c, r, str(val), ha="center", va="center", color=txt_color, fontsize=6.5)

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_confusion_matrices_comparison_figure(
    cm_panels: Sequence[tuple[str, np.ndarray]],
    output_path: Path = FIG_1_6_CM_COMPARE,
) -> Path:
    """Plot a 2x2 comparison of normalized 37x37 confusion matrices across key methods."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.8))
    axes_flat = axes.ravel()

    last_im = None
    for idx, ax in enumerate(axes_flat):
        if idx >= len(cm_panels):
            ax.axis("off")
            continue
        title, cm = cm_panels[idx]
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_norm = cm.astype(np.float64) / row_sums
        last_im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Predicted Class Index (0–36)")
        ax.set_ylabel("True Class Index (0–36)")

    if last_im is not None:
        fig.subplots_adjust(right=0.88, hspace=0.30, wspace=0.24)
        cax = fig.add_axes([0.90, 0.15, 0.02, 0.70])
        cbar = fig.colorbar(last_im, cax=cax)
        cbar.set_label("Row-Normalised Recall")

    fig.suptitle(
        "TEST 37x37 Confusion Matrices Across Feature Extraction Methods",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _pick_breed_sample_rows(
    df: pd.DataFrame,
    preferred_breeds: Sequence[str] = ("Bengal", "Bombay", "Samoyed"),
) -> pd.DataFrame:
    """Select one deterministic sample row for each preferred breed (with fallback)."""
    rows: list[pd.Series] = []
    used_indices: set[int] = set()
    for breed in preferred_breeds:
        sub = df[df["breed"] == breed]
        if not sub.empty:
            rows.append(sub.iloc[0])
            used_indices.add(int(sub.index[0]))
    if len(rows) < 3:
        for idx, row in df.iterrows():
            if int(idx) not in used_indices:
                rows.append(row)
                used_indices.add(int(idx))
                if len(rows) == 3:
                    break
    return pd.DataFrame(rows)


def save_handcrafted_breed_examples_figure(
    train_df: pd.DataFrame,
    preproc_config: PreprocessingConfig,
    output_path: Path = FIG_1_3_BREED_EXAMPLES,
) -> Path:
    """Plot RGB/Hue histograms, Uniform LBP histograms, and GLCM stats for 3 different breeds."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    samples = _pick_breed_sample_rows(train_df, ("Bengal", "Bombay", "Samoyed"))
    n_rows = len(samples)

    fig, axes = plt.subplots(n_rows, 4, figsize=(15.5, 3.6 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    stat_names = ("Contrast", "Homogeneity", "Energy", "Correlation", "Entropy")

    for r, (_, row) in enumerate(samples.iterrows()):
        raw_rgb = load_rgb_image(row["abs_image_path"])
        proc = preprocess_image(raw_rgb, preproc_config)
        proc_u8 = np.clip(proc, 0.0, 255.0).astype(np.uint8)

        rgb_hist = extract_rgb_histograms(proc, num_bins=16).reshape(3, 16)
        hue_hist = extract_hue_histogram(proc, num_bins=36)
        lbp_global = extract_lbp_features(proc)[:59]
        glcm_vec = extract_glcm_features(proc).reshape(8, 5)
        glcm_means = glcm_vec.mean(axis=0)

        axes[r, 0].imshow(proc_u8)
        axes[r, 0].set_title(f"{row['breed']} ({row['species']})\n64x64 Input", fontsize=9.5)
        axes[r, 0].axis("off")

        x_rgb = np.arange(16)
        for ch_idx, (cname, col) in enumerate((("R", "#d62728"), ("G", "#2ca02c"), ("B", "#1f77b4"))):
            axes[r, 1].plot(x_rgb, rgb_hist[ch_idx], color=col, linewidth=1.6, label=cname)
        ax_hue = axes[r, 1].twinx()
        ax_hue.plot(np.linspace(0, 15, 36), hue_hist, color="#ff7f0e", linestyle="--", alpha=0.85, label="Hue")
        ax_hue.set_yticks([])
        axes[r, 1].set_title("Family A: RGB (16b) & Hue (36b)", fontsize=9.5)
        axes[r, 1].set_xlabel("Bin")
        axes[r, 1].set_ylabel("L1 Density")
        axes[r, 1].grid(True, alpha=0.25)
        if r == 0:
            h1, l1 = axes[r, 1].get_legend_handles_labels()
            h2, l2 = ax_hue.get_legend_handles_labels()
            axes[r, 1].legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.2)

        axes[r, 2].bar(np.arange(59), lbp_global, color="#4c72b0", width=0.85)
        axes[r, 2].set_title("Family B: Global Uniform LBP (59 bins)", fontsize=9.5)
        axes[r, 2].set_xlabel("LBP Code Bin")
        axes[r, 2].set_ylabel("L1 Density")
        axes[r, 2].grid(axis="y", alpha=0.25)

        axes[r, 3].axis("off")
        lines = ["Family B: Mean GLCM (d∈{1,2}, 4θ)", "-" * 34]
        for sname, sval in zip(stat_names, glcm_means):
            lines.append(f"{sname:<13}: {sval:8.4f}")
        axes[r, 3].text(
            0.05,
            0.5,
            "\n".join(lines),
            va="center",
            ha="left",
            family="monospace",
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f5f7fa", "edgecolor": "#cccccc"},
        )

    fig.suptitle(
        "Colour, Uniform LBP Histograms & GLCM Statistics Across 3 Pet Breeds",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _draw_hog_cell_glyphs(ax: plt.Axes, mag: np.ndarray, cell_hists: np.ndarray, cell_size: int = 16) -> None:
    """Overlay HOG cell dominant orientation segments onto gradient magnitude image."""
    ax.imshow(mag, cmap="gray")
    ny, nx, nbins = cell_hists.shape
    max_energy = float(cell_hists.max()) if cell_hists.size else 1.0
    max_energy = max(max_energy, 1e-6)
    angles_rad = np.deg2rad((np.arange(nbins) + 0.5) * (180.0 / nbins))

    for cy in range(ny):
        yc = (cy + 0.5) * cell_size
        for cx in range(nx):
            xc = (cx + 0.5) * cell_size
            hist = cell_hists[cy, cx]
            for b in range(nbins):
                strength = float(hist[b]) / max_energy
                if strength < 0.08:
                    continue
                rad = angles_rad[b]
                dx = (cell_size * 0.42) * np.cos(rad) * min(1.0, strength * 1.4)
                dy = (cell_size * 0.42) * np.sin(rad) * min(1.0, strength * 1.4)
                ax.plot([xc - dx, xc + dx], [yc - dy, yc + dy], color="#ffdd33", linewidth=1.1, alpha=min(1.0, 0.35 + strength))


def save_hog_lbp_keypoint_examples_figure(
    train_df: pd.DataFrame,
    preproc_config: PreprocessingConfig,
    output_path: Path = FIG_1_8_DESCRIPTORS,
) -> Path:
    """Save visualisations of Original, LBP Grid, HOG Cell Orientations, and SIFT Keypoints."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    samples = _pick_breed_sample_rows(train_df, ("Abyssinian", "Bengal", "Samoyed"))
    n_rows = len(samples)

    fig, axes = plt.subplots(n_rows, 4, figsize=(15.0, 3.6 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    sift = cv2.SIFT_create()

    for r, (_, row) in enumerate(samples.iterrows()):
        raw_rgb = load_rgb_image(row["abs_image_path"])
        proc = preprocess_image(raw_rgb, preproc_config)
        proc_u8 = np.clip(proc, 0.0, 255.0).astype(np.uint8)

        # LBP map + 4x4 grid lines
        lbp_map = compute_lbp_map(proc)
        # HOG magnitude & cell orientation vectors
        _, _, mag, _ = compute_gradients(proc)
        cell_hists = compute_hog_cells(proc, cell_size=(16, 16), nbins=9)

        # SIFT keypoints on 224x224 RGB image
        rgb_224 = cv2.resize(raw_rgb, (BACKBONE_IMAGE_SIZE, BACKBONE_IMAGE_SIZE), interpolation=cv2.INTER_CUBIC)
        gray_224 = cv2.cvtColor(rgb_224, cv2.COLOR_RGB2GRAY)
        kps, _ = sift.detectAndCompute(gray_224, None)
        kps_tuple = tuple(kps or ())
        kp_vis = cv2.drawKeypoints(
            rgb_224,
            list(kps_tuple[:200]),
            None,
            color=(0, 255, 80),
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )

        axes[r, 0].imshow(proc_u8)
        axes[r, 0].set_title(f"{row['breed']}\n64x64 Preprocessed", fontsize=9.5)
        axes[r, 0].axis("off")

        axes[r, 1].imshow(lbp_map, cmap="viridis")
        h, w = lbp_map.shape
        for g in range(1, 4):
            axes[r, 1].axhline(g * h / 4.0, color="white", linestyle="--", linewidth=0.9, alpha=0.8)
            axes[r, 1].axvline(g * w / 4.0, color="white", linestyle="--", linewidth=0.9, alpha=0.8)
        axes[r, 1].set_title("Uniform LBP Map + 4x4 Grid", fontsize=9.5)
        axes[r, 1].axis("off")

        _draw_hog_cell_glyphs(axes[r, 2], mag, cell_hists, cell_size=16)
        axes[r, 2].set_title("HOG Magnitude & 16x16 Cell Glyphs", fontsize=9.5)
        axes[r, 2].axis("off")

        axes[r, 3].imshow(kp_vis)
        axes[r, 3].set_title(f"SIFT Keypoints (224x224, n={len(kps_tuple)})", fontsize=9.5)
        axes[r, 3].axis("off")

    fig.suptitle(
        "Example Pet Images with Uniform LBP, HOG Cell Orientations, and SIFT Keypoints",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_test_qualitative_figure(
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    breed_names: Sequence[str] = BREED_NAMES,
    output_path: Path = FIG_1_9_QUALITATIVE,
) -> Path:
    """Save a 2x4 panel of 4 correctly classified and 4 misclassified TEST images."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    correct_idx = np.where(y_test == y_pred)[0]
    wrong_idx = np.where(y_test != y_pred)[0]

    # Pick diverse classes for both rows
    chosen_correct: list[int] = []
    seen_c_cls: set[int] = set()
    for idx in correct_idx:
        lbl = int(y_test[idx])
        if lbl not in seen_c_cls:
            chosen_correct.append(int(idx))
            seen_c_cls.add(lbl)
            if len(chosen_correct) == 4:
                break

    chosen_wrong: list[int] = []
    seen_w_true_cls: set[int] = set()
    for idx in wrong_idx:
        t_lbl = int(y_test[idx])
        if t_lbl not in seen_w_true_cls:
            chosen_wrong.append(int(idx))
            seen_w_true_cls.add(t_lbl)
            if len(chosen_wrong) == 4:
                break
    if len(chosen_wrong) < 4:
        for idx in wrong_idx:
            if int(idx) not in chosen_wrong:
                chosen_wrong.append(int(idx))
                if len(chosen_wrong) == 4:
                    break

    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.2))
    for col, idx in enumerate(chosen_correct):
        img = load_rgb_image(test_df.iloc[idx]["abs_image_path"])
        axes[0, col].imshow(img)
        tname = breed_names[int(y_test[idx])]
        pname = breed_names[int(y_pred[idx])]
        axes[0, col].set_title(f"CORRECT\nTrue: {tname}\nPred: {pname}", fontsize=8.5, color="#1a7f37")
        axes[0, col].axis("off")

    for col in range(len(chosen_correct), 4):
        axes[0, col].axis("off")

    for col, idx in enumerate(chosen_wrong):
        img = load_rgb_image(test_df.iloc[idx]["abs_image_path"])
        axes[1, col].imshow(img)
        tname = breed_names[int(y_test[idx])]
        pname = breed_names[int(y_pred[idx])]
        axes[1, col].set_title(f"MISCLASSIFIED\nTrue: {tname}\nPred: {pname}", fontsize=8.5, color="#cf222e")
        axes[1, col].axis("off")

    for col in range(len(chosen_wrong), 4):
        axes[1, col].axis("off")

    fig.suptitle(
        "Qualitative TEST Examples: Best Milestone 1 Classifier (Correct vs Misclassified)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


# %% [Block 5] Full Pipeline Runner & CLI
# ---------------------------------------------------------------------------
def run_full_m1_evaluation(
    features_dir: Path = M1_FEATURES_DIR,
    splits_dir: Path = SPLITS_DIR,
    raw_dir: Path = RAW_DATA_DIR,
    tables_dir: Path = M1_TABLES_DIR,
    figures_dir: Path = M1_FIGURES_DIR,
    timing_sample_size: int = 100,
) -> dict[str, Any]:
    """Execute the complete Milestone 1 final evaluation and save all tables and figures."""
    set_seed(SEED)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    fdict = load_feature_dictionary(features_dir=features_dir)
    mrmr_results = load_mrmr_results(json_path=features_dir / MRMR_SELECTED_JSON.name)
    preproc_cfg = load_winning_preprocessing_config(tables_dir / "winning_preprocessing.json")

    train_df = load_split("train", splits_dir=splits_dir, raw_dir=raw_dir, resolve_paths=True)
    test_df = load_split("test", splits_dir=splits_dir, raw_dir=raw_dir, resolve_paths=True)

    def _loader(fset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return load_all_splits_for_feature_set(fset, features_dir=features_dir)

    print("=== [1/4] Evaluating Table 1.2 & Table 1.3 across all 9 feature sets ===", flush=True)
    fs_eval = evaluate_feature_sets(_loader, num_classes=NUM_CLASSES)
    table_1_2_df: pd.DataFrame = fs_eval["table_1_2"]
    table_1_3_df: pd.DataFrame = fs_eval["table_1_3"]

    print("\n=== [2/4] Evaluating Table 1.4 (mRMR k in {20, 50, 100}) ONCE on TEST ===", flush=True)
    X_tr_all, y_tr_all = load_feature_set("all", "train", features_dir=features_dir)
    X_te_all, y_te_all = load_feature_set("all", "test", features_dir=features_dir)
    mrmr_eval = evaluate_mrmr_on_test(
        mrmr_results,
        X_train_all=X_tr_all,
        y_train=y_tr_all,
        X_test_all=X_te_all,
        y_test=y_te_all,
        num_classes=NUM_CLASSES,
    )
    table_1_4_df: pd.DataFrame = mrmr_eval["table_1_4"]

    print("\n=== [3/4] Measuring Table 1.5 Cost Breakdown & Per-Class Metrics ===", flush=True)
    sample_paths = train_df["abs_image_path"].iloc[:timing_sample_size].tolist()
    family_ms = measure_handcrafted_family_timings(sample_paths, preproc_cfg)
    X_tr_bb, y_tr_bb = load_feature_set("backbone", "train", features_dir=features_dir)
    X_te_bb, y_te_bb = load_feature_set("backbone", "test", features_dir=features_dir)

    all_knn_metric = str(fs_eval["per_set_knn_meta"]["all"]["chosen_metric"])
    bb_knn_metric = str(fs_eval["per_set_knn_meta"]["backbone"]["chosen_metric"])
    knn_all_timings = time_knn_across_k(X_tr_all, y_tr_all, X_te_all, y_te_all, metric=all_knn_metric)
    knn_bb_timings = time_knn_across_k(X_tr_bb, y_tr_bb, X_te_bb, y_te_bb, metric=bb_knn_metric)
    hardware = get_hardware_summary()

    table_1_5_df = build_cost_table(
        feature_dict=fdict,
        table_1_2_df=table_1_2_df,
        mrmr_results=mrmr_results,
        table_1_4_df=table_1_4_df,
        family_extract_ms=family_ms,
        knn_all_timings=knn_all_timings,
        knn_bb_timings=knn_bb_timings,
        hardware=hardware,
    )

    # Identify best overall Milestone 1 model by VAL accuracy (backbone vs mRMR k* vs all)
    best_t12_row = table_1_2_df.sort_values(["knn_val_accuracy", "knn_val_macro_f1"], ascending=False).iloc[0]
    best_t14_row = table_1_4_df.sort_values(["val_accuracy", "val_macro_f1"], ascending=False).iloc[0]
    if float(best_t12_row["knn_val_accuracy"]) >= float(best_t14_row["val_accuracy"]):
        best_model_name = str(best_t12_row["feature_set"])
        best_k = int(best_t12_row["knn_chosen_k"])
        best_metric = str(best_t12_row["knn_chosen_metric"])
        best_val_acc = float(best_t12_row["knn_val_accuracy"])
        best_test_acc = float(best_t12_row["knn_test_accuracy"])
        best_test_f1 = float(best_t12_row["knn_test_macro_f1"])
        best_cm = fs_eval["confusion_matrices"][best_model_name]
        best_preds = fs_eval["test_predictions"][best_model_name]
    else:
        best_k_mrmr = int(best_t14_row["k"])
        best_model_name = f"mrmr_k{best_k_mrmr}"
        best_k = int(best_t14_row["knn_k"])
        best_metric = str(best_t14_row["knn_metric"])
        best_val_acc = float(best_t14_row["val_accuracy"])
        best_test_acc = float(best_t14_row["test_accuracy"])
        best_test_f1 = float(best_t14_row["test_macro_f1"])
        best_cm = mrmr_eval["confusion_matrices_by_k"][best_k_mrmr]
        best_preds = mrmr_eval["test_predictions_by_k"][best_k_mrmr]

    per_class_df, top_confused = compute_per_class_metrics(y_te_all, best_preds, breed_names=BREED_NAMES)

    # Save CSV tables
    table_1_2_df.to_csv(tables_dir / TABLE_1_2_CSV.name, index=False)
    table_1_3_df.to_csv(tables_dir / TABLE_1_3_CSV.name, index=False)
    table_1_4_df.to_csv(tables_dir / TABLE_1_4_CSV.name, index=False)
    table_1_5_df.to_csv(tables_dir / TABLE_1_5_CSV.name, index=False)
    per_class_df.to_csv(tables_dir / PER_CLASS_BEST_CSV.name, index=False)
    pd.DataFrame(best_cm, index=BREED_NAMES, columns=BREED_NAMES).to_csv(tables_dir / CM_BEST_CSV.name)

    print("\n=== [4/4] Generating Report Figures ===", flush=True)
    save_handcrafted_breed_examples_figure(train_df, preproc_cfg, output_path=figures_dir / FIG_1_3_BREED_EXAMPLES.name)
    save_knn_val_curves_figure(table_1_3_df, output_path=figures_dir / FIG_1_4_KNN_VS_K.name)

    bb_row = table_1_2_df[table_1_2_df["feature_set"] == "backbone"].iloc[0]
    save_best_confusion_matrix_figure(
        fs_eval["confusion_matrices"]["backbone"],
        title=(
            f"37x37 TEST Confusion Matrix — Backbone Swin-Tiny K-NN "
            f"(K={int(bb_row['knn_chosen_k'])}, {bb_row['knn_chosen_metric']}, "
            f"Acc={float(bb_row['knn_test_accuracy']) * 100:.2f}%, "
            f"Macro-F1={float(bb_row['knn_test_macro_f1']):.4f})"
        ),
        output_path=figures_dir / FIG_1_6_CM_BEST.name,
    )

    mrmr_chosen_k = int(mrmr_results["chosen_k"])
    mrmr_row = table_1_4_df[table_1_4_df["k"] == mrmr_chosen_k].iloc[0]
    hc_row = table_1_2_df[table_1_2_df["feature_set"] == "handcrafted"].iloc[0]
    bv_row = table_1_2_df[table_1_2_df["feature_set"] == "bovw"].iloc[0]
    save_confusion_matrices_comparison_figure(
        cm_panels=[
            (
                f"Handcrafted K-NN ({float(hc_row['knn_test_accuracy']) * 100:.2f}%)",
                fs_eval["confusion_matrices"]["handcrafted"],
            ),
            (
                f"BoVW SIFT K-NN ({float(bv_row['knn_test_accuracy']) * 100:.2f}%)",
                fs_eval["confusion_matrices"]["bovw"],
            ),
            (
                f"mRMR k={mrmr_chosen_k} K-NN ({float(mrmr_row['test_accuracy']) * 100:.2f}%)",
                mrmr_eval["confusion_matrices_by_k"][mrmr_chosen_k],
            ),
            (
                f"Backbone Swin-Tiny K-NN ({float(bb_row['knn_test_accuracy']) * 100:.2f}%)",
                fs_eval["confusion_matrices"]["backbone"],
            ),
        ],
        output_path=figures_dir / FIG_1_6_CM_COMPARE.name,
    )

    save_hog_lbp_keypoint_examples_figure(train_df, preproc_cfg, output_path=figures_dir / FIG_1_8_DESCRIPTORS.name)
    save_test_qualitative_figure(
        test_df,
        y_te_all,
        best_preds,
        breed_names=BREED_NAMES,
        output_path=figures_dir / FIG_1_9_QUALITATIVE.name,
    )

    summary = {
        "seed": SEED,
        "hardware": hardware,
        "best_m1_model": {
            "feature_set": best_model_name,
            "knn_k": best_k,
            "knn_metric": best_metric,
            "val_accuracy": best_val_acc,
            "test_accuracy": best_test_acc,
            "test_macro_f1": best_test_f1,
        },
        "distance_comparison_val": fs_eval["per_set_knn_meta"],
        "handcrafted_family_ms_per_img": family_ms,
        "top_10_confused_breed_pairs": top_confused,
        "best_3_breeds_test": per_class_df.sort_values(["f1_score", "recall"], ascending=False)
        .head(3)
        .to_dict("records"),
        "worst_3_breeds_test": per_class_df.sort_values(["f1_score", "recall"], ascending=True)
        .head(3)
        .to_dict("records"),
    }
    with (tables_dir / M1_SUMMARY_JSON.name).open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


def main() -> None:
    """CLI entrypoint to run the final Milestone 1 evaluation once."""
    ensure_project_dirs()
    summary = run_full_m1_evaluation()
    best = summary["best_m1_model"]
    print(
        f"\nMilestone 1 Complete -> Best Model: {best['feature_set']} "
        f"(K={best['knn_k']}, {best['knn_metric']}) | "
        f"VAL={best['val_accuracy'] * 100:.2f}% | "
        f"TEST={best['test_accuracy'] * 100:.2f}% | Macro-F1={best['test_macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
