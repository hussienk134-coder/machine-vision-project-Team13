"""Stage 3 Feature Selection with mRMR (Minimum Redundancy Maximum Relevance).

Milestone 1 Owner: Tarek Elsayed Mohamed Elsawy (2200651)

Uses mrmr_selection==0.2.8 (mrmr.mrmr_classif):
    - Relevance measure: ANOVA F-statistic ('f') between each feature and class label.
    - Redundancy measure: Mean absolute Pearson correlation ('c', denominator='mean')
      with features already selected.
    - Combination rule: Ratio (FCQ: relevance / mean_redundancy).

Fits strictly on TRAIN features of ALL, evaluates k in {20, 50, 100} on VAL using the
K-NN setting chosen for ALL on VAL, and records selected features per method.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import time
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mrmr import mrmr_classif
import numpy as np
import pandas as pd

from src.config import (
    M1_FEATURES_DIR,
    M1_FIGURES_DIR,
    KNN_DISTANCES,
    KNN_K_VALUES,
    MRMR_K_VALUES,
    NUM_CLASSES,
    SEED,
    ensure_project_dirs,
    set_seed,
)
from src.m1.feature_pipeline import load_feature_dictionary, load_feature_set
from src.m1.knn import (
    NearestNeighbourClassifier,
    compute_accuracy,
    compute_macro_f1,
    grid_search_knn,
)

MRMR_SELECTED_JSON: Path = M1_FEATURES_DIR / "mrmr_selected_features.json"
FIG_MRMR_VAL_PATH: Path = M1_FIGURES_DIR / "fig_1_mrmr_val_accuracy.png"


# %% [Block 1] mRMR Metadata & TRAIN-Only Selector Fitting
# ---------------------------------------------------------------------------
def get_mrmr_library_info() -> dict[str, str]:
    """Return exact mRMR library version and scoring formulation for the report."""
    try:
        pkg_version = importlib.metadata.version("mrmr_selection")
    except importlib.metadata.PackageNotFoundError:
        pkg_version = "unknown"
    return {
        "package": "mrmr_selection",
        "function": "mrmr.mrmr_classif",
        "version": pkg_version,
        "relevance_measure": "ANOVA F-statistic (relevance='f')",
        "redundancy_measure": "Mean absolute Pearson correlation (redundancy='c', denominator='mean')",
        "combination_rule": "Ratio (FCQ: relevance / mean_abs_correlation)",
    }


def fit_mrmr_on_train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: Sequence[str],
    k: int,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Fit mrmr_classif strictly on TRAIN features and return selected indices and timing."""
    if X_train.ndim != 2 or X_train.shape[0] != len(y_train):
        raise ValueError("X_train and y_train shapes do not match.")
    if len(feature_names) != X_train.shape[1]:
        raise ValueError(
            f"feature_names length ({len(feature_names)}) != X_train cols ({X_train.shape[1]})."
        )
    if k < 1 or k > X_train.shape[1]:
        raise ValueError(f"k must be in [1, {X_train.shape[1]}], got {k}.")

    name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
    X_df = pd.DataFrame(X_train, columns=list(feature_names))
    y_ser = pd.Series(y_train)

    t0 = time.perf_counter()
    selected_names, relevance_ser, _ = mrmr_classif(
        X=X_df,
        y=y_ser,
        K=int(k),
        relevance="f",
        redundancy="c",
        denominator="mean",
        return_scores=True,
        n_jobs=n_jobs,
        show_progress=False,
    )
    selection_time_s = time.perf_counter() - t0

    selected_indices = [name_to_idx[name] for name in selected_names]
    rel_scores = {
        name: round(float(relevance_ser.get(name, 0.0)), 4) for name in selected_names
    }
    return {
        "k": int(len(selected_indices)),
        "selected_names": list(selected_names),
        "selected_indices": selected_indices,
        "relevance_scores": rel_scores,
        "selection_time_s": round(selection_time_s, 4),
    }


# %% [Block 2] Selected Feature Interpretation & Method Breakdown
# ---------------------------------------------------------------------------
def summarize_selected_features(
    selected_names: Sequence[str],
    relevance_scores: dict[str, float],
    feature_dict: dict[str, Any],
) -> dict[str, Any]:
    """Map selected feature names back to feature_dictionary.json methods and families."""
    col_lookup = {col["name"]: col for col in feature_dict["columns"]}
    counts_per_method: dict[str, int] = {"handcrafted": 0, "backbone": 0, "bovw": 0}
    counts_per_family: dict[str, int] = {
        "colour": 0,
        "lbp": 0,
        "glcm": 0,
        "hog": 0,
        "pooled_hog": 0,
        "swin_tiny": 0,
        "sift_bovw": 0,
    }

    details: list[dict[str, Any]] = []
    for rank, name in enumerate(selected_names, start=1):
        meta = col_lookup[name]
        method = str(meta["method"])
        family = str(meta["family"])
        counts_per_method[method] = counts_per_method.get(method, 0) + 1
        counts_per_family[family] = counts_per_family.get(family, 0) + 1
        details.append(
            {
                "rank": rank,
                "index": int(meta["index"]),
                "name": name,
                "method": method,
                "family": family,
                "how_computed": meta["how_computed"],
                "relevance_score": float(relevance_scores.get(name, 0.0)),
            }
        )

    return {
        "counts_per_method": counts_per_method,
        "counts_per_family": counts_per_family,
        "features": details,
    }


# %% [Block 3] VAL Evaluation Across k in {20, 50, 100}
# ---------------------------------------------------------------------------
def run_mrmr_val_selection(
    X_train_all: np.ndarray,
    y_train: np.ndarray,
    X_val_all: np.ndarray,
    y_val: np.ndarray,
    feature_dict: dict[str, Any],
    k_values: Sequence[int] = MRMR_K_VALUES,
    knn_k: int | None = None,
    knn_metric: str | None = None,
    num_classes: int = NUM_CLASSES,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Run mRMR for each k on TRAIN, evaluate original values on VAL, and pick best k*."""
    if knn_k is None or knn_metric is None:
        gs_all = grid_search_knn(
            X_train_all,
            y_train,
            X_val_all,
            y_val,
            k_values=KNN_K_VALUES,
            distances=KNN_DISTANCES,
            standardize=True,
            num_classes=num_classes,
        )
        chosen_knn_k = int(gs_all["best"]["k"])
        chosen_knn_metric = str(gs_all["best"]["metric"])
        all_val_acc = float(gs_all["best"]["val_accuracy"])
        all_val_f1 = float(gs_all["best"]["val_macro_f1"])
    else:
        chosen_knn_k = int(knn_k)
        chosen_knn_metric = str(knn_metric)
        clf_all = NearestNeighbourClassifier(
            k=chosen_knn_k, metric=chosen_knn_metric, standardize=True
        ).fit(X_train_all, y_train)
        pred_all = clf_all.predict(X_val_all)
        all_val_acc = compute_accuracy(y_val, pred_all)
        all_val_f1 = compute_macro_f1(y_val, pred_all, num_classes=num_classes)

    feature_names = [col["name"] for col in feature_dict["columns"]]
    trials: list[dict[str, Any]] = []

    for k in k_values:
        sel = fit_mrmr_on_train(
            X_train_all,
            y_train,
            feature_names=feature_names,
            k=int(k),
            n_jobs=n_jobs,
        )
        idx = sel["selected_indices"]

        # Feed original (unmodified) values of selected features to K-NN
        X_tr_sub = X_train_all[:, idx]
        X_va_sub = X_val_all[:, idx]

        t_pred0 = time.perf_counter()
        clf = NearestNeighbourClassifier(
            k=chosen_knn_k, metric=chosen_knn_metric, standardize=True
        ).fit(X_tr_sub, y_train)
        y_pred = clf.predict(X_va_sub)
        pred_time_s = time.perf_counter() - t_pred0

        val_acc = compute_accuracy(y_val, y_pred)
        val_f1 = compute_macro_f1(y_val, y_pred, num_classes=num_classes)
        interp = summarize_selected_features(
            sel["selected_names"], sel["relevance_scores"], feature_dict
        )

        trial = {
            "k": int(k),
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "selection_time_s": sel["selection_time_s"],
            "prediction_time_s": round(pred_time_s, 4),
            "ms_per_image": round(pred_time_s * 1000.0 / len(y_val), 3),
            "counts_per_method": interp["counts_per_method"],
            "counts_per_family": interp["counts_per_family"],
            "selected_indices": idx,
            "selected_names": sel["selected_names"],
            "features": interp["features"],
        }
        trials.append(trial)
        print(
            f"[mRMR k={int(k):>3}] VAL Acc={val_acc * 100:5.2f}% | "
            f"Macro-F1={val_f1:.4f} | select={sel['selection_time_s']:5.2f}s | "
            f"methods={interp['counts_per_method']}",
            flush=True,
        )

    best_trial = max(trials, key=lambda t: (t["val_accuracy"], t["val_macro_f1"], -t["k"]))
    return {
        "seed": SEED,
        "library": get_mrmr_library_info(),
        "knn_setting_for_all": {
            "k": chosen_knn_k,
            "metric": chosen_knn_metric,
            "all_features_dim": int(X_train_all.shape[1]),
            "all_val_accuracy": all_val_acc,
            "all_val_macro_f1": all_val_f1,
        },
        "chosen_k": int(best_trial["k"]),
        "trials": trials,
    }


# %% [Block 4] Save Outputs, Figure, Loader, and CLI
# ---------------------------------------------------------------------------
def save_mrmr_val_figure(
    mrmr_results: dict[str, Any],
    output_path: Path = FIG_MRMR_VAL_PATH,
) -> Path:
    """Plot VAL accuracy vs k for mRMR alongside selected feature counts per method."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    trials = mrmr_results["trials"]
    k_vals = [t["k"] for t in trials]
    accs = [t["val_accuracy"] * 100.0 for t in trials]
    all_acc = mrmr_results["knn_setting_for_all"]["all_val_accuracy"] * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))

    ax1.plot(k_vals, accs, marker="o", linewidth=2.2, color="#1f77b4", label="mRMR Selected")
    for kv, av in zip(k_vals, accs):
        ax1.annotate(f"{av:.2f}%", (kv, av), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax1.axhline(all_acc, color="#ff7f0e", linestyle="--", label=f"ALL ({mrmr_results['knn_setting_for_all']['all_features_dim']} dims): {all_acc:.2f}%")
    ax1.set_title("VAL Accuracy vs mRMR k")
    ax1.set_xlabel("Number of Selected Features (k)")
    ax1.set_ylabel("VAL Accuracy (%)")
    ax1.set_xticks(k_vals)
    ax1.set_ylim(max(0.0, min(accs + [all_acc]) - 5.0), min(100.0, max(accs + [all_acc]) + 5.0))
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    x = np.arange(len(k_vals))
    hc_counts = np.array([t["counts_per_method"].get("handcrafted", 0) for t in trials])
    bb_counts = np.array([t["counts_per_method"].get("backbone", 0) for t in trials])
    bv_counts = np.array([t["counts_per_method"].get("bovw", 0) for t in trials])

    ax2.bar(x, bb_counts, width=0.5, label="Backbone (Swin-Tiny)", color="#2ca02c")
    ax2.bar(x, hc_counts, width=0.5, bottom=bb_counts, label="Handcrafted", color="#1f77b4")
    ax2.bar(x, bv_counts, width=0.5, bottom=bb_counts + hc_counts, label="BoVW (SIFT)", color="#9467bd")
    ax2.set_title("Selected Features per Method")
    ax2.set_xlabel("mRMR k")
    ax2.set_ylabel("Feature Count")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(k) for k in k_vals])
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle(
        f"mRMR Feature Selection on ALL (K={mrmr_results['knn_setting_for_all']['k']}, "
        f"{mrmr_results['knn_setting_for_all']['metric']})",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_and_save_mrmr(
    features_dir: Path = M1_FEATURES_DIR,
    output_json: Path = MRMR_SELECTED_JSON,
    fig_path: Path = FIG_MRMR_VAL_PATH,
    k_values: Sequence[int] = MRMR_K_VALUES,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Load cached ALL features, run mRMR on TRAIN, evaluate on VAL, and save JSON + figure."""
    set_seed(SEED)
    fdict = load_feature_dictionary(features_dir=features_dir)
    X_train, y_train = load_feature_set("all", "train", features_dir=features_dir)
    X_val, y_val = load_feature_set("all", "val", features_dir=features_dir)

    results = run_mrmr_val_selection(
        X_train,
        y_train,
        X_val,
        y_val,
        feature_dict=fdict,
        k_values=k_values,
        num_classes=NUM_CLASSES,
        n_jobs=n_jobs,
    )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    save_mrmr_val_figure(results, output_path=fig_path)
    return results


def load_mrmr_results(json_path: Path = MRMR_SELECTED_JSON) -> dict[str, Any]:
    """Load saved mRMR selection metadata and selected column indices."""
    if not json_path.is_file():
        raise FileNotFoundError(
            f"mRMR results not found at {json_path}. Run python -m src.m1.mrmr_selection first."
        )
    with json_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    """CLI entrypoint to fit mRMR on TRAIN, select k* on VAL, and save results."""
    parser = argparse.ArgumentParser(description="Run mRMR feature selection on ALL (TRAIN -> VAL).")
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()

    ensure_project_dirs()
    res = run_and_save_mrmr(n_jobs=args.n_jobs)
    print(f"\nChosen mRMR k* = {res['chosen_k']} -> saved {MRMR_SELECTED_JSON}")
    print(f"Saved figure -> {FIG_MRMR_VAL_PATH}")


if __name__ == "__main__":
    main()
