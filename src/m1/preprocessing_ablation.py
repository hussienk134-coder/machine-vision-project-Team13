"""Stage 1 ablation runner: evaluate all preprocessing configs for Table 1.1 on VAL.

Milestone 1 Owner: Hussein Khaled Hussein (2201055)

Implements:
    1. Combined handcrafted feature extractor (Colour + LBP + GLCM + HOG + Pooled HOG).
    2. Single-core honest per-image timing benchmark + multi-worker extraction on TRAIN & VAL.
    3. 1-NN (Euclidean, TRAIN-standardised) evaluation per preprocessing configuration.
    4. Export of Table 1.1 CSV, winning config JSON, and Required Figures 1.1 & 1.2.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    M1_FIGURES_DIR,
    NUM_CLASSES,
    RAW_DATA_DIR,
    SEED,
    SPLITS_DIR,
    M1_TABLES_DIR,
    ensure_project_dirs,
    set_seed,
)
from src.m1.color_descriptors import extract_color_features
from src.m1.hog_descriptors import DEFAULT_POOLED_HOG_GRID, compute_hog_blocks
from src.m1.knn import NearestNeighbourClassifier, compute_accuracy, compute_macro_f1
from src.m1.preprocessing import (
    PreprocessingConfig,
    compute_histogram,
    get_ablation_configs,
    load_rgb_image,
    preprocess_image,
    to_grayscale,
)
from src.m1.texture_descriptors import extract_glcm_features, extract_lbp_features
from src.splits import load_split

TABLE_1_1_CSV: Path = M1_TABLES_DIR / "table_1_1_preprocessing.csv"
WINNING_PREPROC_JSON: Path = M1_TABLES_DIR / "winning_preprocessing.json"
FIG_1_1_PATH: Path = M1_FIGURES_DIR / "fig_1_1_preprocessing_examples_histograms.png"
FIG_1_2_PATH: Path = M1_FIGURES_DIR / "fig_1_2_preprocessing_1nn_accuracy.png"


# %% [Block 1] Combined Handcrafted Feature Extractor (All 3 Families)
# ---------------------------------------------------------------------------
def _pool_hog_from_blocks(
    blocks: np.ndarray,
    pool_grid: tuple[int, int] = DEFAULT_POOLED_HOG_GRID,
    eps: float = 1e-5,
) -> np.ndarray:
    """Compute Pooled HOG directly from precomputed HOG blocks without redundant work."""
    pool_rows, pool_cols = pool_grid
    pooled_cells: list[np.ndarray] = []
    for row_band in np.array_split(blocks, pool_rows, axis=0):
        for patch in np.array_split(row_band, pool_cols, axis=1):
            pooled_cells.append(patch.mean(axis=(0, 1)))
    pooled = np.concatenate(pooled_cells).astype(np.float32, copy=False)
    norm = float(np.sqrt(np.sum(pooled ** 2) + eps ** 2))
    return (pooled / norm).astype(np.float32, copy=False)


def extract_all_handcrafted_features(image: np.ndarray) -> np.ndarray:
    """Extract concatenated Family A (Colour) + B (LBP, GLCM) + C (HOG, Pooled HOG).

    Computes grayscale and HOG blocks once per image (mathematically identical to calling
    each individual extractor separately).
    """
    color_vec = extract_color_features(image)
    gray = to_grayscale(image)
    lbp_vec = extract_lbp_features(gray)
    glcm_vec = extract_glcm_features(gray)
    hog_blocks = compute_hog_blocks(gray)
    hog_vec = hog_blocks.ravel().astype(np.float32, copy=False)
    pooled_hog_vec = _pool_hog_from_blocks(hog_blocks)

    combined = np.concatenate([color_vec, lbp_vec, glcm_vec, hog_vec, pooled_hog_vec]).astype(
        np.float32, copy=False
    )
    if not np.isfinite(combined).all():
        raise RuntimeError("Handcrafted feature extraction produced NaN or Inf values.")
    return combined


def _process_path_chunk(args: tuple[list[str], PreprocessingConfig]) -> np.ndarray:
    """Worker helper to load, preprocess, and extract features for a chunk of image paths."""
    paths, config = args
    rows = [extract_all_handcrafted_features(preprocess_image(load_rgb_image(p), config)) for p in paths]
    return np.vstack(rows).astype(np.float32, copy=False)


def extract_handcrafted_matrix(
    image_paths: Sequence[Path | str],
    config: PreprocessingConfig,
    max_workers: int | None = None,
    chunk_size: int = 256,
    pool: ProcessPoolExecutor | None = None,
) -> np.ndarray:
    """Extract (N, D) handcrafted feature matrix for a list of image paths."""
    str_paths = [str(p) for p in image_paths]
    if not str_paths:
        raise ValueError("image_paths must not be empty.")

    workers = max(1, (os.cpu_count() or 2) - 2) if max_workers is None else int(max_workers)
    if workers <= 1 or len(str_paths) <= chunk_size:
        return _process_path_chunk((str_paths, config))

    chunks = [
        (str_paths[i : i + chunk_size], config)
        for i in range(0, len(str_paths), chunk_size)
    ]
    if pool is not None:
        parts = list(pool.map(_process_path_chunk, chunks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as local_pool:
            parts = list(local_pool.map(_process_path_chunk, chunks))
    return np.vstack(parts).astype(np.float32, copy=False)


# %% [Block 2] Honest Single-Core Per-Image Timing & 1-NN VAL Ablation
# ---------------------------------------------------------------------------
def measure_per_image_timing(
    image_paths: Sequence[Path | str],
    config: PreprocessingConfig,
    max_samples: int = 100,
) -> dict[str, float]:
    """Measure single-core sequential preprocess & feature extraction time (ms/image)."""
    sample_paths = list(image_paths[:max_samples])
    raw_images = [load_rgb_image(p) for p in sample_paths]

    t0 = time.perf_counter()
    pre_images = [preprocess_image(im, config) for im in raw_images]
    t1 = time.perf_counter()
    _ = [extract_all_handcrafted_features(im) for im in pre_images]
    t2 = time.perf_counter()

    n = float(len(raw_images))
    prep_ms = (t1 - t0) * 1000.0 / n
    ext_ms = (t2 - t1) * 1000.0 / n
    return {
        "preprocess_ms_per_img": prep_ms,
        "extract_ms_per_img": ext_ms,
        "total_ms_per_img": prep_ms + ext_ms,
    }


def evaluate_preprocessing_ablation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    configs: Sequence[PreprocessingConfig] | None = None,
    max_workers: int | None = None,
    timing_samples: int = 100,
    num_classes: int = NUM_CLASSES,
) -> tuple[pd.DataFrame, PreprocessingConfig]:
    """Evaluate every preprocessing config on VAL using 1-NN (Euclidean, TRAIN-standardised)."""
    cfg_list = list(configs) if configs is not None else get_ablation_configs()
    train_paths = train_df["abs_image_path"].tolist()
    val_paths = val_df["abs_image_path"].tolist()
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    y_val = val_df["label"].to_numpy(dtype=np.int64)

    workers = max(1, (os.cpu_count() or 2) - 2) if max_workers is None else int(max_workers)
    records: list[dict[str, Any]] = []
    pool_ctx = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for idx, cfg in enumerate(cfg_list, start=1):
            t_wall0 = time.perf_counter()
            X_train = extract_handcrafted_matrix(
                train_paths, cfg, max_workers=workers, pool=pool_ctx
            )
            X_val = extract_handcrafted_matrix(
                val_paths, cfg, max_workers=workers, pool=pool_ctx
            )

            clf = NearestNeighbourClassifier(k=1, metric="euclidean", standardize=True)
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_val)

            val_acc = compute_accuracy(y_val, y_pred)
            val_f1 = compute_macro_f1(y_val, y_pred, num_classes=num_classes)
            timing = measure_per_image_timing(train_paths, cfg, max_samples=timing_samples)
            wall_s = time.perf_counter() - t_wall0

            records.append(
                {
                    "config_name": cfg.name,
                    "size": cfg.size,
                    "filter_type": cfg.filter_type,
                    "contrast_method": cfg.contrast_method,
                    "norm_method": cfg.norm_method,
                    "val_accuracy": val_acc,
                    "val_macro_f1": val_f1,
                    "feature_count": int(X_train.shape[1]),
                    "preprocess_ms_per_img": round(timing["preprocess_ms_per_img"], 3),
                    "extract_ms_per_img": round(timing["extract_ms_per_img"], 3),
                    "total_ms_per_img": round(timing["total_ms_per_img"], 3),
                    "wall_time_s": round(wall_s, 2),
                }
            )
            print(
                f"[{idx:2d}/{len(cfg_list)} {cfg.name:<20}] VAL Acc={val_acc * 100:6.2f}% | "
                f"Macro-F1={val_f1:.4f} | D={X_train.shape[1]:4d} | "
                f"time={timing['total_ms_per_img']:5.2f} ms/img (wall {wall_s:5.1f}s)",
                flush=True,
            )
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    results_df = pd.DataFrame(records)
    best_idx = int(
        results_df.sort_values(
            by=["val_accuracy", "val_macro_f1", "total_ms_per_img"],
            ascending=[False, False, True],
        ).index[0]
    )
    results_df["is_winner"] = False
    results_df.loc[best_idx, "is_winner"] = True
    winner_cfg = cfg_list[best_idx]
    return results_df, winner_cfg


# %% [Block 3] Report Figures & CSV/JSON Persistence
# ---------------------------------------------------------------------------
def _to_display_uint8(img: np.ndarray) -> np.ndarray:
    """Map an arbitrary float image (including z-score) to [0, 255] uint8 for plotting."""
    arr = np.asarray(img, dtype=np.float32)
    vmin, vmax = float(arr.min()), float(arr.max())
    if vmin >= 0.0 and vmax <= 1.0 + 1e-5:
        scaled = arr * 255.0
    elif vmin >= 0.0 and vmax <= 255.0 + 1e-3:
        scaled = arr
    else:
        span = vmax - vmin
        scaled = (arr - vmin) / span * 255.0 if span > 1e-8 else np.zeros_like(arr)
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def save_preprocessing_examples_figure(
    sample_image: np.ndarray,
    configs: Sequence[PreprocessingConfig],
    output_path: Path = FIG_1_1_PATH,
    breed_label: str = "Abyssinian",
) -> Path:
    """Plot example images and their luminance histograms for every Table 1.1 config."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_cfg = len(configs)
    cols = 5
    rows = int(np.ceil(n_cfg / cols)) * 2

    fig, axes = plt.subplots(rows, cols, figsize=(18, 3.2 * rows))
    axes_grid = np.atleast_2d(axes)

    for idx, cfg in enumerate(configs):
        block_row = (idx // cols) * 2
        col = idx % cols
        out = preprocess_image(sample_image, cfg)

        ax_img = axes_grid[block_row, col]
        ax_hist = axes_grid[block_row + 1, col]

        ax_img.imshow(_to_display_uint8(out))
        ax_img.set_title(f"{cfg.name}\n({cfg.size}x{cfg.size})", fontsize=9)
        ax_img.axis("off")

        gray = to_grayscale(out)
        vmin, vmax = float(gray.min()), float(gray.max())
        hist_range = (vmin, vmax) if (cfg.norm_method in ("minmax", "zscore") and vmax > vmin) else (0.0, 255.0)
        counts, edges = compute_histogram(gray, num_bins=48, value_range=hist_range)
        centers = 0.5 * (edges[:-1] + edges[1:])
        width = (hist_range[1] - hist_range[0]) / 48.0 * 0.85
        ax_hist.bar(centers, counts, width=width, color="steelblue", edgecolor="none")
        ax_hist.set_title(f"Hist (range [{vmin:.1f}, {vmax:.1f}])", fontsize=8)
        ax_hist.tick_params(labelsize=7)

    # Hide any unused grid slots
    for idx in range(n_cfg, (rows // 2) * cols):
        block_row = (idx // cols) * 2
        col = idx % cols
        axes_grid[block_row, col].axis("off")
        axes_grid[block_row + 1, col].axis("off")

    fig.suptitle(
        f"Preprocessing Steps & Luminance Histograms ({breed_label})",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_preprocessing_accuracy_figure(
    results_df: pd.DataFrame,
    output_path: Path = FIG_1_2_PATH,
) -> Path:
    """Plot 1-NN VAL accuracy (%) across every preprocessing change (Required Figure)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = results_df.sort_values("val_accuracy", ascending=True)
    colors = [
        "#2ca02c" if is_w else ("#1f77b4" if name == "baseline_128" else "#7f7f7f")
        for is_w, name in zip(ordered["is_winner"], ordered["config_name"])
    ]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(ordered["config_name"], ordered["val_accuracy"] * 100.0, color=colors)
    for bar, (_, row) in zip(bars, ordered.iterrows()):
        acc_pct = row["val_accuracy"] * 100.0
        tag = " (Winner)" if row["is_winner"] else ""
        ax.text(
            bar.get_width() + 0.15,
            bar.get_y() + bar.get_height() / 2.0,
            f"{acc_pct:.2f}% | {row['total_ms_per_img']:.1f} ms{tag}",
            va="center",
            fontsize=8.5,
        )

    max_acc = float(ordered["val_accuracy"].max() * 100.0)
    ax.set_xlim(0.0, max(max_acc * 1.35, 10.0))
    ax.set_xlabel("1-NN VAL Accuracy (%)")
    ax.set_title("Table 1.1: 1-NN VAL Accuracy for Each Preprocessing Change (Handcrafted)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_ablation_outputs(
    results_df: pd.DataFrame,
    winner_cfg: PreprocessingConfig,
    sample_image: np.ndarray,
    sample_breed: str = "Abyssinian",
    table_path: Path = TABLE_1_1_CSV,
    winner_path: Path = WINNING_PREPROC_JSON,
    fig_examples_path: Path = FIG_1_1_PATH,
    fig_acc_path: Path = FIG_1_2_PATH,
    configs: Sequence[PreprocessingConfig] | None = None,
) -> None:
    """Persist Table 1.1 CSV, winning config JSON, and Required Figures 1.1 & 1.2."""
    table_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(table_path, index=False)

    winner_row = results_df[results_df["is_winner"]].iloc[0].to_dict()
    payload = {
        "winning_config": asdict(winner_cfg),
        "metrics": {
            "val_accuracy": float(winner_row["val_accuracy"]),
            "val_macro_f1": float(winner_row["val_macro_f1"]),
            "feature_count": int(winner_row["feature_count"]),
            "total_ms_per_img": float(winner_row["total_ms_per_img"]),
        },
    }
    winner_path.parent.mkdir(parents=True, exist_ok=True)
    with winner_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    cfg_list = list(configs) if configs is not None else get_ablation_configs()
    save_preprocessing_examples_figure(
        sample_image,
        cfg_list,
        output_path=fig_examples_path,
        breed_label=sample_breed,
    )
    save_preprocessing_accuracy_figure(results_df, output_path=fig_acc_path)


def load_winning_preprocessing_config(
    winner_path: Path = WINNING_PREPROC_JSON,
) -> PreprocessingConfig:
    """Load the winning PreprocessingConfig selected by Table 1.1."""
    if not winner_path.is_file():
        raise FileNotFoundError(
            f"Winning preprocessing JSON not found at {winner_path}. Run Table 1.1 ablation first."
        )
    with winner_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return PreprocessingConfig(**data["winning_config"])


# %% [Block 4] CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    """Run full Table 1.1 preprocessing ablation on TRAIN & VAL and save all outputs."""
    parser = argparse.ArgumentParser(description="Run Table 1.1 preprocessing ablation on VAL.")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker processes.")
    parser.add_argument("--timing-samples", type=int, default=100, help="Images for single-core timing.")
    args = parser.parse_args()

    set_seed(SEED)
    ensure_project_dirs()
    train_df = load_split("train", splits_dir=SPLITS_DIR, raw_dir=RAW_DATA_DIR, resolve_paths=True)
    val_df = load_split("val", splits_dir=SPLITS_DIR, raw_dir=RAW_DATA_DIR, resolve_paths=True)

    configs = get_ablation_configs()
    results_df, winner_cfg = evaluate_preprocessing_ablation(
        train_df,
        val_df,
        configs=configs,
        max_workers=args.workers,
        timing_samples=args.timing_samples,
        num_classes=NUM_CLASSES,
    )

    sample_row = train_df.iloc[0]
    sample_img = load_rgb_image(sample_row["abs_image_path"])
    save_ablation_outputs(
        results_df,
        winner_cfg,
        sample_image=sample_img,
        sample_breed=str(sample_row["breed"]),
        configs=configs,
    )
    print(f"\nSaved Table 1.1 -> {TABLE_1_1_CSV}")
    print(f"Saved winner    -> {WINNING_PREPROC_JSON} ({winner_cfg.name})")


if __name__ == "__main__":
    main()
