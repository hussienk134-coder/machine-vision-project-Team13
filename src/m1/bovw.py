"""Method 3: Bag of Visual Words (BoVW) using OpenCV SIFT and K-Means.

Milestone 1 Owner: Tarek Elsayed Mohamed Elsawy (2200651)

Implements:
    1. SIFT keypoint detection & 128-D descriptor extraction on 224x224 grayscale images.
    2. Visual vocabulary construction via MiniBatchKMeans fitted strictly on subsampled
       TRAIN descriptors (at most 200 descriptors per image, SEED=42).
    3. Vocabulary size tuning on VAL over {100, 200, 500}.
    4. Assignment of every image descriptor to its nearest visual word + L1 normalisation.
    5. Caching to features/bovw_{train,val,test}.npy and SIFT keypoint visualisations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Sequence

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.cluster import MiniBatchKMeans

from src.config import (
    BACKBONE_IMAGE_SIZE,
    BOVW_MAX_DESCRIPTORS_PER_IMAGE,
    BOVW_VOCAB_SIZES,
    M1_FEATURES_DIR,
    M1_FIGURES_DIR,
    NUM_CLASSES,
    RAW_DATA_DIR,
    SEED,
    SPLITS_DIR,
    ensure_project_dirs,
    set_seed,
)
from src.m1.knn import NearestNeighbourClassifier, compute_accuracy, compute_macro_f1
from src.splits import load_split

BOVW_METADATA_JSON: Path = M1_FEATURES_DIR / "bovw_metadata.json"
FIG_BOVW_KEYPOINTS_PATH: Path = M1_FIGURES_DIR / "fig_1_bovw_keypoints.png"


# %% [Block 1] OpenCV SIFT Keypoint Detection & Descriptor Extraction
# ---------------------------------------------------------------------------
def load_resized_gray_uint8(
    image_path: Path | str,
    image_size: int = BACKBONE_IMAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Load an image, resize to (image_size, image_size), and return (rgb_u8, gray_u8)."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC)
    rgb_u8 = np.asarray(rgb, dtype=np.uint8)
    gray_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    return rgb_u8, gray_u8


def extract_sift_descriptors(
    image_or_gray: np.ndarray,
    sift: cv2.SIFT | None = None,
) -> tuple[tuple[cv2.KeyPoint, ...], np.ndarray]:
    """Detect SIFT keypoints and compute (M, 128) float32 descriptors.

    Safely returns an empty (0, 128) float32 array when zero keypoints are detected.
    """
    arr = np.asarray(image_or_gray)
    if arr.ndim == 3 and arr.shape[2] == 3:
        gray = cv2.cvtColor(arr.astype(np.uint8, copy=False), cv2.COLOR_RGB2GRAY)
    elif arr.ndim == 2:
        gray = arr.astype(np.uint8, copy=False)
    else:
        raise ValueError(f"Expected 2D gray or 3D RGB uint8 image, got shape {arr.shape}.")

    detector = sift if sift is not None else cv2.SIFT_create()
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None or len(descriptors) == 0:
        return tuple(keypoints or ()), np.empty((0, 128), dtype=np.float32)
    return tuple(keypoints), np.asarray(descriptors, dtype=np.float32)


def extract_split_sift_descriptors(
    image_paths: Sequence[Path | str],
    image_size: int = BACKBONE_IMAGE_SIZE,
) -> tuple[list[np.ndarray], dict[str, float]]:
    """Extract SIFT descriptor arrays for all images in an ordered split."""
    if not image_paths:
        raise ValueError("image_paths must not be empty.")

    sift = cv2.SIFT_create()
    descriptors_list: list[np.ndarray] = []
    kp_counts: list[int] = []

    t0 = time.perf_counter()
    for p in image_paths:
        _, gray = load_resized_gray_uint8(p, image_size=image_size)
        _, desc = extract_sift_descriptors(gray, sift=sift)
        descriptors_list.append(desc)
        kp_counts.append(int(desc.shape[0]))
    elapsed_s = time.perf_counter() - t0

    n_images = len(image_paths)
    stats = {
        "num_images": n_images,
        "sift_time_s": round(elapsed_s, 3),
        "sift_ms_per_img": round(elapsed_s * 1000.0 / n_images, 3),
        "mean_keypoints": round(float(np.mean(kp_counts)), 2),
        "zero_keypoint_images": int(sum(c == 0 for c in kp_counts)),
    }
    return descriptors_list, stats


# %% [Block 2] Visual Vocabulary Construction on TRAIN Subsample (K-Means)
# ---------------------------------------------------------------------------
def subsample_descriptors(
    descriptors_list: Sequence[np.ndarray],
    max_per_image: int = BOVW_MAX_DESCRIPTORS_PER_IMAGE,
    seed: int = SEED,
) -> np.ndarray:
    """Randomly subsample at most max_per_image SIFT descriptors per TRAIN image."""
    if max_per_image <= 0:
        raise ValueError(f"max_per_image must be positive, got {max_per_image}.")

    rng = np.random.default_rng(seed)
    sampled: list[np.ndarray] = []
    for desc in descriptors_list:
        n_desc = desc.shape[0]
        if n_desc == 0:
            continue
        if n_desc <= max_per_image:
            sampled.append(desc)
        else:
            idx = rng.choice(n_desc, size=max_per_image, replace=False)
            sampled.append(desc[idx])

    if not sampled:
        raise RuntimeError("No SIFT descriptors extracted across training images.")
    return np.vstack(sampled).astype(np.float32, copy=False)


def fit_visual_vocabulary(
    train_pool: np.ndarray,
    vocab_size: int,
    seed: int = SEED,
    batch_size: int = 4096,
) -> np.ndarray:
    """Fit K-Means visual vocabulary on TRAIN descriptors and return (k, 128) centroids."""
    if vocab_size < 2:
        raise ValueError(f"vocab_size must be >= 2, got {vocab_size}.")
    if train_pool.shape[0] < vocab_size:
        raise ValueError(
            f"Not enough descriptors ({train_pool.shape[0]}) to fit vocab_size={vocab_size}."
        )

    kmeans = MiniBatchKMeans(
        n_clusters=vocab_size,
        random_state=seed,
        batch_size=min(batch_size, train_pool.shape[0]),
        max_iter=100,
        n_init=3,
    )
    kmeans.fit(train_pool)
    return np.asarray(kmeans.cluster_centers_, dtype=np.float32)


# %% [Block 3] Nearest Visual Word Assignment & L1-Normalised Histogram
# ---------------------------------------------------------------------------
def encode_bovw_histogram(
    descriptors: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    """Assign every descriptor of an image to its nearest centroid and L1-normalise."""
    vocab_size = int(centroids.shape[0])
    if descriptors.shape[0] == 0:
        return np.zeros(vocab_size, dtype=np.float32)

    desc64 = descriptors.astype(np.float64, copy=False)
    cent64 = centroids.astype(np.float64, copy=False)

    d_sq = np.sum(desc64 ** 2, axis=1, keepdims=True)
    c_sq = np.sum(cent64 ** 2, axis=1, keepdims=True).T
    sq_dists = d_sq + c_sq - 2.0 * (desc64 @ cent64.T)

    nearest_words = np.argmin(sq_dists, axis=1)
    counts = np.bincount(nearest_words, minlength=vocab_size).astype(np.float32)
    total = float(counts.sum())
    if total > 0.0:
        counts /= total
    return counts


def encode_dataset_bovw(
    descriptors_list: Sequence[np.ndarray],
    centroids: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Encode a list of per-image descriptor matrices into an (N, k) L1-normalised matrix."""
    t0 = time.perf_counter()
    rows = [encode_bovw_histogram(desc, centroids) for desc in descriptors_list]
    elapsed_s = time.perf_counter() - t0
    matrix = np.vstack(rows).astype(np.float32, copy=False)
    if not np.isfinite(matrix).all():
        raise RuntimeError("BoVW encoding produced NaN or Inf values.")
    return matrix, elapsed_s


# %% [Block 4] VAL Vocabulary Tuning, Caching, Visualisation & Metadata Specs
# ---------------------------------------------------------------------------
def tune_bovw_vocabulary(
    train_descriptors: Sequence[np.ndarray],
    y_train: np.ndarray,
    val_descriptors: Sequence[np.ndarray],
    y_val: np.ndarray,
    vocab_sizes: Sequence[int] = BOVW_VOCAB_SIZES,
    max_per_image: int = BOVW_MAX_DESCRIPTORS_PER_IMAGE,
    seed: int = SEED,
) -> dict[str, Any]:
    """Fit vocabularies on subsampled TRAIN descriptors and choose k* on VAL via 1-NN."""
    t_sub0 = time.perf_counter()
    train_pool = subsample_descriptors(train_descriptors, max_per_image=max_per_image, seed=seed)
    subsample_s = time.perf_counter() - t_sub0

    trials: list[dict[str, Any]] = []
    best_trial: dict[str, Any] | None = None
    best_bundle: dict[str, np.ndarray] = {}

    for k in vocab_sizes:
        t_fit0 = time.perf_counter()
        centroids = fit_visual_vocabulary(train_pool, vocab_size=int(k), seed=seed)
        kmeans_s = time.perf_counter() - t_fit0

        X_train, enc_tr_s = encode_dataset_bovw(train_descriptors, centroids)
        X_val, enc_va_s = encode_dataset_bovw(val_descriptors, centroids)

        clf = NearestNeighbourClassifier(k=1, metric="euclidean", standardize=True)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_val)

        val_acc = compute_accuracy(y_val, y_pred)
        val_f1 = compute_macro_f1(y_val, y_pred, num_classes=NUM_CLASSES)

        trial_info = {
            "vocab_size": int(k),
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "kmeans_fit_s": round(kmeans_s, 3),
            "encode_train_s": round(enc_tr_s, 3),
            "encode_val_s": round(enc_va_s, 3),
        }
        trials.append(trial_info)
        print(
            f"[BoVW k={int(k):>3}] VAL 1-NN Acc={val_acc * 100:5.2f}% | "
            f"Macro-F1={val_f1:.4f} | kmeans={kmeans_s:5.2f}s | "
            f"encode={enc_tr_s + enc_va_s:4.2f}s",
            flush=True,
        )

        if best_trial is None or (val_acc, val_f1, -int(k)) > (
            best_trial["val_accuracy"],
            best_trial["val_macro_f1"],
            -best_trial["vocab_size"],
        ):
            best_trial = trial_info
            best_bundle = {
                "centroids": centroids,
                "X_train": X_train,
                "X_val": X_val,
            }

    assert best_trial is not None
    return {
        "train_pool_descriptors": int(train_pool.shape[0]),
        "subsample_time_s": round(subsample_s, 3),
        "trials": trials,
        "best": best_trial,
        **best_bundle,
    }


def save_sift_keypoints_figure(
    image_paths: Sequence[Path | str],
    breeds: Sequence[str],
    output_path: Path = FIG_BOVW_KEYPOINTS_PATH,
    image_size: int = BACKBONE_IMAGE_SIZE,
) -> Path:
    """Save rich SIFT keypoint visualisations (location, scale, orientation) for sample breeds."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sift = cv2.SIFT_create()

    fig, axes = plt.subplots(2, len(image_paths), figsize=(4.5 * len(image_paths), 8))
    axes_grid = np.atleast_2d(axes)

    for col, (path, breed) in enumerate(zip(image_paths, breeds)):
        rgb_u8, gray_u8 = load_resized_gray_uint8(path, image_size=image_size)
        keypoints, _ = extract_sift_descriptors(gray_u8, sift=sift)
        drawn = cv2.drawKeypoints(
            rgb_u8,
            list(keypoints),
            None,
            color=(0, 255, 0),
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )

        axes_grid[0, col].imshow(rgb_u8)
        axes_grid[0, col].set_title(f"{breed} ({image_size}x{image_size})")
        axes_grid[0, col].axis("off")

        axes_grid[1, col].imshow(drawn)
        axes_grid[1, col].set_title(f"SIFT Keypoints (n={len(keypoints)})")
        axes_grid[1, col].axis("off")

    fig.suptitle("Method 3: OpenCV SIFT Keypoint Visualisations", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def get_bovw_feature_specs(vocab_size: int) -> list[dict[str, str]]:
    """Return ordered metadata entries for BoVW visual word histogram columns."""
    return [
        {
            "name": f"bovw_word_{idx}",
            "how_computed": (
                f"L1-normalised BoVW histogram bin for SIFT visual word {idx}/{vocab_size} "
                f"(224x224, KMeans fitted on TRAIN <=200 desc/img)"
            ),
        }
        for idx in range(vocab_size)
    ]


def cache_bovw_features(
    features_dir: Path = M1_FEATURES_DIR,
    splits_dir: Path = SPLITS_DIR,
    raw_dir: Path = RAW_DATA_DIR,
    vocab_sizes: Sequence[int] = BOVW_VOCAB_SIZES,
    image_size: int = BACKBONE_IMAGE_SIZE,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run SIFT extraction, VAL vocabulary tuning, caching, and keypoint figure export."""
    out_dir = Path(features_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "bovw_metadata.json"

    expected_paths = {s: out_dir / f"bovw_{s}.npy" for s in ("train", "val", "test")}
    if not overwrite and meta_path.is_file() and all(p.is_file() for p in expected_paths.values()):
        with meta_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    set_seed(SEED)
    train_df = load_split("train", splits_dir=splits_dir, raw_dir=raw_dir, resolve_paths=True)
    val_df = load_split("val", splits_dir=splits_dir, raw_dir=raw_dir, resolve_paths=True)
    test_df = load_split("test", splits_dir=splits_dir, raw_dir=raw_dir, resolve_paths=True)

    train_desc, train_sift_stats = extract_split_sift_descriptors(
        train_df["abs_image_path"].tolist(), image_size=image_size
    )
    val_desc, val_sift_stats = extract_split_sift_descriptors(
        val_df["abs_image_path"].tolist(), image_size=image_size
    )
    test_desc, test_sift_stats = extract_split_sift_descriptors(
        test_df["abs_image_path"].tolist(), image_size=image_size
    )

    tuning = tune_bovw_vocabulary(
        train_desc,
        train_df["label"].to_numpy(dtype=np.int64),
        val_desc,
        val_df["label"].to_numpy(dtype=np.int64),
        vocab_sizes=vocab_sizes,
        max_per_image=BOVW_MAX_DESCRIPTORS_PER_IMAGE,
        seed=SEED,
    )

    centroids = tuning["centroids"]
    X_train = tuning["X_train"]
    X_val = tuning["X_val"]
    X_test, enc_te_s = encode_dataset_bovw(test_desc, centroids)
    vocab_k = int(tuning["best"]["vocab_size"])

    np.save(expected_paths["train"], X_train)
    np.save(expected_paths["val"], X_val)
    np.save(expected_paths["test"], X_test)
    np.save(out_dir / "bovw_centroids.npy", centroids)

    # Export SIFT keypoint visualisations for 3 distinct breeds
    fig_breeds = ["Abyssinian", "Bengal", "Scottish Terrier"]
    fig_paths = [
        train_df[train_df["breed"] == b].iloc[0]["abs_image_path"] for b in fig_breeds
    ]
    save_sift_keypoints_figure(fig_paths, fig_breeds, output_path=FIG_BOVW_KEYPOINTS_PATH, image_size=image_size)

    def _split_entry(name: str, mat: np.ndarray, sift_st: dict[str, float], enc_s: float) -> dict[str, Any]:
        total_s = float(sift_st["sift_time_s"]) + float(enc_s)
        return {
            "path": f"bovw_{name}.npy",
            "shape": list(mat.shape),
            "dtype": str(mat.dtype),
            "memory_mb": round(mat.nbytes / (1024.0 ** 2), 2),
            **sift_st,
            "encode_time_s": round(enc_s, 3),
            "total_extract_s": round(total_s, 3),
            "ms_per_image": round(total_s * 1000.0 / mat.shape[0], 3),
        }

    metadata = {
        "seed": SEED,
        "image_size": image_size,
        "max_descriptors_per_image": BOVW_MAX_DESCRIPTORS_PER_IMAGE,
        "chosen_vocab_size": vocab_k,
        "train_pool_descriptors": tuning["train_pool_descriptors"],
        "vocab_tuning_trials": tuning["trials"],
        "best_vocab_trial": tuning["best"],
        "splits": {
            "train": _split_entry("train", X_train, train_sift_stats, tuning["best"]["encode_train_s"]),
            "val": _split_entry("val", X_val, val_sift_stats, tuning["best"]["encode_val_s"]),
            "test": _split_entry("test", X_test, test_sift_stats, enc_te_s),
        },
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    return metadata


def load_cached_bovw_features(
    split_name: str,
    features_dir: Path = M1_FEATURES_DIR,
) -> np.ndarray:
    """Load cached (N, k*) float32 BoVW histograms for train, val, or test."""
    key = split_name.lower()
    if key not in ("train", "val", "test"):
        raise ValueError(f"Invalid split_name '{split_name}'. Expected train, val, or test.")
    npy_path = Path(features_dir) / f"bovw_{key}.npy"
    if not npy_path.is_file():
        raise FileNotFoundError(
            f"Cached BoVW matrix not found at {npy_path}. Run python -m src.m1.bovw first."
        )
    return np.load(npy_path).astype(np.float32, copy=False)


def main() -> None:
    """CLI entrypoint to tune BoVW vocabulary on VAL and cache all splits."""
    parser = argparse.ArgumentParser(description="Build and cache Method 3 BoVW features.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ensure_project_dirs()
    meta = cache_bovw_features(overwrite=args.overwrite)
    print(f"\nChosen BoVW vocabulary size: k={meta['chosen_vocab_size']}")
    print(f"Saved metadata -> {BOVW_METADATA_JSON}")


if __name__ == "__main__":
    main()
