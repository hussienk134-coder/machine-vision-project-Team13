"""From-scratch vectorised 1-NN and K-NN classifiers, scaler, and metrics in NumPy.

Milestone 1 Owner: Mahmoud Ahmed Elgazzar (2200928)

Implements:
    1. StandardScalerNP: Z-score feature standardisation fitted strictly on TRAIN.
    2. Vectorised Euclidean and Cosine distance matrices (no pair-wise Python loops).
    3. NearestNeighbourClassifier (1-NN & K-NN with nearest-neighbour tie-breaking).
    4. Pure-NumPy accuracy, macro-F1, confusion matrix, and VAL grid search.

No scikit-learn neighbour classifiers are imported or used anywhere in this module.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from src.config import KNN_DISTANCES, KNN_K_VALUES, NUM_CLASSES


# %% [Block 1] TRAIN-Only Feature Standardisation (StandardScalerNP)
# ---------------------------------------------------------------------------
class StandardScalerNP:
    """Zero-mean, unit-variance feature scaler fitted strictly on TRAIN features."""

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = float(eps)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray) -> StandardScalerNP:
        """Compute per-feature mean and std on TRAIN only."""
        arr = _validate_feature_matrix(X_train, name="X_train")
        mean = arr.mean(axis=0, dtype=np.float64)
        std = arr.std(axis=0, dtype=np.float64)
        scale = np.where(std > self.eps, std, 1.0)

        self.mean_ = mean.astype(np.float32)
        self.scale_ = scale.astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply TRAIN mean and scale to any feature split."""
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScalerNP must be fitted on TRAIN before calling transform().")
        arr = _validate_feature_matrix(X, name="X")
        if arr.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"Feature dimension mismatch: expected {self.mean_.shape[0]}, got {arr.shape[1]}."
            )
        return ((arr - self.mean_) / self.scale_).astype(np.float32)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        """Fit on TRAIN and return standardised TRAIN features."""
        return self.fit(X_train).transform(X_train)


def _validate_feature_matrix(X: np.ndarray, name: str = "X") -> np.ndarray:
    """Validate that a feature matrix is 2D, non-empty, and free of NaN/Inf."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or Inf values.")
    return arr


# %% [Block 2] Vectorised Euclidean & Cosine Distance Computation
# ---------------------------------------------------------------------------
def _normalize_rows_unit(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """L2-normalise each row vector in float64 precision; zero rows stay zero."""
    arr64 = np.asarray(X, dtype=np.float64)
    norms = np.linalg.norm(arr64, axis=1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    return np.where(norms > eps, arr64 / safe_norms, 0.0)


def compute_distance_matrix(
    X_query: np.ndarray,
    X_train: np.ndarray,
    metric: str = "euclidean",
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute pairwise distances (M, N) between X_query (M, D) and X_train (N, D).

    Uses vectorised BLAS matrix multiplication (no Python loop over sample pairs).
    Supports 'euclidean' and 'cosine' (1 - cosine_similarity).
    """
    q_arr = _validate_feature_matrix(X_query, name="X_query")
    t_arr = _validate_feature_matrix(X_train, name="X_train")
    if q_arr.shape[1] != t_arr.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: X_query has {q_arr.shape[1]}, X_train has {t_arr.shape[1]}."
        )

    metric_key = metric.lower()
    if metric_key == "euclidean":
        q64 = q_arr.astype(np.float64)
        t64 = t_arr.astype(np.float64)
        q_sq = np.sum(q64 ** 2, axis=1, keepdims=True)
        t_sq = np.sum(t64 ** 2, axis=1, keepdims=True).T
        sq_dists = q_sq + t_sq - 2.0 * (q64 @ t64.T)
        return np.sqrt(np.maximum(sq_dists, 0.0)).astype(np.float32)

    if metric_key == "cosine":
        q_unit = _normalize_rows_unit(q_arr, eps=eps)
        t_unit = _normalize_rows_unit(t_arr, eps=eps)
        cos_sim = q_unit @ t_unit.T
        return np.clip(1.0 - cos_sim, 0.0, 2.0).astype(np.float32)

    raise ValueError(f"Unsupported metric '{metric}'. Expected 'euclidean' or 'cosine'.")


# %% [Block 3] 1-NN and K-NN Classifier with Nearest-Neighbour Tie-Breaking
# ---------------------------------------------------------------------------
def _majority_vote_nearest_tiebreak(sorted_neighbour_labels: np.ndarray) -> np.ndarray:
    """Predict majority class per row; break ties by the closest neighbour."""
    preds = np.empty(sorted_neighbour_labels.shape[0], dtype=np.int64)
    for row_idx, row in enumerate(sorted_neighbour_labels):
        labels_list = row.tolist()
        counts: dict[int, int] = {}
        for lbl in labels_list:
            counts[lbl] = counts.get(lbl, 0) + 1
        max_count = max(counts.values())
        # Labels are ordered closest -> farthest, so first hit with max_count breaks ties cleanly
        for lbl in labels_list:
            if counts[lbl] == max_count:
                preds[row_idx] = lbl
                break
    return preds


def predict_from_distance_matrix(
    distances: np.ndarray,
    y_train: np.ndarray,
    k: int = 1,
) -> np.ndarray:
    """Predict labels from a precomputed (M, N_train) distance matrix for any k >= 1."""
    if k < 1 or k > len(y_train):
        raise ValueError(f"k must be in [1, {len(y_train)}], got {k}.")

    if k == 1:
        nearest_idx = np.argmin(distances, axis=1)
        return y_train[nearest_idx].astype(np.int64, copy=False)

    part_idx = np.argpartition(distances, kth=k - 1, axis=1)[:, :k]
    part_dists = np.take_along_axis(distances, part_idx, axis=1)
    order_within_k = np.argsort(part_dists, axis=1, kind="mergesort")
    top_k_idx = np.take_along_axis(part_idx, order_within_k, axis=1)
    top_k_labels = y_train[top_k_idx]
    return _majority_vote_nearest_tiebreak(top_k_labels)


class NearestNeighbourClassifier:
    """Vectorised NumPy 1-NN and K-NN classifier with optional TRAIN standardisation."""

    def __init__(
        self,
        k: int = 1,
        metric: str = "euclidean",
        standardize: bool = True,
        batch_size: int = 256,
    ) -> None:
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        metric_key = metric.lower()
        if metric_key not in ("euclidean", "cosine"):
            raise ValueError(f"Unsupported metric '{metric}'. Expected 'euclidean' or 'cosine'.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

        self.k = int(k)
        self.metric = metric_key
        self.standardize = bool(standardize)
        self.batch_size = int(batch_size)

        self.scaler_: StandardScalerNP | None = None
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> NearestNeighbourClassifier:
        """Store TRAIN features/labels and fit TRAIN-only standardisation if enabled."""
        X_arr = _validate_feature_matrix(X_train, name="X_train")
        y_arr = np.asarray(y_train, dtype=np.int64)
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError(
                f"y_train shape {y_arr.shape} must match X_train samples ({X_arr.shape[0]})."
            )
        if self.k > X_arr.shape[0]:
            raise ValueError(f"k={self.k} exceeds number of training samples ({X_arr.shape[0]}).")

        if self.standardize:
            self.scaler_ = StandardScalerNP().fit(X_arr)
            self.X_train_ = self.scaler_.transform(X_arr)
        else:
            self.scaler_ = None
            self.X_train_ = X_arr

        self.y_train_ = y_arr
        return self

    def predict(self, X_query: np.ndarray) -> np.ndarray:
        """Predict class labels for query samples in vectorised batches."""
        if self.X_train_ is None or self.y_train_ is None:
            raise RuntimeError("Classifier must be fitted before calling predict().")

        X_arr = _validate_feature_matrix(X_query, name="X_query")
        if self.scaler_ is not None:
            X_arr = self.scaler_.transform(X_arr)

        preds: list[np.ndarray] = []
        n_queries = X_arr.shape[0]
        for start in range(0, n_queries, self.batch_size):
            batch = X_arr[start : start + self.batch_size]
            dists = compute_distance_matrix(batch, self.X_train_, metric=self.metric)
            preds.append(predict_from_distance_matrix(dists, self.y_train_, k=self.k))
        return np.concatenate(preds).astype(np.int64, copy=False)


# %% [Block 4] Pure-NumPy Metrics & VAL Grid Search
# ---------------------------------------------------------------------------
def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute top-1 classification accuracy in [0.0, 1.0]."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape or yt.ndim != 1 or yt.size == 0:
        raise ValueError(f"Expected matching non-empty 1D label arrays, got {yt.shape} and {yp.shape}.")
    return float(np.mean(yt == yp))


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> np.ndarray:
    """Compute (num_classes, num_classes) confusion matrix (rows=true, cols=pred)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape or yt.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {yt.shape} and {yp.shape}.")
    if (yt < 0).any() or (yt >= num_classes).any() or (yp < 0).any() or (yp >= num_classes).any():
        raise ValueError(f"Labels must be in [0, {num_classes - 1}].")

    flat_idx = yt * num_classes + yp
    return np.bincount(flat_idx, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )


def compute_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int | None = None,
) -> float:
    """Compute unweighted macro-averaged F1 score across classes."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape or yt.ndim != 1 or yt.size == 0:
        raise ValueError(f"Expected matching non-empty 1D arrays, got {yt.shape} and {yp.shape}.")

    if num_classes is None:
        classes = np.unique(np.concatenate([yt, yp]))
        label_map = {int(c): idx for idx, c in enumerate(classes)}
        yt_mapped = np.array([label_map[int(c)] for c in yt], dtype=np.int64)
        yp_mapped = np.array([label_map[int(c)] for c in yp], dtype=np.int64)
        cm = compute_confusion_matrix(yt_mapped, yp_mapped, num_classes=len(classes))
    else:
        cm = compute_confusion_matrix(yt, yp, num_classes=num_classes)

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn

    f1_per_class = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0.0)
    return float(np.mean(f1_per_class))


def grid_search_knn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    k_values: Sequence[int] = KNN_K_VALUES,
    distances: Sequence[str] = KNN_DISTANCES,
    standardize: bool = True,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Grid search K and distance metric on VAL, reusing distance matrices per metric."""
    X_tr = _validate_feature_matrix(X_train, name="X_train")
    X_va = _validate_feature_matrix(X_val, name="X_val")
    y_tr = np.asarray(y_train, dtype=np.int64)
    y_va = np.asarray(y_val, dtype=np.int64)

    if standardize:
        scaler = StandardScalerNP().fit(X_tr)
        X_tr = scaler.transform(X_tr)
        X_va = scaler.transform(X_va)

    trials: list[dict[str, Any]] = []
    for metric in distances:
        metric_key = metric.lower()
        t_dist0 = time.perf_counter()
        dist_mat = compute_distance_matrix(X_va, X_tr, metric=metric_key)
        dist_time_s = time.perf_counter() - t_dist0

        for k in k_values:
            t_vote0 = time.perf_counter()
            y_pred = predict_from_distance_matrix(dist_mat, y_tr, k=int(k))
            vote_time_s = time.perf_counter() - t_vote0
            total_pred_s = dist_time_s + vote_time_s

            acc = compute_accuracy(y_va, y_pred)
            macro_f1 = compute_macro_f1(y_va, y_pred, num_classes=num_classes)
            trials.append(
                {
                    "k": int(k),
                    "metric": metric_key,
                    "val_accuracy": acc,
                    "val_macro_f1": macro_f1,
                    "prediction_time_s": total_pred_s,
                    "ms_per_image": total_pred_s * 1000.0 / len(y_va),
                }
            )

    best = max(
        trials,
        key=lambda t: (t["val_accuracy"], t["val_macro_f1"], -t["k"]),
    )
    return {"trials": trials, "best": dict(best)}
