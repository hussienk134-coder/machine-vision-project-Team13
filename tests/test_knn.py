"""Unit and integration tests for src.m1.knn."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier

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


def test_standard_scaler_fits_train_only_and_guards_constants() -> None:
    """Verify StandardScalerNP fits on TRAIN only and handles zero-variance columns."""
    rng = np.random.default_rng(42)
    X_train = rng.normal(loc=50.0, scale=10.0, size=(100, 6)).astype(np.float32)
    X_train[:, 2] = 7.0  # constant feature column

    X_val = rng.normal(loc=80.0, scale=20.0, size=(25, 6)).astype(np.float32)

    scaler = StandardScalerNP()
    with pytest.raises(RuntimeError, match="fitted"):
        scaler.transform(X_val)

    X_tr_scaled = scaler.fit_transform(X_train)
    assert X_tr_scaled.dtype == np.float32
    np.testing.assert_allclose(X_tr_scaled[:, [0, 1, 3, 4, 5]].mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(X_tr_scaled[:, [0, 1, 3, 4, 5]].std(axis=0), 1.0, atol=1e-5)
    np.testing.assert_array_equal(X_tr_scaled[:, 2], 0.0)

    # VAL must be shifted by TRAIN mean (50), not VAL's own mean (80)
    X_va_scaled = scaler.transform(X_val)
    assert X_va_scaled[:, 0].mean() > 1.5


def test_compute_distance_matrix_matches_scipy_euclidean_and_cosine() -> None:
    """Verify vectorised Euclidean and Cosine distances match SciPy cdist exactly."""
    rng = np.random.default_rng(42)
    X_query = rng.normal(size=(15, 24)).astype(np.float32)
    X_train = rng.normal(size=(40, 24)).astype(np.float32)

    for metric in ("euclidean", "cosine"):
        got = compute_distance_matrix(X_query, X_train, metric=metric)
        ref = cdist(X_query, X_train, metric=metric).astype(np.float32)
        assert got.shape == (15, 40)
        assert got.dtype == np.float32
        np.testing.assert_allclose(got, ref, atol=1e-5)

    # Identical points must have distance ~0 and zero-norm row must remain finite
    self_dist = compute_distance_matrix(X_train[:5], X_train[:5], metric="euclidean")
    np.testing.assert_allclose(np.diag(self_dist), 0.0, atol=1e-5)

    zero_query = np.zeros((2, 8), dtype=np.float32)
    cos_zero = compute_distance_matrix(zero_query, X_train[:, :8], metric="cosine")
    assert np.isfinite(cos_zero).all()
    np.testing.assert_allclose(cos_zero, 1.0, atol=1e-6)


def test_tie_breaking_uses_nearest_neighbour() -> None:
    """Verify K-NN breaks vote ties strictly in favour of the closest tied neighbour."""
    # Distances strictly ascending: idx 0..4 -> dist 0.1, 0.2, 0.3, 0.4, 0.5
    dists = np.array(
        [
            [0.1, 0.2, 0.3, 0.4, 0.5],
            [0.1, 0.2, 0.3, 0.4, 0.5],
        ],
        dtype=np.float32,
    )
    # Row 0: neighbours ordered [5, 7, 12, 7, 12] -> 7 and 12 tie (2 votes each); 7 is closer (0.2 < 0.3)
    # Row 1: flipped tie order -> 12 must win
    y_train_a = np.array([5, 7, 12, 7, 12], dtype=np.int64)
    y_train_b = np.array([5, 12, 7, 12, 7], dtype=np.int64)

    pred_a = predict_from_distance_matrix(dists[:1], y_train_a, k=5)
    pred_b = predict_from_distance_matrix(dists[1:], y_train_b, k=5)
    assert int(pred_a[0]) == 7
    assert int(pred_b[0]) == 12


def test_knn_classifier_matches_sklearn_on_separated_clusters() -> None:
    """Verify 1-NN and K-NN match scikit-learn on clean multi-class data."""
    rng = np.random.default_rng(42)
    centers = np.array([[0, 0, 5], [5, 0, 0], [0, 5, 0], [5, 5, 5]], dtype=np.float32)
    X_train = np.vstack([c + rng.normal(scale=0.35, size=(25, 3)) for c in centers]).astype(np.float32)
    y_train = np.repeat(np.arange(4), 25)

    X_test = np.vstack([c + rng.normal(scale=0.35, size=(10, 3)) for c in centers]).astype(np.float32)
    y_test = np.repeat(np.arange(4), 10)

    for k, metric in ((1, "euclidean"), (3, "euclidean"), (5, "cosine")):
        ours = NearestNeighbourClassifier(k=k, metric=metric, standardize=False, batch_size=12)
        ours.fit(X_train, y_train)
        y_ours = ours.predict(X_test)

        ref = KNeighborsClassifier(n_neighbors=k, metric=metric)
        ref.fit(X_train, y_train)
        y_ref = ref.predict(X_test)

        np.testing.assert_array_equal(y_ours, y_ref)
        assert compute_accuracy(y_test, y_ours) >= 0.95


def test_metrics_and_grid_search_knn() -> None:
    """Verify accuracy, macro-F1, confusion matrix, and grid_search_knn output."""
    y_true = np.array([0, 0, 1, 1, 2, 2, 2], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 1, 2, 0, 2], dtype=np.int64)

    assert compute_accuracy(y_true, y_pred) == pytest.approx(accuracy_score(y_true, y_pred))
    np.testing.assert_array_equal(
        compute_confusion_matrix(y_true, y_pred, num_classes=3),
        confusion_matrix(y_true, y_pred, labels=[0, 1, 2]),
    )
    assert compute_macro_f1(y_true, y_pred, num_classes=3) == pytest.approx(
        f1_score(y_true, y_pred, average="macro", zero_division=0)
    )

    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(60, 12)).astype(np.float32)
    y_tr = np.repeat(np.arange(6), 10)
    X_va = X_tr[:18] + rng.normal(scale=0.1, size=(18, 12)).astype(np.float32)
    y_va = y_tr[:18]

    res = grid_search_knn(X_tr, y_tr, X_va, y_va, k_values=(3, 5), distances=("euclidean", "cosine"), num_classes=6)
    assert len(res["trials"]) == 4
    assert res["best"]["val_accuracy"] >= 0.8
