"""Read-only-safe demonstration table reproduction and metric verification (no retraining).

Milestone 2 Owner: Mahmoud Ahmed Elgazzar (2200928)

Designed for ``notebooks/m2/06_demo_reproduce_table.ipynb``:
- Strictly separates ``artifacts_input_dir`` (read-only, e.g. ``/kaggle/input/...``) from
  ``writable_output_dir`` (writable, e.g. ``/kaggle/working/m2_demo_output``).
- Recomputes classification top-1 accuracy, unweighted 37-breed macro-F1, and confusion
  matrices directly from saved ``y_true`` and ``y_pred`` arrays inside
  ``final_test_cache/test_classifier_*_preds.npz``.
- Cross-checks recomputed metrics against the saved official TEST JSON records and raises
  a clear ``ValueError`` if any mismatch is found.
- Reproduces Table 2.1 (plus Tables 2.2-2.5) into ``writable_output_dir`` in seconds
  without retraining any model or re-running GPU TEST inference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.m2.config import NUM_CLASSES
from src.m2.metrics import compute_classification_metrics
from src.m2.reporting import (
    build_table_2_1_classifiers,
    build_table_2_2_semantic,
    build_table_2_3_instance,
    build_table_2_4_hpo,
    build_table_pet_iou_comparison,
)


def _locate_subdir(root: Path, name: str) -> Path:
    """Locate ``<root>/<name>`` or one nested folder deep (e.g. Kaggle dataset mount)."""
    direct = root / name
    if direct.is_dir():
        return direct
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / name).is_dir():
                return child / name
    return direct


def verify_and_recompute_classifier_predictions(
    test_cache_dir: Path,
    atol: float = 1e-6,
) -> list[dict[str, Any]]:
    """Recompute accuracy & macro-F1 from saved NPZ predictions and verify against saved JSON."""
    if not test_cache_dir.is_dir():
        return []

    rows: list[dict[str, Any]] = []
    for json_path in sorted(test_cache_dir.glob("test_classifier_*.json")):
        with json_path.open("r", encoding="utf-8") as fh:
            saved = json.load(fh)
        if saved.get("is_official_test") is not True:
            continue

        tag = str(saved.get("tag", json_path.stem.replace("test_classifier_", "")))
        npz_path = test_cache_dir / f"test_classifier_{tag}_preds.npz"
        if not npz_path.is_file() and saved.get("preds_npz"):
            cand = Path(str(saved["preds_npz"]))
            if cand.is_file():
                npz_path = cand
        if not npz_path.is_file():
            raise FileNotFoundError(
                f"Saved prediction archive missing for official classifier '{tag}': expected {npz_path}"
            )

        with np.load(npz_path) as data:
            y_true = data["y_true"]
            y_pred = data["y_pred"]

        recomputed = compute_classification_metrics(y_true, y_pred, num_classes=NUM_CLASSES)
        rec_acc = float(recomputed["accuracy"])
        rec_f1 = float(recomputed["macro_f1"])
        saved_acc = float(saved["test_accuracy"])
        saved_f1 = float(saved["test_macro_f1"])

        acc_diff = abs(rec_acc - saved_acc)
        f1_diff = abs(rec_f1 - saved_f1)
        if acc_diff > atol or f1_diff > atol:
            raise ValueError(
                f"Metric verification FAILED for '{tag}': "
                f"recomputed acc={rec_acc:.6f} vs saved={saved_acc:.6f} (diff={acc_diff:.2e}); "
                f"recomputed macro_f1={rec_f1:.6f} vs saved={saved_f1:.6f} (diff={f1_diff:.2e})."
            )

        rows.append(
            {
                "tag": tag,
                "model_key": str(saved.get("model_key", tag)),
                "num_test_samples": int(len(y_true)),
                "recomputed_test_accuracy": rec_acc,
                "saved_test_accuracy": saved_acc,
                "recomputed_test_macro_f1": rec_f1,
                "saved_test_macro_f1": saved_f1,
                "max_abs_diff": float(max(acc_diff, f1_diff)),
                "verified_match": True,
            }
        )

    return rows


def reproduce_tables_from_saved_artifacts(
    artifacts_input_dir: str | Path,
    writable_output_dir: str | Path,
    m1_tables_dir: str | Path | None = None,
    features_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Reproduce Milestone 2 tables strictly from read-only saved artifacts into a writable folder.

    Never writes to ``artifacts_input_dir``, never retrains any model, and never runs TEST inference.
    """
    in_root = Path(artifacts_input_dir)
    if not in_root.exists():
        raise FileNotFoundError(f"Saved artifacts input directory not found: {in_root}")

    out_root = Path(writable_output_dir)
    tables_out = out_root / "tables"
    tables_out.mkdir(parents=True, exist_ok=True)

    logs_dir = _locate_subdir(in_root, "logs")
    test_cache_dir = _locate_subdir(in_root, "final_test_cache")

    # 1. Recompute & cross-verify classifier accuracy & macro-F1 directly from saved y_true/y_pred
    verification_rows = verify_and_recompute_classifier_predictions(test_cache_dir)
    ver_df = pd.DataFrame(verification_rows)
    ver_csv = tables_out / "demo_recomputed_verification.csv"
    ver_df.to_csv(ver_csv, index=False)

    # 2. Reproduce Tables 2.1 - 2.5 strictly into writable tables_out
    m1_dir = Path(m1_tables_dir) if m1_tables_dir is not None else None
    feat_dir = Path(features_dir) if features_dir is not None else None
    t21 = build_table_2_1_classifiers(
        logs_dir=logs_dir,
        test_cache_dir=test_cache_dir,
        tables_dir=tables_out,
        m1_tables_dir=m1_dir,
        features_dir=feat_dir,
    )
    t22 = build_table_2_2_semantic(
        logs_dir=logs_dir,
        test_cache_dir=test_cache_dir,
        tables_dir=tables_out,
    )
    t23 = build_table_2_3_instance(
        logs_dir=logs_dir,
        test_cache_dir=test_cache_dir,
        tables_dir=tables_out,
    )
    t24 = build_table_2_4_hpo(
        logs_dir=logs_dir,
        test_cache_dir=test_cache_dir,
        tables_dir=tables_out,
    )
    t25 = build_table_pet_iou_comparison(
        test_cache_dir=test_cache_dir,
        tables_dir=tables_out,
    )

    summary = {
        "artifacts_input_dir": str(in_root),
        "writable_output_dir": str(out_root),
        "verified_classifiers_count": len(verification_rows),
        "all_recomputed_metrics_match": all(r["verified_match"] for r in verification_rows),
        "verification_csv": str(ver_csv),
        "tables": {
            "table_2_1": str(tables_out / "table_2_1_classifiers.csv"),
            "table_2_2": str(tables_out / "table_2_2_semantic_segmentation.csv"),
            "table_2_3": str(tables_out / "table_2_3_instance_segmentation.csv"),
            "table_2_4": str(tables_out / "table_2_4_hyperparameter_tuning.csv"),
            "table_2_5_pet_iou": str(tables_out / "table_2_5_pet_iou_comparison.csv"),
        },
        "row_counts": {
            "table_2_1": int(len(t21)),
            "table_2_2": int(len(t22)),
            "table_2_3": int(len(t23)),
            "table_2_4": int(len(t24)),
            "table_2_5_pet_iou": int(len(t25)),
        },
    }
    with (out_root / "demo_reproduction_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary
