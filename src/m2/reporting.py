"""Milestone 2 reporting pipeline: CSV tables (2.1-2.4 + matched pet IoU), plots, diagrams, and M1 integration.

Milestone 2 Owner: Hussein Khaled Hussein (2201055)

Compliance & honesty guarantees:
- Strictly excludes smoke-test records (``is_smoke_record``) and non-official partial TEST caches.
- Selects learning curves from the ACTUAL winning VAL checkpoints recorded in ledgers (never alphabetical fallback).
- Integrates available Milestone 1 tables (1.1, 1.2, 1.3, 1.4, 1.5, backbone_metadata.json),
  selecting the official best M1 K-NN strictly using VAL accuracy and marking missing M1 tables PENDING.
- Keeps incomparable metrics (classification accuracy vs. semantic mIoU vs. instance COCO AP) on separate panels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.m2.checkpoints import (
    is_smoke_record,
    select_best_classifier_record,
    select_best_instance_record,
    select_best_semantic_record,
)
from src.m2.config import (
    BREED_NAMES,
    CLASSIFIER_MODELS,
    PROJECT_ROOT,
    SEMANTIC_IMAGE_SIZE,
    resolve_m2_paths,
)


def _read_jsonl_production(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL trial ledger while strictly filtering out any smoke/subset entries."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if is_smoke_record(rec):
                continue
            rows.append(rec)
    # Deduplicate by trial_id preserving latest entry
    dedup: dict[str, dict[str, Any]] = {}
    for rec in rows:
        dedup[str(rec.get("trial_id", len(dedup)))] = rec
    return list(dedup.values())


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _read_official_test_json(path: Path) -> dict[str, Any] | None:
    """Load a cached TEST JSON only if it represents an official full-TEST evaluation."""
    data = _read_json(path)
    if data is None:
        return None
    if data.get("is_official_test") is not True:
        return None
    return data


def _first_present(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in row and pd.notna(row[k]):
            return row[k]
    return None


def _is_truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return False
    return str(val).strip().lower() in ("true", "1", "yes")


# ---------------------------------------------------------------------------
# 1. Milestone 1 Integration (Auto-Discovery, Real Schemas, VAL-Only Selection)
# ---------------------------------------------------------------------------
_M1_TABLE_MARKERS: tuple[str, ...] = (
    "table_1_2_feature_sets.csv",
    "m1_evaluation_summary.json",
    "table_1_3_knn_grid.csv",
    "table_1_1_preprocessing.csv",
    "m1_best_knn.json",
)


def _dir_has_m1_tables(d: Path) -> bool:
    return d.is_dir() and any((d / m).is_file() for m in _M1_TABLE_MARKERS)


def _dir_has_backbone_meta(d: Path) -> bool:
    return d.is_dir() and (d / "backbone_metadata.json").is_file()


def discover_m1_paths(
    m1_tables_dir: str | Path | None = None,
    features_dir: str | Path | None = None,
    search_roots: list[str | Path] | None = None,
) -> dict[str, Path | None]:
    """Locate Milestone 1 ``tables/``, ``features/``, and ``figures/`` directories portably.

    Supports:
    - Explicit directory overrides (pointing directly to ``tables/`` OR to an M1 root folder)
    - Team 13's canonical ``results/m1_results/tables/`` and ``features/m1_features/`` layout
    - Legacy ``results/tables/`` and ``features/`` layout
    - Automatic discovery under Kaggle ``/kaggle/input/`` (any nesting depth)
    """
    resolved_tables: Path | None = None
    resolved_features: Path | None = None
    resolved_figures: Path | None = None

    # 1. Explicit m1_tables_dir override
    if m1_tables_dir is not None:
        base = Path(m1_tables_dir)
        for cand in (
            base,
            base / "tables",
            base / "m1_results" / "tables",
            base / "results" / "m1_results" / "tables",
            base / "results" / "tables",
        ):
            if _dir_has_m1_tables(cand):
                resolved_tables = cand
                break
        if resolved_tables is None:
            resolved_tables = base

    # 2. Explicit features_dir override
    if features_dir is not None:
        fbase = Path(features_dir)
        for cand in (
            fbase,
            fbase / "m1_features",
            fbase / "features" / "m1_features",
            fbase / "features",
        ):
            if _dir_has_backbone_meta(cand):
                resolved_features = cand
                break
        if resolved_features is None:
            resolved_features = fbase

    # 3. Search candidate roots when tables_dir was not explicitly supplied
    candidate_roots: list[Path] = []
    if search_roots:
        candidate_roots.extend(Path(r) for r in search_roots if r is not None)
    if Path("/kaggle/input").is_dir():
        candidate_roots.append(Path("/kaggle/input"))
    candidate_roots.append(PROJECT_ROOT)

    if resolved_tables is None:
        # Prioritize canonical results/m1_results/tables with rich tables (table_1_2 / summary)
        for root in candidate_roots:
            if not root.exists():
                continue
            for sub in (
                root / "results" / "m1_results" / "tables",
                root / "m1_results" / "tables",
                root / "tables",
                root / "results" / "tables",
            ):
                if (sub / "table_1_2_feature_sets.csv").is_file() or (
                    sub / "m1_evaluation_summary.json"
                ).is_file():
                    resolved_tables = sub
                    break
            if resolved_tables is not None:
                break
            # Recursive scan (e.g. /kaggle/input/team13-m1-results/...)
            for marker in ("table_1_2_feature_sets.csv", "m1_evaluation_summary.json"):
                matches = sorted(root.rglob(marker))
                if matches:
                    resolved_tables = matches[0].parent
                    break
            if resolved_tables is not None:
                break

        # Fallback to any directory containing table_1_1_preprocessing.csv (legacy local checkout)
        if resolved_tables is None:
            for cand in (
                PROJECT_ROOT / "results" / "m1_results" / "tables",
                PROJECT_ROOT / "results" / "tables",
            ):
                if _dir_has_m1_tables(cand):
                    resolved_tables = cand
                    break
        if resolved_tables is None:
            resolved_tables = PROJECT_ROOT / "results" / "m1_results" / "tables"

    # 4. Derive features_dir relative to resolved_tables first (keeps paired Kaggle M1 dataset together!)
    if resolved_features is None:
        derived_roots: list[Path] = []
        if resolved_tables is not None:
            for anc in (
                resolved_tables.parent,
                resolved_tables.parent.parent,
                resolved_tables.parent.parent.parent,
            ):
                if anc.is_dir() and anc not in derived_roots:
                    derived_roots.append(anc)
        for root in derived_roots + candidate_roots:
            if not root.exists():
                continue
            for sub in (
                root / "features" / "m1_features",
                root / "m1_features",
                root / "features",
                root,
            ):
                if _dir_has_backbone_meta(sub):
                    resolved_features = sub
                    break
            if resolved_features is not None:
                break
            matches = sorted(root.rglob("backbone_metadata.json"))
            if matches:
                resolved_features = matches[0].parent
                break
        if resolved_features is None:
            resolved_features = PROJECT_ROOT / "features" / "m1_features"

    # 5. Sibling figures directory if available
    if resolved_tables is not None:
        sib_fig = resolved_tables.parent / "figures"
        if sib_fig.is_dir():
            resolved_figures = sib_fig

    return {
        "tables_dir": resolved_tables,
        "features_dir": resolved_features,
        "figures_dir": resolved_figures,
    }


def load_m1_confusion_matrix(
    cm_csv_path: Path,
    expected_class_names: tuple[str, ...] = BREED_NAMES,
) -> dict[str, Any] | None:
    """Load, validate class ordering, and independently verify metrics from ``cm_best_m1_test.csv``."""
    if not cm_csv_path.is_file():
        return None
    df = pd.read_csv(cm_csv_path, index_col=0)
    expected = list(expected_class_names)
    if df.shape != (len(expected), len(expected)):
        raise ValueError(
            f"M1 confusion matrix '{cm_csv_path}' has shape {df.shape}, expected "
            f"({len(expected)}, {len(expected)})."
        )
    if list(df.index) != expected or list(df.columns) != expected:
        raise ValueError(
            f"M1 confusion matrix '{cm_csv_path}' class ordering does not match canonical BREED_NAMES!"
        )
    cm = df.to_numpy(dtype=np.int64)
    total = int(cm.sum())
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_total = cm.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, pred_total, out=np.zeros_like(tp), where=pred_total > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )
    return {
        "path": str(cm_csv_path),
        "matrix": cm,
        "num_classes": int(len(expected)),
        "total": total,
        "correct": int(np.trace(cm)),
        "accuracy": float(np.trace(cm) / total) if total > 0 else 0.0,
        "macro_f1": float(np.mean(f1)),
        "class_order_verified": True,
    }


def load_m1_results_summary(
    m1_tables_dir: Path | None = None,
    features_dir: Path | None = None,
    search_roots: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Inspect all Milestone 1 result tables, confusion matrix, per-class metrics, and metadata.

    Supports Team 13's real M1 outputs under ``results/m1_results/tables/`` and
    ``features/m1_features/`` (as well as legacy ``results/tables/`` and ``features/``):
    - ``table_1_1_preprocessing.csv``
    - ``table_1_2_feature_sets.csv``
    - ``table_1_3_knn_grid.csv`` (filters strictly to ``is_chosen == True`` for K-NN candidates)
    - ``table_1_4_mrmr.csv`` (and fallback ``table_1_4_feature_selection.csv``)
    - ``table_1_5_cost.csv`` (separates ``extraction_ms_per_img`` from ``prediction_ms_per_img`` + hardware)
    - ``m1_evaluation_summary.json`` (and legacy ``m1_best_knn.json``)
    - ``winning_preprocessing.json``
    - ``cm_best_m1_test.csv`` (verified 37x37 with canonical ``BREED_NAMES`` ordering)
    - ``per_class_metrics_best_test.csv``
    - ``backbone_metadata.json`` (frozen Swin-Tiny params, memory, TRAIN/VAL/TEST extraction times)

    Best M1 K-NN selection strictly uses VAL accuracy (tie-breaking on VAL macro-F1), NEVER TEST.
    Separates extraction latency from K-NN prediction latency and labels estimated end-to-end sums.
    """
    discovered = discover_m1_paths(
        m1_tables_dir=m1_tables_dir,
        features_dir=features_dir,
        search_roots=search_roots,
    )
    tables_dir = discovered["tables_dir"] or (PROJECT_ROOT / "results" / "m1_results" / "tables")
    feat_dir = discovered["features_dir"] or (PROJECT_ROOT / "features" / "m1_features")

    t14_mrmr_path = tables_dir / "table_1_4_mrmr.csv"
    t14_legacy_path = tables_dir / "table_1_4_feature_selection.csv"
    t14_path = t14_mrmr_path if t14_mrmr_path.is_file() else t14_legacy_path

    table_paths = {
        "table_1_1_preprocessing": tables_dir / "table_1_1_preprocessing.csv",
        "table_1_2_feature_sets": tables_dir / "table_1_2_feature_sets.csv",
        "table_1_3_knn_grid": tables_dir / "table_1_3_knn_grid.csv",
        "table_1_4_mrmr": t14_path,
        "table_1_5_cost": tables_dir / "table_1_5_cost.csv",
    }
    availability = {k: p.is_file() for k, p in table_paths.items()}
    # Backward-compatible alias key used by earlier tests/callers
    availability["table_1_4_feature_selection"] = availability["table_1_4_mrmr"]

    eval_summary_json = _read_json(tables_dir / "m1_evaluation_summary.json")
    winning_preproc_json = _read_json(tables_dir / "winning_preprocessing.json")
    backbone_meta = _read_json(feat_dir / "backbone_metadata.json")
    cm_info = load_m1_confusion_matrix(tables_dir / "cm_best_m1_test.csv")

    per_class_path = tables_dir / "per_class_metrics_best_test.csv"
    per_class_summary: dict[str, Any] | None = None
    if per_class_path.is_file():
        df_pc = pd.read_csv(per_class_path)
        per_class_summary = {
            "path": str(per_class_path),
            "num_classes": int(len(df_pc)),
            "total_support": int(df_pc["support"].sum()) if "support" in df_pc.columns else None,
            "total_correct": int(df_pc["correct"].sum()) if "correct" in df_pc.columns else None,
        }

    availability["m1_evaluation_summary"] = eval_summary_json is not None
    availability["winning_preprocessing"] = winning_preproc_json is not None
    availability["cm_best_m1_test"] = cm_info is not None
    availability["per_class_metrics_best_test"] = per_class_summary is not None
    availability["backbone_metadata"] = backbone_meta is not None

    m1_hardware: dict[str, str] = {}
    if isinstance(eval_summary_json, dict) and isinstance(eval_summary_json.get("hardware"), dict):
        m1_hardware = {str(k): str(v) for k, v in eval_summary_json["hardware"].items()}

    # Parse Table 1.5 cost breakdown (real schema: category, item, feature_dim,
    # extraction_ms_per_img, memory_mb_all_splits, selection_time_s, prediction_ms_per_img, hardware)
    cost_details: dict[str, dict[str, Any]] = {}
    if table_paths["table_1_5_cost"].is_file():
        df_cost = pd.read_csv(table_paths["table_1_5_cost"])
        for _, r in df_cost.iterrows():
            rd = r.to_dict()
            name = _first_present(rd, ("item", "method", "feature_set", "config_name", "name"))
            if name is None:
                continue
            ext_ms = _first_present(rd, ("extraction_ms_per_img", "extraction_ms_per_image"))
            pred_ms = _first_present(
                rd,
                ("prediction_ms_per_img", "prediction_ms_per_image", "knn_test_ms_per_img"),
            )
            legacy_total_ms = _first_present(
                rd, ("total_ms_per_img", "total_ms_per_image", "ms_per_image")
            )
            mem_mb = _first_present(rd, ("memory_mb_all_splits", "memory_mb"))
            sel_s = _first_present(rd, ("selection_time_s",))
            hw = _first_present(rd, ("hardware",))
            fdim = _first_present(rd, ("feature_dim", "feature_count"))
            cost_details[str(name)] = {
                "category": str(rd.get("category", "")),
                "feature_dim": int(fdim) if fdim is not None else None,
                "extraction_ms_per_img": float(ext_ms) if ext_ms is not None else None,
                "prediction_ms_per_img": float(pred_ms) if pred_ms is not None else None,
                "legacy_total_ms_per_img": float(legacy_total_ms) if legacy_total_ms is not None else None,
                "memory_mb_all_splits": float(mem_mb) if mem_mb is not None else None,
                "selection_time_s": float(sel_s) if sel_s is not None else None,
                "hardware": str(hw) if hw is not None else None,
            }

    cost_points: list[dict[str, Any]] = []

    # Table 1.1 preprocessing configs (VAL 1-NN accuracy; latency = preprocess + extraction only)
    if table_paths["table_1_1_preprocessing"].is_file():
        df_11 = pd.read_csv(table_paths["table_1_1_preprocessing"])
        for _, r in df_11.iterrows():
            rd = r.to_dict()
            val_acc = _first_present(rd, ("val_accuracy",))
            ms = _first_present(rd, ("total_ms_per_img", "extract_ms_per_img"))
            if val_acc is not None and ms is not None:
                cost_points.append(
                    {
                        "label": f"M1 Preproc ({rd.get('config_name', 'cfg')})",
                        "feature_set": str(rd.get("config_name", "preproc")),
                        "milestone": "M1",
                        "split": "VAL",
                        "accuracy": float(val_acc),
                        "extraction_ms_per_image": float(ms),
                        "knn_prediction_ms_per_image": None,
                        "ms_per_image": float(ms),
                        "latency_type": "measured_preprocess_plus_extract_only",
                        "hardware": m1_hardware.get("cpu", "Local CPU"),
                        "source": "table_1_1_preprocessing.csv",
                    }
                )

    # Collect K-NN candidates strictly for VAL-based selection (NEVER TEST!)
    knn_candidates: list[dict[str, Any]] = []

    def _enrich_and_build_candidate(
        *,
        source: str,
        feature_set: str,
        feature_count: int | None,
        knn_k: int | None,
        knn_metric: str | None,
        val_acc: float,
        val_f1: float | None,
        test_acc: float | None,
        test_f1: float | None,
        knn_pred_ms: float | None,
        selection_time_s: float | None = None,
        cost_key: str | None = None,
        label_override: str | None = None,
        legacy_total_ms: float | None = None,
    ) -> dict[str, Any]:
        cinfo = cost_details.get(cost_key or feature_set, {})
        ext_ms_table15 = cinfo.get("extraction_ms_per_img")
        pred_ms = knn_pred_ms if knn_pred_ms is not None else cinfo.get("prediction_ms_per_img")

        ext_ms_train: float | None = ext_ms_table15
        ext_ms_test: float | None = None
        ext_train_time_s: float | None = None
        knn_train_index_mb: float | None = None
        total_params: int = 0
        trainable_params: int = 0
        frozen_params: int = 0
        backbone_weights_mb: float | None = None
        ext_hw = cinfo.get("hardware")
        pred_hw = (
            f"CPU ({m1_hardware['cpu']})"
            if m1_hardware.get("cpu")
            else ("Local CPU" if pred_ms is not None else None)
        )

        uses_backbone = feature_set in ("backbone", "all") or feature_set.startswith("mrmr_")
        if uses_backbone and isinstance(backbone_meta, dict):
            bb_info = backbone_meta.get("backbone", {})
            bb_splits = backbone_meta.get("splits", {})
            if bb_info.get("total_params") is not None:
                total_params = int(bb_info["total_params"])
                trainable_params = int(bb_info.get("trainable_params", 0))
                frozen_params = int(bb_info.get("frozen_params", total_params - trainable_params))
                backbone_weights_mb = round((total_params * 4.0) / (1024.0 ** 2), 2)
            if feature_set == "backbone":
                if isinstance(bb_splits.get("train"), dict):
                    ext_ms_train = float(bb_splits["train"]["ms_per_image"])
                    ext_train_time_s = float(bb_splits["train"]["total_time_s"])
                    knn_train_index_mb = float(bb_splits["train"]["memory_mb"])
                if isinstance(bb_splits.get("test"), dict):
                    ext_ms_test = float(bb_splits["test"]["ms_per_image"])
                if bb_info.get("hardware") and not ext_hw:
                    ext_hw = f"GPU ({bb_info['hardware']})"

        if knn_train_index_mb is None and feature_count is not None:
            # 2,944 TRAIN samples * feature_count * 4 bytes (float32)
            knn_train_index_mb = round((2944 * int(feature_count) * 4.0) / (1024.0 ** 2), 2)

        est_e2e_test: float | None = None
        est_e2e_table15: float | None = None
        if ext_ms_test is not None and pred_ms is not None:
            est_e2e_test = round(ext_ms_test + pred_ms, 4)
        if ext_ms_table15 is not None and pred_ms is not None:
            est_e2e_table15 = round(ext_ms_table15 + pred_ms, 4)

        # Preferred reporting latency: same-split TEST estimated sum first, else Table 1.5 sum
        # (explicitly labeled mixed-split), else legacy total_ms, else K-NN only.
        if est_e2e_test is not None:
            reported_ms = est_e2e_test
            latency_type = "estimated_e2e_same_split_test"
            latency_note = (
                f"Estimated end-to-end = TEST extraction ({ext_ms_test:.4f} ms/img on {ext_hw or 'M1 GPU'}) "
                f"+ TEST K-NN ({pred_ms:.4f} ms/img on {pred_hw or 'M1 CPU'}); not single-pipeline measured."
            )
        elif est_e2e_table15 is not None:
            reported_ms = est_e2e_table15
            latency_type = "estimated_e2e_table15_train_extract_plus_test_knn"
            latency_note = (
                f"Estimated end-to-end = Table 1.5 TRAIN-split extraction ({ext_ms_table15:.4f} ms/img on "
                f"{ext_hw or 'M1 HW'}) + TEST K-NN ({pred_ms:.4f} ms/img on {pred_hw or 'M1 CPU'}); "
                "combines TRAIN extraction rate with TEST K-NN prediction rate."
            )
        elif legacy_total_ms is not None:
            reported_ms = float(legacy_total_ms)
            latency_type = "reported_ms_per_image"
            latency_note = "Directly supplied ms_per_image from M1 table."
        elif pred_ms is not None:
            reported_ms = float(pred_ms)
            latency_type = "measured_knn_prediction_only"
            latency_note = (
                f"Measured K-NN prediction only ({pred_ms:.4f} ms/img on {pred_hw or 'M1 CPU'}); "
                "excludes feature extraction time."
            )
        else:
            reported_ms = None
            latency_type = "unavailable"
            latency_note = "Latency unavailable."

        if label_override:
            model_label = label_override
        elif feature_set == "backbone" and knn_k is not None and knn_metric:
            dim_str = f"{feature_count}-D, " if feature_count is not None else ""
            model_label = f"M1 Best K-NN (Swin-Tiny {dim_str}K={knn_k}, {knn_metric})"
        elif knn_k is not None and knn_metric:
            model_label = f"M1 K-NN ({feature_set}, K={knn_k}, {knn_metric})"
        else:
            model_label = f"M1 K-NN ({feature_set})"

        return {
            "source": source,
            "feature_set": feature_set,
            "feature_count": int(feature_count) if feature_count is not None else None,
            "knn_k": int(knn_k) if knn_k is not None else None,
            "knn_metric": str(knn_metric) if knn_metric is not None else None,
            "model_label": model_label,
            "val_accuracy": float(val_acc),
            "val_macro_f1": float(val_f1) if val_f1 is not None else None,
            "test_accuracy": float(test_acc) if test_acc is not None else None,
            "test_macro_f1": float(test_f1) if test_f1 is not None else None,
            "knn_prediction_ms_per_image": float(pred_ms) if pred_ms is not None else None,
            "extraction_ms_per_image_train": float(ext_ms_train) if ext_ms_train is not None else None,
            "extraction_ms_per_image_test": float(ext_ms_test) if ext_ms_test is not None else None,
            "estimated_e2e_ms_per_image_test": est_e2e_test,
            "estimated_e2e_ms_per_image_table15": est_e2e_table15,
            "inference_ms_per_image": reported_ms,
            "latency_type": latency_type,
            "latency_note": latency_note,
            "extraction_hardware": ext_hw,
            "prediction_hardware": pred_hw,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "frozen_params": frozen_params,
            "backbone_weights_size_mb": backbone_weights_mb,
            "knn_train_index_mb": knn_train_index_mb,
            "memory_mb_all_splits": cinfo.get("memory_mb_all_splits"),
            "feature_extraction_train_time_s": ext_train_time_s,
            "selection_time_s": float(selection_time_s) if selection_time_s is not None else cinfo.get("selection_time_s"),
        }

    # A. Legacy explicit m1_best_knn.json (if present)
    explicit_json = _read_json(tables_dir / "m1_best_knn.json")
    if explicit_json is not None and explicit_json.get("val_accuracy") is not None:
        knn_candidates.append(
            _enrich_and_build_candidate(
                source=str(tables_dir / "m1_best_knn.json"),
                feature_set=str(explicit_json.get("feature_set", "m1_best_knn")),
                feature_count=explicit_json.get("feature_count"),
                knn_k=explicit_json.get("knn_k"),
                knn_metric=explicit_json.get("knn_metric"),
                val_acc=float(explicit_json["val_accuracy"]),
                val_f1=(
                    float(explicit_json["val_macro_f1"])
                    if explicit_json.get("val_macro_f1") is not None
                    else None
                ),
                test_acc=(
                    float(explicit_json["test_accuracy"])
                    if explicit_json.get("test_accuracy") is not None
                    else None
                ),
                test_f1=(
                    float(explicit_json["test_macro_f1"])
                    if explicit_json.get("test_macro_f1") is not None
                    else None
                ),
                knn_pred_ms=None,
                legacy_total_ms=(
                    float(explicit_json["inference_ms_per_image"])
                    if explicit_json.get("inference_ms_per_image") is not None
                    else None
                ),
                label_override=str(explicit_json.get("model_label", "M1 Best K-NN")),
            )
        )

    # B. Table 1.2 — Feature sets (primary source for all 9 feature sets)
    t12_feature_sets_seen: set[str] = set()
    if table_paths["table_1_2_feature_sets"].is_file():
        df_12 = pd.read_csv(table_paths["table_1_2_feature_sets"])
        for _, r in df_12.iterrows():
            rd = r.to_dict()
            val_acc = _first_present(rd, ("knn_val_accuracy", "val_knn_accuracy", "val_accuracy"))
            if val_acc is None:
                continue
            fset = str(_first_present(rd, ("feature_set", "method", "config_name")) or "unknown")
            t12_feature_sets_seen.add(fset)
            fcount = _first_present(rd, ("feature_count", "feature_dim"))
            knn_k = _first_present(rd, ("knn_chosen_k", "k"))
            knn_metric = _first_present(rd, ("knn_chosen_metric", "metric"))
            val_f1 = _first_present(rd, ("knn_val_macro_f1", "val_knn_macro_f1", "val_macro_f1"))
            test_acc = _first_present(rd, ("knn_test_accuracy", "test_knn_accuracy", "test_accuracy"))
            test_f1 = _first_present(rd, ("knn_test_macro_f1", "test_knn_macro_f1", "test_macro_f1"))
            pred_ms = _first_present(rd, ("knn_test_ms_per_img", "prediction_ms_per_img", "prediction_ms_per_image"))
            legacy_ms = _first_present(rd, ("total_ms_per_img", "ms_per_image"))

            cand = _enrich_and_build_candidate(
                source=str(table_paths["table_1_2_feature_sets"]),
                feature_set=fset,
                feature_count=int(fcount) if fcount is not None else None,
                knn_k=int(knn_k) if knn_k is not None else None,
                knn_metric=str(knn_metric) if knn_metric is not None else None,
                val_acc=float(val_acc),
                val_f1=float(val_f1) if val_f1 is not None else None,
                test_acc=float(test_acc) if test_acc is not None else None,
                test_f1=float(test_f1) if test_f1 is not None else None,
                knn_pred_ms=float(pred_ms) if pred_ms is not None else None,
                legacy_total_ms=float(legacy_ms) if legacy_ms is not None else None,
            )
            knn_candidates.append(cand)
            if cand["inference_ms_per_image"] is not None:
                cost_points.append(
                    {
                        "label": cand["model_label"],
                        "feature_set": fset,
                        "milestone": "M1",
                        "split": "TEST" if test_acc is not None else "VAL",
                        "accuracy": float(test_acc if test_acc is not None else val_acc),
                        "val_accuracy": float(val_acc),
                        "extraction_ms_per_image": (
                            cand["extraction_ms_per_image_test"]
                            if cand["extraction_ms_per_image_test"] is not None
                            else cand["extraction_ms_per_image_train"]
                        ),
                        "knn_prediction_ms_per_image": cand["knn_prediction_ms_per_image"],
                        "ms_per_image": float(cand["inference_ms_per_image"]),
                        "latency_type": cand["latency_type"],
                        "hardware": cand["extraction_hardware"] or cand["prediction_hardware"] or "M1 HW",
                        "source": table_paths["table_1_2_feature_sets"].name,
                    }
                )

    # C. Table 1.3 — K-NN VAL grid search (ONLY chosen VAL rows, avoiding duplicate pollution when Table 1.2 exists)
    if table_paths["table_1_3_knn_grid"].is_file():
        df_13 = pd.read_csv(table_paths["table_1_3_knn_grid"])
        has_is_chosen = "is_chosen" in df_13.columns
        for _, r in df_13.iterrows():
            rd = r.to_dict()
            if has_is_chosen and not _is_truthy(rd.get("is_chosen")):
                continue
            fset = str(_first_present(rd, ("feature_set", "method", "config_name")) or "unknown")
            if fset in t12_feature_sets_seen:
                continue  # Already represented with full metadata from Table 1.2
            val_acc = _first_present(rd, ("val_accuracy", "knn_val_accuracy"))
            if val_acc is None:
                continue
            val_f1 = _first_present(rd, ("val_macro_f1", "knn_val_macro_f1"))
            test_acc = _first_present(rd, ("test_accuracy_once", "knn_test_accuracy", "test_accuracy"))
            test_f1 = _first_present(rd, ("test_macro_f1_once", "knn_test_macro_f1", "test_macro_f1"))
            fcount = _first_present(rd, ("feature_count", "feature_dim"))
            knn_k = _first_present(rd, ("k", "knn_chosen_k"))
            knn_metric = _first_present(rd, ("metric", "knn_chosen_metric"))

            cand = _enrich_and_build_candidate(
                source=str(table_paths["table_1_3_knn_grid"]),
                feature_set=fset,
                feature_count=int(fcount) if fcount is not None else None,
                knn_k=int(knn_k) if knn_k is not None else None,
                knn_metric=str(knn_metric) if knn_metric is not None else None,
                val_acc=float(val_acc),
                val_f1=float(val_f1) if val_f1 is not None else None,
                test_acc=float(test_acc) if test_acc is not None else None,
                test_f1=float(test_f1) if test_f1 is not None else None,
                knn_pred_ms=None,
            )
            knn_candidates.append(cand)

    # D. Table 1.4 — mRMR feature selection (table_1_4_mrmr.csv or table_1_4_feature_selection.csv)
    mrmr_rows: list[dict[str, Any]] = []
    if table_paths["table_1_4_mrmr"].is_file():
        df_14 = pd.read_csv(table_paths["table_1_4_mrmr"])
        for _, r in df_14.iterrows():
            rd = r.to_dict()
            val_acc = _first_present(rd, ("val_accuracy", "knn_val_accuracy"))
            if val_acc is None:
                continue
            k_sub = _first_present(rd, ("k", "k_features"))
            k_int = int(k_sub) if k_sub is not None else None
            cost_key = f"mrmr_k={k_int}" if k_int is not None else "mrmr"
            fset = f"mrmr_k{k_int}" if k_int is not None else "mrmr"
            val_f1 = _first_present(rd, ("val_macro_f1", "knn_val_macro_f1"))
            test_acc = _first_present(rd, ("test_accuracy", "knn_test_accuracy"))
            test_f1 = _first_present(rd, ("test_macro_f1", "knn_test_macro_f1"))
            knn_k = _first_present(rd, ("knn_k",))
            knn_metric = _first_present(rd, ("knn_metric",))
            pred_ms = _first_present(rd, ("test_ms_per_img", "val_ms_per_img", "prediction_ms_per_img"))
            sel_s = _first_present(rd, ("selection_time_s",))

            label_mrmr = (
                f"M1 mRMR k={k_int} (K={int(knn_k)}, {knn_metric})"
                if (k_int is not None and knn_k is not None and knn_metric is not None)
                else f"M1 mRMR (k={k_int})"
            )
            cand = _enrich_and_build_candidate(
                source=str(table_paths["table_1_4_mrmr"]),
                feature_set=fset,
                feature_count=k_int,
                knn_k=int(knn_k) if knn_k is not None else None,
                knn_metric=str(knn_metric) if knn_metric is not None else None,
                val_acc=float(val_acc),
                val_f1=float(val_f1) if val_f1 is not None else None,
                test_acc=float(test_acc) if test_acc is not None else None,
                test_f1=float(test_f1) if test_f1 is not None else None,
                knn_pred_ms=float(pred_ms) if pred_ms is not None else None,
                selection_time_s=float(sel_s) if sel_s is not None else None,
                cost_key=cost_key,
                label_override=label_mrmr,
            )
            # Include mRMR in VAL candidates (exact parity with M1 evaluate_m1.py!)
            knn_candidates.append(cand)
            mrmr_rows.append(
                {
                    "k": k_int,
                    "is_chosen": _is_truthy(rd.get("is_chosen")),
                    "val_accuracy": float(val_acc),
                    "val_macro_f1": float(val_f1) if val_f1 is not None else None,
                    "test_accuracy": float(test_acc) if test_acc is not None else None,
                    "test_macro_f1": float(test_f1) if test_f1 is not None else None,
                    "selection_time_s": float(sel_s) if sel_s is not None else None,
                    "test_ms_per_img": float(pred_ms) if pred_ms is not None else None,
                    "selected_handcrafted": int(rd["selected_handcrafted"]) if pd.notna(rd.get("selected_handcrafted")) else None,
                    "selected_backbone": int(rd["selected_backbone"]) if pd.notna(rd.get("selected_backbone")) else None,
                    "selected_bovw": int(rd["selected_bovw"]) if pd.notna(rd.get("selected_bovw")) else None,
                }
            )
            if cand["inference_ms_per_image"] is not None:
                cost_points.append(
                    {
                        "label": label_mrmr,
                        "feature_set": fset,
                        "milestone": "M1",
                        "split": "TEST" if test_acc is not None else "VAL",
                        "accuracy": float(test_acc if test_acc is not None else val_acc),
                        "val_accuracy": float(val_acc),
                        "extraction_ms_per_image": cand["extraction_ms_per_image_train"],
                        "knn_prediction_ms_per_image": cand["knn_prediction_ms_per_image"],
                        "ms_per_image": float(cand["inference_ms_per_image"]),
                        "latency_type": cand["latency_type"],
                        "hardware": cand["extraction_hardware"] or cand["prediction_hardware"] or "M1 HW",
                        "source": table_paths["table_1_4_mrmr"].name,
                    }
                )

    # E. Fallback to m1_evaluation_summary.json ONLY if no CSV tables produced candidates
    if not knn_candidates and isinstance(eval_summary_json, dict) and isinstance(
        eval_summary_json.get("best_m1_model"), dict
    ):
        bm = eval_summary_json["best_m1_model"]
        if bm.get("val_accuracy") is not None:
            fset = str(bm.get("feature_set", "backbone"))
            dc = (eval_summary_json.get("distance_comparison_val") or {}).get(fset, {})
            knn_candidates.append(
                _enrich_and_build_candidate(
                    source=str(tables_dir / "m1_evaluation_summary.json"),
                    feature_set=fset,
                    feature_count=768 if fset == "backbone" else None,
                    knn_k=bm.get("knn_k"),
                    knn_metric=bm.get("knn_metric"),
                    val_acc=float(bm["val_accuracy"]),
                    val_f1=float(bm["val_macro_f1"]) if bm.get("val_macro_f1") is not None else None,
                    test_acc=float(bm["test_accuracy"]) if bm.get("test_accuracy") is not None else None,
                    test_f1=float(bm["test_macro_f1"]) if bm.get("test_macro_f1") is not None else None,
                    knn_pred_ms=float(dc["knn_test_ms_per_img"]) if dc.get("knn_test_ms_per_img") is not None else None,
                )
            )

    if knn_candidates:
        # Select strictly by VAL accuracy -> VAL macro-F1 -> smaller K -> deterministic name, NEVER TEST!
        best_knn = min(
            knn_candidates,
            key=lambda c: (
                -float(c["val_accuracy"]),
                -(float(c["val_macro_f1"]) if c["val_macro_f1"] is not None else -1.0),
                int(c["knn_k"]) if c["knn_k"] is not None else 9999,
                str(c["feature_set"]),
            ),
        )
        best_knn_out: dict[str, Any] = {
            "available": True,
            "selected_on": "VAL",
            "confusion_matrix_csv": cm_info["path"] if cm_info is not None else None,
            "cm_verified_accuracy": cm_info["accuracy"] if cm_info is not None else None,
            "cm_verified_macro_f1": cm_info["macro_f1"] if cm_info is not None else None,
            **best_knn,
        }
        # Tag matching cost point as the VAL-selected winner so plots highlight VAL winner (never TEST max!)
        for cp in cost_points:
            cp["is_val_winner"] = (
                cp.get("feature_set") == best_knn_out["feature_set"]
                and cp.get("source") != "table_1_1_preprocessing.csv"
            )
    else:
        best_knn_out = {
            "available": False,
            "selected_on": "PENDING",
            "source": "NOT_FOUND",
            "feature_set": None,
            "feature_count": None,
            "knn_k": None,
            "knn_metric": None,
            "model_label": "M1 Best K-NN (PENDING — M1 Tables 1.2/1.3 not yet attached)",
            "val_accuracy": None,
            "val_macro_f1": None,
            "test_accuracy": None,
            "test_macro_f1": None,
            "knn_prediction_ms_per_image": None,
            "extraction_ms_per_image_train": None,
            "extraction_ms_per_image_test": None,
            "estimated_e2e_ms_per_image_test": None,
            "estimated_e2e_ms_per_image_table15": None,
            "inference_ms_per_image": None,
            "latency_type": "pending",
            "latency_note": "PENDING",
            "extraction_hardware": None,
            "prediction_hardware": None,
            "total_params": None,
            "trainable_params": None,
            "frozen_params": None,
            "backbone_weights_size_mb": None,
            "knn_train_index_mb": None,
            "memory_mb_all_splits": None,
            "feature_extraction_train_time_s": None,
            "selection_time_s": None,
            "confusion_matrix_csv": None,
            "cm_verified_accuracy": None,
            "cm_verified_macro_f1": None,
        }

    return {
        "resolved_paths": {
            "tables_dir": str(tables_dir),
            "features_dir": str(feat_dir),
            "figures_dir": str(discovered["figures_dir"]) if discovered["figures_dir"] else None,
        },
        "tables_available": availability,
        "best_knn": best_knn_out,
        "mrmr_results": mrmr_rows,
        "confusion_matrix": cm_info,
        "per_class_metrics": per_class_summary,
        "winning_preprocessing": winning_preproc_json,
        "evaluation_summary": eval_summary_json,
        "backbone_metadata": backbone_meta,
        "hardware": m1_hardware,
        "cost_points": cost_points,
    }


def load_m1_best_knn_baseline(
    m1_tables_dir: Path | None = None,
    features_dir: Path | None = None,
) -> dict[str, Any]:
    """Load the verified VAL-selected Milestone 1 best K-NN baseline (or PENDING)."""
    return load_m1_results_summary(
        m1_tables_dir=m1_tables_dir, features_dir=features_dir
    )["best_knn"]


# ---------------------------------------------------------------------------
# 2. CSV Table Builders (Tables 2.1 through 2.4 + Matched Pet IoU Table)
# ---------------------------------------------------------------------------
def build_table_2_1_classifiers(
    logs_dir: Path,
    test_cache_dir: Path,
    tables_dir: Path,
    m1_tables_dir: Path | None = None,
    features_dir: Path | None = None,
) -> pd.DataFrame:
    """Build Table 2.1 comparing the 3 fine-tuned classifiers, HPO winner, and M1 best K-NN."""
    init_records = _read_jsonl_production(logs_dir / "initial_classifiers_ledger.jsonl")
    rows: list[dict[str, Any]] = []

    for model_key in CLASSIFIER_MODELS:
        model_recs = [
            r
            for r in init_records
            if r.get("model_key") == model_key and r.get("status") == "completed"
        ]
        best_val = select_best_classifier_record(
            model_recs, model_key=model_key, allow_smoke=False
        )
        test_res = _read_official_test_json(test_cache_dir / f"test_classifier_initial_{model_key}.json")

        total_p = (
            best_val.get("total_params")
            if best_val
            else (test_res["architecture"]["total_params"] if test_res else np.nan)
        )
        train_p = (
            best_val.get("trainable_params")
            if best_val
            else (test_res["architecture"]["trainable_params"] if test_res else np.nan)
        )
        frozen_p = (
            int(total_p - train_p)
            if (pd.notna(total_p) and pd.notna(train_p))
            else np.nan
        )
        hw_device = (
            test_res.get("runtime_info", {}).get("hardware", {}).get("device_name")
            if test_res
            else None
        )

        rows.append(
            {
                "model": model_key,
                "stage": "initial_comparison",
                "val_trials_run": len(model_recs),
                "best_trial_id": best_val["trial_id"] if best_val else "PENDING",
                "val_accuracy": best_val["best_val_accuracy"] if best_val else np.nan,
                "val_macro_f1": best_val["best_val_macro_f1"] if best_val else np.nan,
                "test_accuracy": test_res["test_accuracy"] if test_res else np.nan,
                "test_macro_f1": test_res["test_macro_f1"] if test_res else np.nan,
                "total_params": total_p,
                "trainable_params": train_p,
                "frozen_params": frozen_p,
                "model_size_mb": (
                    best_val.get("model_size_mb")
                    if best_val
                    else (test_res["architecture"]["model_size_mb"] if test_res else np.nan)
                ),
                "knn_index_mb": np.nan,
                "training_time_s": best_val.get("training_time_s") if best_val else np.nan,
                "m1_extraction_ms_per_image": np.nan,
                "m1_knn_prediction_ms_per_image": np.nan,
                "inference_ms_per_image": (
                    test_res["ms_per_image"]
                    if test_res
                    else (best_val.get("ms_per_image") if best_val else np.nan)
                ),
                "latency_type": "directly_measured_e2e" if (test_res or best_val) else "pending",
                "hardware_note": str(hw_device) if hw_device else "Kaggle GPU (pending TEST)" if best_val else "PENDING",
                "confusion_matrix_npz": test_res["preds_npz"] if test_res else "PENDING",
                "status": (
                    "COMPLETE"
                    if (best_val and test_res)
                    else ("VAL_ONLY" if best_val else "PENDING")
                ),
            }
        )

    # Also include the HPO-tuned winner row when HPO trials exist
    hpo_records: list[dict[str, Any]] = []
    for lp in sorted(logs_dir.glob("hpo_*_ledger.jsonl")):
        if lp.name.startswith("smoke_"):
            continue
        hpo_records.extend(_read_jsonl_production(lp))
    hpo_completed = [r for r in hpo_records if r.get("status") == "completed"]
    best_hpo = select_best_classifier_record(hpo_completed, allow_smoke=False)
    if best_hpo is not None:
        mkey = str(best_hpo["model_key"])
        hpo_test = _read_official_test_json(test_cache_dir / f"test_classifier_hpo_winner_{mkey}.json")
        total_p = (
            best_hpo.get("total_params")
            if best_hpo.get("total_params") is not None
            else (hpo_test["architecture"]["total_params"] if hpo_test else np.nan)
        )
        train_p = (
            best_hpo.get("trainable_params")
            if best_hpo.get("trainable_params") is not None
            else (hpo_test["architecture"]["trainable_params"] if hpo_test else np.nan)
        )
        frozen_p = (
            int(total_p - train_p)
            if (pd.notna(total_p) and pd.notna(train_p))
            else np.nan
        )
        hw_device = (
            hpo_test.get("runtime_info", {}).get("hardware", {}).get("device_name")
            if hpo_test
            else None
        )
        rows.append(
            {
                "model": f"{mkey} (HPO Tuned)",
                "stage": "hpo_winner",
                "val_trials_run": len(hpo_completed),
                "best_trial_id": best_hpo["trial_id"],
                "val_accuracy": best_hpo.get("best_val_accuracy", np.nan),
                "val_macro_f1": best_hpo.get("best_val_macro_f1", np.nan),
                "test_accuracy": hpo_test["test_accuracy"] if hpo_test else np.nan,
                "test_macro_f1": hpo_test["test_macro_f1"] if hpo_test else np.nan,
                "total_params": total_p,
                "trainable_params": train_p,
                "frozen_params": frozen_p,
                "model_size_mb": (
                    best_hpo.get("model_size_mb")
                    if best_hpo.get("model_size_mb") is not None
                    else (hpo_test["architecture"]["model_size_mb"] if hpo_test else np.nan)
                ),
                "knn_index_mb": np.nan,
                "training_time_s": best_hpo.get("training_time_s", np.nan),
                "m1_extraction_ms_per_image": np.nan,
                "m1_knn_prediction_ms_per_image": np.nan,
                "inference_ms_per_image": (
                    hpo_test["ms_per_image"]
                    if hpo_test
                    else best_hpo.get("ms_per_image", np.nan)
                ),
                "latency_type": "directly_measured_e2e",
                "hardware_note": str(hw_device) if hw_device else "Kaggle GPU (pending TEST)",
                "confusion_matrix_npz": hpo_test["preds_npz"] if hpo_test else "PENDING",
                "status": "COMPLETE" if hpo_test else "VAL_ONLY",
            }
        )

    # Append M1 Best K-NN row (selected on VAL only, honestly PENDING if absent)
    m1 = load_m1_best_knn_baseline(m1_tables_dir=m1_tables_dir, features_dir=features_dir)
    m1_avail = bool(m1.get("available"))
    m1_ext_ms = (
        m1.get("extraction_ms_per_image_test")
        if m1.get("extraction_ms_per_image_test") is not None
        else m1.get("extraction_ms_per_image_train")
    )
    m1_hw_parts = []
    if m1.get("extraction_hardware"):
        m1_hw_parts.append(f"Extract: {m1['extraction_hardware']}")
    if m1.get("prediction_hardware"):
        m1_hw_parts.append(f"K-NN: {m1['prediction_hardware']}")
    m1_hw_note = "; ".join(m1_hw_parts) if m1_hw_parts else ("M1 Local HW" if m1_avail else "PENDING")

    rows.append(
        {
            "model": m1["model_label"],
            "stage": "milestone_1_baseline",
            "val_trials_run": np.nan,
            "best_trial_id": (
                f"M1_VAL_{m1.get('feature_set')}_K{m1.get('knn_k')}_{m1.get('knn_metric')}"
                if (m1_avail and m1.get("knn_k") is not None)
                else ("M1_selected_on_VAL" if m1_avail else "PENDING")
            ),
            "val_accuracy": m1["val_accuracy"] if m1_avail else np.nan,
            "val_macro_f1": m1["val_macro_f1"] if (m1_avail and m1["val_macro_f1"] is not None) else np.nan,
            "test_accuracy": m1["test_accuracy"] if (m1_avail and m1["test_accuracy"] is not None) else np.nan,
            "test_macro_f1": m1["test_macro_f1"] if (m1_avail and m1["test_macro_f1"] is not None) else np.nan,
            "total_params": m1["total_params"] if (m1_avail and m1["total_params"] is not None) else np.nan,
            "trainable_params": m1["trainable_params"] if (m1_avail and m1["trainable_params"] is not None) else np.nan,
            "frozen_params": m1["frozen_params"] if (m1_avail and m1["frozen_params"] is not None) else np.nan,
            "model_size_mb": (
                m1["backbone_weights_size_mb"]
                if (m1_avail and m1["backbone_weights_size_mb"] is not None)
                else np.nan
            ),
            "knn_index_mb": (
                m1["knn_train_index_mb"]
                if (m1_avail and m1["knn_train_index_mb"] is not None)
                else np.nan
            ),
            "training_time_s": (
                0.0 if m1_avail else np.nan
            ),
            "m1_extraction_ms_per_image": float(m1_ext_ms) if (m1_avail and m1_ext_ms is not None) else np.nan,
            "m1_knn_prediction_ms_per_image": (
                float(m1["knn_prediction_ms_per_image"])
                if (m1_avail and m1["knn_prediction_ms_per_image"] is not None)
                else np.nan
            ),
            "inference_ms_per_image": (
                float(m1["inference_ms_per_image"])
                if (m1_avail and m1["inference_ms_per_image"] is not None)
                else np.nan
            ),
            "latency_type": m1.get("latency_type", "pending") if m1_avail else "pending",
            "hardware_note": m1_hw_note,
            "confusion_matrix_npz": (
                m1["confusion_matrix_csv"]
                if (m1_avail and m1.get("confusion_matrix_csv"))
                else (m1["source"] if m1_avail else "PENDING")
            ),
            "status": (
                "COMPLETE"
                if (m1_avail and m1.get("test_accuracy") is not None)
                else ("VAL_ONLY" if m1_avail else "PENDING_M1_RESULTS")
            ),
        }
    )

    df = pd.DataFrame(rows)
    tables_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables_dir / "table_2_1_classifiers.csv", index=False)
    return df


def build_table_2_2_semantic(
    logs_dir: Path,
    test_cache_dir: Path,
    tables_dir: Path,
) -> pd.DataFrame:
    """Build Table 2.2 for U-Net ResNet-34 semantic segmentation (VAL trials + official TEST)."""
    records = _read_jsonl_production(logs_dir / "semantic_ledger.jsonl")
    completed = [r for r in records if r.get("status") == "completed"]
    best_rec = select_best_semantic_record(completed, allow_smoke=False)
    best_id = best_rec["trial_id"] if best_rec else None

    rows: list[dict[str, Any]] = []
    for r in completed:
        rows.append(
            {
                "trial_id": r["trial_id"],
                "split": "VAL",
                "model": "unet_resnet34",
                "lr": r.get("lr"),
                "batch_size": r.get("batch_size"),
                "epochs_completed": r.get("epochs_completed"),
                "best_epoch": r.get("best_epoch"),
                "mean_iou": r.get("best_val_mean_iou"),
                "pet_iou": r.get("best_val_pet_iou"),
                "background_iou": r.get("best_val_background_iou"),
                "border_iou": r.get("best_val_border_iou"),
                "pixel_accuracy": r.get("best_val_pixel_accuracy"),
                "training_time_s": r.get("training_time_s"),
                "inference_ms_per_image": r.get("ms_per_image"),
                "is_selected": bool(r["trial_id"] == best_id),
            }
        )

    test_sem = _read_official_test_json(test_cache_dir / "test_semantic_unet.json")
    if test_sem is not None:
        rows.append(
            {
                "trial_id": best_id or "frozen_semantic",
                "split": "TEST",
                "model": "unet_resnet34",
                "lr": best_rec.get("lr") if best_rec else np.nan,
                "batch_size": best_rec.get("batch_size") if best_rec else np.nan,
                "epochs_completed": best_rec.get("epochs_completed") if best_rec else np.nan,
                "best_epoch": best_rec.get("best_epoch") if best_rec else np.nan,
                "mean_iou": test_sem["test_mean_iou"],
                "pet_iou": test_sem["test_pet_iou"],
                "background_iou": test_sem["test_background_iou"],
                "border_iou": test_sem["test_border_iou"],
                "pixel_accuracy": test_sem["test_pixel_accuracy"],
                "training_time_s": best_rec.get("training_time_s") if best_rec else np.nan,
                "inference_ms_per_image": test_sem["ms_per_image"],
                "is_selected": True,
            }
        )

    if not rows:
        rows.append(
            {
                "trial_id": "PENDING",
                "split": "VAL/TEST",
                "model": "unet_resnet34",
                "lr": np.nan,
                "batch_size": np.nan,
                "epochs_completed": np.nan,
                "best_epoch": np.nan,
                "mean_iou": np.nan,
                "pet_iou": np.nan,
                "background_iou": np.nan,
                "border_iou": np.nan,
                "pixel_accuracy": np.nan,
                "training_time_s": np.nan,
                "inference_ms_per_image": np.nan,
                "is_selected": False,
            }
        )

    df = pd.DataFrame(rows)
    tables_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables_dir / "table_2_2_semantic_segmentation.csv", index=False)
    return df


def build_table_2_3_instance(
    logs_dir: Path,
    test_cache_dir: Path,
    tables_dir: Path,
) -> pd.DataFrame:
    """Build Table 2.3 for Mask R-CNN instance segmentation (VAL trials + official TEST)."""
    records = _read_jsonl_production(logs_dir / "instance_ledger.jsonl")
    completed = [r for r in records if r.get("status") == "completed"]
    best_rec = select_best_instance_record(completed, allow_smoke=False)
    best_id = best_rec["trial_id"] if best_rec else None

    rows: list[dict[str, Any]] = []
    for r in completed:
        rows.append(
            {
                "trial_id": r["trial_id"],
                "split": "VAL",
                "model": "maskrcnn_resnet50_fpn",
                "lr": r.get("lr"),
                "merge_border": r.get("merge_border", False),
                "epochs_completed": r.get("epochs_completed"),
                "best_epoch": r.get("best_epoch"),
                "box_ap50": r.get("best_val_box_ap50"),
                "box_ap50_95": r.get("best_val_box_ap50_95"),
                "mask_ap50": r.get("best_val_mask_ap50"),
                "mask_ap50_95": r.get("best_val_mask_ap50_95"),
                "training_time_s": r.get("training_time_s"),
                "inference_ms_per_image": r.get("ms_per_image"),
                "is_selected": bool(r["trial_id"] == best_id),
            }
        )

    test_inst = _read_official_test_json(test_cache_dir / "test_instance_maskrcnn.json")
    if test_inst is not None:
        rows.append(
            {
                "trial_id": best_id or "frozen_instance",
                "split": "TEST",
                "model": "maskrcnn_resnet50_fpn",
                "lr": best_rec.get("lr") if best_rec else np.nan,
                "merge_border": test_inst.get("merge_border", False),
                "epochs_completed": best_rec.get("epochs_completed") if best_rec else np.nan,
                "best_epoch": best_rec.get("best_epoch") if best_rec else np.nan,
                "box_ap50": test_inst["test_box_ap50"],
                "box_ap50_95": test_inst["test_box_ap50_95"],
                "mask_ap50": test_inst["test_mask_ap50"],
                "mask_ap50_95": test_inst["test_mask_ap50_95"],
                "training_time_s": best_rec.get("training_time_s") if best_rec else np.nan,
                "inference_ms_per_image": test_inst["ms_per_image"],
                "is_selected": True,
            }
        )

    if not rows:
        rows.append(
            {
                "trial_id": "PENDING",
                "split": "VAL/TEST",
                "model": "maskrcnn_resnet50_fpn",
                "lr": np.nan,
                "merge_border": False,
                "epochs_completed": np.nan,
                "best_epoch": np.nan,
                "box_ap50": np.nan,
                "box_ap50_95": np.nan,
                "mask_ap50": np.nan,
                "mask_ap50_95": np.nan,
                "training_time_s": np.nan,
                "inference_ms_per_image": np.nan,
                "is_selected": False,
            }
        )

    df = pd.DataFrame(rows)
    tables_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables_dir / "table_2_3_instance_segmentation.csv", index=False)
    return df


def build_table_2_4_hpo(
    logs_dir: Path,
    test_cache_dir: Path,
    tables_dir: Path,
) -> pd.DataFrame:
    """Build Table 2.4 recording EVERY non-smoke HPO trial, all 7 hyperparams, chosen setting, and TEST once."""
    hpo_ledgers = [
        lp for lp in sorted(logs_dir.glob("hpo_*_ledger.jsonl")) if not lp.name.startswith("smoke_")
    ]
    records: list[dict[str, Any]] = []
    for lp in hpo_ledgers:
        records.extend(_read_jsonl_production(lp))

    completed = [r for r in records if r.get("status") == "completed"]
    best_trial = select_best_classifier_record(completed, allow_smoke=False)

    test_winner = None
    if best_trial is not None:
        test_winner = _read_official_test_json(
            test_cache_dir / f"test_classifier_hpo_winner_{best_trial['model_key']}.json"
        )

    rows: list[dict[str, Any]] = []
    for r in completed:
        is_best = best_trial is not None and r["trial_id"] == best_trial["trial_id"]
        rows.append(
            {
                "trial_id": r["trial_id"],
                "model_key": r.get("model_key"),
                "lr": r.get("lr"),
                "weight_decay": r.get("weight_decay"),
                "batch_size": r.get("batch_size"),
                "dropout": r.get("dropout"),
                "label_smoothing": r.get("label_smoothing"),
                "aug_strength": r.get("aug_strength"),
                "freeze_stage": r.get("freeze_stage"),
                "epochs_completed": r.get("epochs_completed"),
                "best_epoch": r.get("best_epoch"),
                "val_accuracy": r.get("best_val_accuracy"),
                "val_macro_f1": r.get("best_val_macro_f1"),
                "training_time_s": r.get("training_time_s"),
                "inference_ms_per_image": r.get("ms_per_image"),
                "is_chosen": bool(is_best),
                "test_accuracy_once": (
                    test_winner["test_accuracy"] if (is_best and test_winner) else np.nan
                ),
                "test_macro_f1_once": (
                    test_winner["test_macro_f1"] if (is_best and test_winner) else np.nan
                ),
            }
        )

    if not rows:
        rows.append(
            {
                "trial_id": "PENDING",
                "model_key": "PENDING",
                "lr": np.nan,
                "weight_decay": np.nan,
                "batch_size": np.nan,
                "dropout": np.nan,
                "label_smoothing": np.nan,
                "aug_strength": "PENDING",
                "freeze_stage": "PENDING",
                "epochs_completed": np.nan,
                "best_epoch": np.nan,
                "val_accuracy": np.nan,
                "val_macro_f1": np.nan,
                "training_time_s": np.nan,
                "inference_ms_per_image": np.nan,
                "is_chosen": False,
                "test_accuracy_once": np.nan,
                "test_macro_f1_once": np.nan,
            }
        )

    df = pd.DataFrame(rows)
    tables_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables_dir / "table_2_4_hyperparameter_tuning.csv", index=False)
    return df


def build_table_pet_iou_comparison(
    test_cache_dir: Path,
    tables_dir: Path,
) -> pd.DataFrame:
    """Build matched Semantic vs. Instance pet-class IoU table on identical official TEST IDs."""
    comp = _read_official_test_json(test_cache_dir / "test_semantic_vs_instance_pet_iou.json")
    if comp is None:
        df = pd.DataFrame(
            [
                {
                    "num_images": np.nan,
                    "eval_resolution": "256x256",
                    "merge_border": False,
                    "semantic_mean_per_image_pet_iou": np.nan,
                    "instance_mean_per_image_pet_iou": np.nan,
                    "semantic_global_pet_iou": np.nan,
                    "instance_global_pet_iou": np.nan,
                    "instance_missed_detections": np.nan,
                    "instance_missed_rate": np.nan,
                    "status": "PENDING",
                }
            ]
        )
    else:
        res = comp.get("eval_resolution", [SEMANTIC_IMAGE_SIZE, SEMANTIC_IMAGE_SIZE])
        df = pd.DataFrame(
            [
                {
                    "num_images": comp["num_images"],
                    "eval_resolution": f"{res[0]}x{res[1]}",
                    "merge_border": comp["merge_border"],
                    "semantic_mean_per_image_pet_iou": comp["semantic_mean_per_image_pet_iou"],
                    "instance_mean_per_image_pet_iou": comp["instance_mean_per_image_pet_iou"],
                    "semantic_global_pet_iou": comp["semantic_global_pet_iou"],
                    "instance_global_pet_iou": comp["instance_global_pet_iou"],
                    "instance_missed_detections": comp["instance_missed_detections"],
                    "instance_missed_rate": comp["instance_missed_rate"],
                    "status": "COMPLETE",
                }
            ]
        )
    tables_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables_dir / "table_2_5_pet_iou_comparison.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 3. Selected-Trial History Resolution (NEVER alphabetical fallback!)
# ---------------------------------------------------------------------------
def _resolve_history_from_record(rec: dict[str, Any]) -> Path | None:
    """Resolve the exact ``history.csv`` belonging to a winning ledger record."""
    if rec.get("history_csv"):
        p = Path(str(rec["history_csv"]))
        if p.is_file():
            return p
    if rec.get("summary_json"):
        sp = Path(str(rec["summary_json"]))
        if sp.is_file():
            summary = _read_json(sp)
            if summary and summary.get("history_csv"):
                hp = Path(str(summary["history_csv"]))
                if hp.is_file():
                    return hp
            sib = sp.parent / "history.csv"
            if sib.is_file():
                return sib
    if rec.get("best_checkpoint"):
        bp = Path(str(rec["best_checkpoint"]))
        sib = bp.parent / "history.csv"
        if sib.is_file():
            return sib
    return None


def resolve_selected_history_files(logs_dir: Path) -> dict[str, dict[str, str]]:
    """Map each selected winning model to its EXACT ``trial_id``, ``best_checkpoint``, and ``history_csv``."""
    selected: dict[str, dict[str, str]] = {}

    # 1-3: Winning VAL trial per initial classifier
    init_records = _read_jsonl_production(logs_dir / "initial_classifiers_ledger.jsonl")
    for model_key in CLASSIFIER_MODELS:
        best = select_best_classifier_record(init_records, model_key=model_key, allow_smoke=False)
        if best is None:
            continue
        hp = _resolve_history_from_record(best)
        if hp is not None:
            selected[model_key] = {
                "trial_id": str(best["trial_id"]),
                "best_checkpoint": str(best.get("best_checkpoint", "")),
                "history_csv": str(hp),
            }

    # Optional: HPO winning trial
    hpo_recs: list[dict[str, Any]] = []
    for lp in sorted(logs_dir.glob("hpo_*_ledger.jsonl")):
        if not lp.name.startswith("smoke_"):
            hpo_recs.extend(_read_jsonl_production(lp))
    best_hpo = select_best_classifier_record(hpo_recs, allow_smoke=False)
    if best_hpo is not None:
        hp = _resolve_history_from_record(best_hpo)
        if hp is not None:
            selected[f"{best_hpo['model_key']}_hpo_winner"] = {
                "trial_id": str(best_hpo["trial_id"]),
                "best_checkpoint": str(best_hpo.get("best_checkpoint", "")),
                "history_csv": str(hp),
            }

    # 4: Winning VAL U-Net semantic trial
    best_sem = select_best_semantic_record(
        _read_jsonl_production(logs_dir / "semantic_ledger.jsonl"), allow_smoke=False
    )
    if best_sem is not None:
        hp = _resolve_history_from_record(best_sem)
        if hp is not None:
            selected["unet_resnet34"] = {
                "trial_id": str(best_sem["trial_id"]),
                "best_checkpoint": str(best_sem.get("best_checkpoint", "")),
                "history_csv": str(hp),
            }

    # 5: Winning VAL Mask R-CNN instance trial
    best_inst = select_best_instance_record(
        _read_jsonl_production(logs_dir / "instance_ledger.jsonl"), allow_smoke=False
    )
    if best_inst is not None:
        hp = _resolve_history_from_record(best_inst)
        if hp is not None:
            selected["maskrcnn_resnet50_fpn"] = {
                "trial_id": str(best_inst["trial_id"]),
                "best_checkpoint": str(best_inst.get("best_checkpoint", "")),
                "history_csv": str(hp),
            }

    return selected


# ---------------------------------------------------------------------------
# 4. Required Figures & Network Architecture Block Diagrams
# ---------------------------------------------------------------------------
def plot_architecture_block_diagrams(output_path: Path) -> Path:
    """Render clean vector-quality block diagrams for all 6 networks (page 5 requirement)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(16, 13))
    fig.suptitle(
        "CSE480 Team 13 — Network Architecture Block Diagrams (M1 Backbone + 5 M2 Models)",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    color_map = {
        "input": "#E3F2FD",
        "frozen": "#CFD8DC",
        "finetuned": "#FFE0B2",
        "new": "#C8E6C9",
        "output": "#F3E5F5",
    }

    diagrams = [
        (
            "1. M1 Frozen Backbone: Swin-Tiny (timm)",
            [
                ("Input RGB\n3x224x224", "input"),
                ("Patch Embed\n4x4 -> 96d\n[FROZEN]", "frozen"),
                ("Swin Stages 1-4\n96->192->384->768\n[FROZEN]", "frozen"),
                ("Global Avg Pool\nNo Cls Head\n27.5M params", "frozen"),
                ("Embedding\n768-D Vector", "output"),
            ],
        ),
        (
            "2. M2 Classifier A (CNN): EfficientNet-B0",
            [
                ("Input RGB\n3x224x224", "input"),
                ("Stem + MBConv 1-4\nfeatures.0..4\n[FROZEN early]", "frozen"),
                ("MBConv 5-7 + Top\nfeatures.5..8\n[FINE-TUNED]", "finetuned"),
                ("Global Pool +\nDropout + Linear\n1280->37 [NEW]", "new"),
                ("37 Breed\nLogits", "output"),
            ],
        ),
        (
            "3. M2 Classifier D (ViT): Swin-Tiny",
            [
                ("Input RGB\n3x224x224", "input"),
                ("Patch + Stages 1-2\nfeatures.0..3\n[FROZEN early]", "frozen"),
                ("Stages 3-4 + Norm\nfeatures.4..7\n[FINE-TUNED]", "finetuned"),
                ("Dropout +\nLinear Head\n768->37 [NEW]", "new"),
                ("37 Breed\nLogits", "output"),
            ],
        ),
        (
            "4. M2 Classifier C (Choice): ConvNeXt-Tiny",
            [
                ("Input RGB\n3x224x224", "input"),
                ("Stem + Stages 1-2\nfeatures.0..3\n[FROZEN early]", "frozen"),
                ("Stages 3-4 + LN2d\nfeatures.4..7\n[FINE-TUNED]", "finetuned"),
                ("Flatten + Dropout\n+ Linear Head\n768->37 [NEW]", "new"),
                ("37 Breed\nLogits", "output"),
            ],
        ),
        (
            "5. M2 Semantic Seg (Role B): U-Net + ResNet-34",
            [
                ("Input RGB\n3x256x256", "input"),
                ("ResNet-34 Encoder\nImageNet Pretrained\n[FINE-TUNED]", "finetuned"),
                ("Skip Connections\nC1..C5 Multi-Scale\n256->16", "new"),
                ("U-Net Decoder +\n3x3 Seg Head\n[NEW]", "new"),
                ("3-Class Map\n3x256x256\npet/bg/border", "output"),
            ],
        ),
        (
            "6. M2 Instance Seg (Role E): Mask R-CNN R50-FPN",
            [
                ("Input RGB\n3xHxW [0,1]", "input"),
                ("ResNet-50 Body\nconv1+L1 [FROZEN]\nL2..L4 [FT]", "frozen"),
                ("FPN + RPN +\nRoIAlign\n[FINE-TUNED]", "finetuned"),
                ("FastRCNN Box (2)\n+ Mask Head (2)\n[NEW HEADS]", "new"),
                ("Boxes, Scores\nLabels (pet)\nMasks (N,1,H,W)", "output"),
            ],
        ),
    ]

    for ax, (title, blocks) in zip(axes.flat, diagrams):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 3)
        ax.axis("off")
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=6)

        n_blocks = len(blocks)
        box_w = 1.65
        gap = (10.0 - n_blocks * box_w) / (n_blocks + 1)
        for i, (label, kind) in enumerate(blocks):
            x = gap + i * (box_w + gap)
            rect = mpatches.FancyBboxPatch(
                (x, 0.55),
                box_w,
                1.85,
                boxstyle="round,pad=0.08,rounding_size=0.15",
                facecolor=color_map[kind],
                edgecolor="#37474F",
                linewidth=1.2,
            )
            ax.add_patch(rect)
            ax.text(
                x + box_w / 2.0,
                1.475,
                label,
                ha="center",
                va="center",
                fontsize=8.2,
                color="#1A237E" if kind == "input" else "#212121",
                fontweight="bold" if kind in ("new", "output") else "normal",
            )
            if i < n_blocks - 1:
                ax.annotate(
                    "",
                    xy=(x + box_w + gap - 0.04, 1.475),
                    xytext=(x + box_w + 0.04, 1.475),
                    arrowprops=dict(arrowstyle="->", color="#455A64", lw=1.4),
                )

    legend_handles = [
        mpatches.Patch(facecolor=color_map["input"], edgecolor="#37474F", label="Input Tensor"),
        mpatches.Patch(facecolor=color_map["frozen"], edgecolor="#37474F", label="Pretrained (Frozen)"),
        mpatches.Patch(facecolor=color_map["finetuned"], edgecolor="#37474F", label="Pretrained (Fine-Tuned)"),
        mpatches.Patch(facecolor=color_map["new"], edgecolor="#37474F", label="New Task Layers / Head"),
        mpatches.Patch(facecolor=color_map["output"], edgecolor="#37474F", label="Model Output"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        frameon=True,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.01),
    )
    plt.tight_layout(rect=[0.0, 0.05, 1.0, 0.95])
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_learning_curves(history_files: dict[str, Path], output_path: Path) -> Path | None:
    """Plot train/val loss and primary validation metric curves for the selected winning trials."""
    valid_items = [(k, p) for k, p in history_files.items() if p is not None and p.is_file()]
    if not valid_items:
        return None

    n = len(valid_items)
    fig, axes = plt.subplots(n, 2, figsize=(12, 3.6 * n), squeeze=False)
    for row_idx, (label, csv_path) in enumerate(valid_items):
        df = pd.read_csv(csv_path)
        ax_loss, ax_metric = axes[row_idx]
        epochs = df["epoch"]

        ax_loss.plot(epochs, df["train_loss"], marker="o", label="Train Loss")
        if "val_loss" in df.columns:
            ax_loss.plot(epochs, df["val_loss"], marker="s", label="Val Loss")
        ax_loss.set_title(f"{label} — Loss")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.grid(True, alpha=0.3)
        ax_loss.legend()

        if "val_accuracy" in df.columns:
            ax_metric.plot(epochs, df["val_accuracy"], marker="o", label="Val Accuracy")
            if "val_macro_f1" in df.columns:
                ax_metric.plot(epochs, df["val_macro_f1"], marker="s", label="Val Macro-F1")
            ax_metric.set_ylabel("Score")
        elif "val_mean_iou" in df.columns:
            ax_metric.plot(epochs, df["val_mean_iou"], marker="o", label="Val Mean IoU")
            ax_metric.plot(epochs, df["val_pet_iou"], marker="^", label="Val Pet IoU")
            ax_metric.set_ylabel("IoU")
        elif "val_mask_ap50_95" in df.columns:
            ax_metric.plot(epochs, df["val_mask_ap50_95"], marker="o", label="Val Mask AP@0.5:0.95")
            ax_metric.plot(epochs, df["val_mask_ap50"], marker="^", label="Val Mask AP@0.50")
            ax_metric.plot(epochs, df["val_box_ap50_95"], marker="s", label="Val Box AP@0.5:0.95")
            ax_metric.set_ylabel("COCO AP")

        ax_metric.set_title(f"{label} — Validation Metrics")
        ax_metric.set_xlabel("Epoch")
        ax_metric.grid(True, alpha=0.3)
        ax_metric.legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_hpo_hyperparameters(table_2_4_df: pd.DataFrame, output_path: Path) -> Path | None:
    """Plot VAL accuracy against every tuned hyperparameter (required by p. 5)."""
    valid = table_2_4_df[table_2_4_df["trial_id"] != "PENDING"].copy()
    if valid.empty:
        return None

    params = [
        ("lr", True),
        ("weight_decay", True),
        ("batch_size", False),
        ("dropout", False),
        ("label_smoothing", False),
        ("aug_strength", False),
        ("freeze_stage", False),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    fig.suptitle(
        "Hyperparameter Random Search — VAL Accuracy vs. Each Tuned Hyperparameter",
        fontsize=13,
        fontweight="bold",
    )

    for ax, (col, use_log) in zip(axes.flat, params):
        if col not in valid.columns:
            ax.axis("off")
            continue
        y = valid["val_accuracy"].astype(float)
        if valid[col].dtype == object or col in ("aug_strength", "freeze_stage"):
            cats = sorted(valid[col].astype(str).unique())
            xs = [cats.index(str(v)) for v in valid[col]]
            ax.scatter(xs, y, alpha=0.8, s=55, c="#1976D2")
            ax.set_xticks(range(len(cats)))
            ax.set_xticklabels(cats, rotation=15)
        else:
            x = valid[col].astype(float)
            ax.scatter(x, y, alpha=0.8, s=55, c="#1976D2")
            if use_log:
                ax.set_xscale("log")
        best_idx = y.idxmax()
        bx = (
            sorted(valid[col].astype(str).unique()).index(str(valid.loc[best_idx, col]))
            if (valid[col].dtype == object or col in ("aug_strength", "freeze_stage"))
            else float(valid.loc[best_idx, col])
        )
        ax.scatter(
            [bx],
            [float(valid.loc[best_idx, "val_accuracy"])],
            c="#D32F2F",
            s=110,
            marker="*",
            label="Best VAL",
        )
        ax.set_title(col)
        ax.set_ylabel("VAL Accuracy")
        ax.grid(True, alpha=0.3)

    axes.flat[-1].axis("off")
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str,
    output_path: Path,
    class_names: tuple[str, ...] = BREED_NAMES,
) -> Path:
    """Save a normalised 37x37 breed confusion matrix heatmap."""
    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    norm_cm = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(norm_cm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalised Recall")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Breed")
    ax.set_ylabel("True Breed")
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_accuracy_vs_cost(
    table_2_1_df: pd.DataFrame,
    table_2_2_df: pd.DataFrame,
    table_2_3_df: pd.DataFrame,
    output_path: Path,
    m1_cost_points: list[dict[str, Any]] | None = None,
    m1_best_knn: dict[str, Any] | None = None,
) -> Path:
    """Plot performance vs. cost for every applicable configuration of BOTH milestones.

    Honesty guarantees:
    - Incomparable metrics (classification accuracy vs. semantic IoU vs. instance COCO AP)
      are strictly separated across dedicated panels.
    - Highlights the VAL-selected M1 winner (never picks a highlighted point by TEST accuracy).
    - Separates M1 VAL preprocessing configs (extraction-only) from M1 TEST configs
      (estimated end-to-end = extraction + K-NN) and M2 directly-measured GPU latencies,
      explicitly noting hardware differences (M1 GTX 1650 / Intel CPU vs. M2 Kaggle GPU).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0))
    fig.suptitle(
        "Performance vs. Computational Cost Across Milestones 1 & 2 (Separate Panels for Incomparable Metrics)",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )

    # Panel A: Classification Accuracy vs Inference Latency (M1 + M2)
    ax_cls = axes[0]
    plotted_any_cls = False

    if m1_cost_points:
        m1_val_preproc = [p for p in m1_cost_points if p.get("source") == "table_1_1_preprocessing.csv"]
        m1_test_pts = [p for p in m1_cost_points if p.get("source") != "table_1_1_preprocessing.csv"]

        if m1_val_preproc:
            ax_cls.scatter(
                [p["ms_per_image"] for p in m1_val_preproc],
                [p["accuracy"] for p in m1_val_preproc],
                s=48,
                marker="o",
                facecolors="none",
                edgecolors="#78909C",
                linewidths=1.2,
                alpha=0.85,
                label="M1 Preproc (VAL, extract-only, CPU)",
            )
            plotted_any_cls = True

        if m1_test_pts:
            ax_cls.scatter(
                [p["ms_per_image"] for p in m1_test_pts],
                [p["accuracy"] for p in m1_test_pts],
                s=65,
                marker="o",
                c="#546E7A",
                alpha=0.85,
                label="M1 Feature Sets / mRMR (TEST, est. E2E, GTX1650/CPU)",
            )
            plotted_any_cls = True

        # Annotate ONLY the strictly VAL-selected M1 winner (never max over TEST accuracy!)
        val_winner_pt = next((p for p in m1_test_pts if p.get("is_val_winner")), None)
        if val_winner_pt is not None:
            ax_cls.scatter(
                [val_winner_pt["ms_per_image"]],
                [val_winner_pt["accuracy"]],
                s=115,
                marker="*",
                c="#00897B",
                zorder=5,
                label="M1 VAL-Selected Winner (est. E2E)",
            )
            knn_ms = val_winner_pt.get("knn_prediction_ms_per_image")
            ext_ms = val_winner_pt.get("extraction_ms_per_image")
            sub_txt = (
                f"\n(ext={ext_ms:.1f} + knn={knn_ms:.2f} ms)"
                if (ext_ms is not None and knn_ms is not None)
                else ""
            )
            ax_cls.annotate(
                f"{val_winner_pt['label']}{sub_txt}",
                (val_winner_pt["ms_per_image"], val_winner_pt["accuracy"]),
                textcoords="offset points",
                xytext=(6, -14),
                fontsize=7.6,
                color="#004D40",
                fontweight="bold",
            )
        elif m1_best_knn and m1_best_knn.get("available") and m1_best_knn.get("inference_ms_per_image") is not None:
            y_val = (
                m1_best_knn["test_accuracy"]
                if m1_best_knn.get("test_accuracy") is not None
                else m1_best_knn["val_accuracy"]
            )
            ax_cls.scatter(
                [m1_best_knn["inference_ms_per_image"]],
                [y_val],
                s=115,
                marker="*",
                c="#00897B",
                zorder=5,
                label="M1 VAL-Selected Winner",
            )
            plotted_any_cls = True

    cls_valid = table_2_1_df[table_2_1_df["stage"] != "milestone_1_baseline"].dropna(
        subset=["inference_ms_per_image"]
    ).copy()
    acc_col = "test_accuracy" if cls_valid["test_accuracy"].notna().any() else "val_accuracy"
    cls_valid = cls_valid.dropna(subset=[acc_col])
    if not cls_valid.empty:
        ax_cls.scatter(
            cls_valid["inference_ms_per_image"],
            cls_valid[acc_col],
            s=105,
            marker="D",
            c="#1976D2",
            zorder=6,
            label=f"M2 Fine-Tuned ({acc_col}, measured GPU)",
        )
        for _, row in cls_valid.iterrows():
            ax_cls.annotate(
                str(row["model"]),
                (row["inference_ms_per_image"], row[acc_col]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8.2,
                fontweight="bold",
            )
        plotted_any_cls = True

    if not plotted_any_cls:
        ax_cls.text(0.5, 0.5, "PENDING REAL TRAINING / TEST RESULTS", ha="center", va="center")
    else:
        ax_cls.legend(fontsize=7.4, loc="lower right")
    ax_cls.set_title("Classification Accuracy vs. Per-Image Latency (M1 & M2)")
    ax_cls.set_xlabel("Time per Image (ms / image; M1 = est. extract+K-NN, M2 = measured GPU)")
    ax_cls.set_ylabel("Top-1 Classification Accuracy")
    ax_cls.grid(True, alpha=0.3)

    # Panel B: Segmentation Metrics (Semantic Mean IoU vs Instance Mask AP@0.50:0.95)
    ax_seg = axes[1]
    plotted_seg = False
    sem_valid = table_2_2_df.dropna(subset=["inference_ms_per_image", "mean_iou"])
    if not sem_valid.empty:
        r = sem_valid[sem_valid["split"] == "TEST"].iloc[-1] if (sem_valid["split"] == "TEST").any() else sem_valid[sem_valid["is_selected"] == True].iloc[-1]
        ax_seg.scatter(
            r["inference_ms_per_image"],
            r["mean_iou"],
            s=115,
            marker="s",
            c="#2E7D32",
            label=f"U-Net Mean IoU ({r['split']})",
        )
        plotted_seg = True
    inst_valid = table_2_3_df.dropna(subset=["inference_ms_per_image", "mask_ap50_95"])
    if not inst_valid.empty:
        r = inst_valid[inst_valid["split"] == "TEST"].iloc[-1] if (inst_valid["split"] == "TEST").any() else inst_valid[inst_valid["is_selected"] == True].iloc[-1]
        ax_seg.scatter(
            r["inference_ms_per_image"],
            r["mask_ap50_95"],
            s=115,
            marker="^",
            c="#D84315",
            label=f"Mask R-CNN Mask AP@0.5:0.95 ({r['split']})",
        )
        plotted_seg = True
    if not plotted_seg:
        ax_seg.text(0.5, 0.5, "PENDING REAL SEGMENTATION RESULTS", ha="center", va="center")
    else:
        ax_seg.legend(fontsize=8.5)
    ax_seg.set_title("Segmentation Score (IoU / AP — Not Directly Comparable) vs. Latency")
    ax_seg.set_xlabel("Inference Time (ms / image, measured on GPU)")
    ax_seg.set_ylabel("Metric Value (IoU or COCO Mask AP)")
    ax_seg.grid(True, alpha=0.3)

    fig.text(
        0.5,
        0.01,
        "Hardware note: M1 timings were measured on local Intel CPU + NVIDIA GTX 1650 (end-to-end = estimated extract + K-NN sum); "
        "M2 TEST inference latencies are measured directly on Kaggle GPU.",
        ha="center",
        fontsize=8.0,
        style="italic",
        color="#455A64",
    )
    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_classification_predictions_vs_gt(
    preds_npz: Path,
    test_df: pd.DataFrame,
    output_path: Path,
    title: str = "Classifier Predictions vs. Ground Truth (TEST)",
    num_examples: int = 8,
) -> Path | None:
    """Plot sample TEST images showing true breed vs. predicted breed and confidence."""
    if not preds_npz.is_file() or test_df.empty:
        return None
    with np.load(preds_npz) as data:
        y_true = data["y_true"]
        y_pred = data["y_pred"]
        conf = data["max_confidence"]
        ids = [str(x) for x in data["image_ids"].tolist()]

    id_to_path = {str(r["image_id"]): Path(r["abs_image_path"]) for _, r in test_df.iterrows()}
    valid_indices = [i for i, img_id in enumerate(ids) if img_id in id_to_path and id_to_path[img_id].is_file()]
    if not valid_indices:
        return None

    correct_idx = [i for i in valid_indices if y_true[i] == y_pred[i]]
    wrong_idx = [i for i in valid_indices if y_true[i] != y_pred[i]]
    half = num_examples // 2
    chosen = correct_idx[:half] + wrong_idx[: num_examples - len(correct_idx[:half])]
    if len(chosen) < min(num_examples, len(valid_indices)):
        for i in valid_indices:
            if i not in chosen:
                chosen.append(i)
            if len(chosen) >= min(num_examples, len(valid_indices)):
                break

    cols = 4
    rows = max(1, (len(chosen) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.6 * rows), squeeze=False)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    for ax in axes.flat:
        ax.axis("off")

    for ax, idx in zip(axes.flat, chosen):
        img_id = ids[idx]
        with Image.open(id_to_path[img_id]) as im:
            rgb = np.asarray(im.convert("RGB").resize((224, 224)))
        ax.imshow(rgb)
        ok = y_true[idx] == y_pred[idx]
        color = "#1B5E20" if ok else "#B71C1C"
        ax.set_title(
            f"{img_id}\nGT: {BREED_NAMES[int(y_true[idx])]}\n"
            f"Pred: {BREED_NAMES[int(y_pred[idx])]} ({conf[idx]*100:.1f}%)",
            fontsize=8,
            color=color,
        )

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_semantic_vs_instance_examples(
    comparison_json: Path,
    sem_preds_npz: Path,
    inst_preds_npz: Path,
    test_df: pd.DataFrame,
    output_path: Path,
    num_examples: int = 6,
) -> Path | None:
    """Plot matched side-by-side TEST examples (Input | GT Pet | U-Net Pet | Mask R-CNN Pet)."""
    comp = _read_official_test_json(comparison_json)
    if comp is None or not sem_preds_npz.is_file() or not inst_preds_npz.is_file():
        return None

    per_img = comp.get("per_image", [])
    if not per_img:
        return None

    with np.load(sem_preds_npz) as sem_data:
        sem_preds = sem_data["preds"]
    with np.load(inst_preds_npz) as inst_data:
        inst_masks = inst_data["pet_masks"]

    id_to_row = {str(r["image_id"]): r for _, r in test_df.iterrows()}
    valid_idxs = [
        i
        for i, rec in enumerate(per_img)
        if str(rec["image_id"]) in id_to_row
        and Path(id_to_row[str(rec["image_id"])]["abs_image_path"]).is_file()
        and Path(id_to_row[str(rec["image_id"])]["abs_mask_path"]).is_file()
    ]
    if not valid_idxs:
        return None

    order = sorted(valid_idxs, key=lambda i: per_img[i]["instance_pet_iou"])
    chosen_pos = np.unique(
        np.linspace(0, len(order) - 1, num=min(num_examples, len(order)), dtype=int)
    )
    indices = [order[int(p)] for p in chosen_pos]
    merge_border = bool(comp.get("merge_border", False))

    fig, axes = plt.subplots(len(indices), 4, figsize=(13, 3.0 * len(indices)), squeeze=False)
    fig.suptitle(
        f"Matched TEST Semantic vs. Instance Pet Masks (256x256, merge_border={merge_border})",
        fontsize=12.5,
        fontweight="bold",
    )
    for row_i, idx in enumerate(indices):
        rec = per_img[idx]
        row = id_to_row[str(rec["image_id"])]
        with Image.open(row["abs_image_path"]) as im:
            rgb = np.asarray(im.convert("RGB").resize((SEMANTIC_IMAGE_SIZE, SEMANTIC_IMAGE_SIZE)))
        with Image.open(row["abs_mask_path"]) as m:
            tri = np.asarray(
                m.convert("L").resize(
                    (SEMANTIC_IMAGE_SIZE, SEMANTIC_IMAGE_SIZE), resample=Image.NEAREST
                )
            )
        gt_pet = ((tri == 1) | (tri == 3)).astype(np.uint8) if merge_border else (tri == 1).astype(np.uint8)
        sem_pet = (
            ((sem_preds[idx] == 0) | (sem_preds[idx] == 2)).astype(np.uint8)
            if merge_border
            else (sem_preds[idx] == 0).astype(np.uint8)
        )
        inst_pet = (inst_masks[idx] > 0).astype(np.uint8)

        axes[row_i, 0].imshow(rgb)
        axes[row_i, 0].set_title(f"{rec['image_id']}\n(Input RGB)", fontsize=8.5)
        axes[row_i, 1].imshow(gt_pet, cmap="viridis")
        axes[row_i, 1].set_title("GT Pet Mask", fontsize=8.5)
        axes[row_i, 2].imshow(sem_pet, cmap="viridis")
        axes[row_i, 2].set_title(f"U-Net Pet\nIoU={rec['semantic_pet_iou']:.3f}", fontsize=8.5)
        axes[row_i, 3].imshow(inst_pet, cmap="viridis")
        axes[row_i, 3].set_title(
            f"Mask R-CNN Pet (dets={rec['instance_num_detections']})\nIoU={rec['instance_pet_iou']:.3f}",
            fontsize=8.5,
        )
        for c in range(4):
            axes[row_i, c].axis("off")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def generate_all_m2_artifacts(
    output_dir: Path | None = None,
    raw_dir: Path | None = None,
    splits_dir: Path | None = None,
    m1_tables_dir: Path | None = None,
    features_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate all Milestone 2 CSV tables (2.1-2.4 + matched pet IoU) and figures from verified runs."""
    paths = resolve_m2_paths(raw_dir=raw_dir, splits_dir=splits_dir, output_dir=output_dir)
    paths.ensure_writable_dirs()

    m1_summary = load_m1_results_summary(m1_tables_dir=m1_tables_dir, features_dir=features_dir)

    t21 = build_table_2_1_classifiers(
        logs_dir=paths.logs_dir,
        test_cache_dir=paths.final_test_cache_dir,
        tables_dir=paths.tables_dir,
        m1_tables_dir=m1_tables_dir,
        features_dir=features_dir,
    )
    t22 = build_table_2_2_semantic(
        logs_dir=paths.logs_dir,
        test_cache_dir=paths.final_test_cache_dir,
        tables_dir=paths.tables_dir,
    )
    t23 = build_table_2_3_instance(
        logs_dir=paths.logs_dir,
        test_cache_dir=paths.final_test_cache_dir,
        tables_dir=paths.tables_dir,
    )
    t24 = build_table_2_4_hpo(
        logs_dir=paths.logs_dir,
        test_cache_dir=paths.final_test_cache_dir,
        tables_dir=paths.tables_dir,
    )
    t25 = build_table_pet_iou_comparison(
        test_cache_dir=paths.final_test_cache_dir,
        tables_dir=paths.tables_dir,
    )

    generated_figures: dict[str, str] = {}

    arch_fig = plot_architecture_block_diagrams(
        paths.figures_dir / "fig_2_9_architecture_diagrams.png"
    )
    generated_figures["architecture_diagrams"] = str(arch_fig)

    # Learning curves strictly from ACTUAL selected winning trials (never alphabetical!)
    selected_histories = resolve_selected_history_files(paths.logs_dir)
    history_map = {
        f"{k} ({v['trial_id']})": Path(v["history_csv"])
        for k, v in selected_histories.items()
    }
    lc_fig = plot_learning_curves(history_map, paths.figures_dir / "fig_2_1_learning_curves.png")
    if lc_fig is not None:
        generated_figures["learning_curves"] = str(lc_fig)

    hpo_fig = plot_hpo_hyperparameters(t24, paths.figures_dir / "fig_2_2_hpo_hyperparameters.png")
    if hpo_fig is not None:
        generated_figures["hpo_hyperparameters"] = str(hpo_fig)

    # Official TEST confusion matrices & classification predictions vs GT
    from src.m2.data import load_m2_split

    test_df_for_viz: pd.DataFrame | None = None
    if (paths.splits_dir / "test.csv").is_file():
        test_df_for_viz = load_m2_split(
            "test", splits_dir=paths.splits_dir, raw_dir=paths.raw_dir, allow_test=True
        )

    for json_path in sorted(paths.final_test_cache_dir.glob("test_classifier_*.json")):
        official = _read_official_test_json(json_path)
        if official is None:
            continue
        tag = str(official.get("tag", json_path.stem.replace("test_classifier_", "")))
        npz_path = Path(str(official.get("preds_npz", "")))
        if not npz_path.is_file():
            npz_path = paths.final_test_cache_dir / f"test_classifier_{tag}_preds.npz"
        if npz_path.is_file():
            with np.load(npz_path) as d:
                cm = d["confusion_matrix"]
            cm_fig = plot_confusion_matrix(
                cm,
                title=f"Official TEST 37-Breed Confusion Matrix — {tag}",
                output_path=paths.figures_dir / f"fig_2_3_cm_{tag}.png",
            )
            generated_figures[f"confusion_matrix_{tag}"] = str(cm_fig)

            if test_df_for_viz is not None and "predictions_vs_gt_classification" not in generated_figures:
                cls_viz = plot_classification_predictions_vs_gt(
                    preds_npz=npz_path,
                    test_df=test_df_for_viz,
                    output_path=paths.figures_dir / "fig_2_4_predictions_vs_gt_classification.png",
                    title=f"Classifier Predictions vs. Ground Truth — {tag}",
                )
                if cls_viz is not None:
                    generated_figures["predictions_vs_gt_classification"] = str(cls_viz)

    # Side-by-side Semantic vs. Instance TEST predictions vs ground truth
    comp_json = paths.final_test_cache_dir / "test_semantic_vs_instance_pet_iou.json"
    sem_npz = paths.final_test_cache_dir / "test_semantic_preds_256.npz"
    inst_npz = paths.final_test_cache_dir / "test_instance_pet_masks_256.npz"
    if test_df_for_viz is not None:
        seg_comp_fig = plot_semantic_vs_instance_examples(
            comparison_json=comp_json,
            sem_preds_npz=sem_npz,
            inst_preds_npz=inst_npz,
            test_df=test_df_for_viz,
            output_path=paths.figures_dir / "fig_2_7_semantic_vs_instance_pet_iou.png",
        )
        if seg_comp_fig is not None:
            generated_figures["semantic_vs_instance_examples"] = str(seg_comp_fig)

    # Render verified M1 Best K-NN 37-breed TEST confusion matrix alongside M2 confusion matrices
    m1_cm = m1_summary.get("confusion_matrix")
    if isinstance(m1_cm, dict) and m1_cm.get("matrix") is not None:
        bk = m1_summary["best_knn"]
        m1_title = (
            f"Official TEST 37-Breed Confusion Matrix — {bk.get('model_label', 'M1 Best K-NN')} "
            f"(Acc={m1_cm['accuracy']*100:.2f}%, Macro-F1={m1_cm['macro_f1']:.4f})"
        )
        m1_cm_fig = plot_confusion_matrix(
            m1_cm["matrix"],
            title=m1_title,
            output_path=paths.figures_dir / "fig_2_3_cm_m1_best_knn.png",
        )
        generated_figures["confusion_matrix_m1_best_knn"] = str(m1_cm_fig)

    cost_fig = plot_accuracy_vs_cost(
        t21,
        t22,
        t23,
        paths.figures_dir / "fig_2_8_accuracy_vs_cost.png",
        m1_cost_points=m1_summary["cost_points"],
        m1_best_knn=m1_summary["best_knn"],
    )
    generated_figures["accuracy_vs_cost"] = str(cost_fig)

    return {
        "tables": {
            "table_2_1": str(paths.tables_dir / "table_2_1_classifiers.csv"),
            "table_2_2": str(paths.tables_dir / "table_2_2_semantic_segmentation.csv"),
            "table_2_3": str(paths.tables_dir / "table_2_3_instance_segmentation.csv"),
            "table_2_4": str(paths.tables_dir / "table_2_4_hyperparameter_tuning.csv"),
            "table_2_5_pet_iou": str(paths.tables_dir / "table_2_5_pet_iou_comparison.csv"),
        },
        "figures": generated_figures,
        "selected_history_sources": selected_histories,
        "m1_summary": {
            "resolved_paths": m1_summary["resolved_paths"],
            "tables_available": m1_summary["tables_available"],
            "best_knn": m1_summary["best_knn"],
            "mrmr_results": m1_summary["mrmr_results"],
            "hardware": m1_summary["hardware"],
            "num_m1_cost_points": len(m1_summary["cost_points"]),
            "cm_verified": bool(m1_cm is not None and m1_cm.get("class_order_verified")),
        },
        "pet_iou_table_rows": int(len(t25)),
    }
