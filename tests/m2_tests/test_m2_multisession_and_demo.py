"""Regression tests for multi-session Kaggle aggregation, consistent winner selection, and demo notebook.

Covers:
1. Equal-accuracy trials with different macro-F1 (and identical acc+F1 trial_id tie-break)
   confirming 100% agreement across TrialLedger, HPO, aggregation, reporting, and frozen TEST.
2. Full multi-session Kaggle simulation across 8 separate read-only session mounts
   (3 classifiers + 3 HPO batches totaling 30 trials + semantic + instance + ignored smoke dir),
   with relocated /kaggle/working/... paths and zero writes to input directories.
3. Missing, conflicting, smoke-contaminated, or split-mismatched artifacts rejected before TEST.
4. Read-only-safe demo table reproduction recomputing accuracy & macro-F1 from saved NPZ
   predictions and catching any metric discrepancy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.m2.aggregate import aggregate_kaggle_sessions, resolve_relocated_path
from src.m2.build_report import build_report_pdf
from src.m2.checkpoints import (
    make_initial_classifier_ledger,
    save_checkpoint,
    select_best_classifier_record,
)
from src.m2.demo import (
    reproduce_tables_from_saved_artifacts,
    verify_and_recompute_classifier_predictions,
)
from src.m2.hpo import sample_hpo_trial_configs, select_best_classifier_from_val
from src.m2.metrics import compute_classification_metrics
from src.m2.reporting import generate_all_m2_artifacts, resolve_selected_history_files


def _snapshot_tree(root: Path) -> set[tuple[str, int]]:
    """Capture relative file paths and sizes to prove read-only input dirs are never modified."""
    return {
        (p.relative_to(root).as_posix(), p.stat().st_size)
        for p in root.rglob("*")
        if p.is_file()
    }


def _make_dummy_ckpt(
    path: Path,
    model_key: str,
    trial_id: str,
    split_fp: str,
    best_metric: float = 0.85,
    is_smoke: bool = False,
) -> Path:
    model = nn.Linear(4, 2)
    return save_checkpoint(
        path=path,
        model=model,
        optimizer=None,
        scheduler=None,
        scaler=None,
        epoch=5,
        best_metric=best_metric,
        patience_counter=0,
        history=[{"epoch": 1, "train_loss": 0.6, "val_loss": 0.5, "val_accuracy": best_metric}],
        seed=42,
        config={"model_key": model_key, "lr": 3e-4},
        split_fingerprint=split_fp,
        trial_id=trial_id,
        model_key=model_key,
        is_smoke=is_smoke,
    )


def _write_history(path: Path, metric_col: str, val: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"epoch": 1, "train_loss": 0.8, "val_loss": 0.7, metric_col: val * 0.9, "val_macro_f1": val * 0.88, "val_pet_iou": val * 0.9, "val_mask_ap50": val * 0.9, "val_box_ap50_95": val * 0.9},
            {"epoch": 2, "train_loss": 0.4, "val_loss": 0.45, metric_col: val, "val_macro_f1": val * 0.99, "val_pet_iou": val, "val_mask_ap50": val, "val_box_ap50_95": val},
        ]
    ).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# 1. Equal-Accuracy Tie-Break Consistency Across All Modules
# ---------------------------------------------------------------------------
def test_equal_accuracy_different_macro_f1_consistent_everywhere(tmp_path: Path) -> None:
    """Two trials with equal VAL accuracy and different macro-F1 MUST pick the exact same winner everywhere."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = logs_dir / "initial_classifiers_ledger.jsonl"

    # Put the LOWER macro-F1 trial FIRST in the ledger (this used to trick TrialLedger.get_best!)
    rec_lower_f1 = {
        "trial_id": "swin_init_00_lr1e-04",
        "model_key": "swin_tiny",
        "status": "completed",
        "is_smoke": False,
        "best_val_accuracy": 0.9000,
        "best_val_macro_f1": 0.8600,
        "training_time_s": 100.0,
        "ms_per_image": 10.0,
        "best_checkpoint": str(tmp_path / "t0" / "best.pt"),
        "history_csv": str(_write_history(tmp_path / "t0" / "history.csv", "val_accuracy", 0.90)),
    }
    rec_higher_f1 = {
        "trial_id": "swin_init_01_lr3e-04",
        "model_key": "swin_tiny",
        "status": "completed",
        "is_smoke": False,
        "best_val_accuracy": 0.9000,  # Equal accuracy!
        "best_val_macro_f1": 0.8950,  # Higher macro-F1 -> MUST win!
        "training_time_s": 105.0,
        "ms_per_image": 10.0,
        "best_checkpoint": str(tmp_path / "t1" / "best.pt"),
        "history_csv": str(_write_history(tmp_path / "t1" / "history.csv", "val_accuracy", 0.90)),
    }
    # Also test exact tie on both acc AND macro-F1 -> lexicographically smallest trial_id wins!
    rec_tie_z = {
        "trial_id": "conv_z",
        "model_key": "convnext_tiny",
        "status": "completed",
        "is_smoke": False,
        "best_val_accuracy": 0.8800,
        "best_val_macro_f1": 0.8700,
    }
    rec_tie_a = {
        "trial_id": "conv_a",
        "model_key": "convnext_tiny",
        "status": "completed",
        "is_smoke": False,
        "best_val_accuracy": 0.8800,
        "best_val_macro_f1": 0.8700,
    }

    ledger = make_initial_classifier_ledger(ledger_path, allow_smoke=False)
    for r in (rec_lower_f1, rec_higher_f1, rec_tie_z, rec_tie_a):
        ledger.record(r, enforce_per_model=True)

    # All selectors must agree 100% on swin_init_01_lr3e-04 (higher macro-F1) and conv_a (trial_id tie-break)
    assert ledger.get_best(model_key="swin_tiny")["trial_id"] == "swin_init_01_lr3e-04"
    assert ledger.get_best(model_key="convnext_tiny")["trial_id"] == "conv_a"
    assert select_best_classifier_record(ledger.records, model_key="swin_tiny")["trial_id"] == "swin_init_01_lr3e-04"
    assert select_best_classifier_from_val(ledger_path)["trial_id"] == "swin_init_01_lr3e-04"

    selected_hist = resolve_selected_history_files(logs_dir)
    assert selected_hist["swin_tiny"]["trial_id"] == "swin_init_01_lr3e-04"


# ---------------------------------------------------------------------------
# 2. Full Multi-Session Kaggle Aggregation Simulation (30 HPO Trials + Relocated Paths)
# ---------------------------------------------------------------------------
def _build_simulated_kaggle_sessions(tmp_path: Path, split_fp: str) -> list[Path]:
    """Simulate 8 separate read-only Kaggle mounted session directories + 1 ignored smoke dir."""
    inputs_root = tmp_path / "kaggle_input"
    session_dirs: list[Path] = []

    # Sessions 1a, 1b, 1c: Initial classifiers (convnext_tiny wins VAL via macro-F1 tie-break!)
    cls_specs = [
        ("s1a_eff", "efficientnet_b0", [("efficientnet_b0_init_00", 0.86, 0.85), ("efficientnet_b0_init_01", 0.88, 0.87)]),
        ("s1b_swin", "swin_tiny", [("swin_tiny_init_00", 0.91, 0.89), ("swin_tiny_init_01", 0.91, 0.90)]),
        ("s1c_conv", "convnext_tiny", [("convnext_tiny_init_00", 0.91, 0.905), ("convnext_tiny_init_01", 0.91, 0.908)]),
    ]
    for sname, mkey, trials in cls_specs:
        sdir = inputs_root / sname
        recs = []
        for tid, acc, f1 in trials:
            rel = Path("checkpoints") / "classifiers_initial" / mkey / tid
            _make_dummy_ckpt(sdir / rel / "best.pt", mkey, tid, split_fp, best_metric=acc)
            _write_history(sdir / rel / "history.csv", "val_accuracy", acc)
            # Record old historical /kaggle/working/... path that NO LONGER exists at that path!
            recs.append(
                {
                    "trial_id": tid,
                    "model_key": mkey,
                    "status": "completed",
                    "is_smoke": False,
                    "lr": 3e-4,
                    "batch_size": 32,
                    "epochs_completed": 10,
                    "best_epoch": 8,
                    "best_val_accuracy": acc,
                    "best_val_macro_f1": f1,
                    "training_time_s": 150.0,
                    "ms_per_image": 8.5,
                    "total_params": 27000000,
                    "trainable_params": 26000000,
                    "model_size_mb": 105.0,
                    "best_checkpoint": f"/kaggle/working/{sname}/checkpoints/classifiers_initial/{mkey}/{tid}/best.pt",
                    "history_csv": f"/kaggle/working/{sname}/checkpoints/classifiers_initial/{mkey}/{tid}/history.csv",
                }
            )
        (sdir / "logs").mkdir(parents=True, exist_ok=True)
        (sdir / "logs" / "initial_classifiers_ledger.jsonl").write_text(
            "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8"
        )
        session_dirs.append(sdir)

    # Sessions 2a, 2b, 2c: 30 HPO trials for convnext_tiny split across 3 sessions (10+10+10)
    # Also include duplicate carry-over records from batch 1 inside batch 2 to test clean dedup!
    hpo_cfgs = sample_hpo_trial_configs("convnext_tiny", num_trials=30, seed=42)
    batches = [("s2a_hpo", 0, 10), ("s2b_hpo", 0, 20), ("s2c_hpo", 20, 30)]
    for sname, start_i, end_i in batches:
        sdir = inputs_root / sname
        recs = []
        for idx in range(start_i, end_i):
            c = hpo_cfgs[idx]
            val_acc = 0.90 + 0.001 * idx  # t29 wins on VAL with 0.929
            val_f1 = 0.895 + 0.001 * idx
            rel = Path("checkpoints") / "hpo" / "convnext_tiny" / c.trial_id
            # Create actual checkpoint/history in the session that ran the trial
            if (sname == "s2a_hpo" and idx < 10) or (sname == "s2b_hpo" and 10 <= idx < 20) or (sname == "s2c_hpo" and idx >= 20):
                _make_dummy_ckpt(sdir / rel / "best.pt", "convnext_tiny", c.trial_id, split_fp, best_metric=val_acc)
                _write_history(sdir / rel / "history.csv", "val_accuracy", val_acc)
            recs.append(
                {
                    "trial_id": c.trial_id,
                    "model_key": "convnext_tiny",
                    "status": "completed",
                    "is_smoke": False,
                    "lr": c.lr,
                    "weight_decay": c.weight_decay,
                    "batch_size": c.batch_size,
                    "dropout": c.dropout,
                    "label_smoothing": c.label_smoothing,
                    "aug_strength": c.aug_strength,
                    "freeze_stage": c.freeze_stage,
                    "epochs_completed": 12,
                    "best_epoch": 10,
                    "best_val_accuracy": val_acc,
                    "best_val_macro_f1": val_f1,
                    "training_time_s": 140.0 + idx,
                    "ms_per_image": 9.1,
                    "total_params": 27848581,
                    "trainable_params": 26613541,
                    "model_size_mb": 106.23,
                    "best_checkpoint": f"/kaggle/working/{sname}/checkpoints/hpo/convnext_tiny/{c.trial_id}/best.pt",
                    "history_csv": f"/kaggle/working/{sname}/checkpoints/hpo/convnext_tiny/{c.trial_id}/history.csv",
                }
            )
        (sdir / "logs").mkdir(parents=True, exist_ok=True)
        (sdir / "logs" / "hpo_convnext_tiny_ledger.jsonl").write_text(
            "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8"
        )
        session_dirs.append(sdir)

    # Session 3: Semantic U-Net ResNet-34
    s3 = inputs_root / "s3_sem"
    sem_tid = "unet_r34_t01_lr3e-04"
    sem_rel = Path("checkpoints") / "semantic" / sem_tid
    _make_dummy_ckpt(s3 / sem_rel / "best.pt", "unet_resnet34", sem_tid, split_fp, best_metric=0.81)
    _write_history(s3 / sem_rel / "history.csv", "val_mean_iou", 0.81)
    (s3 / "logs").mkdir(parents=True, exist_ok=True)
    (s3 / "logs" / "semantic_ledger.jsonl").write_text(
        json.dumps(
            {
                "trial_id": sem_tid,
                "model_key": "unet_resnet34",
                "status": "completed",
                "is_smoke": False,
                "lr": 3e-4,
                "batch_size": 16,
                "epochs_completed": 18,
                "best_epoch": 15,
                "best_val_mean_iou": 0.81,
                "best_val_pet_iou": 0.89,
                "best_val_background_iou": 0.93,
                "best_val_border_iou": 0.61,
                "best_val_pixel_accuracy": 0.92,
                "training_time_s": 420.0,
                "ms_per_image": 6.4,
                "best_checkpoint": f"/kaggle/working/s3_sem/checkpoints/semantic/{sem_tid}/best.pt",
                "history_csv": f"/kaggle/working/s3_sem/checkpoints/semantic/{sem_tid}/history.csv",
            }
        ) + "\n",
        encoding="utf-8",
    )
    session_dirs.append(s3)

    # Session 4: Instance Mask R-CNN R50-FPN
    s4 = inputs_root / "s4_inst"
    inst_tid = "maskrcnn_r50_t01_lr1e-04"
    inst_rel = Path("checkpoints") / "instance" / inst_tid
    _make_dummy_ckpt(s4 / inst_rel / "best.pt", "maskrcnn_resnet50_fpn", inst_tid, split_fp, best_metric=0.74)
    _write_history(s4 / inst_rel / "history.csv", "val_mask_ap50_95", 0.74)
    (s4 / "logs").mkdir(parents=True, exist_ok=True)
    (s4 / "logs" / "instance_ledger.jsonl").write_text(
        json.dumps(
            {
                "trial_id": inst_tid,
                "model_key": "maskrcnn_resnet50_fpn",
                "status": "completed",
                "is_smoke": False,
                "lr": 1e-4,
                "merge_border": False,
                "epochs_completed": 10,
                "best_epoch": 8,
                "best_val_box_ap50": 0.92,
                "best_val_box_ap50_95": 0.77,
                "best_val_mask_ap50": 0.91,
                "best_val_mask_ap50_95": 0.74,
                "training_time_s": 980.0,
                "ms_per_image": 45.2,
                "best_checkpoint": f"/kaggle/working/s4_inst/checkpoints/instance/{inst_tid}/best.pt",
                "history_csv": f"/kaggle/working/s4_inst/checkpoints/instance/{inst_tid}/history.csv",
            }
        ) + "\n",
        encoding="utf-8",
    )
    session_dirs.append(s4)

    # Session 0 (Smoke — MUST BE IGNORED even with bogus 0.9999 accuracy!)
    s0_smoke = inputs_root / "s0_smoke" / "smoke"
    (s0_smoke / "logs").mkdir(parents=True, exist_ok=True)
    (s0_smoke / "logs" / "initial_classifiers_ledger.jsonl").write_text(
        json.dumps(
            {
                "trial_id": "smoke_eff_bogus",
                "model_key": "efficientnet_b0",
                "status": "completed",
                "is_smoke": True,
                "best_val_accuracy": 0.9999,
                "best_val_macro_f1": 0.9999,
            }
        ) + "\n",
        encoding="utf-8",
    )
    session_dirs.append(inputs_root / "s0_smoke")
    return session_dirs


def test_multisession_kaggle_aggregation_preserves_30_hpo_and_readonly_inputs(tmp_path: Path) -> None:
    """Full simulation of aggregating 8 separate Kaggle sessions into /kaggle/working/."""
    split_fp = "fp_kaggle_prod_test_001"
    session_dirs = _build_simulated_kaggle_sessions(tmp_path, split_fp)
    inputs_root = tmp_path / "kaggle_input"
    before_snap = _snapshot_tree(inputs_root)

    writable_out = tmp_path / "kaggle_working" / "m2_final_test"
    agg = aggregate_kaggle_sessions(
        previous_output_dirs=session_dirs,
        writable_output_dir=writable_out,
        expected_split_fingerprint=split_fp,
        require_complete=True,
    )

    # 1. Zero writes to read-only input mounts!
    assert _snapshot_tree(inputs_root) == before_snap

    # 2. All 30 HPO trials preserved across 3 batches & smoke completely ignored
    assert agg["summary"]["is_complete"] is True
    assert agg["summary"]["counts"]["hpo_trials_by_model"]["convnext_tiny"] == 30
    assert agg["summary"]["selected_winners"]["val_winning_classifier"] == "convnext_tiny"
    assert agg["summary"]["selected_winners"]["initial_classifiers"]["swin_tiny"] == "swin_tiny_init_01"
    assert agg["summary"]["selected_winners"]["initial_classifiers"]["convnext_tiny"] == "convnext_tiny_init_01"
    assert agg["summary"]["selected_winners"]["hpo_winner"] == "hpo_convnext_tiny_t29"

    # 3. Relocated checkpoints exist on disk & agree 100% with reporting.py selected histories!
    fm = agg["frozen_manifest"]
    for mkey, ckpt_path in fm["initial_classifiers"].items():
        assert Path(ckpt_path).is_file()
    assert Path(fm["tuned_winner"]["checkpoint"]).is_file()
    assert Path(fm["semantic_segmentation"]["checkpoint"]).is_file()
    assert Path(fm["instance_segmentation"]["checkpoint"]).is_file()

    artifacts = generate_all_m2_artifacts(output_dir=writable_out)
    sel_hist = artifacts["selected_history_sources"]
    assert sel_hist["swin_tiny"]["trial_id"] == fm["initial_classifier_trial_ids"]["swin_tiny"]
    assert sel_hist["convnext_tiny"]["trial_id"] == fm["initial_classifier_trial_ids"]["convnext_tiny"]
    assert sel_hist["convnext_tiny_hpo_winner"]["trial_id"] == fm["tuned_winner"]["trial_id"]
    assert sel_hist["unet_resnet34"]["trial_id"] == fm["semantic_segmentation"]["trial_id"]
    assert sel_hist["maskrcnn_resnet50_fpn"]["trial_id"] == fm["instance_segmentation"]["trial_id"]

    t24 = pd.read_csv(artifacts["tables"]["table_2_4"])
    assert len(t24) == 30
    assert Path(artifacts["figures"]["learning_curves"]).is_file()


def test_aggregation_rejects_missing_conflicting_and_mismatched_sessions(tmp_path: Path) -> None:
    """Completeness gate must refuse official evaluation when artifacts are missing or conflicting."""
    split_fp = "fp_check_001"
    session_dirs = _build_simulated_kaggle_sessions(tmp_path, split_fp)

    # A. Missing semantic session -> completeness check MUST fail!
    without_sem = [d for d in session_dirs if d.name != "s3_sem"]
    with pytest.raises(ValueError, match="Pre-TEST production completeness check FAILED"):
        aggregate_kaggle_sessions(
            previous_output_dirs=without_sem,
            writable_output_dir=tmp_path / "out_missing",
            expected_split_fingerprint=split_fp,
            require_complete=True,
        )

    # B. Conflicting duplicate trial_id across two sessions -> MUST raise ValueError!
    conflict_dir = tmp_path / "kaggle_input" / "s_conflict"
    (conflict_dir / "logs").mkdir(parents=True, exist_ok=True)
    (conflict_dir / "logs" / "semantic_ledger.jsonl").write_text(
        json.dumps(
            {
                "trial_id": "unet_r34_t01_lr3e-04",
                "model_key": "unet_resnet34",
                "status": "completed",
                "is_smoke": False,
                "best_val_mean_iou": 0.42,  # Conflicts with 0.81 in s3_sem!
            }
        ) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting duplicate production record"):
        aggregate_kaggle_sessions(
            previous_output_dirs=session_dirs + [conflict_dir],
            writable_output_dir=tmp_path / "out_conflict",
            expected_split_fingerprint=split_fp,
            require_complete=True,
        )

    # C. Split fingerprint mismatch -> MUST raise ValueError!
    with pytest.raises(ValueError, match="split_fingerprint mismatch"):
        aggregate_kaggle_sessions(
            previous_output_dirs=session_dirs,
            writable_output_dir=tmp_path / "out_wrong_fp",
            expected_split_fingerprint="different_fingerprint_xyz",
            require_complete=True,
        )


# ---------------------------------------------------------------------------
# 3. Read-Only-Safe Demo Table Reproduction & Metric Re-Verification
# ---------------------------------------------------------------------------
def test_demo_reproduces_tables_readonly_and_verifies_recomputed_metrics(tmp_path: Path) -> None:
    """Demo must separate read-only inputs from writable outputs and verify recomputed metrics."""
    split_fp = "fp_demo_001"
    session_dirs = _build_simulated_kaggle_sessions(tmp_path, split_fp)
    saved_step05_dir = tmp_path / "readonly_step05_output"
    aggregate_kaggle_sessions(
        previous_output_dirs=session_dirs,
        writable_output_dir=saved_step05_dir,
        expected_split_fingerprint=split_fp,
        require_complete=True,
    )

    # Populate synthetic official TEST prediction NPZ + JSON for all 3 classifiers
    rng = np.random.default_rng(42)
    cache_dir = saved_step05_dir / "final_test_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.arange(37 * 3, dtype=np.int64) % 37

    for tag, mkey, flip_n in (
        ("initial_efficientnet_b0", "efficientnet_b0", 12),
        ("initial_swin_tiny", "swin_tiny", 7),
        ("initial_convnext_tiny", "convnext_tiny", 5),
    ):
        y_pred = y_true.copy()
        y_pred[:flip_n] = (y_pred[:flip_n] + 1) % 37
        m = compute_classification_metrics(y_true, y_pred, num_classes=37)
        npz_path = cache_dir / f"test_classifier_{tag}_preds.npz"
        np.savez_compressed(
            npz_path,
            image_ids=np.array([f"img_{i}" for i in range(len(y_true))]),
            y_true=y_true,
            y_pred=y_pred,
            max_confidence=rng.uniform(0.7, 0.99, size=len(y_true)).astype(np.float32),
            confusion_matrix=m["confusion_matrix"],
        )
        (cache_dir / f"test_classifier_{tag}.json").write_text(
            json.dumps(
                {
                    "tag": tag,
                    "model_key": mkey,
                    "is_official_test": True,
                    "num_images": int(len(y_true)),
                    "test_accuracy": m["accuracy"],
                    "test_macro_f1": m["macro_f1"],
                    "ms_per_image": 9.5,
                    "architecture": {"total_params": 27000000, "trainable_params": 26000000, "model_size_mb": 105.0},
                    "preds_npz": f"/kaggle/working/old_path/test_classifier_{tag}_preds.npz",
                }
            ),
            encoding="utf-8",
        )

    before_snap = _snapshot_tree(saved_step05_dir)
    writable_demo_out = tmp_path / "writable_demo_out"

    demo_out = reproduce_tables_from_saved_artifacts(
        artifacts_input_dir=saved_step05_dir,
        writable_output_dir=writable_demo_out,
    )

    # 1. Read-only saved Step 05 input directory MUST NOT be modified!
    assert _snapshot_tree(saved_step05_dir) == before_snap

    # 2. All 3 classifiers recomputed from NPZ and verified against saved JSON!
    assert demo_out["verified_classifiers_count"] == 3
    assert demo_out["all_recomputed_metrics_match"] is True
    assert demo_out["row_counts"]["table_2_4"] == 30

    t21 = pd.read_csv(demo_out["tables"]["table_2_1"])
    assert t21[t21["model"] == "convnext_tiny"]["test_accuracy"].notna().all()

    # 3. Tampering with a saved JSON metric MUST fail verification!
    tampered_json = cache_dir / "test_classifier_initial_swin_tiny.json"
    tampered = json.loads(tampered_json.read_text(encoding="utf-8"))
    tampered["test_accuracy"] = 0.1234
    tampered_json.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="Metric verification FAILED"):
        verify_and_recompute_classifier_predictions(cache_dir)
