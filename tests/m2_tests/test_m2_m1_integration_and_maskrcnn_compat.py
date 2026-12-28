"""Regression tests for M1 real-schema integration, Mask R-CNN FrozenBatchNorm2d compatibility,
nested Kaggle/Windows path relocation, and Notebooks 05 & 06 safety/auto-discovery (CPU-only).
"""

from __future__ import annotations

import gc
import io
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from torchvision.ops import misc as misc_nn_ops

from src.m2.aggregate import aggregate_kaggle_sessions, resolve_relocated_path
from src.m2.checkpoints import resume_training_state, save_checkpoint
from src.m2.config import BREED_NAMES, NUM_INSTANCE_CLASSES, PROJECT_ROOT
from src.m2.demo import reproduce_tables_from_saved_artifacts
from src.m2.models import build_instance_model, checkpoint_uses_frozen_bn
from src.m2.reporting import (
    discover_m1_paths,
    generate_all_m2_artifacts,
    load_m1_confusion_matrix,
    load_m1_results_summary,
)

REAL_M1_EXPORT_DIR = Path(os.environ.get("TEAM13_M1_DIR", str(PROJECT_ROOT)))
REAL_MASKRCNN_ZIP = Path(os.environ.get("USERPROFILE", "")) / "Downloads" / "MASKRCNN_FINAL.zip"


# ---------------------------------------------------------------------------
# 1. Real Milestone 1 Schema, Verified Metrics, CM & Cost Separation
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not (REAL_M1_EXPORT_DIR / "results" / "m1_results" / "tables" / "table_1_2_feature_sets.csv").is_file(),
    reason="Exported M1 integration directory not present on this machine.",
)
def test_real_m1_schema_full_integration_and_verified_metrics(tmp_path: Path) -> None:
    """Verify full M1 integration against actual exported Team 13 M1 files (no hardcoded results)."""
    discovered = discover_m1_paths(search_roots=[REAL_M1_EXPORT_DIR])
    assert discovered["tables_dir"] == REAL_M1_EXPORT_DIR / "results" / "m1_results" / "tables"
    assert discovered["features_dir"] == REAL_M1_EXPORT_DIR / "features" / "m1_features"

    summary = load_m1_results_summary(
        m1_tables_dir=discovered["tables_dir"],
        features_dir=discovered["features_dir"],
    )
    avail = summary["tables_available"]
    for key in (
        "table_1_1_preprocessing",
        "table_1_2_feature_sets",
        "table_1_3_knn_grid",
        "table_1_4_mrmr",
        "table_1_5_cost",
        "m1_evaluation_summary",
        "winning_preprocessing",
        "cm_best_m1_test",
        "per_class_metrics_best_test",
        "backbone_metadata",
    ):
        assert avail[key] is True, f"Expected M1 artifact available: {key}"

    bk = summary["best_knn"]
    assert bk["available"] is True
    assert bk["selected_on"] == "VAL"
    assert bk["feature_set"] == "backbone"
    assert bk["feature_count"] == 768
    assert bk["knn_k"] == 3
    assert bk["knn_metric"] == "cosine"
    assert bk["val_accuracy"] == pytest.approx(0.917120, abs=1e-6)
    assert bk["val_macro_f1"] == pytest.approx(0.917192, abs=1e-6)
    assert bk["test_accuracy"] == pytest.approx(0.892069, abs=1e-6)
    assert bk["test_macro_f1"] == pytest.approx(0.890105, abs=1e-6)
    assert bk["knn_prediction_ms_per_image"] == pytest.approx(0.1912, abs=1e-4)
    assert bk["extraction_ms_per_image_train"] == pytest.approx(17.3045, abs=1e-3)
    assert bk["extraction_ms_per_image_test"] == pytest.approx(26.6917, abs=1e-3)
    assert bk["estimated_e2e_ms_per_image_test"] == pytest.approx(26.8829, abs=1e-3)
    assert bk["latency_type"] == "estimated_e2e_same_split_test"
    assert bk["total_params"] == 27_519_354
    assert bk["trainable_params"] == 0
    assert bk["frozen_params"] == 27_519_354
    assert bk["knn_train_index_mb"] == pytest.approx(8.62, abs=1e-2)
    assert "GTX 1650" in str(bk["extraction_hardware"])

    cm_info = summary["confusion_matrix"]
    assert cm_info is not None
    assert cm_info["class_order_verified"] is True
    assert cm_info["matrix"].shape == (37, 37)
    assert cm_info["total"] == 3669
    assert cm_info["correct"] == 3273
    assert cm_info["accuracy"] == pytest.approx(0.892069, abs=1e-6)
    assert cm_info["macro_f1"] == pytest.approx(0.890105, abs=1e-6)

    assert len(summary["mrmr_results"]) == 3
    assert [r["k"] for r in summary["mrmr_results"]] == [20, 50, 100]

    # End-to-end artifact generation including Table 2.1, M1 CM plot, and cross-milestone cost plot
    out_dir = tmp_path / "m2_out"
    arts = generate_all_m2_artifacts(
        output_dir=out_dir,
        m1_tables_dir=discovered["tables_dir"],
        features_dir=discovered["features_dir"],
    )
    assert "confusion_matrix_m1_best_knn" in arts["figures"]
    assert Path(arts["figures"]["confusion_matrix_m1_best_knn"]).is_file()
    assert Path(arts["figures"]["accuracy_vs_cost"]).is_file()

    t21 = pd.read_csv(arts["tables"]["table_2_1"])
    m1_row = t21[t21["stage"] == "milestone_1_baseline"].iloc[0]
    assert int(m1_row["total_params"]) == 27_519_354
    assert int(m1_row["trainable_params"]) == 0
    assert int(m1_row["frozen_params"]) == 27_519_354
    assert float(m1_row["m1_knn_prediction_ms_per_image"]) == pytest.approx(0.1912, abs=1e-4)
    assert float(m1_row["m1_extraction_ms_per_image"]) == pytest.approx(26.6917, abs=1e-3)
    assert str(m1_row["confusion_matrix_npz"]).endswith("cm_best_m1_test.csv")
    assert m1_row["status"] == "COMPLETE"


def test_m1_val_only_selection_and_macro_f1_tie_break_never_uses_test(tmp_path: Path) -> None:
    """Verify VAL-only selection, VAL macro-F1 tie-breaking, is_chosen filtering, and no TEST bias."""
    m1_tables = tmp_path / "results" / "m1_results" / "tables"
    m1_tables.mkdir(parents=True, exist_ok=True)

    # Table 1.3: K=3 and K=5 tie on VAL acc (0.917120), K=3 wins by VAL macro-F1.
    # Give K=5 a bogus 0.9999 TEST accuracy and is_chosen=False to ensure TEST never overrides VAL.
    pd.DataFrame(
        [
            {
                "feature_set": "backbone",
                "feature_count": 768,
                "k": 5,
                "metric": "cosine",
                "val_accuracy": 0.917120,
                "val_macro_f1": 0.917138,
                "is_chosen": False,
                "test_accuracy_once": 0.9999,
                "test_macro_f1_once": 0.9999,
            },
            {
                "feature_set": "backbone",
                "feature_count": 768,
                "k": 3,
                "metric": "cosine",
                "val_accuracy": 0.917120,
                "val_macro_f1": 0.917192,
                "is_chosen": True,
                "test_accuracy_once": 0.892069,
                "test_macro_f1_once": 0.890105,
            },
        ]
    ).to_csv(m1_tables / "table_1_3_knn_grid.csv", index=False)

    # Table 1.4 (table_1_4_mrmr.csv): lower VAL acc, bogus higher TEST acc -> MUST NOT win!
    pd.DataFrame(
        [
            {
                "k": 100,
                "is_chosen": True,
                "knn_k": 15,
                "knn_metric": "cosine",
                "val_accuracy": 0.903533,
                "val_macro_f1": 0.902708,
                "test_accuracy": 0.9995,
                "test_macro_f1": 0.9995,
                "selection_time_s": 289.0,
                "val_ms_per_img": 0.52,
                "test_ms_per_img": 0.064,
                "selected_handcrafted": 0,
                "selected_backbone": 100,
                "selected_bovw": 0,
            }
        ]
    ).to_csv(m1_tables / "table_1_4_mrmr.csv", index=False)

    summary = load_m1_results_summary(m1_tables_dir=m1_tables, features_dir=tmp_path)
    bk = summary["best_knn"]
    assert bk["selected_on"] == "VAL"
    assert bk["feature_set"] == "backbone"
    assert bk["knn_k"] == 3
    assert bk["val_macro_f1"] == pytest.approx(0.917192)
    assert bk["test_accuracy"] == pytest.approx(0.892069)
    assert summary["tables_available"]["table_1_4_mrmr"] is True
    # Ensure cost points never mark the bogus higher-TEST mRMR row as val winner
    for cp in summary["cost_points"]:
        if cp.get("feature_set") == "mrmr_k100":
            assert cp.get("is_val_winner") is False


def test_m1_confusion_matrix_rejects_wrong_class_order(tmp_path: Path) -> None:
    """Confusion matrix loader MUST raise ValueError if breed ordering diverges from BREED_NAMES."""
    wrong_names = list(BREED_NAMES)
    wrong_names[0], wrong_names[1] = wrong_names[1], wrong_names[0]
    cm = np.eye(len(BREED_NAMES), dtype=np.int64) * 10
    cm_path = tmp_path / "cm_best_m1_test.csv"
    pd.DataFrame(cm, index=wrong_names, columns=wrong_names).to_csv(cm_path)
    with pytest.raises(ValueError, match="class ordering"):
        load_m1_confusion_matrix(cm_path)


# ---------------------------------------------------------------------------
# 2. Mask R-CNN Offline FrozenBatchNorm2d vs BatchNorm2d Compatibility (CPU)
# ---------------------------------------------------------------------------
def test_maskrcnn_offline_frozen_bn_and_ordinary_bn_checkpoint_compat(tmp_path: Path) -> None:
    """Verify strict reload, optimizer resume, eps=0.0, and FPN parity for both BN variants."""
    # A. FrozenBatchNorm2d (COCO_V1 offline architecture)
    m_fbn, sum_fbn = build_instance_model(
        pretrained=False,
        num_classes=NUM_INSTANCE_CLASSES,
        trainable_backbone_layers=3,
        use_frozen_bn=True,
        frozen_bn_eps=0.0,
    )
    assert sum_fbn.total_params == 43_922_395
    assert sum_fbn.trainable_params == 43_699_995
    fbn_modules = [m for m in m_fbn.modules() if isinstance(m, misc_nn_ops.FrozenBatchNorm2d)]
    assert len(fbn_modules) == 53
    assert {m.eps for m in fbn_modules} == {0.0}
    assert checkpoint_uses_frozen_bn(m_fbn.state_dict()) is True

    opt_fbn = torch.optim.AdamW([p for p in m_fbn.parameters() if p.requires_grad], lr=5e-5)
    assert sum(len(g["params"]) for g in opt_fbn.param_groups) == 84
    sched_fbn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_fbn, T_max=12)

    ckpt_fbn = tmp_path / "fbn_latest.pt"
    save_checkpoint(
        path=ckpt_fbn,
        model=m_fbn,
        optimizer=opt_fbn,
        scheduler=sched_fbn,
        scaler=None,
        epoch=3,
        best_metric=0.77,
        patience_counter=1,
        history=[{"epoch": 3, "val_mask_ap50_95": 0.77}],
        seed=42,
        config={"model_key": "maskrcnn_resnet50_fpn", "lr": 5e-5, "trainable_backbone_layers": 3},
        split_fingerprint="fp_fbn_test",
        trial_id="t_fbn",
        model_key="maskrcnn_resnet50_fpn",
        is_smoke=False,
    )

    m_fbn_2, _ = build_instance_model(
        pretrained=False,
        num_classes=NUM_INSTANCE_CLASSES,
        trainable_backbone_layers=3,
        use_frozen_bn=True,
        frozen_bn_eps=0.0,
    )
    opt_fbn_2 = torch.optim.AdamW([p for p in m_fbn_2.parameters() if p.requires_grad], lr=5e-5)
    sched_fbn_2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_fbn_2, T_max=12)
    restored = resume_training_state(
        ckpt_path=ckpt_fbn,
        model=m_fbn_2,
        optimizer=opt_fbn_2,
        scheduler=sched_fbn_2,
        expected_split_fingerprint="fp_fbn_test",
        expected_model_key="maskrcnn_resnet50_fpn",
        expected_trial_id="t_fbn",
        map_location="cpu",
    )
    assert restored["start_epoch"] == 4

    # Exact bit-for-bit FPN feature parity on synthetic input
    torch.manual_seed(7)
    x = torch.rand(1, 3, 128, 128)
    m_fbn.eval()
    m_fbn_2.eval()
    with torch.inference_mode():
        f1 = m_fbn.backbone(x)
        f2 = m_fbn_2.backbone(x)
    for k in f1:
        assert torch.equal(f1[k], f2[k])

    del m_fbn, m_fbn_2, opt_fbn, opt_fbn_2
    gc.collect()

    # B. Ordinary nn.BatchNorm2d (random-init offline architecture)
    m_bn, sum_bn = build_instance_model(
        pretrained=False,
        num_classes=NUM_INSTANCE_CLASSES,
        trainable_backbone_layers=3,
        use_frozen_bn=False,
    )
    assert checkpoint_uses_frozen_bn(m_bn.state_dict()) is False
    assert sum_bn.total_params == 43_975_515
    opt_bn = torch.optim.AdamW([p for p in m_bn.parameters() if p.requires_grad], lr=1e-4)
    assert sum(len(g["params"]) for g in opt_bn.param_groups) == 168
    del m_bn, opt_bn
    gc.collect()


@pytest.mark.skipif(
    not REAL_MASKRCNN_ZIP.is_file(),
    reason="Real MASKRCNN_FINAL.zip not present in Downloads.",
)
def test_maskrcnn_real_kaggle_checkpoint_cpu_compatibility() -> None:
    """Read-only CPU check on real MASKRCNN_FINAL.zip checkpoint: strict load, optimizer & FPN drift."""
    with zipfile.ZipFile(REAL_MASKRCNN_ZIP, "r") as zf:
        raw = zf.read("instance_maskrcnn_r50/checkpoints/instance/maskrcnn_r50_t00_lr5e-05/best.pt")
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    del raw

    sd = payload["model_state_dict"]
    assert checkpoint_uses_frozen_bn(sd) is True

    m_off, sum_off = build_instance_model(
        pretrained=False,
        num_classes=NUM_INSTANCE_CLASSES,
        trainable_backbone_layers=3,
        use_frozen_bn=True,
        frozen_bn_eps=0.0,
    )
    m_off.load_state_dict(sd, strict=True)
    opt_off = torch.optim.AdamW([p for p in m_off.parameters() if p.requires_grad], lr=5e-5)
    opt_off.load_state_dict(payload["optimizer_state_dict"])
    assert sum_off.total_params == 43_922_395

    # Verify non-zero numerical drift when mistakenly loaded into BatchNorm2d(eps=1e-5)
    m_bn, _ = build_instance_model(
        pretrained=False,
        num_classes=NUM_INSTANCE_CLASSES,
        trainable_backbone_layers=3,
        use_frozen_bn=False,
    )
    m_bn.load_state_dict(sd, strict=True)
    with pytest.raises(ValueError, match="parameter group"):
        opt_bn = torch.optim.AdamW([p for p in m_bn.parameters() if p.requires_grad], lr=5e-5)
        opt_bn.load_state_dict(payload["optimizer_state_dict"])

    torch.manual_seed(42)
    x = torch.rand(1, 3, 128, 128)
    m_off.eval()
    m_bn.eval()
    with torch.inference_mode():
        fpn_off = m_off.backbone(x)
        fpn_bn = m_bn.backbone(x)
    max_bn_drift = max((fpn_off[k] - fpn_bn[k]).abs().max().item() for k in fpn_off)
    assert max_bn_drift > 0.0, "Expected measurable FPN drift between FrozenBN(eps=0) and BN(eps=1e-5)"

    del m_off, m_bn, opt_off, payload, sd
    gc.collect()


# ---------------------------------------------------------------------------
# 3. Nested Kaggle + Windows Path Relocation & Notebooks 05/06 Integrity
# ---------------------------------------------------------------------------
def test_relocated_path_supports_deep_kaggle_and_windows_paths(tmp_path: Path) -> None:
    """Verify deep /kaggle/input/datasets/<user>/<slug>/<session>/ and Windows paths relocate cleanly."""
    deep_ckpt = (
        tmp_path
        / "kaggle_input"
        / "datasets"
        / "yassin"
        / "maskrcnn-trial02"
        / "instance_t02"
        / "checkpoints"
        / "instance"
        / "maskrcnn_r50_t02_lr3e-04"
        / "best.pt"
    )
    deep_ckpt.parent.mkdir(parents=True, exist_ok=True)
    deep_ckpt.write_bytes(b"stub")

    win_recorded = r"C:\nonexistent_host\local_prod_runs\instance_t02\checkpoints\instance\maskrcnn_r50_t02_lr3e-04\best.pt"
    resolved = resolve_relocated_path(win_recorded, [tmp_path / "kaggle_input" / "datasets"])
    assert resolved == deep_ckpt


def test_notebooks_05_and_06_safety_and_m1_autodiscovery() -> None:
    """Verify Notebook 05 keeps CONFIRM_FROZEN_TEST_EVAL=False default and both notebooks wire M1 discovery."""
    nb05_path = PROJECT_ROOT / "notebooks" / "m2_notebooks" / "05_final_test_and_artifacts.ipynb"
    nb06_path = PROJECT_ROOT / "notebooks" / "m2_notebooks" / "06_demo_reproduce_table.ipynb"
    nb05 = json.loads(nb05_path.read_text(encoding="utf-8"))
    nb06 = json.loads(nb06_path.read_text(encoding="utf-8"))

    src05 = "\n".join("".join(c.get("source", [])) for c in nb05["cells"] if c["cell_type"] == "code")
    src06 = "\n".join("".join(c.get("source", [])) for c in nb06["cells"] if c["cell_type"] == "code")

    assert "CONFIRM_FROZEN_TEST_EVAL = False" in src05
    assert "if not CONFIRM_FROZEN_TEST_EVAL:" in src05
    assert "discover_m1_paths" in src05
    assert "M1_FEATURES_DIR" in src05
    assert "features_dir=m1_paths[\"features_dir\"]" in src05

    assert "discover_m1_paths" in src06
    assert "M1_FEATURES_DIR" in src06
    assert "features_dir=m1_paths[\"features_dir\"]" in src06
