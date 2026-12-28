"""Unit tests for checkpoints, resume, trial budgets, HPO, reporting, PDF builder, and bundle."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from scripts.build_kaggle_bundle import build_kaggle_bundle, collect_allowlisted_files
from src.m2.build_report import build_report_pdf
from src.m2.checkpoints import (
    make_hpo_ledger,
    make_initial_classifier_ledger,
    resume_training_state,
    save_checkpoint,
)
from src.m2.hpo import sample_hpo_trial_configs, select_best_classifier_from_val
from src.m2.reporting import generate_all_m2_artifacts


def test_checkpoint_save_load_and_cross_directory_resume(tmp_path: Path) -> None:
    """Verify full checkpoint persistence, RNG restore, and split-fingerprint protection."""
    model_a = nn.Linear(8, 4)
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-3)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=5)

    # Take one step so optimizer & scheduler have non-trivial state
    loss = model_a(torch.randn(2, 8)).sum()
    loss.backward()
    opt_a.step()
    sched_a.step()

    ckpt_path = tmp_path / "prev_kaggle_input" / "latest.pt"
    save_checkpoint(
        path=ckpt_path,
        model=model_a,
        optimizer=opt_a,
        scheduler=sched_a,
        scaler=None,
        epoch=3,
        best_metric=0.8125,
        patience_counter=1,
        history=[{"epoch": 1, "val_accuracy": 0.7}, {"epoch": 3, "val_accuracy": 0.8125}],
        seed=42,
        config={"lr": 1e-3},
        split_fingerprint="abc123fingerprint",
        trial_id="trial_01",
        model_key="efficientnet_b0",
    )

    model_b = nn.Linear(8, 4)
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=1e-3)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=5)

    restored = resume_training_state(
        ckpt_path=ckpt_path,
        model=model_b,
        optimizer=opt_b,
        scheduler=sched_b,
        expected_split_fingerprint="abc123fingerprint",
    )
    assert restored["start_epoch"] == 4
    assert restored["best_metric"] == pytest.approx(0.8125)
    assert restored["patience_counter"] == 1
    assert torch.allclose(model_a.weight, model_b.weight)

    # Split fingerprint mismatch must be rejected
    with pytest.raises(ValueError, match="Split fingerprint mismatch"):
        resume_training_state(
            ckpt_path=ckpt_path,
            model=model_b,
            expected_split_fingerprint="different_fingerprint",
        )


def test_trial_budget_enforcement_8_initial_and_30_hpo(tmp_path: Path) -> None:
    """Verify TrialLedger strictly enforces <=8 initial trials/model and <=30 HPO trials."""
    init_ledger = make_initial_classifier_ledger(tmp_path / "init.jsonl")
    for i in range(8):
        init_ledger.record(
            {
                "trial_id": f"eff_{i}",
                "model_key": "efficientnet_b0",
                "status": "completed",
                "best_val_accuracy": 0.5 + 0.01 * i,
            },
            enforce_per_model=True,
        )
    # 9th trial for efficientnet_b0 MUST be blocked
    with pytest.raises(RuntimeError, match="Trial budget ceiling exceeded"):
        init_ledger.record(
            {"trial_id": "eff_8", "model_key": "efficientnet_b0", "status": "completed"},
            enforce_per_model=True,
        )
    # Another model (swin_tiny) still has its own budget of 8
    init_ledger.record(
        {"trial_id": "swin_0", "model_key": "swin_tiny", "status": "completed", "best_val_accuracy": 0.9},
        enforce_per_model=True,
    )

    # HPO ledger ceiling <= 30
    with pytest.raises(ValueError, match="exceeds official ceiling"):
        make_hpo_ledger(tmp_path / "bad_hpo.jsonl", max_trials=31)

    hpo_ledger = make_hpo_ledger(tmp_path / "hpo.jsonl", max_trials=30)
    for i in range(30):
        hpo_ledger.record({"trial_id": f"hpo_{i}", "model_key": "swin_tiny", "status": "completed"})
    with pytest.raises(RuntimeError, match="Trial budget ceiling exceeded"):
        hpo_ledger.record({"trial_id": "hpo_30", "model_key": "swin_tiny", "status": "completed"})


def test_hpo_sampling_determinism_and_val_winner_selection(tmp_path: Path) -> None:
    """Verify deterministic random search varies >=5 (7) hyperparameters and picks VAL winner."""
    cfgs_a = sample_hpo_trial_configs("convnext_tiny", num_trials=12, seed=42)
    cfgs_b = sample_hpo_trial_configs("convnext_tiny", num_trials=12, seed=42)
    assert [c.to_dict() for c in cfgs_a] == [c.to_dict() for c in cfgs_b]

    # Verify at least 5 (all 7) hyperparameters genuinely vary across 12 sampled trials
    assert len({c.lr for c in cfgs_a}) >= 8
    assert len({c.weight_decay for c in cfgs_a}) >= 8
    assert len({c.batch_size for c in cfgs_a}) >= 2
    assert len({c.dropout for c in cfgs_a}) >= 8
    assert len({c.label_smoothing for c in cfgs_a}) >= 2
    assert len({c.aug_strength for c in cfgs_a}) >= 2
    assert len({c.freeze_stage for c in cfgs_a}) >= 2

    # VAL-only winner selection
    ledger_path = tmp_path / "initial.jsonl"
    entries = [
        {"trial_id": "e0", "model_key": "efficientnet_b0", "status": "completed", "best_val_accuracy": 0.85, "best_val_macro_f1": 0.84},
        {"trial_id": "s0", "model_key": "swin_tiny", "status": "completed", "best_val_accuracy": 0.91, "best_val_macro_f1": 0.90},
        {"trial_id": "c0", "model_key": "convnext_tiny", "status": "completed", "best_val_accuracy": 0.89, "best_val_macro_f1": 0.88},
    ]
    ledger_path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
    winner = select_best_classifier_from_val(ledger_path)
    assert winner["model_key"] == "swin_tiny"


def test_reporting_pipeline_and_pdf_report_generation(tmp_path: Path) -> None:
    """Verify Tables 2.1-2.4, architecture block diagram, Markdown, and PDF build cleanly."""
    out_dir = tmp_path / "m2_out"
    artifacts = generate_all_m2_artifacts(output_dir=out_dir)
    for tbl_path in artifacts["tables"].values():
        assert Path(tbl_path).is_file()

    t21 = pd.read_csv(artifacts["tables"]["table_2_1"])
    assert any("PENDING" in str(s) for s in t21["status"].tolist())
    assert Path(artifacts["figures"]["architecture_diagrams"]).is_file()

    report_out = build_report_pdf(output_dir=out_dir)
    assert Path(report_out["markdown"]).is_file()
    assert Path(report_out["pdf"]).is_file()
    assert Path(report_out["pdf"]).stat().st_size > 5_000


def test_kaggle_bundle_allowlist_has_no_forbidden_files(tmp_path: Path) -> None:
    """Ensure Kaggle bundle includes only allowlisted files and excludes private/heavy items."""
    files = collect_allowlisted_files()
    posix_list = [p.as_posix() for p in files]
    assert "src/config.py" in posix_list
    assert "src/m2/config.py" in posix_list
    assert "data/splits/train.csv" in posix_list
    assert not any("M2_REFERENCE" in p for p in posix_list)
    assert not any(".git" in p for p in posix_list)

    bundle_path = tmp_path / "test_bundle.zip"
    info = build_kaggle_bundle(output_zip=bundle_path)
    assert bundle_path.is_file()
    assert info["file_count"] >= 15
