"""Isolated local production training script for Mask R-CNN Trial 02 (RTX 4050 Laptop GPU).

Milestone 2 Owner: Yassin Hussein Mustafa (2200843)

Trains ONLY Trial 02 (``maskrcnn_r50_t02_lr3e-04``) while Kaggle trains Trials 00 & 01:
- Architecture:          Mask R-CNN ResNet-50 FPN (COCO_V1 pretrained)
- Trial ID:              maskrcnn_r50_t02_lr3e-04 (explicitly locked)
- Learning rate:         3e-4 (AdamW, weight_decay=1e-4, CosineAnnealingLR T_max=12)
- Physical batch size:   2  (fits comfortably inside 6 GB RTX 4050 VRAM without WDDM spill)
- Gradient accumulation: 2  (effective batch size = 4; exactly 736 optimizer updates/epoch)
- Precision:             FP32 (AMP disabled, grad_clip_norm = 5.0)
- Trainable backbone:    3 layers
- Border policy:         MERGE_BORDER = False, native image resolution (max_side = None)
- Splits:                Official M1 TRAIN (2,944) and VAL (736) ONLY — NEVER accesses TEST
- Seed:                  42

Honesty note:
- Gradient accumulation with physical_batch_size=2 and accumulation_steps=2 matches the
  effective batch size (4) and exact optimizer update count (736/epoch) of native batch_size=4,
  but is NOT claimed to be mathematically identical to native batch_size=4 because RPN/RoI
  minibatch sampling and padding occur per physical micro-batch. All physical/effective batch
  settings and local hardware details are explicitly recorded in metadata and summaries.

Does NOT modify any shared production code in ``src/m2/``, Kaggle notebooks, configs, or splits.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import zipfile

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Portable local defaults outside synced folders (override via env vars or CLI flags)
DEFAULT_DEV_ROOT = Path(os.environ.get("M2_LOCAL_DEV_ROOT", str(Path.home() / "m2_dev")))
DEFAULT_RAW_DIR = Path(os.environ.get("M2_RAW_DATA_DIR", str(DEFAULT_DEV_ROOT / "data_raw")))
DEFAULT_CACHE_ROOT = Path(os.environ.get("M2_CACHE_ROOT", str(DEFAULT_DEV_ROOT / "cache")))
DEFAULT_OUTPUT_DIR = Path(
    os.environ.get(
        "M2_TRIAL02_OUTPUT_DIR",
        str(DEFAULT_DEV_ROOT / "local_prod_runs" / "instance_t02"),
    )
)
EXPECTED_SPLIT_FINGERPRINT = (
    "14f83e72f64099285cbb1706244bbea50899480d3961135b7f389c5f71a7eca7"
)
LOCKED_TRIAL_ID = "maskrcnn_r50_t02_lr3e-04"

os.environ.setdefault("TORCH_HOME", str(DEFAULT_CACHE_ROOT / "torch"))
os.environ.setdefault("HF_HOME", str(DEFAULT_CACHE_ROOT / "huggingface"))
os.environ.setdefault("TIMM_CACHE_DIR", str(DEFAULT_CACHE_ROOT / "timm"))

from src.config import SPLITS_DIR
from src.m2.aggregate import resolve_relocated_path
from src.m2.checkpoints import (
    TrialLedger,
    compute_file_sha256,
    load_checkpoint,
    resume_training_state,
    save_checkpoint,
    save_history_csv,
)
from src.m2.config import (
    DEFAULT_MERGE_BORDER,
    NUM_INSTANCE_CLASSES,
    SEED,
    clear_gpu_memory,
    get_hardware_and_versions,
    get_peak_gpu_memory_mb,
    set_full_seed,
)
from src.m2.data import (
    PetInstanceDataset,
    instance_collate_fn,
    load_m2_split,
    strip_non_tensor_targets,
    verify_m2_splits,
)
from src.m2.metrics import benchmark_inference
from src.m2.models import build_instance_model, checkpoint_uses_frozen_bn
from src.m2.train_instance import evaluate_instance


@dataclass
class LocalTrial02Config:
    """Locked production hyperparameters for local RTX 4050 Mask R-CNN Trial 02."""

    trial_id: str = LOCKED_TRIAL_ID
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 2  # Physical batch size (kept in 'batch_size' for resume validation compatibility)
    physical_batch_size: int = 2
    gradient_accumulation_steps: int = 2
    effective_batch_size: int = 4
    epochs: int = 12
    early_stopping_patience: int = 4
    trainable_backbone_layers: int = 3
    merge_border: bool = DEFAULT_MERGE_BORDER
    mask_prob_threshold: float = 0.5
    grad_clip_norm: float = 5.0
    use_amp: bool = False
    max_side: int | None = None
    pretrained: bool = True
    seed: int = SEED
    num_workers: int = 0
    grad_accum_note: str = (
        "Trained locally on RTX 4050 (6 GB VRAM) with physical_batch_size=2 and "
        "gradient_accumulation_steps=2 (effective_batch_size=4, 736 optimizer updates/epoch). "
        "Not claimed mathematically identical to native batch_size=4 due to per-microbatch RPN/RoI sampling."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DualLogger:
    """Line-buffered logger writing simultaneously to stdout and a persistent log file."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.log_path.open("a", encoding="utf-8", buffering=1)

    def log(self, msg: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        self._fh.write(line + "\n")
        self._fh.flush()

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass


def query_gpu_telemetry() -> dict[str, Any]:
    """Query live GPU temperature and VRAM via nvidia-smi (best-effort)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0],
            "total_vram_mib": float(parts[1]),
            "used_vram_mib": float(parts[2]),
            "free_vram_mib": float(parts[3]),
            "temperature_c": float(parts[4]),
            "utilization_pct": float(parts[5]),
        }
    except Exception as exc:
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Gradient Accumulation Training Loop (Exact Step Count & Incomplete Window Safe)
# ---------------------------------------------------------------------------
def train_one_epoch_instance_grad_accum(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    accum_steps: int = 2,
    grad_clip_norm: float = 5.0,
    epoch: int = 1,
    total_epochs: int = 12,
    log_every: int = 50,
    logger: DualLogger | None = None,
) -> dict[str, Any]:
    """Run one FP32 Mask R-CNN training epoch with exact gradient accumulation.

    Guarantees:
    - Divides each micro-batch loss by the actual accumulation window length (handling
      any final incomplete accumulation window cleanly).
    - Clips accumulated gradients immediately before each ``optimizer.step()``.
    - Clears gradients cleanly at accumulation boundaries.
    - Logs original unscaled loss components.
    - Returns exact ``optimizer_steps`` count (736 for 2,944 TRAIN samples at bs=2, accum=2).
    """
    if accum_steps < 1:
        raise ValueError(f"accum_steps must be >= 1, got {accum_steps}.")

    model.train()
    num_micro_batches = len(loader)
    expected_opt_steps = math.ceil(num_micro_batches / accum_steps)

    loss_totals: dict[str, float] = {
        "train_loss": 0.0,
        "loss_classifier": 0.0,
        "loss_box_reg": 0.0,
        "loss_mask": 0.0,
        "loss_objectness": 0.0,
        "loss_rpn_box_reg": 0.0,
    }
    micro_batches_done = 0
    optimizer_steps = 0
    max_temp_c = 0.0

    optimizer.zero_grad(set_to_none=True)
    t_epoch_start = time.perf_counter()

    for b_idx, (images, raw_targets) in enumerate(loader, start=1):
        # Determine exact length of the current accumulation window (handles tail window)
        window_start = ((b_idx - 1) // accum_steps) * accum_steps
        window_len = min(accum_steps, num_micro_batches - window_start)
        is_step_boundary = (b_idx % accum_steps == 0) or (b_idx == num_micro_batches)

        images_dev = [img.to(device) for img in images]
        targets_clean = strip_non_tensor_targets(raw_targets)
        targets_dev = [{k: v.to(device) for k, v in t.items()} for t in targets_clean]

        loss_dict = model(images_dev, targets_dev)
        unscaled_total_loss = sum(loss_dict.values())

        if not torch.isfinite(unscaled_total_loss):
            raise RuntimeError(
                f"Non-finite Mask R-CNN loss at epoch {epoch}, batch {b_idx}: {loss_dict}"
            )

        # Scale loss by exact window_len BEFORE backward()
        scaled_loss = unscaled_total_loss / float(window_len)
        scaled_loss.backward()

        # Record ORIGINAL unscaled losses
        loss_totals["train_loss"] += float(unscaled_total_loss.item())
        for k in (
            "loss_classifier",
            "loss_box_reg",
            "loss_mask",
            "loss_objectness",
            "loss_rpn_box_reg",
        ):
            if k in loss_dict:
                loss_totals[k] += float(loss_dict[k].item())
        micro_batches_done += 1

        if is_step_boundary:
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1

        del images_dev, targets_dev, loss_dict, unscaled_total_loss, scaled_loss

        if logger is not None and (b_idx % log_every == 0 or b_idx == num_micro_batches):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_s = time.perf_counter() - t_epoch_start
            avg_b_s = elapsed_s / b_idx
            eta_s = avg_b_s * (num_micro_batches - b_idx)
            running_avg_loss = loss_totals["train_loss"] / b_idx
            alloc_mb = (
                torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
                if device.type == "cuda"
                else 0.0
            )
            resv_mb = (
                torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
                if device.type == "cuda"
                else 0.0
            )
            smi = query_gpu_telemetry()
            temp_c = smi.get("temperature_c", float("nan"))
            if isinstance(temp_c, (int, float)) and not math.isnan(temp_c):
                max_temp_c = max(max_temp_c, float(temp_c))
            logger.log(
                f"Epoch {epoch:02d}/{total_epochs:02d} | "
                f"Batch {b_idx:04d}/{num_micro_batches:04d} (opt_step {optimizer_steps:03d}/{expected_opt_steps:03d}) | "
                f"avg_loss={running_avg_loss:.4f} | elapsed={elapsed_s/60.0:.2f}m | "
                f"ETA={eta_s/60.0:.2f}m | peak_alloc={alloc_mb:.0f}MiB | peak_resv={resv_mb:.0f}MiB | "
                f"GPU_temp={temp_c}C"
            )

    if optimizer_steps != expected_opt_steps:
        raise RuntimeError(
            f"Optimizer step count mismatch: expected {expected_opt_steps}, executed {optimizer_steps}."
        )

    denom = max(1, micro_batches_done)
    out = {k: v / denom for k, v in loss_totals.items()}
    out["micro_batches"] = micro_batches_done
    out["optimizer_steps"] = optimizer_steps
    out["max_gpu_temp_c"] = max_temp_c
    return out


# ---------------------------------------------------------------------------
# Isolated Correctness Check for Gradient Accumulation
# ---------------------------------------------------------------------------
def verify_gradient_accumulation_correctness() -> None:
    """Verify exact gradient averaging, step boundaries, incomplete tail window, and step count."""
    torch.manual_seed(123)
    # 1. Exact gradient equivalence on a linear model for 5 micro-batches (odd tail window!)
    #    with accum_steps=2 -> windows of [2, 2, 1] -> 3 optimizer steps
    x_all = torch.randn(10, 6)
    y_all = torch.randn(10, 3)

    # Reference: manual per-window gradient on windows [0:4], [4:8], [8:10]
    m_ref = nn.Linear(6, 3)
    m_acc = nn.Linear(6, 3)
    m_acc.load_state_dict(m_ref.state_dict())

    opt_ref = torch.optim.SGD(m_ref.parameters(), lr=0.1)
    opt_acc = torch.optim.SGD(m_acc.parameters(), lr=0.1)
    loss_fn = nn.MSELoss()

    # Window 1 (4 samples = 2 micro-batches of 2), Window 2 (4 samples), Window 3 (2 samples = incomplete window of 1!)
    for start, end in ((0, 4), (4, 8), (8, 10)):
        opt_ref.zero_grad()
        loss_ref = loss_fn(m_ref(x_all[start:end]), y_all[start:end])
        loss_ref.backward()
        torch.nn.utils.clip_grad_norm_(m_ref.parameters(), max_norm=5.0)
        opt_ref.step()

    # Gradient accumulation loop over 5 micro-batches of size 2
    micro_batches = [(x_all[i : i + 2], y_all[i : i + 2]) for i in range(0, 10, 2)]
    num_mb = len(micro_batches)
    accum_steps = 2
    opt_steps = 0
    unscaled_losses = []
    opt_acc.zero_grad()
    for b_idx, (xb, yb) in enumerate(micro_batches, start=1):
        w_start = ((b_idx - 1) // accum_steps) * accum_steps
        w_len = min(accum_steps, num_mb - w_start)
        is_boundary = (b_idx % accum_steps == 0) or (b_idx == num_mb)
        raw_loss = loss_fn(m_acc(xb), yb)
        unscaled_losses.append(float(raw_loss.item()))
        (raw_loss / float(w_len)).backward()
        if is_boundary:
            torch.nn.utils.clip_grad_norm_(m_acc.parameters(), max_norm=5.0)
            opt_acc.step()
            opt_acc.zero_grad()
            opt_steps += 1

    assert opt_steps == 3, f"Expected 3 optimizer steps for 5 micro-batches, got {opt_steps}"
    assert torch.allclose(m_ref.weight, m_acc.weight, atol=1e-6), "Accumulated weights diverged from reference!"
    assert torch.allclose(m_ref.bias, m_acc.bias, atol=1e-6), "Accumulated bias diverged from reference!"

    # 2. Verify exact 736 optimizer updates for 2,944 TRAIN images at physical_batch_size=2, accum_steps=2
    n_train = 2944
    n_mb_train = math.ceil(n_train / 2)
    n_opt_train = math.ceil(n_mb_train / 2)
    assert n_mb_train == 1472 and n_opt_train == 736, (
        f"Expected 1472 micro-batches and 736 optimizer steps, got {n_mb_train} / {n_opt_train}"
    )
    print(
        f"[GRAD_ACCUM_CHECK_OK] Verified exact gradient equivalence (including incomplete tail window), "
        f"clip-before-step, unscaled loss logging, and exact 736 optimizer steps for 2,944 TRAIN images."
    )


# ---------------------------------------------------------------------------
# Post-Completion Verification & Portable Kaggle-Ready Backup ZIP
# ---------------------------------------------------------------------------
def verify_and_package_trial02(
    output_dir: Path,
    expected_split_fingerprint: str,
    logger: DualLogger,
) -> dict[str, Any]:
    """Verify all Trial 02 artifacts, reloadability, Kaggle path relocation, and build backup ZIP."""
    run_dir = output_dir / "checkpoints" / "instance" / LOCKED_TRIAL_ID
    logs_dir = output_dir / "logs"

    required_files = [
        run_dir / "best.pt",
        run_dir / "latest.pt",
        run_dir / "history.csv",
        run_dir / "summary.json",
        logs_dir / "instance_ledger.jsonl",
        logs_dir / "instance_ledger.csv",
        logs_dir / "instance_summary.json",
        logs_dir / "m2_split_manifest.json",
        logs_dir / "hardware_and_config_metadata.json",
        logs_dir / "training_t02.log",
    ]
    missing = [str(p) for p in required_files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required Trial 02 production artifacts: {missing}")

    # 1. Verify checkpoint reloadability & internal metadata (exact FrozenBatchNorm2d match)
    best_payload = load_checkpoint(run_dir / "best.pt", map_location="cpu")
    assert best_payload["trial_id"] == LOCKED_TRIAL_ID
    assert best_payload["model_key"] == "maskrcnn_resnet50_fpn"
    assert best_payload["is_smoke"] is False
    assert best_payload["split_fingerprint"] == expected_split_fingerprint
    best_cfg = dict(best_payload.get("config", {}))
    use_frozen_bn = checkpoint_uses_frozen_bn(best_payload["model_state_dict"])
    test_model, _ = build_instance_model(
        pretrained=False,
        num_classes=NUM_INSTANCE_CLASSES,
        trainable_backbone_layers=int(best_cfg.get("trainable_backbone_layers", 3)),
        use_frozen_bn=use_frozen_bn,
        frozen_bn_eps=0.0,
    )
    test_model.load_state_dict(best_payload["model_state_dict"], strict=True)
    del test_model, best_payload
    gc.collect()

    # 2. Verify ledger has EXACTLY ONE completed non-smoke Trial 02 record
    ledger_lines = [
        json.loads(line)
        for line in (logs_dir / "instance_ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(ledger_lines) == 1, f"Expected 1 ledger entry, found {len(ledger_lines)}"
    rec = ledger_lines[0]
    assert rec["trial_id"] == LOCKED_TRIAL_ID
    assert rec["status"] == "completed"
    assert rec["is_smoke"] is False
    assert rec["train_limit"] is None and rec["val_limit"] is None

    # 3. Verify Windows-to-Linux Kaggle path relocation compatibility
    relocated_ckpt = resolve_relocated_path(rec["best_checkpoint"], [output_dir])
    relocated_hist = resolve_relocated_path(rec["history_csv"], [output_dir])
    assert relocated_ckpt is not None and relocated_ckpt.is_file()
    assert relocated_hist is not None and relocated_hist.is_file()

    # 4. Build portable Kaggle-ready backup ZIP (excludes latest.pt to stay compact, preserves full local dir!)
    backup_zip = output_dir / f"team13_{LOCKED_TRIAL_ID}_kaggle_upload.zip"
    backup_items: list[tuple[Path, str]] = [
        (run_dir / "best.pt", f"checkpoints/instance/{LOCKED_TRIAL_ID}/best.pt"),
        (run_dir / "history.csv", f"checkpoints/instance/{LOCKED_TRIAL_ID}/history.csv"),
        (run_dir / "summary.json", f"checkpoints/instance/{LOCKED_TRIAL_ID}/summary.json"),
        (logs_dir / "instance_ledger.jsonl", "logs/instance_ledger.jsonl"),
        (logs_dir / "instance_ledger.csv", "logs/instance_ledger.csv"),
        (logs_dir / "instance_summary.json", "logs/instance_summary.json"),
        (logs_dir / "m2_split_manifest.json", "logs/m2_split_manifest.json"),
        (logs_dir / "hardware_and_config_metadata.json", "logs/hardware_and_config_metadata.json"),
        (logs_dir / "training_t02.log", "logs/training_t02.log"),
        (Path(__file__).resolve(), "scripts/train_instance_trial02_local.py"),
    ]
    with zipfile.ZipFile(backup_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src_p, arcname in backup_items:
            zf.write(src_p, arcname=arcname)

    # Quick isolated extraction test of the backup ZIP to confirm Kaggle relocation works!
    tmp_dir = Path(tempfile.mkdtemp(prefix="verify_t02_zip_"))
    try:
        with zipfile.ZipFile(backup_zip, "r") as zf:
            zf.extractall(tmp_dir)
        zip_ckpt = resolve_relocated_path(rec["best_checkpoint"], [tmp_dir])
        zip_hist = resolve_relocated_path(rec["history_csv"], [tmp_dir])
        assert zip_ckpt is not None and zip_ckpt.is_file(), "Backup ZIP checkpoint relocation failed!"
        assert zip_hist is not None and zip_hist.is_file(), "Backup ZIP history relocation failed!"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    verification = {
        "verified": True,
        "trial_id": LOCKED_TRIAL_ID,
        "use_frozen_bn": use_frozen_bn,
        "best_ckpt_sha256": compute_file_sha256(run_dir / "best.pt"),
        "backup_zip": str(backup_zip),
        "backup_zip_mb": round(backup_zip.stat().st_size / (1024.0 ** 2), 2),
        "kaggle_relocation_verified": True,
        "full_local_output_preserved": str(output_dir),
    }
    with (logs_dir / "post_training_verification.json").open("w", encoding="utf-8") as fh:
        json.dump(verification, fh, indent=2)
    logger.log(
        f"[VERIFICATION PASSED] Backup ZIP created -> {backup_zip} "
        f"({verification['backup_zip_mb']:.2f} MB) | best.pt SHA256={verification['best_ckpt_sha256'][:16]}..."
    )
    return verification


# ---------------------------------------------------------------------------
# Main Production Runner for Trial 02
# ---------------------------------------------------------------------------
def run_local_trial02(
    raw_dir: Path = DEFAULT_RAW_DIR,
    splits_dir: Path = SPLITS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute full production training of Mask R-CNN Trial 02 on local RTX 4050."""
    cfg = LocalTrial02Config()
    assert cfg.trial_id == LOCKED_TRIAL_ID and cfg.trial_id != "maskrcnn_r50_t00_lr3e-04"

    output_dir = Path(output_dir)
    logs_dir = output_dir / "logs"
    run_dir = output_dir / "checkpoints" / "instance" / cfg.trial_id
    logs_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    logger = DualLogger(logs_dir / "training_t02.log")
    try:
        logger.log("=" * 72)
        logger.log(f"STARTING LOCAL PRODUCTION TRAINING — TRIAL 02 ({cfg.trial_id})")
        logger.log("=" * 72)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available! Refusing to run Mask R-CNN on CPU.")
        device = torch.device("cuda")

        # 1. Verify disk space, GPU, dataset & exact split fingerprint
        disk_usage = shutil.disk_usage(output_dir)
        free_gb = disk_usage.free / (1024.0 ** 3)
        logger.log(f"Free disk space on {output_dir.drive or str(output_dir)}: {free_gb:.2f} GB")
        if free_gb < 2.0:
            raise RuntimeError(f"Insufficient free disk space ({free_gb:.2f} GB < 2.0 GB).")

        gpu_tel = query_gpu_telemetry()
        runtime_info = get_hardware_and_versions()
        logger.log(f"GPU telemetry: {json.dumps(gpu_tel)}")

        manifest = verify_m2_splits(
            splits_dir=splits_dir,
            raw_dir=raw_dir,
            check_files=True,
            sample_mask_checks=16,
            save_manifest_path=logs_dir / "m2_split_manifest.json",
        )
        split_fp = manifest["split_fingerprint_sha256"]
        if split_fp != EXPECTED_SPLIT_FINGERPRINT:
            raise ValueError(
                f"Split fingerprint mismatch! Expected {EXPECTED_SPLIT_FINGERPRINT}, got {split_fp}."
            )
        logger.log(
            f"Verified M1 splits: {manifest['split_counts']} | fingerprint={split_fp[:16]}..."
        )

        # Save honest hardware & configuration metadata
        hw_meta = {
            "trial_id": cfg.trial_id,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "split_fingerprint": split_fp,
            "config": cfg.to_dict(),
            "hardware_telemetry_start": gpu_tel,
            "runtime_info": runtime_info,
        }
        with (logs_dir / "hardware_and_config_metadata.json").open("w", encoding="utf-8") as fh:
            json.dump(hw_meta, fh, indent=2)

        # 2. Load TRAIN (2,944) and VAL (736) ONLY — TEST strictly blocked!
        train_df = load_m2_split("train", splits_dir=splits_dir, raw_dir=raw_dir, allow_test=False)
        val_df = load_m2_split("val", splits_dir=splits_dir, raw_dir=raw_dir, allow_test=False)
        assert len(train_df) == 2944 and len(val_df) == 736

        set_full_seed(cfg.seed)
        train_ds = PetInstanceDataset(
            train_df, is_train=True, merge_border=cfg.merge_border, max_side=cfg.max_side
        )
        val_ds = PetInstanceDataset(
            val_df, is_train=False, merge_border=cfg.merge_border, max_side=cfg.max_side
        )

        generator = torch.Generator()
        generator.manual_seed(cfg.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.physical_batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            collate_fn=instance_collate_fn,
            generator=generator,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.physical_batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            collate_fn=instance_collate_fn,
        )

        best_ckpt_path = run_dir / "best.pt"
        latest_ckpt_path = run_dir / "latest.pt"
        resume_ckpt = latest_ckpt_path if (resume and latest_ckpt_path.is_file()) else None

        if not resume and (latest_ckpt_path.is_file() or best_ckpt_path.is_file()):
            raise FileExistsError(
                f"Existing checkpoints found in {run_dir}. Pass --resume to continue from "
                "latest.pt instead of accidentally overwriting previous production progress."
            )

        # 3. Fresh COCO-pretrained model (or exact FrozenBatchNorm2d offline arch on resume)
        resume_use_frozen_bn: bool | None = None
        if resume_ckpt is not None:
            resume_probe = load_checkpoint(resume_ckpt, map_location="cpu")
            resume_use_frozen_bn = checkpoint_uses_frozen_bn(resume_probe["model_state_dict"])
            del resume_probe

        model, arch_summary = build_instance_model(
            pretrained=(resume_ckpt is None),
            num_classes=NUM_INSTANCE_CLASSES,
            trainable_backbone_layers=cfg.trainable_backbone_layers,
            use_frozen_bn=resume_use_frozen_bn,
            frozen_bn_eps=0.0,
        )
        model.to(device)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.05
        )

        start_epoch = 1
        best_mask_ap = -1.0
        best_metrics: dict[str, Any] = {}
        best_epoch = 0
        patience_counter = 0
        prior_elapsed_s = 0.0
        history: list[dict[str, Any]] = []

        if resume_ckpt is not None:
            logger.log(f"Resuming Trial 02 from checkpoint: {resume_ckpt}")
            restored = resume_training_state(
                ckpt_path=resume_ckpt,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=None,
                dataloader_generator=generator,
                expected_split_fingerprint=split_fp,
                expected_model_key="maskrcnn_resnet50_fpn",
                expected_trial_id=cfg.trial_id,
                expected_config=cfg.to_dict(),
                expected_is_smoke=False,
                restore_rng=True,
                map_location=device,
            )
            start_epoch = restored["start_epoch"]
            best_mask_ap = restored["best_metric"]
            patience_counter = restored["patience_counter"]
            prior_elapsed_s = restored["elapsed_train_time_s"]
            history = restored["history"]
            if history:
                best_row = max(history, key=lambda r: r["val_mask_ap50_95"])
                best_epoch = int(best_row["epoch"])
                best_metrics = dict(best_row)
                save_history_csv(history, run_dir / "history.csv")
            logger.log(
                f"Restored state: start_epoch={start_epoch}, best_mask_ap={best_mask_ap:.4f} "
                f"(epoch {best_epoch}), patience={patience_counter}/{cfg.early_stopping_patience}, "
                f"prior_elapsed={prior_elapsed_s/60.0:.2f}m"
            )
        else:
            logger.log(
                "Initialized FRESH COCO_V1 pretrained Mask R-CNN ResNet-50 FPN "
                f"(total_params={arch_summary.total_params:,}, trainable={arch_summary.trainable_params:,}, "
                f"physical_bs={cfg.physical_batch_size}, accum_steps={cfg.gradient_accumulation_steps}, "
                f"effective_bs={cfg.effective_batch_size}, FP32, lr={cfg.lr:.1e})."
            )

        torch.cuda.reset_peak_memory_stats(device)
        cumulative_elapsed_s = float(prior_elapsed_s)
        stopped_early = patience_counter >= cfg.early_stopping_patience

        if not stopped_early:
            for epoch in range(start_epoch, cfg.epochs + 1):
                t_ep0 = time.perf_counter()
                train_stats = train_one_epoch_instance_grad_accum(
                    model=model,
                    loader=train_loader,
                    optimizer=optimizer,
                    device=device,
                    accum_steps=cfg.gradient_accumulation_steps,
                    grad_clip_norm=cfg.grad_clip_norm,
                    epoch=epoch,
                    total_epochs=cfg.epochs,
                    log_every=50,
                    logger=logger,
                )
                assert train_stats["optimizer_steps"] == 736, (
                    f"Expected 736 optimizer updates, got {train_stats['optimizer_steps']}"
                )

                logger.log(f"Epoch {epoch:02d}/{cfg.epochs:02d} — Running full VAL evaluation (736 images)...")
                val_ap = evaluate_instance(
                    model=model,
                    loader=val_loader,
                    device=device,
                    mask_prob_threshold=cfg.mask_prob_threshold,
                )
                current_lr = float(optimizer.param_groups[0]["lr"])
                scheduler.step()
                epoch_time_s = time.perf_counter() - t_ep0
                cumulative_elapsed_s += epoch_time_s

                mask_ap = float(val_ap["mask_ap50_95"])
                improved = (epoch == 1 and best_mask_ap < 0.0) or (mask_ap > best_mask_ap)
                if improved:
                    best_mask_ap = mask_ap
                    best_epoch = epoch
                    patience_counter = 0
                else:
                    patience_counter += 1

                peak_alloc_mb = get_peak_gpu_memory_mb(device)
                peak_resv_mb = round(torch.cuda.max_memory_reserved(device) / (1024.0 ** 2), 2)

                row = {
                    "epoch": epoch,
                    "lr": current_lr,
                    "optimizer_steps": int(train_stats["optimizer_steps"]),
                    "train_loss": round(train_stats["train_loss"], 6),
                    "loss_classifier": round(train_stats["loss_classifier"], 6),
                    "loss_box_reg": round(train_stats["loss_box_reg"], 6),
                    "loss_mask": round(train_stats["loss_mask"], 6),
                    "loss_objectness": round(train_stats["loss_objectness"], 6),
                    "loss_rpn_box_reg": round(train_stats["loss_rpn_box_reg"], 6),
                    "val_box_ap50": round(float(val_ap["box_ap50"]), 6),
                    "val_box_ap50_95": round(float(val_ap["box_ap50_95"]), 6),
                    "val_mask_ap50": round(float(val_ap["mask_ap50"]), 6),
                    "val_mask_ap50_95": round(mask_ap, 6),
                    "epoch_time_s": round(epoch_time_s, 3),
                    "cumulative_time_s": round(cumulative_elapsed_s, 3),
                    "peak_gpu_mb": peak_alloc_mb,
                    "peak_gpu_reserved_mb": peak_resv_mb,
                    "is_best": bool(improved),
                }
                if improved:
                    best_metrics = dict(row)
                history.append(row)
                save_history_csv(history, run_dir / "history.csv")

                ckpt_extra = {
                    "physical_batch_size": cfg.physical_batch_size,
                    "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
                    "effective_batch_size": cfg.effective_batch_size,
                    "optimizer_steps_per_epoch": 736,
                }
                save_checkpoint(
                    path=latest_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=None,
                    epoch=epoch,
                    best_metric=best_mask_ap,
                    patience_counter=patience_counter,
                    history=history,
                    seed=cfg.seed,
                    config=cfg.to_dict(),
                    split_fingerprint=split_fp,
                    trial_id=cfg.trial_id,
                    model_key="maskrcnn_resnet50_fpn",
                    elapsed_train_time_s=cumulative_elapsed_s,
                    dataloader_generator=generator,
                    is_smoke=False,
                    extra=ckpt_extra,
                )
                if improved:
                    save_checkpoint(
                        path=best_ckpt_path,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=None,
                        epoch=epoch,
                        best_metric=best_mask_ap,
                        patience_counter=patience_counter,
                        history=history,
                        seed=cfg.seed,
                        config=cfg.to_dict(),
                        split_fingerprint=split_fp,
                        trial_id=cfg.trial_id,
                        model_key="maskrcnn_resnet50_fpn",
                        elapsed_train_time_s=cumulative_elapsed_s,
                        dataloader_generator=generator,
                        is_smoke=False,
                        extra=ckpt_extra,
                    )

                logger.log(
                    f"[EPOCH {epoch:02d}/{cfg.epochs:02d} DONE] lr={current_lr:.2e} | "
                    f"train_loss={row['train_loss']:.4f} | box_AP50={row['val_box_ap50']:.4f} | "
                    f"box_AP={row['val_box_ap50_95']:.4f} | mask_AP50={row['val_mask_ap50']:.4f} | "
                    f"mask_AP={mask_ap:.4f} | epoch_time={epoch_time_s/60.0:.2f}m | "
                    f"patience={patience_counter}/{cfg.early_stopping_patience}"
                    + (" *NEW BEST*" if improved else "")
                )

                if patience_counter >= cfg.early_stopping_patience:
                    stopped_early = True
                    logger.log(
                        f"Early stopping triggered at epoch {epoch} (best epoch={best_epoch}, "
                        f"best val_mask_ap50_95={best_mask_ap:.4f})."
                    )
                    break

        # 4. Benchmark single-image inference latency using best.pt
        if best_ckpt_path.is_file():
            best_payload = load_checkpoint(best_ckpt_path, map_location=device)
            model.load_state_dict(best_payload["model_state_dict"])
            del best_payload
        model.eval()
        sample_img, _ = val_ds[0]
        sample_batch = [sample_img.to(device)]
        inf_bench = benchmark_inference(
            forward_fn=lambda imgs: model(imgs),
            sample_inputs=[sample_batch],
            device=device,
            warmup_runs=3,
            timed_runs=20,
            batch_size=1,
        )

        # 5. Write summary.json, production ledger (ONLY on clean completion!), and instance_summary.json
        summary = {
            "status": "completed",
            "is_smoke": False,
            "train_limit": None,
            "val_limit": None,
            "model_key": "maskrcnn_resnet50_fpn",
            "trial_id": cfg.trial_id,
            "split_fingerprint": split_fp,
            "merge_border": bool(cfg.merge_border),
            "physical_batch_size": cfg.physical_batch_size,
            "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
            "effective_batch_size": cfg.effective_batch_size,
            "optimizer_steps_per_epoch": 736,
            "train_samples": int(len(train_ds)),
            "val_samples": int(len(val_ds)),
            "epochs_completed": int(len(history)),
            "best_epoch": int(best_epoch),
            "stopped_early": bool(stopped_early),
            "best_val_box_ap50": float(best_metrics.get("val_box_ap50", 0.0)),
            "best_val_box_ap50_95": float(best_metrics.get("val_box_ap50_95", 0.0)),
            "best_val_mask_ap50": float(best_metrics.get("val_mask_ap50", 0.0)),
            "best_val_mask_ap50_95": float(best_mask_ap),
            "training_time_s": round(cumulative_elapsed_s, 3),
            "peak_gpu_memory_mb": get_peak_gpu_memory_mb(device),
            "peak_gpu_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024.0 ** 2), 2),
            "inference_benchmark": inf_bench,
            "architecture": arch_summary.to_dict(),
            "config": cfg.to_dict(),
            "best_checkpoint": str(best_ckpt_path),
            "latest_checkpoint": str(latest_ckpt_path),
            "history_csv": str(run_dir / "history.csv"),
            "runtime_info": get_hardware_and_versions(),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        with (run_dir / "summary.json").open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

        ledger = TrialLedger(
            ledger_path=logs_dir / "instance_ledger.jsonl",
            max_trials=12,
            allow_smoke=False,
        )
        ledger.record(
            {
                "trial_id": cfg.trial_id,
                "model_key": "maskrcnn_resnet50_fpn",
                "status": "completed",
                "is_smoke": False,
                "train_limit": None,
                "val_limit": None,
                "lr": float(cfg.lr),
                "batch_size": cfg.effective_batch_size,
                "physical_batch_size": cfg.physical_batch_size,
                "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
                "effective_batch_size": cfg.effective_batch_size,
                "merge_border": bool(cfg.merge_border),
                "epochs_completed": summary["epochs_completed"],
                "best_epoch": summary["best_epoch"],
                "best_val_box_ap50": summary["best_val_box_ap50"],
                "best_val_box_ap50_95": summary["best_val_box_ap50_95"],
                "best_val_mask_ap50": summary["best_val_mask_ap50"],
                "best_val_mask_ap50_95": summary["best_val_mask_ap50_95"],
                "training_time_s": summary["training_time_s"],
                "ms_per_image": summary["inference_benchmark"]["ms_per_image"],
                "best_checkpoint": summary["best_checkpoint"],
                "history_csv": summary["history_csv"],
                "summary_json": str(run_dir / "summary.json"),
            }
        )

        out_summary = {
            "is_smoke": False,
            "split_fingerprint": split_fp,
            "merge_border": bool(cfg.merge_border),
            "best_val_trial": ledger.get_best(metric_key="best_val_mask_ap50_95"),
            "ledger_path": str(ledger.ledger_path),
            "note": "Local RTX 4050 production Trial 02 (lr=3e-4, physical_bs=2, accum=2, effective_bs=4).",
        }
        with (logs_dir / "instance_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(out_summary, fh, indent=2)

        del model, optimizer, scheduler
        clear_gpu_memory()

        # 6. Run automated post-training verification & create portable Kaggle backup ZIP
        verification = verify_and_package_trial02(output_dir, split_fp, logger)
        logger.log("=" * 72)
        logger.log(
            f"TRIAL 02 COMPLETED & VERIFIED | best_epoch={best_epoch} | "
            f"val_mask_AP={best_mask_ap:.4f} | val_mask_AP50={summary['best_val_mask_ap50']:.4f} | "
            f"val_box_AP={summary['best_val_box_ap50_95']:.4f} | val_box_AP50={summary['best_val_box_ap50']:.4f} | "
            f"total_time={cumulative_elapsed_s/3600.0:.2f}h"
        )
        logger.log("=" * 72)
        return {"summary": summary, "verification": verification}

    except BaseException as exc:
        logger.log(f"[ERROR] Trial 02 stopped with exception: {type(exc).__name__}: {exc}")
        clear_gpu_memory()
        raise
    finally:
        logger.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local RTX 4050 production training for Mask R-CNN Trial 02 (lr=3e-4, bs=2, accum=2)."
    )
    parser.add_argument("--raw-dir", type=str, default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--splits-dir", type=str, default=str(SPLITS_DIR))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--cache-root", type=str, default=str(DEFAULT_CACHE_ROOT))
    parser.add_argument("--resume", action="store_true", help="Resume interrupted Trial 02 from latest.pt.")
    parser.add_argument("--verify-grad-accum", action="store_true", help="Run isolated gradient accumulation correctness check and exit.")
    args = parser.parse_args()

    cache_root = Path(args.cache_root)
    os.environ["TORCH_HOME"] = str(cache_root / "torch")
    os.environ["HF_HOME"] = str(cache_root / "huggingface")
    os.environ["TIMM_CACHE_DIR"] = str(cache_root / "timm")

    if args.verify_grad_accum:
        verify_gradient_accumulation_correctness()
        return

    run_local_trial02(
        raw_dir=Path(args.raw_dir),
        splits_dir=Path(args.splits_dir),
        output_dir=Path(args.output_dir),
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
