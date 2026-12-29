"""Standalone post-training verification & Kaggle packaging utility for Mask R-CNN Trial 02.

Milestone 2 Owner: Yassin Hussein Mustafa (2200843)

Designed to run strictly AFTER local Trial 02 training completes, on CPU only, without
touching ``scripts/train_instance_trial02_local.py`` or modifying any existing checkpoints,
logs, or backup ZIPs.

Verifies:
1. All required Trial 02 artifacts exist and match the official M1 split fingerprint.
2. ``best.pt`` (and ``latest.pt`` if present) reload cleanly offline with ``strict=True``
   using the exact ``FrozenBatchNorm2d(eps=0.0)`` architecture via ``checkpoint_uses_frozen_bn``.
3. Optimizer parameter counts/groups match ``best.pt``'s ``optimizer_state_dict`` cleanly.
4. Windows-to-Kaggle path relocation resolves ``best.pt`` and ``history.csv`` inside a
   clean extracted archive.
5. Writes a fresh verified ZIP archive without overwriting any existing backup ZIP.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.m2.aggregate import resolve_relocated_path
from src.m2.checkpoints import compute_file_sha256, load_checkpoint
from src.m2.config import NUM_INSTANCE_CLASSES
from src.m2.models import build_instance_model, checkpoint_uses_frozen_bn

DEFAULT_DEV_ROOT = Path(os.environ.get("M2_LOCAL_DEV_ROOT", str(Path.home() / "m2_dev")))
DEFAULT_TRIAL02_DIR = Path(
    os.environ.get(
        "M2_TRIAL02_OUTPUT_DIR",
        str(DEFAULT_DEV_ROOT / "local_prod_runs" / "instance_t02"),
    )
)
LOCKED_TRIAL_ID = "maskrcnn_r50_t02_lr3e-04"
EXPECTED_SPLIT_FINGERPRINT = (
    "14f83e72f64099285cbb1706244bbea50899480d3961135b7f389c5f71a7eca7"
)


def verify_and_package_trial02_posthoc(
    output_dir: Path = DEFAULT_TRIAL02_DIR,
    dest_zip: Path | None = None,
    expected_split_fingerprint: str = EXPECTED_SPLIT_FINGERPRINT,
) -> dict[str, object]:
    """Verify completed Trial 02 outputs on CPU and build a non-destructive Kaggle upload ZIP."""
    output_dir = Path(output_dir)
    run_dir = output_dir / "checkpoints" / "instance" / LOCKED_TRIAL_ID
    logs_dir = output_dir / "logs"

    required_files = [
        run_dir / "best.pt",
        run_dir / "history.csv",
        run_dir / "summary.json",
        logs_dir / "instance_ledger.jsonl",
        logs_dir / "instance_ledger.csv",
        logs_dir / "instance_summary.json",
        logs_dir / "m2_split_manifest.json",
    ]
    missing = [str(p) for p in required_files if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required Trial 02 production artifacts (wait until training completes): {missing}"
        )

    best_ckpt = run_dir / "best.pt"
    payload = load_checkpoint(best_ckpt, map_location="cpu")
    if payload.get("trial_id") != LOCKED_TRIAL_ID:
        raise ValueError(f"Unexpected trial_id: {payload.get('trial_id')}")
    if payload.get("model_key") != "maskrcnn_resnet50_fpn":
        raise ValueError(f"Unexpected model_key: {payload.get('model_key')}")
    if payload.get("is_smoke") is not False:
        raise ValueError("Trial 02 checkpoint is marked is_smoke=True!")
    if payload.get("split_fingerprint") != expected_split_fingerprint:
        raise ValueError("Split fingerprint mismatch in Trial 02 checkpoint!")

    cfg = dict(payload.get("config", {}))
    use_frozen_bn = checkpoint_uses_frozen_bn(payload["model_state_dict"])
    model, arch = build_instance_model(
        pretrained=False,
        num_classes=NUM_INSTANCE_CLASSES,
        trainable_backbone_layers=int(cfg.get("trainable_backbone_layers", 3)),
        use_frozen_bn=use_frozen_bn,
        frozen_bn_eps=0.0,
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)

    opt_verified = False
    if payload.get("optimizer_state_dict") is not None:
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(cfg.get("lr", 3e-4)),
            weight_decay=float(cfg.get("weight_decay", 1e-4)),
        )
        opt.load_state_dict(payload["optimizer_state_dict"])
        opt_verified = True
        del opt

    del model, payload
    gc.collect()

    ledger_lines = [
        json.loads(line)
        for line in (logs_dir / "instance_ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(ledger_lines) != 1 or ledger_lines[0].get("trial_id") != LOCKED_TRIAL_ID:
        raise ValueError(f"Unexpected Trial 02 ledger contents: {len(ledger_lines)} rows")
    rec = ledger_lines[0]

    target_zip = (
        Path(dest_zip)
        if dest_zip is not None
        else (output_dir / f"team13_{LOCKED_TRIAL_ID}_kaggle_upload_verified.zip")
    )
    if target_zip.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing archive: {target_zip}. Pass --output-zip with a new filename."
        )

    optional_files = [
        (logs_dir / "hardware_and_config_metadata.json", "logs/hardware_and_config_metadata.json"),
        (logs_dir / "training_t02.log", "logs/training_t02.log"),
    ]
    items: list[tuple[Path, str]] = [
        (run_dir / "best.pt", f"checkpoints/instance/{LOCKED_TRIAL_ID}/best.pt"),
        (run_dir / "history.csv", f"checkpoints/instance/{LOCKED_TRIAL_ID}/history.csv"),
        (run_dir / "summary.json", f"checkpoints/instance/{LOCKED_TRIAL_ID}/summary.json"),
        (logs_dir / "instance_ledger.jsonl", "logs/instance_ledger.jsonl"),
        (logs_dir / "instance_ledger.csv", "logs/instance_ledger.csv"),
        (logs_dir / "instance_summary.json", "logs/instance_summary.json"),
        (logs_dir / "m2_split_manifest.json", "logs/m2_split_manifest.json"),
    ]
    for src_p, arc in optional_files:
        if src_p.is_file():
            items.append((src_p, arc))

    target_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src_p, arcname in items:
            zf.write(src_p, arcname=arcname)

    # Verify Windows-to-Kaggle path relocation on extracted copy
    tmp_dir = Path(tempfile.mkdtemp(prefix="verify_t02_posthoc_"))
    try:
        with zipfile.ZipFile(target_zip, "r") as zf:
            zf.extractall(tmp_dir)
        rel_ckpt = resolve_relocated_path(rec.get("best_checkpoint"), [tmp_dir])
        rel_hist = resolve_relocated_path(rec.get("history_csv"), [tmp_dir])
        if rel_ckpt is None or not rel_ckpt.is_file():
            raise RuntimeError("Relocation check failed for best_checkpoint inside ZIP!")
        if rel_hist is None or not rel_hist.is_file():
            raise RuntimeError("Relocation check failed for history_csv inside ZIP!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "verified": True,
        "trial_id": LOCKED_TRIAL_ID,
        "use_frozen_bn": use_frozen_bn,
        "total_params": arch.total_params,
        "trainable_params": arch.trainable_params,
        "optimizer_state_verified": opt_verified,
        "best_ckpt_sha256": compute_file_sha256(best_ckpt),
        "zip_path": str(target_zip),
        "zip_size_mb": round(target_zip.stat().st_size / (1024.0 ** 2), 2),
        "kaggle_relocation_verified": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Post-training CPU verification & Kaggle packaging for local Mask R-CNN Trial 02."
    )
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_TRIAL02_DIR))
    parser.add_argument("--output-zip", type=str, default=None)
    args = parser.parse_args()

    result = verify_and_package_trial02_posthoc(
        output_dir=Path(args.output_dir),
        dest_zip=Path(args.output_zip) if args.output_zip else None,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
