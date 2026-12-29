"""Checkpoint management, cross-session Kaggle resumption, and smoke-isolated trial ledgers.

Milestone 2 Owner: Mahmoud Ahmed Elgazzar (2200928)
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Sequence

import torch
import torch.nn as nn

from src.m2.config import (
    MAX_HPO_TRIALS,
    MAX_INITIAL_CLASSIFIER_TRIALS,
    get_hardware_and_versions,
    get_rng_state,
    set_rng_state,
)

# Config keys that MUST match when resuming an interrupted trial checkpoint
_RESUME_CONFIG_CHECK_KEYS: tuple[str, ...] = (
    "model_key",
    "encoder_name",
    "lr",
    "weight_decay",
    "batch_size",
    "dropout",
    "label_smoothing",
    "aug_strength",
    "freeze_stage",
    "image_size",
    "merge_border",
    "trainable_backbone_layers",
)


def compute_file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file (e.g., checkpoint weight file)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {p}")
    hasher = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def is_smoke_record(rec: dict[str, Any]) -> bool:
    """Return True if a trial/ledger record originated from a smoke or subset run."""
    if bool(rec.get("is_smoke", False)):
        return True
    if rec.get("train_limit") is not None or rec.get("val_limit") is not None:
        return True
    tid = str(rec.get("trial_id", "")).lower()
    if tid.startswith("smoke_") or tid.startswith("local_smoke_"):
        return True
    return False


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any | None,
    scaler: Any | None,
    epoch: int,
    best_metric: float,
    patience_counter: int,
    history: list[dict[str, Any]],
    seed: int,
    config: dict[str, Any],
    split_fingerprint: str,
    trial_id: str,
    model_key: str,
    elapsed_train_time_s: float = 0.0,
    dataloader_generator: torch.Generator | None = None,
    is_smoke: bool = False,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save a complete resumable checkpoint (best or latest) atomically to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    gen_state = (
        dataloader_generator.get_state().detach().cpu()
        if dataloader_generator is not None
        else None
    )
    payload: dict[str, Any] = {
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_key": model_key,
        "trial_id": trial_id,
        "is_smoke": bool(is_smoke),
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "patience_counter": int(patience_counter),
        "elapsed_train_time_s": float(elapsed_train_time_s),
        "history": history,
        "seed": int(seed),
        "rng_state": get_rng_state(),
        "dataloader_generator_state": gen_state,
        "config": config,
        "split_fingerprint": split_fingerprint,
        "runtime_info": get_hardware_and_versions(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "extra": extra or {},
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)
    return path


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a saved Milestone 2 checkpoint payload."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    return torch.load(ckpt_path, map_location=map_location, weights_only=False)


def _validate_resume_config(
    ckpt_config: dict[str, Any],
    expected_config: dict[str, Any],
) -> None:
    """Ensure critical trial hyperparameters match before resuming a checkpoint."""
    mismatches: list[str] = []
    for key in _RESUME_CONFIG_CHECK_KEYS:
        if key in expected_config and key in ckpt_config:
            ev = expected_config[key]
            cv = ckpt_config[key]
            if isinstance(ev, float) or isinstance(cv, float):
                if abs(float(ev) - float(cv)) > 1e-12:
                    mismatches.append(f"{key}: expected={ev} vs ckpt={cv}")
            elif ev != cv:
                mismatches.append(f"{key}: expected={ev} vs ckpt={cv}")
    if mismatches:
        raise ValueError(
            "Checkpoint configuration mismatch on resume — refusing to mix incompatible trials: "
            + "; ".join(mismatches)
        )


def resume_training_state(
    ckpt_path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    dataloader_generator: torch.Generator | None = None,
    expected_split_fingerprint: str | None = None,
    expected_model_key: str | None = None,
    expected_trial_id: str | None = None,
    expected_config: dict[str, Any] | None = None,
    expected_is_smoke: bool | None = None,
    restore_rng: bool = True,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Restore full training state from checkpoint with strict identity validation.

    Supports resuming from a read-only Kaggle input checkpoint (``/kaggle/input/...``)
    while subsequent saves write to a brand-new writable output directory.
    """
    payload = load_checkpoint(ckpt_path, map_location=map_location)

    if (
        expected_split_fingerprint is not None
        and payload.get("split_fingerprint") != expected_split_fingerprint
    ):
        raise ValueError(
            "Split fingerprint mismatch between current splits and checkpoint! "
            f"Current={expected_split_fingerprint[:12]} vs Checkpoint={str(payload.get('split_fingerprint'))[:12]}."
        )

    if expected_model_key is not None and payload.get("model_key") != expected_model_key:
        raise ValueError(
            f"Model mismatch on resume: expected '{expected_model_key}', "
            f"got '{payload.get('model_key')}'."
        )

    if expected_trial_id is not None and payload.get("trial_id") != expected_trial_id:
        raise ValueError(
            f"Trial ID mismatch on resume: expected '{expected_trial_id}', "
            f"got '{payload.get('trial_id')}'."
        )

    if expected_is_smoke is not None and bool(payload.get("is_smoke", False)) != bool(expected_is_smoke):
        raise ValueError(
            f"Smoke/production mismatch on resume: expected is_smoke={expected_is_smoke}, "
            f"got is_smoke={payload.get('is_smoke', False)}."
        )

    if expected_config is not None:
        _validate_resume_config(dict(payload.get("config", {})), expected_config)

    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None and payload.get("scaler_state_dict") is not None:
        scaler.load_state_dict(payload["scaler_state_dict"])

    if restore_rng:
        set_rng_state(payload.get("rng_state"))
        gen_state = payload.get("dataloader_generator_state")
        if dataloader_generator is not None and gen_state is not None:
            gen_bytes = torch.as_tensor(gen_state, dtype=torch.uint8).detach().cpu()
            dataloader_generator.set_state(gen_bytes)

    return {
        "start_epoch": int(payload["epoch"]) + 1,
        "best_metric": float(payload["best_metric"]),
        "patience_counter": int(payload.get("patience_counter", 0)),
        "elapsed_train_time_s": float(payload.get("elapsed_train_time_s", 0.0)),
        "history": list(payload.get("history", [])),
        "trial_id": str(payload.get("trial_id", "")),
        "config": dict(payload.get("config", {})),
    }


def find_resumable_checkpoint(
    run_dir: Path,
    relative_trial_subpath: Path,
    previous_output_dirs: Sequence[str | Path] | None = None,
) -> tuple[Path | None, Path | None]:
    """Locate ``(latest_ckpt, best_ckpt)`` in ``run_dir`` or read-only previous Kaggle outputs.

    When resuming across Kaggle sessions, ``previous_output_dirs`` can point to mounted
    ``/kaggle/input/<prev-session>/`` directories. Returns both ``latest.pt`` and
    accompanying ``best.pt`` (if present) so the writable ``run_dir`` preserves the
    previous best weights even if resumed epochs do not improve further.
    """
    local_latest = run_dir / "latest.pt"
    local_best = run_dir / "best.pt"
    if local_latest.is_file():
        return local_latest, (local_best if local_best.is_file() else None)

    for prev_root in previous_output_dirs or ():
        root = Path(prev_root)
        if not root.exists():
            continue
        candidates = [
            root / "checkpoints" / relative_trial_subpath / "latest.pt",
            root / relative_trial_subpath / "latest.pt",
        ]
        for cand in candidates:
            if cand.is_file():
                sib_best = cand.parent / "best.pt"
                return cand, (sib_best if sib_best.is_file() else None)
    return None, None


def carry_over_best_checkpoint(
    best_ckpt_seed: Path | None,
    dest_best_ckpt: Path,
) -> None:
    """Copy a previous read-only session's ``best.pt`` into the new writable run folder."""
    if best_ckpt_seed is None or not best_ckpt_seed.is_file():
        return
    if dest_best_ckpt.is_file():
        return
    if best_ckpt_seed.resolve() == dest_best_ckpt.resolve():
        return
    dest_best_ckpt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_ckpt_seed, dest_best_ckpt)


def save_history_csv(history: list[dict[str, Any]], csv_path: Path) -> Path:
    """Persist per-epoch training and validation metrics to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return csv_path
    fieldnames: list[str] = []
    for row in history:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(row)
    return csv_path


# ---------------------------------------------------------------------------
# Persistent Trial Ledger & Strict Trial-Budget Enforcement (Smoke-Isolated)
# ---------------------------------------------------------------------------
class TrialLedger:
    """Persistent JSONL + CSV trial ledger enforcing official M2 trial ceilings.

    Official Project Description (p. 4):
    - Initial classifier comparison: at most 8 trials per model.
    - Winner hyperparameter search: at most 30 trials total.

    Smoke Isolation Guarantee:
    - When ``allow_smoke=False`` (default for ALL official/production ledgers), smoke
      records are NEVER accepted by ``record()``, NEVER loaded into official records,
      NEVER consume trial budget, NEVER skip real trials, and NEVER influence ``get_best()``.
    """

    def __init__(
        self,
        ledger_path: Path,
        max_trials: int,
        seed_ledger_path: Path | None = None,
        allow_smoke: bool = False,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.max_trials = int(max_trials)
        self.allow_smoke = bool(allow_smoke)
        self.records: list[dict[str, Any]] = []
        self.ignored_smoke_records: int = 0

        if seed_ledger_path is not None and Path(seed_ledger_path).is_file():
            self._load_jsonl(Path(seed_ledger_path))
        if self.ledger_path.is_file():
            self._load_jsonl(self.ledger_path)

        dedup: dict[str, dict[str, Any]] = {}
        for rec in self.records:
            dedup[str(rec["trial_id"])] = rec
        self.records = list(dedup.values())

    def _load_jsonl(self, path: Path) -> None:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not self.allow_smoke and is_smoke_record(rec):
                    self.ignored_smoke_records += 1
                    continue
                self.records.append(rec)

    def _eligible_records(self, model_key: str | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in self.records:
            if not self.allow_smoke and is_smoke_record(r):
                continue
            if model_key is not None and r.get("model_key") != model_key:
                continue
            out.append(r)
        return out

    def count_trials(self, model_key: str | None = None) -> int:
        """Count unique eligible recorded trials (smoke records excluded in production)."""
        return len(self._eligible_records(model_key=model_key))

    def has_completed_trial(self, trial_id: str) -> bool:
        """Return True iff trial_id is already logged as a completed eligible trial."""
        return any(
            str(r.get("trial_id")) == str(trial_id) and r.get("status") == "completed"
            for r in self._eligible_records()
        )

    def assert_budget_allows(self, trial_id: str, model_key: str | None = None) -> None:
        """Raise RuntimeError if registering a new trial_id would exceed max_trials."""
        existing_ids = {str(r["trial_id"]) for r in self._eligible_records(model_key=model_key)}
        if str(trial_id) in existing_ids:
            return
        if len(existing_ids) >= self.max_trials:
            scope = f"model '{model_key}'" if model_key else "search"
            raise RuntimeError(
                f"Trial budget ceiling exceeded for {scope}: already recorded "
                f"{len(existing_ids)}/{self.max_trials} trials. Refusing to run trial '{trial_id}'."
            )

    def record(self, entry: dict[str, Any], enforce_per_model: bool = False) -> None:
        """Record or update an eligible trial entry and flush JSONL + CSV exports to disk."""
        if not self.allow_smoke and is_smoke_record(entry):
            raise ValueError(
                f"Refusing to record smoke-test trial '{entry.get('trial_id')}' into production "
                f"ledger '{self.ledger_path}'. Use a separate smoke ledger instead."
            )

        trial_id = str(entry["trial_id"])
        model_key = str(entry["model_key"]) if enforce_per_model else None
        self.assert_budget_allows(trial_id, model_key=model_key)

        enriched = dict(entry)
        enriched["is_smoke"] = bool(enriched.get("is_smoke", self.allow_smoke))
        enriched.setdefault("logged_at_utc", datetime.now(timezone.utc).isoformat())

        updated = False
        for i, existing in enumerate(self.records):
            if str(existing["trial_id"]) == trial_id:
                self.records[i] = enriched
                updated = True
                break
        if not updated:
            self.records.append(enriched)

        self.flush()

    def flush(self) -> None:
        """Write deduplicated JSONL and flat CSV representations."""
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("w", encoding="utf-8") as fh:
            for rec in self.records:
                fh.write(json.dumps(rec) + "\n")

        csv_path = self.ledger_path.with_suffix(".csv")
        if self.records:
            flat_rows = [_flatten_dict(r) for r in self.records]
            fields: list[str] = []
            for r in flat_rows:
                for k in r.keys():
                    if k not in fields:
                        fields.append(k)
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fields)
                writer.writeheader()
                for r in flat_rows:
                    writer.writerow(r)

    def get_best(
        self,
        metric_key: str = "best_val_accuracy",
        model_key: str | None = None,
    ) -> dict[str, Any] | None:
        """Return the highest-scoring completed eligible trial using canonical deterministic tie-breaks."""
        return select_best_record(
            self._eligible_records(model_key=model_key),
            metric_key=metric_key,
            model_key=model_key,
            allow_smoke=self.allow_smoke,
        )


def _eligible_completed(
    records: Sequence[dict[str, Any]],
    model_key: str | None = None,
    allow_smoke: bool = False,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in records:
        if r.get("status") != "completed":
            continue
        if not allow_smoke and is_smoke_record(r):
            continue
        if model_key is not None and r.get("model_key") != model_key:
            continue
        out.append(r)
    return out


def select_best_classifier_record(
    records: Sequence[dict[str, Any]],
    model_key: str | None = None,
    allow_smoke: bool = False,
) -> dict[str, Any] | None:
    """Canonical deterministic classifier winner selector used across the entire M2 pipeline.

    Tie-breaking order (strictly on VAL):
    1. Highest ``best_val_accuracy``
    2. Highest ``best_val_macro_f1``
    3. Lexicographically smallest ``trial_id`` (deterministic tie-break)
    """
    candidates = [
        r
        for r in _eligible_completed(records, model_key=model_key, allow_smoke=allow_smoke)
        if "best_val_accuracy" in r
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda r: (
            -float(r["best_val_accuracy"]),
            -float(r.get("best_val_macro_f1", -1.0)),
            str(r.get("trial_id", "")),
        ),
    )


def select_best_semantic_record(
    records: Sequence[dict[str, Any]],
    allow_smoke: bool = False,
) -> dict[str, Any] | None:
    """Canonical deterministic semantic segmentation selector (VAL mean IoU -> pet IoU -> trial_id)."""
    candidates = [
        r
        for r in _eligible_completed(records, allow_smoke=allow_smoke)
        if "best_val_mean_iou" in r
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda r: (
            -float(r["best_val_mean_iou"]),
            -float(r.get("best_val_pet_iou", -1.0)),
            -float(r.get("best_val_pixel_accuracy", -1.0)),
            str(r.get("trial_id", "")),
        ),
    )


def select_best_instance_record(
    records: Sequence[dict[str, Any]],
    allow_smoke: bool = False,
) -> dict[str, Any] | None:
    """Canonical deterministic instance segmentation selector (VAL Mask AP@0.5:0.95 -> Box AP -> trial_id)."""
    candidates = [
        r
        for r in _eligible_completed(records, allow_smoke=allow_smoke)
        if "best_val_mask_ap50_95" in r
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda r: (
            -float(r["best_val_mask_ap50_95"]),
            -float(r.get("best_val_box_ap50_95", -1.0)),
            -float(r.get("best_val_mask_ap50", -1.0)),
            str(r.get("trial_id", "")),
        ),
    )


def select_best_record(
    records: Sequence[dict[str, Any]],
    metric_key: str = "best_val_accuracy",
    model_key: str | None = None,
    allow_smoke: bool = False,
) -> dict[str, Any] | None:
    """Dispatch to the canonical deterministic selector matching ``metric_key``."""
    if metric_key == "best_val_accuracy":
        return select_best_classifier_record(records, model_key=model_key, allow_smoke=allow_smoke)
    if metric_key == "best_val_mean_iou":
        return select_best_semantic_record(records, allow_smoke=allow_smoke)
    if metric_key == "best_val_mask_ap50_95":
        return select_best_instance_record(records, allow_smoke=allow_smoke)
    candidates = [
        r
        for r in _eligible_completed(records, model_key=model_key, allow_smoke=allow_smoke)
        if metric_key in r
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda r: (-float(r[metric_key]), str(r.get("trial_id", ""))))


def _flatten_dict(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
        if isinstance(v, dict):
            out.update(_flatten_dict(v, prefix=key))
        elif isinstance(v, (list, tuple)):
            out[key] = json.dumps(v)
        else:
            out[key] = v
    return out


def make_initial_classifier_ledger(
    ledger_path: Path,
    seed_ledger_path: Path | None = None,
    allow_smoke: bool = False,
) -> TrialLedger:
    """Create a TrialLedger enforcing the official <= 8 trials/classifier rule."""
    return TrialLedger(
        ledger_path=ledger_path,
        max_trials=MAX_INITIAL_CLASSIFIER_TRIALS,
        seed_ledger_path=seed_ledger_path,
        allow_smoke=allow_smoke,
    )


def make_hpo_ledger(
    ledger_path: Path,
    max_trials: int = MAX_HPO_TRIALS,
    seed_ledger_path: Path | None = None,
    allow_smoke: bool = False,
) -> TrialLedger:
    """Create a TrialLedger enforcing the official <= 30 HPO trials ceiling."""
    if max_trials > MAX_HPO_TRIALS:
        raise ValueError(
            f"Requested max_trials={max_trials} exceeds official ceiling of {MAX_HPO_TRIALS}."
        )
    return TrialLedger(
        ledger_path=ledger_path,
        max_trials=max_trials,
        seed_ledger_path=seed_ledger_path,
        allow_smoke=allow_smoke,
    )
