"""Reproducible random-search hyperparameter optimization (<= 30 trials) for the VAL-winning classifier.

Milestone 2 Owner: Tarek Elsayed Mohamed Elsawy (2200651)

Official Project Description (p. 4):
- Select the best of the three classifiers using VAL ONLY (strictly excluding smoke runs).
- Tune at least 5 genuinely varying hyperparameters (7 tuned: lr, weight_decay,
  batch_size, dropout, label_smoothing, aug_strength, freeze_stage).
- Random search of at most 30 trials on VAL.
- Record every trial, configuration, VAL accuracy/macro-F1, runtime, and checkpoint.
- Support resuming across multiple Kaggle sessions with read-only previous outputs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
from typing import Any, Sequence

from src.m2.checkpoints import (
    find_resumable_checkpoint,
    is_smoke_record,
    make_hpo_ledger,
    select_best_classifier_record,
)
from src.m2.config import (
    CLASSIFIER_MODELS,
    MAX_HPO_TRIALS,
    SEED,
    load_defaults_config,
    resolve_m2_paths,
)
from src.m2.data import verify_m2_splits
from src.m2.train_classifiers import ClassifierTrainConfig, run_classifier_trial


def select_best_classifier_from_val(initial_summary_or_ledger: Path) -> dict[str, Any]:
    """Select the winning classifier strictly from real (non-smoke) VAL results."""
    path = Path(initial_summary_or_ledger)
    if not path.is_file():
        raise FileNotFoundError(
            f"Initial classifier VAL summary/ledger not found at {path}. "
            "Run initial classifier comparison first."
        )

    if path.suffix == ".json":
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("is_smoke"):
            raise ValueError(
                f"Refusing to select HPO winner from smoke summary '{path}'. "
                "Complete real production initial classifier runs first."
            )
        winner = data.get("val_winner")
        if not winner or is_smoke_record(winner):
            raise ValueError(f"No completed non-smoke VAL winner found in {path}.")
        return dict(winner)

    # Parse JSONL ledger, strictly excluding smoke/subset records
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if is_smoke_record(rec):
                continue
            if rec.get("status") == "completed" and rec.get("model_key") in CLASSIFIER_MODELS:
                records.append(rec)
    if not records:
        raise ValueError(
            f"No completed non-smoke classifier records found in ledger {path}. "
            "Smoke runs cannot participate in real experiment selection."
        )
    winner = select_best_classifier_record(records, allow_smoke=False)
    if winner is None:
        raise ValueError(f"No eligible classifier winner found in ledger {path}.")
    return dict(winner)


def sample_hpo_trial_configs(
    model_key: str,
    num_trials: int = MAX_HPO_TRIALS,
    search_space: dict[str, Any] | None = None,
    epochs: int = 15,
    early_stopping_patience: int = 4,
    seed: int = SEED,
    trial_prefix: str = "",
) -> list[ClassifierTrainConfig]:
    """Deterministically sample up to 30 random search configs across 7 hyperparameters."""
    if num_trials < 1 or num_trials > MAX_HPO_TRIALS:
        raise ValueError(
            f"num_trials must be in [1, {MAX_HPO_TRIALS}], got {num_trials}."
        )
    if model_key not in CLASSIFIER_MODELS:
        raise ValueError(f"Unsupported model_key '{model_key}'. Expected one of {CLASSIFIER_MODELS}.")

    defaults = load_defaults_config()
    space = search_space or defaults["classifiers"]["hpo_search_space"]
    if len(space) < 5:
        raise ValueError(
            f"Official requirement mandates tuning at least 5 hyperparameters; got {len(space)}."
        )

    rng = random.Random(seed)
    configs: list[ClassifierTrainConfig] = []

    for idx in range(num_trials):
        sampled: dict[str, Any] = {}
        for param_name, spec in space.items():
            ptype = spec["type"]
            if ptype == "log_uniform":
                lo = math.log10(float(spec["low"]))
                hi = math.log10(float(spec["high"]))
                sampled[param_name] = float(10.0 ** rng.uniform(lo, hi))
            elif ptype == "uniform":
                sampled[param_name] = float(rng.uniform(float(spec["low"]), float(spec["high"])))
            elif ptype == "choice":
                sampled[param_name] = rng.choice(spec["values"])
            else:
                raise ValueError(f"Unknown search space parameter type '{ptype}' for '{param_name}'.")

        configs.append(
            ClassifierTrainConfig(
                model_key=model_key,
                trial_id=f"{trial_prefix}hpo_{model_key}_t{idx:02d}",
                lr=round(float(sampled["lr"]), 8),
                weight_decay=round(float(sampled["weight_decay"]), 8),
                batch_size=int(sampled["batch_size"]),
                dropout=round(float(sampled["dropout"]), 4),
                label_smoothing=round(float(sampled["label_smoothing"]), 4),
                aug_strength=str(sampled["aug_strength"]),
                freeze_stage=str(sampled["freeze_stage"]),
                epochs=int(epochs),
                early_stopping_patience=int(early_stopping_patience),
                seed=seed + idx + 1,
            )
        )

    return configs


def run_hpo_search(
    model_key: str,
    num_trials: int = MAX_HPO_TRIALS,
    start_trial: int = 0,
    end_trial: int | None = None,
    epochs: int | None = None,
    output_dir: Path | None = None,
    splits_dir: Path | None = None,
    raw_dir: Path | None = None,
    seed_ledger_path: Path | None = None,
    previous_output_dirs: Sequence[str | Path] | None = None,
    train_limit: int | None = None,
    val_limit: int | None = None,
    pretrained: bool = True,
    seed: int = SEED,
    is_smoke: bool = False,
) -> dict[str, Any]:
    """Run or resume a slice of random-search HPO trials on VAL only (smoke-isolated)."""
    effective_smoke = bool(is_smoke or train_limit is not None or val_limit is not None)
    defaults = load_defaults_config()
    hpo_epochs = int(epochs if epochs is not None else defaults["classifiers"]["hpo_epochs"])
    hpo_patience = int(defaults["classifiers"]["hpo_patience"])

    paths = resolve_m2_paths(
        raw_dir=raw_dir, splits_dir=splits_dir, output_dir=output_dir, is_smoke=effective_smoke
    )
    paths.ensure_writable_dirs()

    manifest = verify_m2_splits(
        splits_dir=paths.splits_dir,
        raw_dir=paths.raw_dir,
        check_files=True,
        save_manifest_path=paths.logs_dir / "m2_split_manifest.json",
    )
    fingerprint = manifest["split_fingerprint_sha256"]

    all_configs = sample_hpo_trial_configs(
        model_key=model_key,
        num_trials=num_trials,
        epochs=hpo_epochs,
        early_stopping_patience=hpo_patience,
        seed=seed,
        trial_prefix="smoke_" if effective_smoke else "",
    )

    slice_end = num_trials if end_trial is None else min(int(end_trial), num_trials)
    if start_trial < 0 or start_trial >= slice_end:
        raise ValueError(f"Invalid trial slice [{start_trial}, {slice_end}) for num_trials={num_trials}.")

    ledger_name = (
        f"smoke_hpo_{model_key}_ledger.jsonl"
        if effective_smoke
        else f"hpo_{model_key}_ledger.jsonl"
    )
    ledger = make_hpo_ledger(
        ledger_path=paths.logs_dir / ledger_name,
        max_trials=MAX_HPO_TRIALS,
        seed_ledger_path=seed_ledger_path,
        allow_smoke=effective_smoke,
    )

    for cfg in all_configs[start_trial:slice_end]:
        cfg.pretrained = bool(pretrained)
        if ledger.has_completed_trial(cfg.trial_id):
            print(f"[HPO SKIP] {cfg.trial_id} already completed in ledger.", flush=True)
            continue

        ledger.assert_budget_allows(cfg.trial_id)
        rel_subpath = Path("hpo") / model_key / cfg.trial_id
        run_dir = paths.checkpoints_dir / rel_subpath
        resume_ckpt, best_seed = find_resumable_checkpoint(
            run_dir=run_dir,
            relative_trial_subpath=rel_subpath,
            previous_output_dirs=previous_output_dirs,
        )

        summary = run_classifier_trial(
            cfg=cfg,
            run_dir=run_dir,
            splits_dir=paths.splits_dir,
            raw_dir=paths.raw_dir,
            resume_from=resume_ckpt,
            best_ckpt_seed=best_seed,
            train_limit=train_limit,
            val_limit=val_limit,
            split_fingerprint=fingerprint,
            is_smoke=effective_smoke,
        )

        ledger.record(
            {
                "trial_id": cfg.trial_id,
                "model_key": model_key,
                "status": "completed",
                "is_smoke": effective_smoke,
                "train_limit": train_limit,
                "val_limit": val_limit,
                "lr": cfg.lr,
                "weight_decay": cfg.weight_decay,
                "batch_size": cfg.batch_size,
                "dropout": cfg.dropout,
                "label_smoothing": cfg.label_smoothing,
                "aug_strength": cfg.aug_strength,
                "freeze_stage": cfg.freeze_stage,
                "epochs_completed": summary["epochs_completed"],
                "best_epoch": summary["best_epoch"],
                "best_val_accuracy": summary["best_val_accuracy"],
                "best_val_macro_f1": summary["best_val_macro_f1"],
                "training_time_s": summary["training_time_s"],
                "peak_gpu_memory_mb": summary["peak_gpu_memory_mb"],
                "ms_per_image": summary["inference_benchmark"]["ms_per_image"],
                "total_params": summary["architecture"]["total_params"],
                "trainable_params": summary["architecture"]["trainable_params"],
                "model_size_mb": summary["architecture"]["model_size_mb"],
                "best_checkpoint": summary["best_checkpoint"],
                "history_csv": summary["history_csv"],
                "summary_json": str(run_dir / "summary.json"),
            }
        )

    best_trial = ledger.get_best(metric_key="best_val_accuracy")
    summary_name = (
        f"smoke_hpo_{model_key}_summary.json"
        if effective_smoke
        else f"hpo_{model_key}_summary.json"
    )
    hpo_summary = {
        "is_smoke": effective_smoke,
        "model_key": model_key,
        "split_fingerprint": fingerprint,
        "max_trials_ceiling": MAX_HPO_TRIALS,
        "configured_num_trials": int(num_trials),
        "completed_trials": int(ledger.count_trials()),
        "best_val_trial": best_trial,
        "ledger_path": str(ledger.ledger_path),
        "ledger_csv": str(ledger.ledger_path.with_suffix(".csv")),
    }
    with (paths.logs_dir / summary_name).open("w", encoding="utf-8") as fh:
        json.dump(hpo_summary, fh, indent=2)
    return hpo_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run random-search HPO on VAL for the winning classifier.")
    parser.add_argument("--model", type=str, choices=list(CLASSIFIER_MODELS), default=None)
    parser.add_argument("--initial-summary", type=str, default=None)
    parser.add_argument("--num-trials", type=int, default=MAX_HPO_TRIALS)
    parser.add_argument("--start-trial", type=int, default=0)
    parser.add_argument("--end-trial", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--raw-dir", type=str, default=None)
    parser.add_argument("--splits-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed-ledger", type=str, default=None)
    parser.add_argument("--prev-outputs", type=str, nargs="*", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    model_key = args.model
    if model_key is None:
        if not args.initial_summary:
            raise ValueError("Provide either --model or --initial-summary to identify the VAL winner.")
        winner = select_best_classifier_from_val(Path(args.initial_summary))
        model_key = str(winner["model_key"])
        print(f"Selected VAL winner: {model_key} (val_acc={winner['best_val_accuracy']:.4f})", flush=True)

    run_hpo_search(
        model_key=model_key,
        num_trials=args.num_trials,
        start_trial=args.start_trial,
        end_trial=args.end_trial,
        epochs=args.epochs,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        splits_dir=Path(args.splits_dir) if args.splits_dir else None,
        raw_dir=Path(args.raw_dir) if args.raw_dir else None,
        seed_ledger_path=Path(args.seed_ledger) if args.seed_ledger else None,
        previous_output_dirs=args.prev_outputs,
        train_limit=args.train_limit,
        val_limit=args.val_limit,
        is_smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
