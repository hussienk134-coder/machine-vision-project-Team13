"""Handwritten PyTorch training and validation loops for Milestone 2 classifiers.

Milestone 2 Owner: Yasmine Ahmad Fergany (2200797)

Implements the shared comparison protocol for:
- EfficientNet-B0  (CNN)
- Swin-Tiny        (Transformer)
- ConvNeXt-Tiny    (Modern CNN)

All three classifiers use identical data augmentation, CrossEntropyLoss, AdamW,
cosine learning-rate schedule, epoch budget, and VAL-based early stopping.
Supports cross-session Kaggle resumption (from read-only previous outputs) and
strict smoke-vs-production isolation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.m2.checkpoints import (
    carry_over_best_checkpoint,
    find_resumable_checkpoint,
    make_initial_classifier_ledger,
    resume_training_state,
    save_checkpoint,
    save_history_csv,
    select_best_classifier_record,
)
from src.m2.config import (
    CLASSIFIER_IMAGE_SIZE,
    CLASSIFIER_MODELS,
    NUM_CLASSES,
    SEED,
    clear_gpu_memory,
    get_hardware_and_versions,
    get_peak_gpu_memory_mb,
    load_defaults_config,
    resolve_device,
    resolve_m2_paths,
    set_full_seed,
)
from src.m2.data import (
    PetClassificationDataset,
    build_classification_transforms,
    load_m2_split,
    verify_m2_splits,
)
from src.m2.metrics import benchmark_inference, compute_classification_metrics
from src.m2.models import build_classifier


@dataclass
class ClassifierTrainConfig:
    """Explicit hyperparameters for one classifier training trial."""

    model_key: str
    trial_id: str = "baseline_00"
    lr: float = 3e-4
    weight_decay: float = 1e-2
    batch_size: int = 32
    dropout: float = 0.2
    label_smoothing: float = 0.05
    aug_strength: str = "standard"
    freeze_stage: str = "early"
    epochs: int = 15
    early_stopping_patience: int = 4
    early_stopping_min_delta: float = 5e-4
    grad_clip_norm: float = 1.0
    use_amp: bool = True
    pretrained: bool = True
    seed: int = SEED
    num_workers: int = 0
    image_size: int = CLASSIFIER_IMAGE_SIZE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def train_one_epoch_classifier(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = True,
    grad_clip_norm: float = 1.0,
) -> dict[str, float]:
    """Run one handwritten training epoch for image classification."""
    model.train()
    amp_enabled = bool(use_amp and device.type == "cuda")
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss encountered: {loss.item()}")

        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            if grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()

        batch_n = int(labels.size(0))
        running_loss += float(loss.item()) * batch_n
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_n

    return {
        "train_loss": running_loss / max(1, total),
        "train_accuracy": correct / max(1, total),
    }


@torch.inference_mode()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Evaluate classifier on a DataLoader (VAL or explicitly unlocked TEST)."""
    model.eval()
    amp_enabled = bool(use_amp and device.type == "cuda")
    running_loss = 0.0
    total = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for batch in loader:
        images, labels = batch[0], batch[1]
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        probs = torch.softmax(logits.float(), dim=1)
        preds = probs.argmax(dim=1)

        batch_n = int(labels.size(0))
        running_loss += float(loss.item()) * batch_n
        total += batch_n

        all_targets.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.max(dim=1).values.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    max_conf = np.concatenate(all_probs)
    metrics = compute_classification_metrics(y_true, y_pred, num_classes=num_classes)
    metrics["loss"] = running_loss / max(1, total)
    metrics["y_true"] = y_true
    metrics["y_pred"] = y_pred
    metrics["max_confidence"] = max_conf
    return metrics


def run_classifier_trial(
    cfg: ClassifierTrainConfig,
    run_dir: Path,
    splits_dir: Path,
    raw_dir: Path,
    device: str | torch.device | None = None,
    resume_from: str | Path | None = None,
    best_ckpt_seed: str | Path | None = None,
    train_limit: int | None = None,
    val_limit: int | None = None,
    split_fingerprint: str | None = None,
    is_smoke: bool = False,
) -> dict[str, Any]:
    """Execute one full or resumable classifier trial strictly on TRAIN and VAL."""
    effective_smoke = bool(is_smoke or train_limit is not None or val_limit is not None)
    set_full_seed(cfg.seed)
    target_device = resolve_device(device)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    if split_fingerprint is None:
        manifest = verify_m2_splits(splits_dir=splits_dir, raw_dir=raw_dir, check_files=False)
        split_fingerprint = manifest["split_fingerprint_sha256"]

    train_df = load_m2_split(
        "train", splits_dir=splits_dir, raw_dir=raw_dir, allow_test=False, limit=train_limit
    )
    val_df = load_m2_split(
        "val", splits_dir=splits_dir, raw_dir=raw_dir, allow_test=False, limit=val_limit
    )

    train_ds = PetClassificationDataset(
        train_df,
        transform=build_classification_transforms(
            is_train=True, image_size=cfg.image_size, aug_strength=cfg.aug_strength
        ),
    )
    val_ds = PetClassificationDataset(
        val_df,
        transform=build_classification_transforms(is_train=False, image_size=cfg.image_size),
    )

    generator = torch.Generator()
    generator.manual_seed(cfg.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(target_device.type == "cuda"),
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(target_device.type == "cuda"),
    )

    model, arch_summary = build_classifier(
        model_key=cfg.model_key,
        num_classes=NUM_CLASSES,
        pretrained=cfg.pretrained if resume_from is None else False,
        dropout=cfg.dropout,
        freeze_stage=cfg.freeze_stage,
    )
    model.to(target_device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.epochs), eta_min=cfg.lr * 0.01
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    amp_enabled = bool(cfg.use_amp and target_device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    start_epoch = 1
    best_val_acc = -1.0
    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    prior_elapsed_s = 0.0
    history: list[dict[str, Any]] = []

    best_ckpt_path = run_dir / "best.pt"
    latest_ckpt_path = run_dir / "latest.pt"

    if resume_from is not None:
        restored = resume_training_state(
            ckpt_path=resume_from,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            dataloader_generator=generator,
            expected_split_fingerprint=split_fingerprint,
            expected_model_key=cfg.model_key,
            expected_trial_id=cfg.trial_id,
            expected_config=cfg.to_dict(),
            expected_is_smoke=effective_smoke,
            restore_rng=True,
            map_location=target_device,
        )
        start_epoch = restored["start_epoch"]
        best_val_acc = restored["best_metric"]
        patience_counter = restored["patience_counter"]
        prior_elapsed_s = restored["elapsed_train_time_s"]
        history = restored["history"]
        if history:
            best_row = max(history, key=lambda r: (r["val_accuracy"], r["val_macro_f1"]))
            best_val_f1 = float(best_row["val_macro_f1"])
            best_epoch = int(best_row["epoch"])
            save_history_csv(history, run_dir / "history.csv")

        # Carry over previous read-only session's best.pt into the writable run_dir
        seed_best = Path(best_ckpt_seed) if best_ckpt_seed is not None else (Path(resume_from).parent / "best.pt")
        carry_over_best_checkpoint(seed_best, best_ckpt_path)

    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)

    cumulative_elapsed_s = float(prior_elapsed_s)
    stopped_early = patience_counter >= cfg.early_stopping_patience
    if not stopped_early:
        for epoch in range(start_epoch, cfg.epochs + 1):
            t_ep0 = time.perf_counter()
            train_stats = train_one_epoch_classifier(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=target_device,
                scaler=scaler,
                use_amp=amp_enabled,
                grad_clip_norm=cfg.grad_clip_norm,
            )
            val_stats = evaluate_classifier(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=target_device,
                use_amp=amp_enabled,
                num_classes=NUM_CLASSES,
            )
            current_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step()
            epoch_time_s = time.perf_counter() - t_ep0
            cumulative_elapsed_s += epoch_time_s

            val_acc = float(val_stats["accuracy"])
            val_f1 = float(val_stats["macro_f1"])
            improved = (val_acc > best_val_acc + cfg.early_stopping_min_delta) or (
                abs(val_acc - best_val_acc) <= cfg.early_stopping_min_delta and val_f1 > best_val_f1
            )
            if improved:
                best_val_acc = val_acc
                best_val_f1 = val_f1
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1

            row = {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": round(train_stats["train_loss"], 6),
                "train_accuracy": round(train_stats["train_accuracy"], 6),
                "val_loss": round(float(val_stats["loss"]), 6),
                "val_accuracy": round(val_acc, 6),
                "val_macro_f1": round(val_f1, 6),
                "epoch_time_s": round(epoch_time_s, 3),
                "cumulative_time_s": round(cumulative_elapsed_s, 3),
                "peak_gpu_mb": get_peak_gpu_memory_mb(target_device),
                "is_best": bool(improved),
            }
            history.append(row)
            save_history_csv(history, run_dir / "history.csv")

            save_checkpoint(
                path=latest_ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_metric=best_val_acc,
                patience_counter=patience_counter,
                history=history,
                seed=cfg.seed,
                config=cfg.to_dict(),
                split_fingerprint=split_fingerprint,
                trial_id=cfg.trial_id,
                model_key=cfg.model_key,
                elapsed_train_time_s=cumulative_elapsed_s,
                dataloader_generator=generator,
                is_smoke=effective_smoke,
            )
            if improved:
                save_checkpoint(
                    path=best_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    best_metric=best_val_acc,
                    patience_counter=patience_counter,
                    history=history,
                    seed=cfg.seed,
                    config=cfg.to_dict(),
                    split_fingerprint=split_fingerprint,
                    trial_id=cfg.trial_id,
                    model_key=cfg.model_key,
                    elapsed_train_time_s=cumulative_elapsed_s,
                    dataloader_generator=generator,
                    is_smoke=effective_smoke,
                )
                np.save(run_dir / "val_confusion_matrix.npy", val_stats["confusion_matrix"])

            print(
                f"[{cfg.model_key} | {cfg.trial_id}] Epoch {epoch:02d}/{cfg.epochs:02d} | "
                f"lr={current_lr:.2e} | train_loss={row['train_loss']:.4f} | "
                f"val_loss={row['val_loss']:.4f} | val_acc={val_acc:.4f} | "
                f"val_f1={val_f1:.4f} | {epoch_time_s:.1f}s"
                + (" *BEST*" if improved else ""),
                flush=True,
            )

            if patience_counter >= cfg.early_stopping_patience:
                stopped_early = True
                break

    total_train_time_s = cumulative_elapsed_s

    if best_ckpt_path.is_file():
        best_payload = torch.load(best_ckpt_path, map_location=target_device, weights_only=False)
        model.load_state_dict(best_payload["model_state_dict"])
    model.eval()
    sample_batch = torch.randn(1, 3, cfg.image_size, cfg.image_size, device=target_device)
    inf_bench = benchmark_inference(
        forward_fn=lambda x: model(x),
        sample_inputs=[sample_batch],
        device=target_device,
        warmup_runs=2 if effective_smoke else 5,
        timed_runs=5 if effective_smoke else 30,
        batch_size=1,
    )

    summary = {
        "status": "completed",
        "is_smoke": effective_smoke,
        "train_limit": train_limit,
        "val_limit": val_limit,
        "model_key": cfg.model_key,
        "trial_id": cfg.trial_id,
        "split_fingerprint": split_fingerprint,
        "train_samples": int(len(train_ds)),
        "val_samples": int(len(val_ds)),
        "epochs_completed": int(len(history)),
        "best_epoch": int(best_epoch),
        "stopped_early": bool(stopped_early),
        "best_val_accuracy": float(best_val_acc),
        "best_val_macro_f1": float(best_val_f1),
        "training_time_s": round(total_train_time_s, 3),
        "peak_gpu_memory_mb": get_peak_gpu_memory_mb(target_device),
        "inference_benchmark": inf_bench,
        "architecture": arch_summary.to_dict(),
        "config": cfg.to_dict(),
        "best_checkpoint": str(best_ckpt_path),
        "latest_checkpoint": str(latest_ckpt_path),
        "history_csv": str(run_dir / "history.csv"),
        "runtime_info": get_hardware_and_versions(),
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    del model, optimizer, scheduler, scaler
    clear_gpu_memory()
    return summary


def run_initial_classifier_comparison(
    model_keys: tuple[str, ...] = CLASSIFIER_MODELS,
    candidate_lrs: list[float] | None = None,
    output_dir: Path | None = None,
    splits_dir: Path | None = None,
    raw_dir: Path | None = None,
    seed_ledger_path: Path | None = None,
    previous_output_dirs: Sequence[str | Path] | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    train_limit: int | None = None,
    val_limit: int | None = None,
    pretrained: bool = True,
    is_smoke: bool = False,
) -> dict[str, Any]:
    """Run the fair initial comparison protocol (<= 8 trials per model) on VAL.

    Supports resuming interrupted trials across Kaggle sessions via ``previous_output_dirs``
    and strictly isolates smoke runs from production ledgers and directories.
    """
    effective_smoke = bool(is_smoke or train_limit is not None or val_limit is not None)
    defaults = load_defaults_config()
    proto = defaults["classifiers"]["shared_protocol"]
    lrs = candidate_lrs if candidate_lrs is not None else defaults["classifiers"]["initial_lr_grid"]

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

    ledger_name = (
        "smoke_initial_classifiers_ledger.jsonl"
        if effective_smoke
        else "initial_classifiers_ledger.jsonl"
    )
    ledger = make_initial_classifier_ledger(
        ledger_path=paths.logs_dir / ledger_name,
        seed_ledger_path=seed_ledger_path,
        allow_smoke=effective_smoke,
    )

    results: dict[str, list[dict[str, Any]]] = {}
    for model_key in model_keys:
        results[model_key] = []
        for idx, lr in enumerate(lrs):
            prefix = "smoke_" if effective_smoke else ""
            trial_id = f"{prefix}{model_key}_init_{idx:02d}_lr{lr:.0e}"
            if ledger.has_completed_trial(trial_id):
                print(f"[SKIP] Already completed trial {trial_id} in ledger.", flush=True)
                continue
            ledger.assert_budget_allows(trial_id, model_key=model_key)

            cfg = ClassifierTrainConfig(
                model_key=model_key,
                trial_id=trial_id,
                lr=float(lr),
                weight_decay=float(proto["weight_decay"]),
                batch_size=int(batch_size or proto["batch_size"]),
                dropout=float(proto["dropout"]),
                label_smoothing=float(proto["label_smoothing"]),
                aug_strength=str(proto["aug_strength"]),
                freeze_stage=str(proto["freeze_stage"]),
                epochs=int(epochs or proto["epochs"]),
                early_stopping_patience=int(proto["early_stopping_patience"]),
                early_stopping_min_delta=float(proto["early_stopping_min_delta"]),
                grad_clip_norm=float(proto["grad_clip_norm"]),
                use_amp=bool(proto["use_amp"]),
                pretrained=bool(pretrained),
                seed=SEED,
            )

            rel_subpath = Path("classifiers_initial") / model_key / trial_id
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
                    "trial_id": trial_id,
                    "model_key": model_key,
                    "status": "completed",
                    "is_smoke": effective_smoke,
                    "train_limit": train_limit,
                    "val_limit": val_limit,
                    "lr": float(lr),
                    "batch_size": cfg.batch_size,
                    "epochs_completed": summary["epochs_completed"],
                    "best_epoch": summary["best_epoch"],
                    "best_val_accuracy": summary["best_val_accuracy"],
                    "best_val_macro_f1": summary["best_val_macro_f1"],
                    "training_time_s": summary["training_time_s"],
                    "ms_per_image": summary["inference_benchmark"]["ms_per_image"],
                    "total_params": summary["architecture"]["total_params"],
                    "trainable_params": summary["architecture"]["trainable_params"],
                    "model_size_mb": summary["architecture"]["model_size_mb"],
                    "best_checkpoint": summary["best_checkpoint"],
                    "history_csv": summary["history_csv"],
                    "summary_json": str(run_dir / "summary.json"),
                },
                enforce_per_model=True,
            )
            results[model_key].append(summary)

    best_per_model = {
        m: ledger.get_best(metric_key="best_val_accuracy", model_key=m)
        for m in CLASSIFIER_MODELS
    }
    completed_models = [v for v in best_per_model.values() if v is not None]
    winner = select_best_classifier_record(completed_models, allow_smoke=effective_smoke)

    summary_name = (
        "smoke_initial_classifiers_summary.json"
        if effective_smoke
        else "initial_classifiers_summary.json"
    )
    comparison_summary = {
        "is_smoke": effective_smoke,
        "split_fingerprint": fingerprint,
        "best_per_model": best_per_model,
        "val_winner": winner,
        "ledger_path": str(ledger.ledger_path),
    }
    with (paths.logs_dir / summary_name).open("w", encoding="utf-8") as fh:
        json.dump(comparison_summary, fh, indent=2)
    return comparison_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Milestone 2 classifiers on TRAIN/VAL.")
    parser.add_argument("--model", type=str, choices=list(CLASSIFIER_MODELS) + ["all"], default="efficientnet_b0")
    parser.add_argument("--lrs", type=float, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--raw-dir", type=str, default=None)
    parser.add_argument("--splits-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed-ledger", type=str, default=None)
    parser.add_argument("--prev-outputs", type=str, nargs="*", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    models = CLASSIFIER_MODELS if args.model == "all" else (args.model,)
    run_initial_classifier_comparison(
        model_keys=models,
        candidate_lrs=args.lrs,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        splits_dir=Path(args.splits_dir) if args.splits_dir else None,
        raw_dir=Path(args.raw_dir) if args.raw_dir else None,
        seed_ledger_path=Path(args.seed_ledger) if args.seed_ledger else None,
        previous_output_dirs=args.prev_outputs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        train_limit=args.train_limit,
        val_limit=args.val_limit,
        is_smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
