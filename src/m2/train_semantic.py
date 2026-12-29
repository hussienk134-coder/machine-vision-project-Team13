"""Handwritten PyTorch training and validation loop for U-Net semantic segmentation.

Milestone 2 Owner: Hussein Khaled Hussein (2201055)

Specification:
- Architecture: U-Net with pretrained ResNet-34 encoder (segmentation_models_pytorch)
- Input/output resolution: 256 x 256
- 3 classes: 0=pet, 1=background, 2=border (mapped from Oxford trimap 1, 2, 3)
- Nearest-neighbour resizing for masks + paired geometric augmentations
- Pixel-wise CrossEntropyLoss
- Validation-based learning rate and epoch selection (mean IoU on VAL)
- Cross-session Kaggle checkpoint resumption and strict smoke isolation
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.m2.checkpoints import (
    TrialLedger,
    carry_over_best_checkpoint,
    find_resumable_checkpoint,
    resume_training_state,
    save_checkpoint,
    save_history_csv,
)
from src.m2.config import (
    NUM_SEMANTIC_CLASSES,
    SEED,
    SEMANTIC_IMAGE_SIZE,
    clear_gpu_memory,
    get_hardware_and_versions,
    get_peak_gpu_memory_mb,
    load_defaults_config,
    resolve_device,
    resolve_m2_paths,
    set_full_seed,
)
from src.m2.data import PetSemanticDataset, load_m2_split, verify_m2_splits
from src.m2.metrics import SemanticMetricsAccumulator, benchmark_inference
from src.m2.models import build_semantic_model


@dataclass
class SemanticTrainConfig:
    """Hyperparameters for a U-Net semantic segmentation run."""

    trial_id: str = "unet_r34_lr3e-4"
    encoder_name: str = "resnet34"
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 16
    epochs: int = 20
    early_stopping_patience: int = 5
    image_size: int = SEMANTIC_IMAGE_SIZE
    freeze_encoder: bool = False
    use_amp: bool = True
    grad_clip_norm: float = 1.0
    pretrained: bool = True
    seed: int = SEED
    num_workers: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def train_one_epoch_semantic(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = True,
    grad_clip_norm: float = 1.0,
) -> float:
    """Run one handwritten pixel-wise cross-entropy training epoch for U-Net."""
    model.train()
    amp_enabled = bool(use_amp and device.type == "cuda")
    running_loss = 0.0
    total_samples = 0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, masks)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite semantic training loss encountered: {loss.item()}")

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

        bs = int(images.size(0))
        running_loss += float(loss.item()) * bs
        total_samples += bs

    return running_loss / max(1, total_samples)


@torch.inference_mode()
def evaluate_semantic(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
) -> dict[str, Any]:
    """Evaluate U-Net on a DataLoader (VAL or explicitly unlocked TEST)."""
    model.eval()
    amp_enabled = bool(use_amp and device.type == "cuda")
    acc = SemanticMetricsAccumulator(num_classes=NUM_SEMANTIC_CLASSES)
    running_loss = 0.0
    total_samples = 0

    for batch in loader:
        images, masks = batch[0], batch[1]
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, masks)

        preds = logits.argmax(dim=1)
        acc.update(preds, masks)

        bs = int(images.size(0))
        running_loss += float(loss.item()) * bs
        total_samples += bs

    metrics = acc.compute()
    metrics["loss"] = running_loss / max(1, total_samples)
    return metrics


def run_semantic_trial(
    cfg: SemanticTrainConfig,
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
    """Train and validate one U-Net semantic segmentation configuration on TRAIN/VAL."""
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

    train_ds = PetSemanticDataset(train_df, image_size=cfg.image_size, is_train=True)
    val_ds = PetSemanticDataset(val_df, image_size=cfg.image_size, is_train=False)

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

    model, arch_summary = build_semantic_model(
        encoder_name=cfg.encoder_name,
        pretrained=cfg.pretrained if resume_from is None else False,
        num_classes=NUM_SEMANTIC_CLASSES,
        freeze_encoder=cfg.freeze_encoder,
    )
    model.to(target_device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.epochs), eta_min=cfg.lr * 0.01
    )
    criterion = nn.CrossEntropyLoss()
    amp_enabled = bool(cfg.use_amp and target_device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    start_epoch = 1
    best_miou = -1.0
    best_metrics: dict[str, Any] = {}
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
            expected_model_key="unet_resnet34",
            expected_trial_id=cfg.trial_id,
            expected_config=cfg.to_dict(),
            expected_is_smoke=effective_smoke,
            restore_rng=True,
            map_location=target_device,
        )
        start_epoch = restored["start_epoch"]
        best_miou = restored["best_metric"]
        patience_counter = restored["patience_counter"]
        prior_elapsed_s = restored["elapsed_train_time_s"]
        history = restored["history"]
        if history:
            best_row = max(history, key=lambda r: r["val_mean_iou"])
            best_epoch = int(best_row["epoch"])
            best_metrics = dict(best_row)
            save_history_csv(history, run_dir / "history.csv")

        seed_best = Path(best_ckpt_seed) if best_ckpt_seed is not None else (Path(resume_from).parent / "best.pt")
        carry_over_best_checkpoint(seed_best, best_ckpt_path)

    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)

    cumulative_elapsed_s = float(prior_elapsed_s)
    if patience_counter < cfg.early_stopping_patience:
        for epoch in range(start_epoch, cfg.epochs + 1):
            t_ep0 = time.perf_counter()
            train_loss = train_one_epoch_semantic(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=target_device,
                scaler=scaler,
                use_amp=amp_enabled,
                grad_clip_norm=cfg.grad_clip_norm,
            )
            val_res = evaluate_semantic(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=target_device,
                use_amp=amp_enabled,
            )
            current_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step()
            epoch_time_s = time.perf_counter() - t_ep0
            cumulative_elapsed_s += epoch_time_s

            miou = float(val_res["mean_iou"])
            improved = miou > best_miou
            if improved:
                best_miou = miou
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1

            row = {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": round(train_loss, 6),
                "val_loss": round(float(val_res["loss"]), 6),
                "val_mean_iou": round(miou, 6),
                "val_pet_iou": round(float(val_res["pet_iou"]), 6),
                "val_background_iou": round(float(val_res["background_iou"]), 6),
                "val_border_iou": round(float(val_res["border_iou"]), 6),
                "val_pixel_accuracy": round(float(val_res["pixel_accuracy"]), 6),
                "epoch_time_s": round(epoch_time_s, 3),
                "cumulative_time_s": round(cumulative_elapsed_s, 3),
                "peak_gpu_mb": get_peak_gpu_memory_mb(target_device),
                "is_best": bool(improved),
            }
            if improved:
                best_metrics = dict(row)
            history.append(row)
            save_history_csv(history, run_dir / "history.csv")

            save_checkpoint(
                path=latest_ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_metric=best_miou,
                patience_counter=patience_counter,
                history=history,
                seed=cfg.seed,
                config=cfg.to_dict(),
                split_fingerprint=split_fingerprint,
                trial_id=cfg.trial_id,
                model_key="unet_resnet34",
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
                    best_metric=best_miou,
                    patience_counter=patience_counter,
                    history=history,
                    seed=cfg.seed,
                    config=cfg.to_dict(),
                    split_fingerprint=split_fingerprint,
                    trial_id=cfg.trial_id,
                    model_key="unet_resnet34",
                    elapsed_train_time_s=cumulative_elapsed_s,
                    dataloader_generator=generator,
                    is_smoke=effective_smoke,
                )

            print(
                f"[U-Net | {cfg.trial_id}] Epoch {epoch:02d}/{cfg.epochs:02d} | "
                f"train_loss={row['train_loss']:.4f} | val_mIoU={miou:.4f} | "
                f"pet_IoU={row['val_pet_iou']:.4f} | pix_acc={row['val_pixel_accuracy']:.4f} | "
                f"{epoch_time_s:.1f}s" + (" *BEST*" if improved else ""),
                flush=True,
            )

            if patience_counter >= cfg.early_stopping_patience:
                break

    total_train_time_s = cumulative_elapsed_s

    if best_ckpt_path.is_file():
        best_payload = torch.load(best_ckpt_path, map_location=target_device, weights_only=False)
        model.load_state_dict(best_payload["model_state_dict"])
    model.eval()
    sample_input = torch.randn(1, 3, cfg.image_size, cfg.image_size, device=target_device)
    inf_bench = benchmark_inference(
        forward_fn=lambda x: model(x),
        sample_inputs=[sample_input],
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
        "model_key": "unet_resnet34",
        "trial_id": cfg.trial_id,
        "split_fingerprint": split_fingerprint,
        "train_samples": int(len(train_ds)),
        "val_samples": int(len(val_ds)),
        "epochs_completed": int(len(history)),
        "best_epoch": int(best_epoch),
        "best_val_mean_iou": float(best_miou),
        "best_val_pet_iou": float(best_metrics.get("val_pet_iou", 0.0)),
        "best_val_background_iou": float(best_metrics.get("val_background_iou", 0.0)),
        "best_val_border_iou": float(best_metrics.get("val_border_iou", 0.0)),
        "best_val_pixel_accuracy": float(best_metrics.get("val_pixel_accuracy", 0.0)),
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


def run_semantic_lr_sweep(
    candidate_lrs: list[float] | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    output_dir: Path | None = None,
    splits_dir: Path | None = None,
    raw_dir: Path | None = None,
    seed_ledger_path: Path | None = None,
    previous_output_dirs: Sequence[str | Path] | None = None,
    train_limit: int | None = None,
    val_limit: int | None = None,
    pretrained: bool = True,
    is_smoke: bool = False,
) -> dict[str, Any]:
    """Sweep candidate learning rates for U-Net on VAL and select the best configuration."""
    effective_smoke = bool(is_smoke or train_limit is not None or val_limit is not None)
    defaults = load_defaults_config()["semantic_segmentation"]
    lrs = candidate_lrs if candidate_lrs is not None else defaults["candidate_lrs"]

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

    ledger_name = "smoke_semantic_ledger.jsonl" if effective_smoke else "semantic_ledger.jsonl"
    ledger = TrialLedger(
        ledger_path=paths.logs_dir / ledger_name,
        max_trials=16,
        seed_ledger_path=seed_ledger_path,
        allow_smoke=effective_smoke,
    )

    for idx, lr in enumerate(lrs):
        prefix = "smoke_" if effective_smoke else ""
        trial_id = f"{prefix}unet_r34_t{idx:02d}_lr{lr:.0e}"
        if ledger.has_completed_trial(trial_id):
            print(f"[SEMANTIC SKIP] {trial_id} already completed.", flush=True)
            continue

        cfg = SemanticTrainConfig(
            trial_id=trial_id,
            encoder_name=str(defaults["encoder_name"]),
            lr=float(lr),
            weight_decay=float(defaults["weight_decay"]),
            batch_size=int(batch_size or defaults["batch_size"]),
            epochs=int(epochs or defaults["epochs"]),
            early_stopping_patience=int(defaults["early_stopping_patience"]),
            image_size=int(defaults["image_size"]),
            use_amp=bool(defaults["use_amp"]),
            pretrained=bool(pretrained),
            seed=SEED,
        )
        rel_subpath = Path("semantic") / trial_id
        run_dir = paths.checkpoints_dir / rel_subpath
        resume_ckpt, best_seed = find_resumable_checkpoint(
            run_dir=run_dir,
            relative_trial_subpath=rel_subpath,
            previous_output_dirs=previous_output_dirs,
        )
        summary = run_semantic_trial(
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
                "model_key": "unet_resnet34",
                "status": "completed",
                "is_smoke": effective_smoke,
                "train_limit": train_limit,
                "val_limit": val_limit,
                "lr": float(lr),
                "batch_size": cfg.batch_size,
                "epochs_completed": summary["epochs_completed"],
                "best_epoch": summary["best_epoch"],
                "best_val_mean_iou": summary["best_val_mean_iou"],
                "best_val_pet_iou": summary["best_val_pet_iou"],
                "best_val_background_iou": summary["best_val_background_iou"],
                "best_val_border_iou": summary["best_val_border_iou"],
                "best_val_pixel_accuracy": summary["best_val_pixel_accuracy"],
                "training_time_s": summary["training_time_s"],
                "ms_per_image": summary["inference_benchmark"]["ms_per_image"],
                "best_checkpoint": summary["best_checkpoint"],
                "history_csv": summary["history_csv"],
                "summary_json": str(run_dir / "summary.json"),
            }
        )

    best_trial = ledger.get_best(metric_key="best_val_mean_iou")
    summary_name = "smoke_semantic_summary.json" if effective_smoke else "semantic_summary.json"
    out_summary = {
        "is_smoke": effective_smoke,
        "split_fingerprint": fingerprint,
        "best_val_trial": best_trial,
        "ledger_path": str(ledger.ledger_path),
    }
    with (paths.logs_dir / summary_name).open("w", encoding="utf-8") as fh:
        json.dump(out_summary, fh, indent=2)
    return out_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train U-Net ResNet-34 semantic segmentation on TRAIN/VAL.")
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

    run_semantic_lr_sweep(
        candidate_lrs=args.lrs,
        epochs=args.epochs,
        batch_size=args.batch_size,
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
