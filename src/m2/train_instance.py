"""Handwritten PyTorch training and validation loop for Mask R-CNN instance segmentation.

Milestone 2 Owner: Yassin Hussein Mustafa (2200843)

Specification:
- COCO-pretrained torchvision Mask R-CNN ResNet-50 FPN
- Single foreground class: pet (1), plus background (0)
- Instance masks and tight full-body bounding boxes derived from Oxford-IIIT Pet trimaps
- Configurable border policy: merge_border=False by default
- Built-in multi-task loss (classifier, box_reg, mask, objectness, rpn_box_reg)
- Validation-based LR and epoch selection using streaming RLE COCO Box AP & Mask AP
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
    load_defaults_config,
    resolve_device,
    resolve_m2_paths,
    set_full_seed,
)
from src.m2.data import (
    PetInstanceDataset,
    instance_collate_fn,
    load_m2_split,
    strip_non_tensor_targets,
    verify_m2_splits,
)
from src.m2.metrics import IncrementalCocoEvaluator, benchmark_inference
from src.m2.models import build_instance_model, checkpoint_uses_frozen_bn


@dataclass
class InstanceTrainConfig:
    """Hyperparameters for a Mask R-CNN instance segmentation run."""

    trial_id: str = "maskrcnn_r50_lr1e-4"
    lr: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 4
    epochs: int = 12
    early_stopping_patience: int = 4
    trainable_backbone_layers: int = 3
    merge_border: bool = DEFAULT_MERGE_BORDER
    mask_prob_threshold: float = 0.5
    grad_clip_norm: float = 5.0
    use_amp: bool = False  # FP32 default for numerical stability in RPN/RoI losses
    max_side: int | None = None
    pretrained: bool = True
    seed: int = SEED
    num_workers: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def train_one_epoch_instance(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
    grad_clip_norm: float = 5.0,
) -> dict[str, float]:
    """Run one handwritten training epoch using Mask R-CNN's built-in multi-task loss."""
    model.train()
    amp_enabled = bool(use_amp and device.type == "cuda")
    loss_totals: dict[str, float] = {
        "train_loss": 0.0,
        "loss_classifier": 0.0,
        "loss_box_reg": 0.0,
        "loss_mask": 0.0,
        "loss_objectness": 0.0,
        "loss_rpn_box_reg": 0.0,
    }
    num_batches = 0

    for images, raw_targets in loader:
        images_dev = [img.to(device) for img in images]
        targets_clean = strip_non_tensor_targets(raw_targets)
        targets_dev = [{k: v.to(device) for k, v in t.items()} for t in targets_clean]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            loss_dict = model(images_dev, targets_dev)
            total_loss = sum(loss_dict.values())

        if not torch.isfinite(total_loss):
            raise RuntimeError(f"Non-finite Mask R-CNN loss encountered: {loss_dict}")

        if scaler is not None and amp_enabled:
            scaler.scale(total_loss).backward()
            if grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()

        loss_totals["train_loss"] += float(total_loss.item())
        for k in ("loss_classifier", "loss_box_reg", "loss_mask", "loss_objectness", "loss_rpn_box_reg"):
            if k in loss_dict:
                loss_totals[k] += float(loss_dict[k].item())
        num_batches += 1

    denom = max(1, num_batches)
    return {k: v / denom for k, v in loss_totals.items()}


@torch.inference_mode()
def evaluate_instance(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    mask_prob_threshold: float = 0.5,
) -> dict[str, Any]:
    """Memory-efficient Mask R-CNN evaluation using incremental COCO RLE encoding.

    Full-resolution floating-point mask tensors are encoded into compact COCO RLE
    immediately per image and released so RAM remains bounded on full VAL/TEST sets.
    """
    model.eval()
    evaluator = IncrementalCocoEvaluator(mask_prob_threshold=mask_prob_threshold)
    num_images = 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for images, targets in loader:
        images_dev = [img.to(device) for img in images]
        outputs = model(images_dev)

        for img, target, pred in zip(images, targets, outputs):
            img_idx = int(target["image_id"].item())
            h, w = int(img.shape[1]), int(img.shape[2])
            evaluator.update(
                image_id=img_idx,
                height=h,
                width=w,
                gt_boxes=target["boxes"],
                gt_labels=target["labels"],
                gt_masks=target["masks"],
                pred_boxes=pred["boxes"],
                pred_scores=pred["scores"],
                pred_labels=pred["labels"],
                pred_masks=pred["masks"],
            )
            num_images += 1
        del images_dev, outputs

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    eval_time_s = time.perf_counter() - t0

    ap_metrics = evaluator.compute()
    ap_metrics["eval_time_s"] = round(eval_time_s, 3)
    ap_metrics["ms_per_image_eval"] = round(
        (eval_time_s * 1000.0) / max(1, num_images), 3
    )
    return ap_metrics


def run_instance_trial(
    cfg: InstanceTrainConfig,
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
    """Train and validate one Mask R-CNN instance segmentation trial on TRAIN/VAL."""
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

    train_ds = PetInstanceDataset(
        train_df,
        is_train=True,
        merge_border=cfg.merge_border,
        max_side=cfg.max_side,
    )
    val_ds = PetInstanceDataset(
        val_df,
        is_train=False,
        merge_border=cfg.merge_border,
        max_side=cfg.max_side,
    )

    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=instance_collate_fn,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, cfg.batch_size),
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=instance_collate_fn,
    )

    resume_use_frozen_bn: bool | None = None
    if resume_from is not None:
        # Inspect checkpoint state_dict on CPU first so we reconstruct the exact
        # FrozenBatchNorm2d (COCO_V1) vs BatchNorm2d architecture offline before
        # building the optimizer and restoring model + optimizer state_dicts.
        resume_probe = load_checkpoint(resume_from, map_location="cpu")
        resume_use_frozen_bn = checkpoint_uses_frozen_bn(resume_probe["model_state_dict"])
        del resume_probe

    model, arch_summary = build_instance_model(
        pretrained=cfg.pretrained if resume_from is None else False,
        num_classes=NUM_INSTANCE_CLASSES,
        trainable_backbone_layers=cfg.trainable_backbone_layers,
        use_frozen_bn=resume_use_frozen_bn,
    )
    model.to(target_device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.epochs), eta_min=cfg.lr * 0.05
    )
    amp_enabled = bool(cfg.use_amp and target_device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    start_epoch = 1
    best_mask_ap = -1.0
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
            expected_model_key="maskrcnn_resnet50_fpn",
            expected_trial_id=cfg.trial_id,
            expected_config=cfg.to_dict(),
            expected_is_smoke=effective_smoke,
            restore_rng=True,
            map_location=target_device,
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

        seed_best = Path(best_ckpt_seed) if best_ckpt_seed is not None else (Path(resume_from).parent / "best.pt")
        carry_over_best_checkpoint(seed_best, best_ckpt_path)

    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)

    cumulative_elapsed_s = float(prior_elapsed_s)
    if patience_counter < cfg.early_stopping_patience:
        for epoch in range(start_epoch, cfg.epochs + 1):
            t_ep0 = time.perf_counter()
            train_losses = train_one_epoch_instance(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                device=target_device,
                scaler=scaler,
                use_amp=amp_enabled,
                grad_clip_norm=cfg.grad_clip_norm,
            )
            val_ap = evaluate_instance(
                model=model,
                loader=val_loader,
                device=target_device,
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

            row = {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": round(train_losses["train_loss"], 6),
                "loss_classifier": round(train_losses["loss_classifier"], 6),
                "loss_box_reg": round(train_losses["loss_box_reg"], 6),
                "loss_mask": round(train_losses["loss_mask"], 6),
                "loss_objectness": round(train_losses["loss_objectness"], 6),
                "loss_rpn_box_reg": round(train_losses["loss_rpn_box_reg"], 6),
                "val_box_ap50": round(float(val_ap["box_ap50"]), 6),
                "val_box_ap50_95": round(float(val_ap["box_ap50_95"]), 6),
                "val_mask_ap50": round(float(val_ap["mask_ap50"]), 6),
                "val_mask_ap50_95": round(mask_ap, 6),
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
                best_metric=best_mask_ap,
                patience_counter=patience_counter,
                history=history,
                seed=cfg.seed,
                config=cfg.to_dict(),
                split_fingerprint=split_fingerprint,
                trial_id=cfg.trial_id,
                model_key="maskrcnn_resnet50_fpn",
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
                    best_metric=best_mask_ap,
                    patience_counter=patience_counter,
                    history=history,
                    seed=cfg.seed,
                    config=cfg.to_dict(),
                    split_fingerprint=split_fingerprint,
                    trial_id=cfg.trial_id,
                    model_key="maskrcnn_resnet50_fpn",
                    elapsed_train_time_s=cumulative_elapsed_s,
                    dataloader_generator=generator,
                    is_smoke=effective_smoke,
                )

            print(
                f"[Mask R-CNN | {cfg.trial_id}] Epoch {epoch:02d}/{cfg.epochs:02d} | "
                f"train_loss={row['train_loss']:.4f} | box_AP50={row['val_box_ap50']:.4f} | "
                f"mask_AP50={row['val_mask_ap50']:.4f} | mask_AP={mask_ap:.4f} | "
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
    sample_img, _ = val_ds[0]
    sample_batch = [sample_img.to(target_device)]
    inf_bench = benchmark_inference(
        forward_fn=lambda imgs: model(imgs),
        sample_inputs=[sample_batch],
        device=target_device,
        warmup_runs=1 if effective_smoke else 3,
        timed_runs=3 if effective_smoke else 20,
        batch_size=1,
    )

    summary = {
        "status": "completed",
        "is_smoke": effective_smoke,
        "train_limit": train_limit,
        "val_limit": val_limit,
        "model_key": "maskrcnn_resnet50_fpn",
        "trial_id": cfg.trial_id,
        "split_fingerprint": split_fingerprint,
        "merge_border": bool(cfg.merge_border),
        "train_samples": int(len(train_ds)),
        "val_samples": int(len(val_ds)),
        "epochs_completed": int(len(history)),
        "best_epoch": int(best_epoch),
        "best_val_box_ap50": float(best_metrics.get("val_box_ap50", 0.0)),
        "best_val_box_ap50_95": float(best_metrics.get("val_box_ap50_95", 0.0)),
        "best_val_mask_ap50": float(best_metrics.get("val_mask_ap50", 0.0)),
        "best_val_mask_ap50_95": float(best_mask_ap),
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


def run_instance_lr_sweep(
    candidate_lrs: list[float] | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    merge_border: bool = DEFAULT_MERGE_BORDER,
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
    """Sweep candidate learning rates for Mask R-CNN on VAL and select the best configuration."""
    effective_smoke = bool(is_smoke or train_limit is not None or val_limit is not None)
    defaults = load_defaults_config()["instance_segmentation"]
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

    ledger_name = "smoke_instance_ledger.jsonl" if effective_smoke else "instance_ledger.jsonl"
    ledger = TrialLedger(
        ledger_path=paths.logs_dir / ledger_name,
        max_trials=12,
        seed_ledger_path=seed_ledger_path,
        allow_smoke=effective_smoke,
    )

    for idx, lr in enumerate(lrs):
        prefix = "smoke_" if effective_smoke else ""
        trial_id = f"{prefix}maskrcnn_r50_t{idx:02d}_lr{lr:.0e}"
        if ledger.has_completed_trial(trial_id):
            print(f"[INSTANCE SKIP] {trial_id} already completed.", flush=True)
            continue

        cfg = InstanceTrainConfig(
            trial_id=trial_id,
            lr=float(lr),
            weight_decay=float(defaults["weight_decay"]),
            batch_size=int(batch_size or defaults["batch_size"]),
            epochs=int(epochs or defaults["epochs"]),
            early_stopping_patience=int(defaults["early_stopping_patience"]),
            trainable_backbone_layers=int(defaults["trainable_backbone_layers"]),
            merge_border=bool(merge_border),
            mask_prob_threshold=float(defaults["mask_prob_threshold"]),
            grad_clip_norm=float(defaults["grad_clip_norm"]),
            use_amp=bool(defaults["use_amp"]),
            pretrained=bool(pretrained),
            seed=SEED,
        )
        rel_subpath = Path("instance") / trial_id
        run_dir = paths.checkpoints_dir / rel_subpath
        resume_ckpt, best_seed = find_resumable_checkpoint(
            run_dir=run_dir,
            relative_trial_subpath=rel_subpath,
            previous_output_dirs=previous_output_dirs,
        )
        summary = run_instance_trial(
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
                "model_key": "maskrcnn_resnet50_fpn",
                "status": "completed",
                "is_smoke": effective_smoke,
                "train_limit": train_limit,
                "val_limit": val_limit,
                "lr": float(lr),
                "batch_size": cfg.batch_size,
                "merge_border": bool(merge_border),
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

    best_trial = ledger.get_best(metric_key="best_val_mask_ap50_95")
    summary_name = "smoke_instance_summary.json" if effective_smoke else "instance_summary.json"
    out_summary = {
        "is_smoke": effective_smoke,
        "split_fingerprint": fingerprint,
        "merge_border": bool(merge_border),
        "best_val_trial": best_trial,
        "ledger_path": str(ledger.ledger_path),
    }
    with (paths.logs_dir / summary_name).open("w", encoding="utf-8") as fh:
        json.dump(out_summary, fh, indent=2)
    return out_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Mask R-CNN instance segmentation on TRAIN/VAL.")
    parser.add_argument("--lrs", type=float, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--merge-border", action="store_true", default=DEFAULT_MERGE_BORDER)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--raw-dir", type=str, default=None)
    parser.add_argument("--splits-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed-ledger", type=str, default=None)
    parser.add_argument("--prev-outputs", type=str, nargs="*", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    run_instance_lr_sweep(
        candidate_lrs=args.lrs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        merge_border=args.merge_border,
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
