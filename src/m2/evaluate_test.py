"""Explicit one-time final TEST evaluation with cryptographic cache integrity verification.

Milestone 2 Owners: Yasmine Ahmad Fergany (2200797 — Classifier & Frozen Manifest Eval) & Yassin Hussein Mustafa (2200843 — Segmentation Eval Pair)

Anti-leakage & integrity protocol:
1. All model selection, early stopping, and HPO decisions MUST be finalized on VAL first
   and written into ``frozen_eval_manifest.json``.
2. ``evaluate_frozen_models_on_test`` is the ONLY entrypoint that passes ``allow_test=True``.
3. Every cached TEST result records a full ``cache_identity`` containing:
   - ``checkpoint_sha256``
   - ``split_fingerprint``
   - ``ordered_image_ids_sha256``
   - ``num_images`` and ``is_official_test``
   - ``model_key`` and ``model_config``
   - ``eval_settings``
4. Incompatible caches raise a clear ``ValueError`` instead of silently reusing stale
   predictions or automatically repeating official TEST evaluation.
5. Partial TEST subsets are rejected by default and NEVER stored in official cache or
   treated as official TEST results.
6. Mask R-CNN evaluation uses ``IncrementalCocoEvaluator`` (streaming RLE) to keep RAM low.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from src.m2.checkpoints import compute_file_sha256, load_checkpoint
from src.m2.config import (
    CLASSIFIER_IMAGE_SIZE,
    DEFAULT_MERGE_BORDER,
    NUM_CLASSES,
    NUM_INSTANCE_CLASSES,
    NUM_SEMANTIC_CLASSES,
    SEMANTIC_IMAGE_SIZE,
    clear_gpu_memory,
    get_hardware_and_versions,
    resolve_device,
    resolve_m2_paths,
)
from src.m2.data import (
    PetClassificationDataset,
    PetInstanceDataset,
    PetSemanticDataset,
    build_classification_transforms,
    instance_collate_fn,
    load_m2_split,
    verify_m2_splits,
)
from src.m2.metrics import (
    IncrementalCocoEvaluator,
    SemanticMetricsAccumulator,
    combine_instance_pet_mask,
    compare_semantic_vs_instance_pet_iou,
    compute_classification_metrics,
)
from src.m2.models import (
    build_classifier,
    build_instance_model,
    build_semantic_model,
    checkpoint_uses_frozen_bn,
)


def compute_image_ids_sha256(image_ids: Sequence[str]) -> str:
    """Hash ordered image IDs so cache verification guarantees identical sample order."""
    h = hashlib.sha256()
    for img_id in image_ids:
        h.update(f"{img_id}\n".encode("utf-8"))
    return h.hexdigest()


def _normalize_model_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical architecture/inference-relevant model config fields."""
    keys = (
        "model_key",
        "encoder_name",
        "dropout",
        "freeze_stage",
        "image_size",
        "merge_border",
        "trainable_backbone_layers",
        "max_side",
    )
    return {k: cfg[k] for k in keys if k in cfg}


def validate_and_load_cache(
    cache_json: Path,
    expected_identity: dict[str, Any],
    expected_npz_path: Path | None = None,
    expected_image_ids: Sequence[str] | None = None,
    force: bool = False,
) -> dict[str, Any] | None:
    """Validate an existing TEST cache against ``expected_identity``.

    Behavior:
    - If ``cache_json`` does not exist or ``force=True``: returns ``None`` (caller runs eval).
    - If ``cache_json`` exists and ALL identity fields + paired ``.npz`` match: returns cached dict.
    - If ``cache_json`` exists and ANY field mismatches (or ``cache_identity`` is missing):
      raises ``ValueError`` with a detailed diff instead of silently reusing stale results
      or automatically repeating official TEST evaluation.
    """
    if not cache_json.is_file() or force:
        return None

    with cache_json.open("r", encoding="utf-8") as fh:
        cached = json.load(fh)

    stored_id = cached.get("cache_identity")
    if not isinstance(stored_id, dict):
        raise ValueError(
            f"Incompatible TEST cache at '{cache_json}': missing required 'cache_identity' block. "
            "Remove the stale cache or rerun explicitly with force=True."
        )

    mismatches: list[str] = []
    for key, exp_val in expected_identity.items():
        got_val = stored_id.get(key)
        if got_val != exp_val:
            mismatches.append(f"{key}: expected={exp_val!r} vs cached={got_val!r}")

    if expected_npz_path is not None:
        if not expected_npz_path.is_file():
            mismatches.append(f"paired prediction archive missing: {expected_npz_path}")
        elif expected_image_ids is not None:
            with np.load(expected_npz_path) as data:
                if "image_ids" not in data:
                    mismatches.append(f"paired archive '{expected_npz_path}' missing 'image_ids'")
                else:
                    cached_ids = [str(x) for x in data["image_ids"].tolist()]
                    if cached_ids != [str(x) for x in expected_image_ids]:
                        mismatches.append(
                            f"paired archive image_ids mismatch (len {len(cached_ids)} vs {len(expected_image_ids)})"
                        )

    if mismatches:
        raise ValueError(
            f"Incompatible TEST cache detected at '{cache_json}'. Refusing to silently reuse "
            "stale metrics or automatically repeat official TEST evaluation. Mismatches:\n  - "
            + "\n  - ".join(mismatches)
            + "\nResolve the checkpoint/config mismatch or explicitly pass force=True to overwrite."
        )

    return cached


def _assert_not_smoke_checkpoint(payload: dict[str, Any], ckpt_path: Path, is_official_test: bool) -> None:
    if is_official_test and bool(payload.get("is_smoke", False)):
        raise ValueError(
            f"Refusing to run official TEST evaluation on smoke checkpoint '{ckpt_path}'."
        )


def build_frozen_eval_manifest(
    output_path: Path,
    split_fingerprint: str,
    initial_classifier_checkpoints: dict[str, str],
    initial_classifier_trial_ids: dict[str, str] | None = None,
    tuned_winner_info: dict[str, Any] | None = None,
    semantic_checkpoint: str | None = None,
    semantic_trial_id: str | None = None,
    instance_checkpoint: str | None = None,
    instance_trial_id: str | None = None,
    merge_border: bool = DEFAULT_MERGE_BORDER,
    score_threshold: float = 0.5,
    mask_prob_threshold: float = 0.5,
    multi_detection_policy: str = "union",
) -> dict[str, Any]:
    """Create and save the frozen evaluation manifest locking all VAL choices before TEST."""
    manifest: dict[str, Any] = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_fingerprint": split_fingerprint,
        "initial_classifiers": initial_classifier_checkpoints,
        "initial_classifier_trial_ids": initial_classifier_trial_ids or {},
        "tuned_winner": tuned_winner_info,
        "semantic_segmentation": {
            "checkpoint": semantic_checkpoint,
            "trial_id": semantic_trial_id,
            "image_size": SEMANTIC_IMAGE_SIZE,
        }
        if semantic_checkpoint
        else None,
        "instance_segmentation": {
            "checkpoint": instance_checkpoint,
            "trial_id": instance_trial_id,
            "merge_border": bool(merge_border),
            "score_threshold": float(score_threshold),
            "mask_prob_threshold": float(mask_prob_threshold),
            "multi_detection_policy": str(multi_detection_policy),
        }
        if instance_checkpoint
        else None,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


@torch.inference_mode()
def evaluate_single_classifier_on_test(
    tag: str,
    model_key: str,
    ckpt_path: Path,
    test_df: Any,
    cache_dir: Path,
    device: torch.device,
    split_fingerprint: str,
    expected_trial_id: str | None = None,
    is_official_test: bool = True,
    batch_size: int = 32,
    force: bool = False,
) -> dict[str, Any]:
    """Evaluate one frozen classifier checkpoint on TEST once with strict cache & winner verification."""
    ckpt_path = Path(ckpt_path)
    ckpt_sha256 = compute_file_sha256(ckpt_path)
    payload = load_checkpoint(ckpt_path, map_location="cpu")
    _assert_not_smoke_checkpoint(payload, ckpt_path, is_official_test=is_official_test)
    if payload.get("split_fingerprint") and payload["split_fingerprint"] != split_fingerprint:
        raise ValueError(
            f"Checkpoint '{ckpt_path}' split_fingerprint does not match current splits!"
        )
    if expected_trial_id is not None and payload.get("trial_id") != expected_trial_id:
        raise ValueError(
            f"Evaluated checkpoint '{ckpt_path}' trial_id '{payload.get('trial_id')}' does NOT "
            f"match selected VAL winner '{expected_trial_id}'!"
        )

    cfg = dict(payload.get("config", {}))
    expected_ids = [str(x) for x in test_df["image_id"].tolist()]
    expected_identity = {
        "tag": tag,
        "model_key": model_key,
        "checkpoint_sha256": ckpt_sha256,
        "split_fingerprint": split_fingerprint,
        "ordered_image_ids_sha256": compute_image_ids_sha256(expected_ids),
        "num_images": int(len(expected_ids)),
        "is_official_test": bool(is_official_test),
        "model_config": _normalize_model_config(cfg),
        "eval_settings": {
            "image_size": int(cfg.get("image_size", CLASSIFIER_IMAGE_SIZE)),
        },
    }

    cache_json = cache_dir / f"test_classifier_{tag}.json"
    preds_npz = cache_dir / f"test_classifier_{tag}_preds.npz"
    cached = validate_and_load_cache(
        cache_json=cache_json,
        expected_identity=expected_identity,
        expected_npz_path=preds_npz,
        expected_image_ids=expected_ids,
        force=force,
    )
    if cached is not None:
        print(f"[TEST CACHE HIT - VERIFIED] Classifier '{tag}' ({ckpt_sha256[:10]}).", flush=True)
        return cached

    model, arch_summary = build_classifier(
        model_key=model_key,
        num_classes=NUM_CLASSES,
        pretrained=False,
        dropout=float(cfg.get("dropout", 0.2)),
        freeze_stage=str(cfg.get("freeze_stage", "early")),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()

    ds = PetClassificationDataset(
        test_df,
        transform=build_classification_transforms(
            is_train=False, image_size=int(cfg.get("image_size", CLASSIFIER_IMAGE_SIZE))
        ),
        return_id=True,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    y_true_list: list[np.ndarray] = []
    y_pred_list: list[np.ndarray] = []
    conf_list: list[np.ndarray] = []
    image_ids: list[str] = []

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for images, labels, ids in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits.float(), dim=1)
        preds = probs.argmax(dim=1)
        y_true_list.append(labels.numpy())
        y_pred_list.append(preds.cpu().numpy())
        conf_list.append(probs.max(dim=1).values.cpu().numpy())
        image_ids.extend(list(ids))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0

    y_true = np.concatenate(y_true_list)
    y_pred = np.concatenate(y_pred_list)
    max_conf = np.concatenate(conf_list)
    metrics = compute_classification_metrics(y_true, y_pred, num_classes=NUM_CLASSES)

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        preds_npz,
        image_ids=np.array(image_ids),
        y_true=y_true,
        y_pred=y_pred,
        max_confidence=max_conf,
        confusion_matrix=metrics["confusion_matrix"],
    )

    result = {
        "tag": tag,
        "model_key": model_key,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha256,
        "split": "TEST",
        "is_official_test": bool(is_official_test),
        "num_images": int(len(y_true)),
        "test_accuracy": float(metrics["accuracy"]),
        "test_macro_f1": float(metrics["macro_f1"]),
        "total_eval_time_s": round(elapsed_s, 3),
        "ms_per_image": round((elapsed_s * 1000.0) / max(1, len(y_true)), 4),
        "architecture": arch_summary.to_dict(),
        "config": cfg,
        "cache_identity": expected_identity,
        "preds_npz": str(preds_npz),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_info": get_hardware_and_versions(),
    }
    with cache_json.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    del model, payload
    clear_gpu_memory()
    return result


@torch.inference_mode()
def evaluate_segmentation_pair_on_test(
    semantic_ckpt: Path | None,
    instance_ckpt: Path | None,
    test_df: Any,
    cache_dir: Path,
    device: torch.device,
    split_fingerprint: str,
    expected_semantic_trial_id: str | None = None,
    expected_instance_trial_id: str | None = None,
    is_official_test: bool = True,
    merge_border: bool = DEFAULT_MERGE_BORDER,
    score_threshold: float = 0.5,
    mask_prob_threshold: float = 0.5,
    multi_detection_policy: str = "union",
    batch_size_semantic: int = 16,
    force: bool = False,
) -> dict[str, Any]:
    """Evaluate frozen semantic and/or instance models on TEST with streaming RLE & cache checks."""
    results: dict[str, Any] = {}
    image_ids = [str(x) for x in test_df["image_id"].tolist()]
    ids_sha256 = compute_image_ids_sha256(image_ids)

    sem_preds_256: list[np.ndarray] = []
    sem_ckpt_sha: str | None = None
    inst_ckpt_sha: str | None = None

    # 1. Semantic Segmentation (U-Net) on TEST
    sem_cache_json = cache_dir / "test_semantic_unet.json"
    sem_preds_npz = cache_dir / "test_semantic_preds_256.npz"
    if semantic_ckpt is not None:
        semantic_ckpt = Path(semantic_ckpt)
        sem_ckpt_sha = compute_file_sha256(semantic_ckpt)
        sem_payload = load_checkpoint(semantic_ckpt, map_location="cpu")
        _assert_not_smoke_checkpoint(sem_payload, semantic_ckpt, is_official_test=is_official_test)
        if expected_semantic_trial_id is not None and sem_payload.get("trial_id") != expected_semantic_trial_id:
            raise ValueError(
                f"Semantic checkpoint trial_id '{sem_payload.get('trial_id')}' does NOT match "
                f"selected VAL winner '{expected_semantic_trial_id}'!"
            )
        sem_cfg = dict(sem_payload.get("config", {}))

        sem_identity = {
            "model_key": "unet_resnet34",
            "checkpoint_sha256": sem_ckpt_sha,
            "split_fingerprint": split_fingerprint,
            "ordered_image_ids_sha256": ids_sha256,
            "num_images": int(len(image_ids)),
            "is_official_test": bool(is_official_test),
            "model_config": _normalize_model_config(sem_cfg),
            "eval_settings": {"image_size": SEMANTIC_IMAGE_SIZE},
        }
        cached_sem = validate_and_load_cache(
            cache_json=sem_cache_json,
            expected_identity=sem_identity,
            expected_npz_path=sem_preds_npz,
            expected_image_ids=image_ids,
            force=force,
        )
        if cached_sem is not None:
            print(f"[TEST CACHE HIT - VERIFIED] Semantic U-Net ({sem_ckpt_sha[:10]}).", flush=True)
            results["semantic"] = cached_sem
            with np.load(sem_preds_npz) as npz_d:
                sem_preds_256 = list(npz_d["preds"])
        else:
            model, arch_summary = build_semantic_model(
                encoder_name=str(sem_cfg.get("encoder_name", "resnet34")),
                pretrained=False,
                num_classes=NUM_SEMANTIC_CLASSES,
            )
            model.load_state_dict(sem_payload["model_state_dict"])
            model.to(device)
            model.eval()

            ds = PetSemanticDataset(test_df, image_size=SEMANTIC_IMAGE_SIZE, is_train=False)
            loader = DataLoader(ds, batch_size=batch_size_semantic, shuffle=False, num_workers=0)
            acc = SemanticMetricsAccumulator(num_classes=NUM_SEMANTIC_CLASSES)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for images, masks in loader:
                images = images.to(device, non_blocking=True)
                logits = model(images)
                preds = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
                acc.update(preds, masks)
                for p in preds:
                    sem_preds_256.append(p)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_s = time.perf_counter() - t0

            sem_metrics = acc.compute()
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                sem_preds_npz,
                image_ids=np.array(image_ids),
                preds=np.stack(sem_preds_256, axis=0),
            )
            sem_out = {
                "model_key": "unet_resnet34",
                "checkpoint": str(semantic_ckpt),
                "checkpoint_sha256": sem_ckpt_sha,
                "split": "TEST",
                "is_official_test": bool(is_official_test),
                "num_images": int(len(image_ids)),
                "test_mean_iou": float(sem_metrics["mean_iou"]),
                "test_pet_iou": float(sem_metrics["pet_iou"]),
                "test_background_iou": float(sem_metrics["background_iou"]),
                "test_border_iou": float(sem_metrics["border_iou"]),
                "test_pixel_accuracy": float(sem_metrics["pixel_accuracy"]),
                "total_eval_time_s": round(elapsed_s, 3),
                "ms_per_image": round((elapsed_s * 1000.0) / max(1, len(image_ids)), 4),
                "architecture": arch_summary.to_dict(),
                "cache_identity": sem_identity,
                "preds_npz": str(sem_preds_npz),
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "runtime_info": get_hardware_and_versions(),
            }
            with sem_cache_json.open("w", encoding="utf-8") as fh:
                json.dump(sem_out, fh, indent=2)
            results["semantic"] = sem_out

            del model
            clear_gpu_memory()
        del sem_payload

    # 2. Instance Segmentation (Mask R-CNN) on TEST using IncrementalCocoEvaluator
    inst_cache_json = cache_dir / "test_instance_maskrcnn.json"
    inst_preds_npz = cache_dir / "test_instance_pet_masks_256.npz"
    inst_pet_masks_256: list[np.ndarray] = []
    inst_det_counts: list[int] = []

    if instance_ckpt is not None:
        instance_ckpt = Path(instance_ckpt)
        inst_ckpt_sha = compute_file_sha256(instance_ckpt)
        inst_payload = load_checkpoint(instance_ckpt, map_location="cpu")
        _assert_not_smoke_checkpoint(inst_payload, instance_ckpt, is_official_test=is_official_test)
        if expected_instance_trial_id is not None and inst_payload.get("trial_id") != expected_instance_trial_id:
            raise ValueError(
                f"Instance checkpoint trial_id '{inst_payload.get('trial_id')}' does NOT match "
                f"selected VAL winner '{expected_instance_trial_id}'!"
            )
        inst_cfg = dict(inst_payload.get("config", {}))

        inst_identity = {
            "model_key": "maskrcnn_resnet50_fpn",
            "checkpoint_sha256": inst_ckpt_sha,
            "split_fingerprint": split_fingerprint,
            "ordered_image_ids_sha256": ids_sha256,
            "num_images": int(len(image_ids)),
            "is_official_test": bool(is_official_test),
            "model_config": _normalize_model_config(inst_cfg),
            "eval_settings": {
                "merge_border": bool(merge_border),
                "score_threshold": float(score_threshold),
                "mask_prob_threshold": float(mask_prob_threshold),
                "multi_detection_policy": str(multi_detection_policy),
                "eval_size": SEMANTIC_IMAGE_SIZE,
            },
        }
        cached_inst = validate_and_load_cache(
            cache_json=inst_cache_json,
            expected_identity=inst_identity,
            expected_npz_path=inst_preds_npz,
            expected_image_ids=image_ids,
            force=force,
        )
        if cached_inst is not None:
            print(f"[TEST CACHE HIT - VERIFIED] Instance Mask R-CNN ({inst_ckpt_sha[:10]}).", flush=True)
            results["instance"] = cached_inst
            with np.load(inst_preds_npz) as loaded_inst:
                inst_pet_masks_256 = list(loaded_inst["pet_masks"])
                inst_det_counts = loaded_inst["det_counts"].tolist()
        else:
            use_frozen_bn = checkpoint_uses_frozen_bn(inst_payload["model_state_dict"])
            model, arch_summary = build_instance_model(
                pretrained=False,
                num_classes=NUM_INSTANCE_CLASSES,
                trainable_backbone_layers=int(inst_cfg.get("trainable_backbone_layers", 3)),
                use_frozen_bn=use_frozen_bn,
                frozen_bn_eps=0.0,
            )
            model.load_state_dict(inst_payload["model_state_dict"], strict=True)
            model.to(device)
            model.eval()

            ds = PetInstanceDataset(
                test_df,
                is_train=False,
                merge_border=merge_border,
                max_side=inst_cfg.get("max_side"),
            )
            loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0, collate_fn=instance_collate_fn)

            # Streaming RLE COCO evaluator — never holds full-res float masks across dataset!
            coco_eval = IncrementalCocoEvaluator(mask_prob_threshold=mask_prob_threshold)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            for images, targets in loader:
                images_dev = [img.to(device) for img in images]
                outputs = model(images_dev)
                for img, target, pred in zip(images, targets, outputs):
                    img_idx = int(target["image_id"].item())
                    h, w = int(img.shape[1]), int(img.shape[2])
                    boxes_cpu = pred["boxes"].detach().cpu()
                    scores_cpu = pred["scores"].detach().cpu()
                    labels_cpu = pred["labels"].detach().cpu()
                    masks_cpu = pred["masks"].detach().cpu()

                    coco_eval.update(
                        image_id=img_idx,
                        height=h,
                        width=w,
                        gt_boxes=target["boxes"],
                        gt_labels=target["labels"],
                        gt_masks=target["masks"],
                        pred_boxes=boxes_cpu,
                        pred_scores=scores_cpu,
                        pred_labels=labels_cpu,
                        pred_masks=masks_cpu,
                    )
                    pet_bin_256, n_det = combine_instance_pet_mask(
                        pred_masks=masks_cpu.numpy(),
                        pred_scores=scores_cpu.numpy(),
                        pred_labels=labels_cpu.numpy(),
                        target_hw=(SEMANTIC_IMAGE_SIZE, SEMANTIC_IMAGE_SIZE),
                        score_threshold=score_threshold,
                        mask_prob_threshold=mask_prob_threshold,
                        multi_detection_policy=multi_detection_policy,
                    )
                    inst_pet_masks_256.append(pet_bin_256)
                    inst_det_counts.append(n_det)
                    del boxes_cpu, scores_cpu, labels_cpu, masks_cpu
                del images_dev, outputs

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_s = time.perf_counter() - t0

            ap_metrics = coco_eval.compute()
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                inst_preds_npz,
                image_ids=np.array(image_ids),
                pet_masks=np.stack(inst_pet_masks_256, axis=0),
                det_counts=np.array(inst_det_counts, dtype=np.int32),
            )
            inst_out = {
                "model_key": "maskrcnn_resnet50_fpn",
                "checkpoint": str(instance_ckpt),
                "checkpoint_sha256": inst_ckpt_sha,
                "split": "TEST",
                "is_official_test": bool(is_official_test),
                "merge_border": bool(merge_border),
                "score_threshold": float(score_threshold),
                "mask_prob_threshold": float(mask_prob_threshold),
                "multi_detection_policy": str(multi_detection_policy),
                "num_images": int(len(image_ids)),
                "test_box_ap50": float(ap_metrics["box_ap50"]),
                "test_box_ap50_95": float(ap_metrics["box_ap50_95"]),
                "test_mask_ap50": float(ap_metrics["mask_ap50"]),
                "test_mask_ap50_95": float(ap_metrics["mask_ap50_95"]),
                "total_eval_time_s": round(elapsed_s, 3),
                "ms_per_image": round((elapsed_s * 1000.0) / max(1, len(image_ids)), 4),
                "backbone_norm_layer": "FrozenBatchNorm2d" if use_frozen_bn else "BatchNorm2d",
                "frozen_bn_eps": 0.0 if use_frozen_bn else None,
                "architecture": arch_summary.to_dict(),
                "cache_identity": inst_identity,
                "preds_npz": str(inst_preds_npz),
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "runtime_info": get_hardware_and_versions(),
            }
            with inst_cache_json.open("w", encoding="utf-8") as fh:
                json.dump(inst_out, fh, indent=2)
            results["instance"] = inst_out

            del model
            clear_gpu_memory()
        del inst_payload

    # 3. Matched Pet-Class IoU Comparison on Identical TEST Image IDs
    if sem_preds_256 and inst_pet_masks_256:
        comp_json = cache_dir / "test_semantic_vs_instance_pet_iou.json"
        comp_identity = {
            "semantic_checkpoint_sha256": sem_ckpt_sha,
            "instance_checkpoint_sha256": inst_ckpt_sha,
            "split_fingerprint": split_fingerprint,
            "ordered_image_ids_sha256": ids_sha256,
            "num_images": int(len(image_ids)),
            "is_official_test": bool(is_official_test),
            "eval_settings": {
                "merge_border": bool(merge_border),
                "score_threshold": float(score_threshold),
                "mask_prob_threshold": float(mask_prob_threshold),
                "multi_detection_policy": str(multi_detection_policy),
                "eval_size": SEMANTIC_IMAGE_SIZE,
            },
        }
        cached_comp = validate_and_load_cache(
            cache_json=comp_json,
            expected_identity=comp_identity,
            force=force,
        )
        if cached_comp is not None:
            results["pet_iou_comparison"] = cached_comp
        else:
            gt_trimaps_256: list[np.ndarray] = []
            for _, row in test_df.iterrows():
                with Image.open(row["abs_mask_path"]) as m:
                    m_256 = m.convert("L").resize(
                        (SEMANTIC_IMAGE_SIZE, SEMANTIC_IMAGE_SIZE), resample=Image.NEAREST
                    )
                    gt_trimaps_256.append(np.asarray(m_256, dtype=np.uint8))

            comparison = compare_semantic_vs_instance_pet_iou(
                image_ids=image_ids,
                gt_trimaps_256=gt_trimaps_256,
                semantic_preds_256=sem_preds_256,
                instance_pet_masks_256=inst_pet_masks_256,
                instance_detection_counts=inst_det_counts,
                merge_border=merge_border,
                eval_size=SEMANTIC_IMAGE_SIZE,
            )
            comparison["is_official_test"] = bool(is_official_test)
            comparison["cache_identity"] = comp_identity
            with comp_json.open("w", encoding="utf-8") as fh:
                json.dump(comparison, fh, indent=2)
            results["pet_iou_comparison"] = comparison

    return results


def evaluate_frozen_models_on_test(
    frozen_manifest_path: Path,
    output_dir: Path | None = None,
    splits_dir: Path | None = None,
    raw_dir: Path | None = None,
    device: str | torch.device | None = None,
    test_limit: int | None = None,
    allow_partial_test: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Run the explicit one-time TEST evaluation for every model listed in frozen_eval_manifest.json.

    Partial TEST subsets (``test_limit is not None``) are rejected unless ``allow_partial_test=True``
    and are NEVER written to the official ``final_test_cache/`` directory or marked official.
    """
    with Path(frozen_manifest_path).open("r", encoding="utf-8") as fh:
        frozen = json.load(fh)

    paths = resolve_m2_paths(raw_dir=raw_dir, splits_dir=splits_dir, output_dir=output_dir)
    paths.ensure_writable_dirs()

    split_manifest = verify_m2_splits(
        splits_dir=paths.splits_dir,
        raw_dir=paths.raw_dir,
        check_files=True,
    )
    split_fp = split_manifest["split_fingerprint_sha256"]
    official_test_count = int(split_manifest["split_counts"]["test"])

    if frozen.get("split_fingerprint") and frozen["split_fingerprint"] != split_fp:
        raise ValueError(
            "Split fingerprint mismatch! Frozen evaluation manifest does not match current splits."
        )

    if test_limit is not None and not allow_partial_test:
        raise ValueError(
            f"Refusing partial TEST evaluation (test_limit={test_limit}) for official results. "
            "Official TEST must cover all 3,669 images. Pass allow_partial_test=True only for "
            "isolated synthetic/debug tests."
        )

    test_df = load_m2_split(
        "test",
        splits_dir=paths.splits_dir,
        raw_dir=paths.raw_dir,
        allow_test=True,
        limit=test_limit,
    )
    is_official_test = (test_limit is None) and (len(test_df) == official_test_count)
    if not is_official_test and not allow_partial_test:
        raise ValueError(
            f"Loaded TEST set has {len(test_df)} samples, expected full official count {official_test_count}."
        )

    target_device = resolve_device(device)
    cache_dir = (
        paths.final_test_cache_dir
        if is_official_test
        else (paths.final_test_cache_dir / "partial_debug_cache")
    )
    cache_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "is_official_test": bool(is_official_test),
        "split_fingerprint": split_fp,
        "official_test_count": official_test_count,
        "test_samples": int(len(test_df)),
        "ordered_image_ids_sha256": compute_image_ids_sha256(test_df["image_id"].tolist()),
        "initial_classifiers": {},
        "tuned_winner": None,
        "segmentation": {},
    }

    init_trial_ids = frozen.get("initial_classifier_trial_ids") or {}
    for model_key, ckpt_str in (frozen.get("initial_classifiers") or {}).items():
        if ckpt_str:
            summary["initial_classifiers"][model_key] = evaluate_single_classifier_on_test(
                tag=f"initial_{model_key}",
                model_key=model_key,
                ckpt_path=Path(ckpt_str),
                test_df=test_df,
                cache_dir=cache_dir,
                device=target_device,
                split_fingerprint=split_fp,
                expected_trial_id=init_trial_ids.get(model_key),
                is_official_test=is_official_test,
                force=force,
            )

    tuned = frozen.get("tuned_winner")
    if tuned and tuned.get("checkpoint"):
        summary["tuned_winner"] = evaluate_single_classifier_on_test(
            tag=f"hpo_winner_{tuned['model_key']}",
            model_key=str(tuned["model_key"]),
            ckpt_path=Path(tuned["checkpoint"]),
            test_df=test_df,
            cache_dir=cache_dir,
            device=target_device,
            split_fingerprint=split_fp,
            expected_trial_id=tuned.get("trial_id"),
            is_official_test=is_official_test,
            force=force,
        )

    sem_cfg = frozen.get("semantic_segmentation") or {}
    inst_cfg = frozen.get("instance_segmentation") or {}
    if sem_cfg.get("checkpoint") or inst_cfg.get("checkpoint"):
        summary["segmentation"] = evaluate_segmentation_pair_on_test(
            semantic_ckpt=Path(sem_cfg["checkpoint"]) if sem_cfg.get("checkpoint") else None,
            instance_ckpt=Path(inst_cfg["checkpoint"]) if inst_cfg.get("checkpoint") else None,
            test_df=test_df,
            cache_dir=cache_dir,
            device=target_device,
            split_fingerprint=split_fp,
            expected_semantic_trial_id=sem_cfg.get("trial_id"),
            expected_instance_trial_id=inst_cfg.get("trial_id"),
            is_official_test=is_official_test,
            merge_border=bool(inst_cfg.get("merge_border", DEFAULT_MERGE_BORDER)),
            score_threshold=float(inst_cfg.get("score_threshold", 0.5)),
            mask_prob_threshold=float(inst_cfg.get("mask_prob_threshold", 0.5)),
            multi_detection_policy=str(inst_cfg.get("multi_detection_policy", "union")),
            force=force,
        )

    summary_name = (
        "final_test_summary.json" if is_official_test else "partial_debug_test_summary.json"
    )
    with (cache_dir / summary_name).open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Explicit one-time final TEST evaluation for frozen Milestone 2 models."
    )
    parser.add_argument("--frozen-manifest", type=str, required=True)
    parser.add_argument("--raw-dir", type=str, default=None)
    parser.add_argument("--splits-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--force", action="store_true", help="Re-evaluate even if cached.")
    args = parser.parse_args()

    evaluate_frozen_models_on_test(
        frozen_manifest_path=Path(args.frozen_manifest),
        output_dir=Path(args.output_dir) if args.output_dir else None,
        splits_dir=Path(args.splits_dir) if args.splits_dir else None,
        raw_dir=Path(args.raw_dir) if args.raw_dir else None,
        force=args.force,
    )


if __name__ == "__main__":
    main()
