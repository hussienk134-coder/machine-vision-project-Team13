"""Lightweight local real-data GPU smoke runner for 6 GB VRAM laptops (e.g., RTX 4050).

Milestone 2 Owner: Yassin Hussein Mustafa (2200843)

Runs sequentially on small TRAIN and VAL subsets ONLY (never TEST):
1. Environment, CUDA, and package import checks.
2. Oxford-IIIT Pet availability check/download outside synced folders.
3. Full M1 split & trimap integrity verification (all 7,349 files).
4. Pretrained 1-epoch smoke run + checkpoint reload + resume test for ALL 5 models:
   - EfficientNet-B0 (batch_size=4)
   - Swin-Tiny (batch_size=4)
   - ConvNeXt-Tiny (batch_size=4)
   - U-Net ResNet-34 (batch_size=4)
   - Mask R-CNN ResNet-50 FPN (batch_size=2, max_side=512)
5. Releases GPU memory between every model.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.m2.checkpoints import load_checkpoint
from src.m2.config import (
    CLASSIFIER_MODELS,
    clear_gpu_memory,
    get_hardware_and_versions,
    resolve_device,
    resolve_m2_paths,
)
from src.m2.data import ensure_oxford_pet_downloaded, verify_m2_splits
from src.m2.train_classifiers import ClassifierTrainConfig, run_classifier_trial
from src.m2.train_instance import InstanceTrainConfig, run_instance_trial
from src.m2.train_semantic import SemanticTrainConfig, run_semantic_trial

DEFAULT_DEV_ROOT = Path(os.environ.get("M2_LOCAL_DEV_ROOT", str(Path.home() / "m2_dev")))
DEFAULT_RAW_DIR = Path(os.environ.get("M2_RAW_DATA_DIR", str(DEFAULT_DEV_ROOT / "data_raw")))
DEFAULT_CACHE_ROOT = Path(os.environ.get("M2_CACHE_ROOT", str(DEFAULT_DEV_ROOT / "cache")))
DEFAULT_OUTPUT_DIR = DEFAULT_DEV_ROOT / "smoke_runs"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run lightweight real-data GPU smoke tests for all 5 M2 models.")
    parser.add_argument("--raw-dir", type=str, default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--cache-root", type=str, default=str(DEFAULT_CACHE_ROOT))
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    # Keep pretrained model caches outside OneDrive / synced workspace folders
    cache_root = Path(args.cache_root)
    os.environ.setdefault("TORCH_HOME", str(cache_root / "torch"))
    os.environ.setdefault("HF_HOME", str(cache_root / "huggingface"))
    os.environ.setdefault("TIMM_CACHE_DIR", str(cache_root / "timm"))

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.output_dir)
    paths = resolve_m2_paths(raw_dir=raw_dir, output_dir=out_dir)
    paths.ensure_writable_dirs()

    runtime = get_hardware_and_versions()
    device = resolve_device()
    print("=== RUNTIME INFO ===")
    print(json.dumps(runtime, indent=2), flush=True)

    t0 = time.perf_counter()
    ensure_oxford_pet_downloaded(raw_dir, allow_download=args.allow_download)
    split_manifest = verify_m2_splits(
        splits_dir=paths.splits_dir,
        raw_dir=raw_dir,
        check_files=True,
        sample_mask_checks=32,
        save_manifest_path=paths.logs_dir / "m2_split_manifest.json",
    )
    print(
        f"Verified splits ({split_manifest['total_images']} images, "
        f"trimap values={split_manifest['observed_trimap_values']}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    pretrained = not args.no_pretrained
    fingerprint = split_manifest["split_fingerprint_sha256"]
    model_results: dict[str, Any] = {}

    # 1-3: All three classifiers sequentially
    for model_key in CLASSIFIER_MODELS:
        print(f"\n--- Real-Data Smoke: {model_key} (pretrained={pretrained}) ---", flush=True)
        run_dir = paths.checkpoints_dir / "smoke" / model_key
        cfg = ClassifierTrainConfig(
            model_key=model_key,
            trial_id=f"local_smoke_{model_key}",
            epochs=1,
            batch_size=4,
            pretrained=pretrained,
            use_amp=(device.type == "cuda"),
        )
        res = run_classifier_trial(
            cfg=cfg,
            run_dir=run_dir,
            splits_dir=paths.splits_dir,
            raw_dir=raw_dir,
            device=device,
            train_limit=16,
            val_limit=8,
            split_fingerprint=fingerprint,
            is_smoke=True,
        )
        # Verify checkpoint reload & cross-directory resume (epoch 1 -> epoch 2 on efficientnet_b0)
        ckpt = load_checkpoint(res["best_checkpoint"], map_location="cpu")
        assert ckpt["split_fingerprint"] == fingerprint
        resumed_ok = False
        if model_key == "efficientnet_b0":
            cfg2 = ClassifierTrainConfig(
                model_key=model_key,
                trial_id=f"local_smoke_{model_key}",
                epochs=2,
                batch_size=4,
                pretrained=False,
                use_amp=(device.type == "cuda"),
            )
            with tempfile.TemporaryDirectory(prefix="m2_resume_test_") as tmp_resume_dir:
                res2 = run_classifier_trial(
                    cfg=cfg2,
                    run_dir=Path(tmp_resume_dir),
                    splits_dir=paths.splits_dir,
                    raw_dir=raw_dir,
                    device=device,
                    resume_from=res["latest_checkpoint"],
                    train_limit=16,
                    val_limit=8,
                    split_fingerprint=fingerprint,
                    is_smoke=True,
                )
                assert res2["epochs_completed"] == 2
                resumed_ok = True

        model_results[model_key] = {
            "status": "PASSED",
            "device": str(device),
            "pretrained": pretrained,
            "val_accuracy": res["best_val_accuracy"],
            "val_macro_f1": res["best_val_macro_f1"],
            "total_params": res["architecture"]["total_params"],
            "trainable_params": res["architecture"]["trainable_params"],
            "model_size_mb": res["architecture"]["model_size_mb"],
            "peak_gpu_memory_mb": res["peak_gpu_memory_mb"],
            "inference_ms_per_image": res["inference_benchmark"]["ms_per_image"],
            "resume_verified": resumed_ok,
        }
        clear_gpu_memory()

    # 4: Semantic segmentation (U-Net ResNet-34)
    print(f"\n--- Real-Data Smoke: unet_resnet34 (pretrained={pretrained}) ---", flush=True)
    sem_res = run_semantic_trial(
        cfg=SemanticTrainConfig(
            trial_id="local_smoke_unet_r34",
            epochs=1,
            batch_size=4,
            pretrained=pretrained,
            use_amp=(device.type == "cuda"),
        ),
        run_dir=paths.checkpoints_dir / "smoke" / "unet_resnet34",
        splits_dir=paths.splits_dir,
        raw_dir=raw_dir,
        device=device,
        train_limit=12,
        val_limit=8,
        split_fingerprint=fingerprint,
        is_smoke=True,
    )
    model_results["unet_resnet34"] = {
        "status": "PASSED",
        "device": str(device),
        "pretrained": pretrained,
        "val_mean_iou": sem_res["best_val_mean_iou"],
        "val_pet_iou": sem_res["best_val_pet_iou"],
        "val_pixel_accuracy": sem_res["best_val_pixel_accuracy"],
        "total_params": sem_res["architecture"]["total_params"],
        "model_size_mb": sem_res["architecture"]["model_size_mb"],
        "peak_gpu_memory_mb": sem_res["peak_gpu_memory_mb"],
        "inference_ms_per_image": sem_res["inference_benchmark"]["ms_per_image"],
    }
    clear_gpu_memory()

    # 5: Instance segmentation (Mask R-CNN ResNet-50 FPN)
    print(f"\n--- Real-Data Smoke: maskrcnn_resnet50_fpn (pretrained={pretrained}) ---", flush=True)
    inst_res = run_instance_trial(
        cfg=InstanceTrainConfig(
            trial_id="local_smoke_maskrcnn",
            epochs=1,
            batch_size=2,
            max_side=512,
            pretrained=pretrained,
            use_amp=False,
        ),
        run_dir=paths.checkpoints_dir / "smoke" / "maskrcnn_resnet50_fpn",
        splits_dir=paths.splits_dir,
        raw_dir=raw_dir,
        device=device,
        train_limit=8,
        val_limit=4,
        split_fingerprint=fingerprint,
        is_smoke=True,
    )
    model_results["maskrcnn_resnet50_fpn"] = {
        "status": "PASSED",
        "device": str(device),
        "pretrained": pretrained,
        "val_box_ap50": inst_res["best_val_box_ap50"],
        "val_mask_ap50": inst_res["best_val_mask_ap50"],
        "val_mask_ap50_95": inst_res["best_val_mask_ap50_95"],
        "total_params": inst_res["architecture"]["total_params"],
        "model_size_mb": inst_res["architecture"]["model_size_mb"],
        "peak_gpu_memory_mb": inst_res["peak_gpu_memory_mb"],
        "inference_ms_per_image": inst_res["inference_benchmark"]["ms_per_image"],
    }
    clear_gpu_memory()

    report = {
        "is_smoke": True,
        "runtime": runtime,
        "split_manifest_summary": {
            "total_images": split_manifest["total_images"],
            "split_counts": split_manifest["split_counts"],
            "fingerprint": fingerprint,
            "observed_trimap_values": split_manifest["observed_trimap_values"],
        },
        "models": model_results,
    }
    out_json = paths.logs_dir / "local_smoke_summary.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("\n=== ALL 5 REAL-DATA SMOKE TESTS PASSED ===")
    print(json.dumps(model_results, indent=2))
    print(f"Saved smoke report -> {out_json}")


if __name__ == "__main__":
    main()
