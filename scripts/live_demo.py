"""Interactive & CLI Live Demo runner for Team 13 (Classification + Semantic + Instance Seg).

Milestone 2 Owner: Mahmoud Ahmed Elgazzar (2200928)

Examples:
    # Run on a random TEST image from Oxford-IIIT Pet
    python scripts/live_demo.py --random-test --show

    # Run on a specific breed or TEST image ID
    python scripts/live_demo.py --test-query Bengal --show
    python scripts/live_demo.py --test-query Abyssinian_215 --show

    # Run on any external image file (or open a file picker dialog)
    python scripts/live_demo.py --image path/to/cat.jpg --show
    python scripts/live_demo.py --pick --show

    # Interactive mode (models stay loaded in RAM across multiple queries)
    python scripts/live_demo.py --interactive
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RAW_DATA_DIR, RESULTS_DIR, SPLITS_DIR
from src.m2.live_demo import (
    DEFAULT_CLASSIFIER_CKPT,
    DEFAULT_INSTANCE_CKPT,
    DEFAULT_SEMANTIC_CKPT,
    load_live_models,
    render_live_demo_figure,
    resolve_test_sample,
    run_live_inference,
)


def _pick_image_dialog() -> Path | None:
    """Open a native file picker dialog for choosing any local image."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    chosen = filedialog.askopenfilename(
        title="Select a Cat or Dog Image for Team 13 Live Demo",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
    )
    root.destroy()
    return Path(chosen) if chosen else None


def _print_result_summary(result: dict) -> None:
    gt = result["ground_truth"]
    cls_r = result["classifier"]
    sem_r = result["semantic"]
    inst_r = result["instance"]
    m1_r = result.get("m1_knn")

    print("\n" + "=" * 72)
    print(f"Image        : {gt['image_id']} ({result['orig_size'][0]}x{result['orig_size'][1]})")
    if gt["gt_breed"]:
        match_tag = "CORRECT" if gt["gt_breed"] == cls_r["pred_breed"] else "MISCLASSIFIED"
        print(f"Ground Truth : {gt['gt_breed']} ({gt['gt_species']}) -> [{match_tag}]")
    print(f"M2 ConvNeXt  : {cls_r['pred_breed']} ({cls_r['confidence']*100:.2f}%) [{cls_r['latency_ms']:.1f} ms]")
    print(
        "  Top-3      : "
        + ", ".join(f"{b} ({p*100:.1f}%)" for b, p in cls_r["top_k"][:3])
    )
    if m1_r is not None:
        print(f"M1 Swin+3-NN : {m1_r['pred_breed']} [{m1_r['latency_ms']:.1f} ms]")
    print(
        f"U-Net SemSeg : Pet={sem_r['class_shares_pct']['pet']:.1f}% | "
        f"Border={sem_r['class_shares_pct']['border']:.1f}% | "
        f"Bkg={sem_r['class_shares_pct']['background']:.1f}% [{sem_r['latency_ms']:.1f} ms]"
    )
    if gt["semantic_metrics"]:
        sm = gt["semantic_metrics"]
        print(
            f"  GT IoU     : mIoU={sm['mean_iou']*100:.2f}% | "
            f"Pet={sm['pet_iou']*100:.2f}% | Border={sm['border_iou']*100:.2f}% | "
            f"PixelAcc={sm['pixel_accuracy']*100:.2f}%"
        )
    scores_str = ", ".join(f"{s:.2f}" for s in inst_r["scores"]) if inst_r["num_detections"] else "none"
    print(
        f"Mask R-CNN   : {inst_r['num_detections']} pet detection(s) (scores={scores_str}) "
        f"[{inst_r['latency_ms']:.1f} ms]"
    )
    if gt["instance_pet_iou_256"] is not None:
        print(f"  GT Pet IoU : {gt['instance_pet_iou_256']*100:.2f}% (at 256x256)")
    print("=" * 72)


def _run_one_and_save(
    models,
    image_path: Path,
    trimap_path: Path | None,
    gt_breed: str | None,
    gt_species: str | None,
    image_id: str | None,
    out_dir: Path,
    show: bool,
) -> Path:
    res = run_live_inference(
        models=models,
        image_path=image_path,
        trimap_path=trimap_path,
        gt_breed=gt_breed,
        gt_species=gt_species,
        image_id=image_id,
    )
    _print_result_summary(res)
    out_png = out_dir / f"live_demo_{res['ground_truth']['image_id']}.png"
    render_live_demo_figure(res, output_path=out_png, show=show)
    print(f"Saved visual panel -> {out_png}")
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Team 13 Live Classification & Segmentation Demo.")
    parser.add_argument("--image", type=str, default=None, help="Path to an external image file.")
    parser.add_argument("--trimap", type=str, default=None, help="Optional trimap mask path.")
    parser.add_argument("--test-query", type=str, default=None, help="TEST image_id, breed name, or integer index.")
    parser.add_argument("--random-test", action="store_true", help="Pick a random image from official TEST.")
    parser.add_argument("--pick", action="store_true", help="Open a file dialog to choose an image.")
    parser.add_argument("--interactive", action="store_true", help="Keep models loaded for repeated queries.")
    parser.add_argument("--show", action="store_true", help="Display the output matplotlib figure window.")
    parser.add_argument("--no-m1", action="store_true", help="Skip optional M1 Swin+3-NN lookup.")
    parser.add_argument("--save-dir", type=str, default=str(RESULTS_DIR / "m2_demo_output" / "live_panels"))
    parser.add_argument("--classifier-ckpt", type=str, default=str(DEFAULT_CLASSIFIER_CKPT))
    parser.add_argument("--semantic-ckpt", type=str, default=str(DEFAULT_SEMANTIC_CKPT))
    parser.add_argument("--instance-ckpt", type=str, default=str(DEFAULT_INSTANCE_CKPT))
    args = parser.parse_args()

    print("Loading Team 13 winning models (ConvNeXt-Tiny, U-Net ResNet-34, Mask R-CNN)...", flush=True)
    models = load_live_models(
        classifier_ckpt=Path(args.classifier_ckpt),
        semantic_ckpt=Path(args.semantic_ckpt),
        instance_ckpt=Path(args.instance_ckpt),
        include_m1=not args.no_m1,
    )
    print(
        f"Models ready on {models.device} | M1 baseline active: {models.m1_baseline is not None}",
        flush=True,
    )
    out_dir = Path(args.save_dir)

    if args.interactive:
        print("\nInteractive mode — enter: <breed name> | <image_id> | rand | pick | <image_path> | quit")
        while True:
            try:
                cmd = input("\nQuery> ").strip()
            except EOFError:
                break
            if not cmd or cmd.lower() in ("q", "quit", "exit"):
                break
            try:
                if cmd.lower() == "pick":
                    picked = _pick_image_dialog()
                    if picked is None:
                        continue
                    _run_one_and_save(models, picked, None, None, None, None, out_dir, show=True)
                elif cmd.lower() in ("rand", "random"):
                    sample = resolve_test_sample(None, splits_dir=SPLITS_DIR, raw_dir=RAW_DATA_DIR)
                    _run_one_and_save(
                        models,
                        sample["image_path"],
                        sample["trimap_path"],
                        sample["gt_breed"],
                        sample["gt_species"],
                        sample["image_id"],
                        out_dir,
                        show=True,
                    )
                elif Path(cmd.strip('"')).is_file():
                    p = Path(cmd.strip('"'))
                    _run_one_and_save(models, p, None, None, None, None, out_dir, show=True)
                else:
                    sample = resolve_test_sample(cmd, splits_dir=SPLITS_DIR, raw_dir=RAW_DATA_DIR)
                    _run_one_and_save(
                        models,
                        sample["image_path"],
                        sample["trimap_path"],
                        sample["gt_breed"],
                        sample["gt_species"],
                        sample["image_id"],
                        out_dir,
                        show=True,
                    )
            except Exception as exc:
                print(f"Error: {exc}")
        return

    if args.pick:
        picked = _pick_image_dialog()
        if picked is None:
            print("No image selected.")
            return
        _run_one_and_save(models, picked, Path(args.trimap) if args.trimap else None, None, None, None, out_dir, args.show)
    elif args.image:
        _run_one_and_save(
            models,
            Path(args.image),
            Path(args.trimap) if args.trimap else None,
            None,
            None,
            None,
            out_dir,
            args.show,
        )
    else:
        query = None if args.random_test else (args.test_query or "Bengal")
        sample = resolve_test_sample(query, splits_dir=SPLITS_DIR, raw_dir=RAW_DATA_DIR, random_seed=42)
        _run_one_and_save(
            models,
            sample["image_path"],
            sample["trimap_path"],
            sample["gt_breed"],
            sample["gt_species"],
            sample["image_id"],
            out_dir,
            args.show,
        )


if __name__ == "__main__":
    main()
