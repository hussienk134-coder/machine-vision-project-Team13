"""Offline-capable live demonstration inference and visualization for Team 13 (M1 & M2).

Milestone 2 Owner: Mahmoud Ahmed Elgazzar (2200928)

Loads the three selected Milestone 2 checkpoints strictly offline (``pretrained=False``):
1. ConvNeXt-Tiny HPO Winner (``checkpoints/convnext_tiny_hpo_t04/best.pt``) -> 37-breed classification
2. U-Net + ResNet-34 (``checkpoints/unet_r34_t00/best.pt``) -> 3-class semantic trimap (256x256)
3. Mask R-CNN ResNet-50 FPN (``checkpoints/maskrcnn_r50_t00/best.pt``) -> pet boxes & instance masks

Optionally runs Milestone 1 (Frozen Swin-Tiny + 3-NN cosine) alongside M2 when cached
``features/m1_features/backbone_train.npy`` is present on disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from src.config import (
    BACKBONE_IMAGE_SIZE,
    BREED_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    M1_FEATURES_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    SPLITS_DIR,
)
from src.m2.checkpoints import load_checkpoint
from src.m2.config import (
    CLASSIFIER_IMAGE_SIZE,
    DEFAULT_MERGE_BORDER,
    NUM_CLASSES,
    NUM_INSTANCE_CLASSES,
    NUM_SEMANTIC_CLASSES,
    SEMANTIC_CLASS_NAMES,
    SEMANTIC_IMAGE_SIZE,
    resolve_device,
)
from src.m2.data import (
    build_classification_transforms,
    load_m2_split,
    trimap_to_pet_binary_mask,
    trimap_to_semantic_mask,
    verify_trimap_values,
)
from src.m2.metrics import (
    SemanticMetricsAccumulator,
    combine_instance_pet_mask,
    compute_binary_iou,
)
from src.m2.models import (
    build_classifier,
    build_instance_model,
    build_semantic_model,
    checkpoint_uses_frozen_bn,
)

DEFAULT_CHECKPOINTS_DIR: Path = PROJECT_ROOT / "checkpoints"
DEFAULT_CLASSIFIER_CKPT: Path = DEFAULT_CHECKPOINTS_DIR / "convnext_tiny_hpo_t04" / "best.pt"
DEFAULT_SEMANTIC_CKPT: Path = DEFAULT_CHECKPOINTS_DIR / "unet_r34_t00" / "best.pt"
DEFAULT_INSTANCE_CKPT: Path = DEFAULT_CHECKPOINTS_DIR / "maskrcnn_r50_t00" / "best.pt"
DEFAULT_M1_SWIN_CKPT: Path = DEFAULT_CHECKPOINTS_DIR / "m1_swin_tiny_frozen.pt"

# RGB palette for 3-class trimaps: 0=pet (teal), 1=background (slate), 2=border (amber)
TRIMAP_PALETTE_RGB = np.array(
    [
        [38, 166, 154],   # 0: pet
        [38, 50, 56],     # 1: background
        [255, 193, 7],    # 2: border
    ],
    dtype=np.uint8,
)


@dataclass
class LoadedM1Baseline:
    """Optional cached M1 Swin-Tiny + 3-NN cosine baseline for live comparison."""

    backbone_model: torch.nn.Module
    transform: Any
    scaler: Any
    X_train_scaled: np.ndarray
    y_train: np.ndarray
    k: int = 3


@dataclass
class LoadedLiveModels:
    """Container holding loaded M2 (and optional M1) models ready for repeated inference."""

    device: torch.device
    classifier: torch.nn.Module
    classifier_transform: Any
    classifier_trial_id: str
    semantic: torch.nn.Module
    semantic_trial_id: str
    semantic_image_size: int
    instance: torch.nn.Module
    instance_trial_id: str
    score_threshold: float
    mask_prob_threshold: float
    merge_border: bool
    m1_baseline: LoadedM1Baseline | None = None


def _load_optional_m1_baseline(
    device: torch.device,
    features_dir: Path = M1_FEATURES_DIR,
    splits_dir: Path = SPLITS_DIR,
) -> LoadedM1Baseline | None:
    """Load M1 Swin-Tiny + 3-NN cosine baseline only if cached TRAIN features & weights exist."""
    backbone_train_path = Path(features_dir) / "backbone_train.npy"
    train_csv_path = Path(splits_dir) / "train.csv"
    if not backbone_train_path.is_file() or not train_csv_path.is_file():
        return None

    try:
        import timm
        from src.m1.backbone import DEFAULT_BACKBONE_MODEL, build_backbone_transform, load_frozen_backbone
        from src.m1.knn import StandardScalerNP

        X_train = np.load(backbone_train_path).astype(np.float32, copy=False)
        train_df = pd.read_csv(train_csv_path)
        y_train = train_df["label"].to_numpy(dtype=np.int64)
        scaler = StandardScalerNP().fit(X_train)
        X_train_scaled = scaler.transform(X_train)

        if DEFAULT_M1_SWIN_CKPT.is_file():
            backbone_model = timm.create_model(
                DEFAULT_BACKBONE_MODEL, pretrained=False, num_classes=0
            )
            backbone_model.load_state_dict(
                torch.load(DEFAULT_M1_SWIN_CKPT, map_location="cpu", weights_only=True),
                strict=True,
            )
            backbone_model.eval()
            for p in backbone_model.parameters():
                p.requires_grad_(False)
            backbone_model.to(device)
        else:
            backbone_model, _ = load_frozen_backbone(pretrained=True, device=device)
        return LoadedM1Baseline(
            backbone_model=backbone_model,
            transform=build_backbone_transform(BACKBONE_IMAGE_SIZE),
            scaler=scaler,
            X_train_scaled=X_train_scaled,
            y_train=y_train,
            k=3,
        )
    except Exception:
        return None


def load_live_models(
    classifier_ckpt: Path = DEFAULT_CLASSIFIER_CKPT,
    semantic_ckpt: Path = DEFAULT_SEMANTIC_CKPT,
    instance_ckpt: Path = DEFAULT_INSTANCE_CKPT,
    device: str | torch.device | None = None,
    score_threshold: float = 0.5,
    mask_prob_threshold: float = 0.5,
    merge_border: bool = DEFAULT_MERGE_BORDER,
    include_m1: bool = True,
) -> LoadedLiveModels:
    """Load all three Milestone 2 winning checkpoints strictly offline for live inference."""
    target_device = resolve_device(device)

    # 1. ConvNeXt-Tiny classifier (HPO winner)
    cls_payload = load_checkpoint(classifier_ckpt, map_location="cpu")
    cls_cfg = dict(cls_payload.get("config", {}))
    cls_model, _ = build_classifier(
        model_key=str(cls_cfg.get("model_key", cls_payload.get("model_key", "convnext_tiny"))),
        num_classes=NUM_CLASSES,
        pretrained=False,
        dropout=float(cls_cfg.get("dropout", 0.2)),
        freeze_stage=str(cls_cfg.get("freeze_stage", "early")),
    )
    cls_model.load_state_dict(cls_payload["model_state_dict"], strict=True)
    cls_model.to(target_device).eval()
    cls_size = int(cls_cfg.get("image_size", CLASSIFIER_IMAGE_SIZE))

    # 2. U-Net ResNet-34 semantic segmentation
    sem_payload = load_checkpoint(semantic_ckpt, map_location="cpu")
    sem_cfg = dict(sem_payload.get("config", {}))
    sem_model, _ = build_semantic_model(
        encoder_name=str(sem_cfg.get("encoder_name", "resnet34")),
        pretrained=False,
        num_classes=NUM_SEMANTIC_CLASSES,
    )
    sem_model.load_state_dict(sem_payload["model_state_dict"], strict=True)
    sem_model.to(target_device).eval()
    sem_size = int(sem_cfg.get("image_size", SEMANTIC_IMAGE_SIZE))

    # 3. Mask R-CNN ResNet-50 FPN instance segmentation
    inst_payload = load_checkpoint(instance_ckpt, map_location="cpu")
    inst_cfg = dict(inst_payload.get("config", {}))
    inst_sd = inst_payload["model_state_dict"]
    inst_model, _ = build_instance_model(
        pretrained=False,
        num_classes=NUM_INSTANCE_CLASSES,
        trainable_backbone_layers=int(inst_cfg.get("trainable_backbone_layers", 3)),
        use_frozen_bn=checkpoint_uses_frozen_bn(inst_sd),
        frozen_bn_eps=0.0,
    )
    inst_model.load_state_dict(inst_sd, strict=True)
    inst_model.to(target_device).eval()

    m1_baseline = _load_optional_m1_baseline(target_device) if include_m1 else None

    return LoadedLiveModels(
        device=target_device,
        classifier=cls_model,
        classifier_transform=build_classification_transforms(is_train=False, image_size=cls_size),
        classifier_trial_id=str(cls_payload.get("trial_id", Path(classifier_ckpt).parent.name)),
        semantic=sem_model,
        semantic_trial_id=str(sem_payload.get("trial_id", Path(semantic_ckpt).parent.name)),
        semantic_image_size=sem_size,
        instance=inst_model,
        instance_trial_id=str(inst_payload.get("trial_id", Path(instance_ckpt).parent.name)),
        score_threshold=float(score_threshold),
        mask_prob_threshold=float(mask_prob_threshold),
        merge_border=bool(merge_border),
        m1_baseline=m1_baseline,
    )


def resolve_test_sample(
    query: str | int | None = None,
    splits_dir: Path = SPLITS_DIR,
    raw_dir: Path = RAW_DATA_DIR,
    random_seed: int | None = None,
) -> dict[str, Any]:
    """Resolve a sample from official TEST split by image_id, breed name, index, or random pick."""
    test_df = load_m2_split("test", splits_dir=splits_dir, raw_dir=raw_dir, allow_test=True)
    if query is None:
        rng = np.random.default_rng(random_seed)
        row = test_df.iloc[int(rng.integers(0, len(test_df)))]
    elif isinstance(query, int) or (isinstance(query, str) and query.strip().isdigit()):
        idx = int(query)
        if not 0 <= idx < len(test_df):
            raise IndexError(f"TEST index {idx} out of range [0, {len(test_df) - 1}].")
        row = test_df.iloc[idx]
    else:
        q = str(query).strip().lower()
        exact_id = test_df[test_df["image_id"].str.lower() == q]
        if not exact_id.empty:
            row = exact_id.iloc[0]
        else:
            breed_match = test_df[test_df["breed"].str.lower() == q]
            if breed_match.empty:
                breed_match = test_df[
                    test_df["breed"].str.lower().str.contains(q, regex=False)
                    | test_df["image_id"].str.lower().str.contains(q, regex=False)
                ]
            if breed_match.empty:
                raise ValueError(
                    f"No TEST image matched '{query}'. Try an exact image_id (e.g. 'Bengal_12') "
                    "or a breed name (e.g. 'Abyssinian', 'Pug')."
                )
            rng = np.random.default_rng(random_seed)
            row = breed_match.iloc[int(rng.integers(0, len(breed_match)))]

    img_path = Path(row["abs_image_path"])
    mask_path = Path(row["abs_mask_path"])
    if not img_path.is_file():
        raise FileNotFoundError(
            f"TEST image file not found at {img_path}. Ensure Oxford-IIIT Pet is under {raw_dir}."
        )
    return {
        "image_id": str(row["image_id"]),
        "image_path": img_path,
        "trimap_path": mask_path if mask_path.is_file() else None,
        "gt_label": int(row["label"]),
        "gt_breed": str(row["breed"]),
        "gt_species": str(row["species"]),
    }


def _run_m1_knn_single(
    rgb: Image.Image,
    m1: LoadedM1Baseline,
    device: torch.device,
) -> dict[str, Any]:
    """Run optional Milestone 1 Frozen Swin-Tiny + 3-NN cosine prediction on one RGB image."""
    from src.m1.knn import compute_distance_matrix, predict_from_distance_matrix

    t0 = time.perf_counter()
    inp = m1.transform(rgb).unsqueeze(0).to(device)
    with torch.inference_mode():
        feat = m1.backbone_model(inp).detach().cpu().numpy().astype(np.float32)
    feat_scaled = m1.scaler.transform(feat)
    dists = compute_distance_matrix(feat_scaled, m1.X_train_scaled, metric="cosine")[0]
    pred_idx = int(predict_from_distance_matrix(dists[None, :], m1.y_train, k=m1.k)[0])
    nn_order = np.argsort(dists)[: m1.k]
    neighbors = [(BREED_NAMES[int(m1.y_train[i])], float(dists[i])) for i in nn_order]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "pred_idx": pred_idx,
        "pred_breed": BREED_NAMES[pred_idx],
        "neighbors": neighbors,
        "latency_ms": round(elapsed_ms, 2),
    }


@torch.inference_mode()
def run_live_inference(
    models: LoadedLiveModels,
    image_path: str | Path,
    trimap_path: str | Path | None = None,
    gt_breed: str | None = None,
    gt_species: str | None = None,
    image_id: str | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run live classification, semantic segmentation, and instance segmentation on one image."""
    img_p = Path(image_path)
    if not img_p.is_file():
        raise FileNotFoundError(f"Input image not found: {img_p}")

    with Image.open(img_p) as im:
        rgb = im.convert("RGB")
    orig_w, orig_h = rgb.size
    rgb_orig_np = np.asarray(rgb, dtype=np.uint8)

    # 1. Classification (ConvNeXt-Tiny HPO Winner)
    t0 = time.perf_counter()
    cls_tensor = models.classifier_transform(rgb).unsqueeze(0).to(models.device)
    cls_logits = models.classifier(cls_tensor)
    cls_probs = torch.softmax(cls_logits.float(), dim=1)[0].cpu().numpy()
    cls_ms = (time.perf_counter() - t0) * 1000.0

    top_indices = np.argsort(-cls_probs)[:top_k]
    top_preds = [(BREED_NAMES[int(i)], float(cls_probs[int(i)])) for i in top_indices]
    pred_idx = int(top_indices[0])

    # 2. Optional Milestone 1 Swin-Tiny + 3-NN baseline
    m1_res = (
        _run_m1_knn_single(rgb, models.m1_baseline, models.device)
        if models.m1_baseline is not None
        else None
    )

    # 3. Semantic Segmentation (U-Net ResNet-34 at 256x256)
    t0 = time.perf_counter()
    sem_img = TF.resize(
        rgb,
        [models.semantic_image_size, models.semantic_image_size],
        interpolation=InterpolationMode.BILINEAR,
    )
    sem_tensor = TF.normalize(TF.to_tensor(sem_img), mean=IMAGENET_MEAN, std=IMAGENET_STD)
    sem_logits = models.semantic(sem_tensor.unsqueeze(0).to(models.device))
    sem_pred_256 = sem_logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    sem_ms = (time.perf_counter() - t0) * 1000.0

    total_px = float(sem_pred_256.size)
    sem_shares = {
        name: round(float((sem_pred_256 == idx).sum()) / total_px * 100.0, 2)
        for idx, name in enumerate(SEMANTIC_CLASS_NAMES)
    }

    # 4. Instance Segmentation (Mask R-CNN at original resolution)
    t0 = time.perf_counter()
    inst_tensor = TF.to_tensor(rgb).to(models.device)
    inst_out = models.instance([inst_tensor])[0]
    inst_ms = (time.perf_counter() - t0) * 1000.0

    raw_boxes = inst_out["boxes"].detach().cpu().numpy()
    raw_scores = inst_out["scores"].detach().cpu().numpy()
    raw_labels = inst_out["labels"].detach().cpu().numpy()
    raw_masks = inst_out["masks"].detach().cpu().numpy()
    if raw_masks.ndim == 4 and raw_masks.shape[1] == 1:
        raw_masks = raw_masks[:, 0, :, :]

    keep = (raw_labels == 1) & (raw_scores >= models.score_threshold)
    kept_boxes = raw_boxes[keep]
    kept_scores = raw_scores[keep]
    kept_masks_bin = (raw_masks[keep] >= models.mask_prob_threshold).astype(np.uint8)

    inst_pet_256, n_det = combine_instance_pet_mask(
        pred_masks=raw_masks,
        pred_scores=raw_scores,
        pred_labels=raw_labels,
        target_hw=(models.semantic_image_size, models.semantic_image_size),
        score_threshold=models.score_threshold,
        mask_prob_threshold=models.mask_prob_threshold,
        multi_detection_policy="union",
    )

    # 5. Ground truth metrics if trimap exists
    gt_info: dict[str, Any] = {
        "image_id": image_id or img_p.stem,
        "gt_breed": gt_breed,
        "gt_species": gt_species,
        "gt_trimap_256": None,
        "gt_pet_256": None,
        "semantic_metrics": None,
        "instance_pet_iou_256": None,
    }
    if trimap_path is not None and Path(trimap_path).is_file():
        with Image.open(trimap_path) as m:
            tri_256 = np.asarray(
                TF.resize(
                    m.convert("L"),
                    [models.semantic_image_size, models.semantic_image_size],
                    interpolation=InterpolationMode.NEAREST,
                ),
                dtype=np.int64,
            )
        verify_trimap_values(tri_256)
        gt_sem_256 = trimap_to_semantic_mask(tri_256)
        gt_pet_256 = trimap_to_pet_binary_mask(tri_256, merge_border=models.merge_border)

        acc = SemanticMetricsAccumulator(num_classes=NUM_SEMANTIC_CLASSES)
        acc.update(sem_pred_256[None, :, :], gt_sem_256[None, :, :])
        sem_metrics = acc.compute()
        inst_pet_iou, _, _ = compute_binary_iou(inst_pet_256, gt_pet_256)

        gt_info["gt_trimap_256"] = gt_sem_256.astype(np.uint8)
        gt_info["gt_pet_256"] = gt_pet_256.astype(np.uint8)
        gt_info["semantic_metrics"] = {
            "mean_iou": float(sem_metrics["mean_iou"]),
            "pet_iou": float(sem_metrics["pet_iou"]),
            "background_iou": float(sem_metrics["background_iou"]),
            "border_iou": float(sem_metrics["border_iou"]),
            "pixel_accuracy": float(sem_metrics["pixel_accuracy"]),
        }
        gt_info["instance_pet_iou_256"] = float(inst_pet_iou)

    return {
        "image_path": str(img_p),
        "orig_size": (orig_w, orig_h),
        "rgb_orig": rgb_orig_np,
        "rgb_256": np.asarray(sem_img, dtype=np.uint8),
        "classifier": {
            "trial_id": models.classifier_trial_id,
            "pred_idx": pred_idx,
            "pred_breed": BREED_NAMES[pred_idx],
            "confidence": float(cls_probs[pred_idx]),
            "top_k": top_preds,
            "latency_ms": round(cls_ms, 2),
        },
        "m1_knn": m1_res,
        "semantic": {
            "trial_id": models.semantic_trial_id,
            "pred_mask_256": sem_pred_256,
            "class_shares_pct": sem_shares,
            "latency_ms": round(sem_ms, 2),
        },
        "instance": {
            "trial_id": models.instance_trial_id,
            "num_detections": int(n_det),
            "boxes": kept_boxes,
            "scores": kept_scores,
            "masks_orig": kept_masks_bin,
            "pet_mask_256": inst_pet_256,
            "latency_ms": round(inst_ms, 2),
        },
        "ground_truth": gt_info,
    }


def _colorize_trimap(mask_2d: np.ndarray) -> np.ndarray:
    """Convert semantic mask (0=pet, 1=background, 2=border) to RGB visualization."""
    return TRIMAP_PALETTE_RGB[np.clip(mask_2d, 0, 2)]


def render_live_demo_figure(
    result: dict[str, Any],
    output_path: str | Path | None = None,
    show: bool = False,
    close_fig: bool = True,
) -> plt.Figure:
    """Render a clean 2x3 presentation figure combining classification & segmentation outputs."""
    backend = matplotlib.get_backend().lower()
    if not show and "inline" not in backend and backend != "agg":
        plt.switch_backend("Agg")

    gt = result["ground_truth"]
    cls_res = result["classifier"]
    sem_res = result["semantic"]
    inst_res = result["instance"]
    m1_res = result.get("m1_knn")

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.6))
    gt_suffix = f" | True Breed: {gt['gt_breed']} ({gt['gt_species']})" if gt["gt_breed"] else ""
    fig.suptitle(
        f"Team 13 Live Demo — {gt['image_id']} ({result['orig_size'][0]}x{result['orig_size'][1]}){gt_suffix}",
        fontsize=13.5,
        fontweight="bold",
    )

    # Panel (0, 0): Input Image
    ax_in = axes[0, 0]
    ax_in.imshow(result["rgb_orig"])
    is_correct = gt["gt_breed"] is not None and gt["gt_breed"] == cls_res["pred_breed"]
    title_color = "#1B5E20" if is_correct else ("#B71C1C" if gt["gt_breed"] else "#1A237E")
    ax_in.set_title(
        f"1. Input Image\nPred (M2): {cls_res['pred_breed']} ({cls_res['confidence']*100:.1f}%)",
        fontsize=10.5,
        fontweight="bold",
        color=title_color,
    )
    ax_in.axis("off")

    # Panel (0, 1): Top-5 Breed Probabilities (+ optional M1 comparison)
    ax_bar = axes[0, 1]
    top_k = cls_res["top_k"]
    breeds = [b for b, _ in reversed(top_k)]
    probs = [p * 100.0 for _, p in reversed(top_k)]
    bar_colors = []
    for b in breeds:
        if gt["gt_breed"] and b == gt["gt_breed"]:
            bar_colors.append("#2E7D32")
        elif b == cls_res["pred_breed"]:
            bar_colors.append("#1565C0")
        else:
            bar_colors.append("#90A4AE")
    bars = ax_bar.barh(breeds, probs, color=bar_colors, edgecolor="#263238", linewidth=0.6)
    ax_bar.set_xlim(0, 108)
    ax_bar.set_xlabel("Confidence (%)")
    m1_line = (
        f"\nM1 (Swin+3-NN): {m1_res['pred_breed']} ({m1_res['latency_ms']:.0f} ms)"
        if m1_res
        else ""
    )
    ax_bar.set_title(
        f"2. Breed Classification (ConvNeXt-Tiny HPO)\nLatency: {cls_res['latency_ms']:.1f} ms{m1_line}",
        fontsize=10.0,
        fontweight="bold",
    )
    for bar, p_val in zip(bars, probs):
        ax_bar.text(
            min(p_val + 1.5, 101.0),
            bar.get_y() + bar.get_height() / 2,
            f"{p_val:.1f}%",
            va="center",
            fontsize=8.5,
        )
    ax_bar.grid(axis="x", alpha=0.25)

    # Panel (0, 2): Ground Truth Trimap or Input Summary
    ax_gt = axes[0, 2]
    if gt["gt_trimap_256"] is not None:
        ax_gt.imshow(_colorize_trimap(gt["gt_trimap_256"]))
        ax_gt.set_title("3. Ground-Truth Trimap (256x256)\nTeal=Pet | Slate=Bkg | Amber=Border", fontsize=10.0, fontweight="bold")
        ax_gt.axis("off")
    else:
        ax_gt.axis("off")
        summary_lines = [
            "3. External Image Mode (No GT Trimap)",
            "",
            f"Classifier: {cls_res['trial_id']}",
            f"  Top-1: {cls_res['pred_breed']} ({cls_res['confidence']*100:.2f}%)",
            f"  Time : {cls_res['latency_ms']:.1f} ms",
            "",
            f"Semantic: {sem_res['trial_id']}",
            f"  Pet / Border / Bkg: {sem_res['class_shares_pct']['pet']:.1f}% / "
            f"{sem_res['class_shares_pct']['border']:.1f}% / {sem_res['class_shares_pct']['background']:.1f}%",
            f"  Time : {sem_res['latency_ms']:.1f} ms",
            "",
            f"Instance: {inst_res['trial_id']}",
            f"  Detections: {inst_res['num_detections']}",
            f"  Time : {inst_res['latency_ms']:.1f} ms",
        ]
        ax_gt.text(
            0.05,
            0.92,
            "\n".join(summary_lines),
            va="top",
            ha="left",
            fontsize=9.5,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#F5F7FA", edgecolor="#B0BEC5"),
        )

    # Panel (1, 0): U-Net Semantic Segmentation
    ax_sem = axes[1, 0]
    ax_sem.imshow(_colorize_trimap(sem_res["pred_mask_256"]))
    sem_m = gt["semantic_metrics"]
    if sem_m is not None:
        sem_title = (
            f"4. U-Net Semantic Seg (256x256)\n"
            f"mIoU={sem_m['mean_iou']*100:.1f}% | Pet={sem_m['pet_iou']*100:.1f}% | "
            f"Border={sem_m['border_iou']*100:.1f}% ({sem_res['latency_ms']:.1f} ms)"
        )
    else:
        sh = sem_res["class_shares_pct"]
        sem_title = (
            f"4. U-Net Semantic Seg (256x256)\n"
            f"Pet={sh['pet']:.1f}% | Border={sh['border']:.1f}% ({sem_res['latency_ms']:.1f} ms)"
        )
    ax_sem.set_title(sem_title, fontsize=9.8, fontweight="bold")
    ax_sem.axis("off")

    # Panel (1, 1): Mask R-CNN Instance Segmentation
    ax_inst = axes[1, 1]
    overlay = result["rgb_orig"].astype(np.float32).copy()
    inst_colors = [
        np.array([239, 83, 80], dtype=np.float32),
        np.array([66, 165, 245], dtype=np.float32),
        np.array([102, 187, 106], dtype=np.float32),
    ]
    for det_i, m_bin in enumerate(inst_res["masks_orig"]):
        col = inst_colors[det_i % len(inst_colors)]
        mask_bool = m_bin > 0
        overlay[mask_bool] = 0.52 * overlay[mask_bool] + 0.48 * col
    ax_inst.imshow(np.clip(overlay, 0, 255).astype(np.uint8))

    for det_i, (box, score) in enumerate(zip(inst_res["boxes"], inst_res["scores"])):
        x1, y1, x2, y2 = [float(v) for v in box]
        edge_rgb = inst_colors[det_i % len(inst_colors)] / 255.0
        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2.2,
            edgecolor=edge_rgb,
            facecolor="none",
        )
        ax_inst.add_patch(rect)
        ax_inst.text(
            x1,
            max(0.0, y1 - 4.0),
            f"pet: {score:.2f}",
            fontsize=8.5,
            fontweight="bold",
            color="white",
            bbox=dict(facecolor=edge_rgb, edgecolor="none", pad=1.5),
        )

    inst_iou_note = (
        f" | Pet IoU={gt['instance_pet_iou_256']*100:.1f}%"
        if gt["instance_pet_iou_256"] is not None
        else ""
    )
    ax_inst.set_title(
        f"5. Mask R-CNN Instance Seg\nDetections={inst_res['num_detections']}{inst_iou_note} ({inst_res['latency_ms']:.1f} ms)",
        fontsize=9.8,
        fontweight="bold",
    )
    ax_inst.axis("off")

    # Panel (1, 2): Semantic vs Instance Pet-Mask Agreement (256x256)
    ax_cmp = axes[1, 2]
    sem_pet = (sem_res["pred_mask_256"] == 0)
    inst_pet = inst_res["pet_mask_256"] > 0
    cmp_canvas = result["rgb_256"].astype(np.float32) * 0.40
    both = sem_pet & inst_pet
    only_sem = sem_pet & (~inst_pet)
    only_inst = inst_pet & (~sem_pet)
    cmp_canvas[both] = 0.45 * cmp_canvas[both] + 0.55 * np.array([76, 175, 80], dtype=np.float32)
    cmp_canvas[only_sem] = 0.35 * cmp_canvas[only_sem] + 0.65 * np.array([38, 166, 154], dtype=np.float32)
    cmp_canvas[only_inst] = 0.35 * cmp_canvas[only_inst] + 0.65 * np.array([239, 83, 80], dtype=np.float32)
    ax_cmp.imshow(np.clip(cmp_canvas, 0, 255).astype(np.uint8))
    agreement_iou, _, _ = compute_binary_iou(sem_pet.astype(np.uint8), inst_pet.astype(np.uint8))
    ax_cmp.set_title(
        f"6. Pet Mask Agreement (IoU={agreement_iou*100:.1f}%)\n"
        "Green=Both | Teal=U-Net | Red=Mask R-CNN",
        fontsize=9.2,
        fontweight="bold",
    )
    ax_cmp.axis("off")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=150)
    if show:
        plt.show()
    elif close_fig:
        plt.close(fig)
    return fig
