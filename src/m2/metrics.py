"""Milestone 2 evaluation metrics, COCO AP evaluator, cross-model pet IoU, and timing benchmarks.

Milestone 2 Component Owners:
- Classification Metrics & Benchmarks:  Yasmine Ahmad Fergany (2200797)
- Semantic mIoU Accumulator:            Hussein Khaled Hussein (2201055)
- Instance COCO RLE & Matched Pet IoU:  Yassin Hussein Mustafa (2200843)
"""

from __future__ import annotations

import contextlib
import io
import time
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.m2.config import (
    DEFAULT_MERGE_BORDER,
    NUM_CLASSES,
    NUM_SEMANTIC_CLASSES,
    SEMANTIC_CLASS_NAMES,
    SEMANTIC_IMAGE_SIZE,
    get_peak_gpu_memory_mb,
)
from src.m2.data import trimap_to_pet_binary_mask


# ---------------------------------------------------------------------------
# A. Classification Metrics (Consistent with M1 src/m1/knn.py)
# ---------------------------------------------------------------------------
def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Compute top-1 accuracy, unweighted macro-F1 across all classes, and confusion matrix."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.ndim != 1 or yp.ndim != 1 or yt.shape != yp.shape or yt.size == 0:
        raise ValueError(f"Expected matching non-empty 1D arrays, got {yt.shape} and {yp.shape}.")
    if (yt < 0).any() or (yt >= num_classes).any() or (yp < 0).any() or (yp >= num_classes).any():
        raise ValueError(f"Labels must fall within [0, {num_classes - 1}].")

    flat_idx = yt * num_classes + yp
    cm = np.bincount(flat_idx, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    accuracy = float(np.mean(yt == yp))

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn
    f1_per_class = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0.0)
    # Macro-F1 across all num_classes (on full VAL/TEST all 37 classes are present)
    present_mask = (cm.sum(axis=1) + cm.sum(axis=0)) > 0
    macro_f1_all = float(np.mean(f1_per_class))
    macro_f1_present = float(np.mean(f1_per_class[present_mask])) if present_mask.any() else 0.0

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1_all,
        "macro_f1_present_classes": macro_f1_present,
        "num_samples": int(yt.size),
        "confusion_matrix": cm,
        "per_class_f1": f1_per_class.tolist(),
    }


# ---------------------------------------------------------------------------
# B. Semantic Segmentation Metrics (Streaming 3x3 Confusion Matrix)
# ---------------------------------------------------------------------------
class SemanticMetricsAccumulator:
    """Memory-efficient confusion-matrix accumulator for 3-class semantic segmentation."""

    def __init__(
        self,
        num_classes: int = NUM_SEMANTIC_CLASSES,
        class_names: Sequence[str] = SEMANTIC_CLASS_NAMES,
    ) -> None:
        self.num_classes = int(num_classes)
        self.class_names = tuple(class_names)
        if len(self.class_names) != self.num_classes:
            raise ValueError("class_names length must match num_classes.")
        self.conf_mat = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, preds: torch.Tensor | np.ndarray, targets: torch.Tensor | np.ndarray) -> None:
        """Accumulate a batch of predicted and ground-truth class maps of shape (B, H, W) or (H, W)."""
        p = preds.detach().cpu().numpy() if isinstance(preds, torch.Tensor) else np.asarray(preds)
        t = (
            targets.detach().cpu().numpy()
            if isinstance(targets, torch.Tensor)
            else np.asarray(targets)
        )
        p_flat = p.reshape(-1).astype(np.int64)
        t_flat = t.reshape(-1).astype(np.int64)
        if p_flat.shape != t_flat.shape:
            raise ValueError(f"Shape mismatch: preds {p.shape} vs targets {t.shape}.")
        valid = (t_flat >= 0) & (t_flat < self.num_classes) & (p_flat >= 0) & (p_flat < self.num_classes)
        idx = t_flat[valid] * self.num_classes + p_flat[valid]
        self.conf_mat += np.bincount(idx, minlength=self.num_classes ** 2).reshape(
            self.num_classes, self.num_classes
        )

    def compute(self) -> dict[str, Any]:
        """Compute per-class IoU, mean IoU, and overall pixel accuracy."""
        cm = self.conf_mat.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        union = tp + fp + fn

        iou_per_class = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0.0)
        total_pixels = cm.sum()
        pixel_acc = float(tp.sum() / total_pixels) if total_pixels > 0 else 0.0
        mean_iou = float(np.mean(iou_per_class))

        per_class_dict = {
            name: float(iou_per_class[i]) for i, name in enumerate(self.class_names)
        }
        return {
            "mean_iou": mean_iou,
            "pixel_accuracy": pixel_acc,
            "per_class_iou": per_class_dict,
            "pet_iou": per_class_dict.get("pet", 0.0),
            "background_iou": per_class_dict.get("background", 0.0),
            "border_iou": per_class_dict.get("border", 0.0),
            "confusion_matrix": self.conf_mat.copy(),
        }


# ---------------------------------------------------------------------------
# C. Instance Segmentation Metrics (Streaming RLE COCO Box AP & Mask AP)
# ---------------------------------------------------------------------------
def _encode_binary_mask_rle(binary_mask: np.ndarray) -> dict[str, Any]:
    """Encode a 2D binary mask (H, W) uint8 into compact COCO RLE format."""
    from pycocotools import mask as mask_utils

    fortran_mask = np.asfortranarray(binary_mask.astype(np.uint8))
    rle = mask_utils.encode(fortran_mask)
    if isinstance(rle["counts"], bytes):
        rle["counts"] = rle["counts"].decode("utf-8")
    return rle


class IncrementalCocoEvaluator:
    """Memory-efficient COCO Box & Mask AP evaluator using incremental RLE encoding.

    Instead of retaining full-resolution floating-point mask tensors for every image in
    RAM, each image's GT and predicted masks are thresholded and RLE-encoded immediately
    during ``update()``, reducing memory usage by >100x while preserving exact standard
    ``pycocotools.COCOeval`` AP@0.50 and AP@0.50:0.95 definitions.
    """

    def __init__(self, mask_prob_threshold: float = 0.5) -> None:
        self.mask_prob_threshold = float(mask_prob_threshold)
        self.coco_images: list[dict[str, Any]] = []
        self.coco_annotations: list[dict[str, Any]] = []
        self.coco_dt_boxes: list[dict[str, Any]] = []
        self.coco_dt_masks: list[dict[str, Any]] = []
        self._ann_id: int = 1

    def update(
        self,
        image_id: int,
        height: int,
        width: int,
        gt_boxes: torch.Tensor | np.ndarray,
        gt_labels: torch.Tensor | np.ndarray,
        gt_masks: torch.Tensor | np.ndarray,
        pred_boxes: torch.Tensor | np.ndarray,
        pred_scores: torch.Tensor | np.ndarray,
        pred_labels: torch.Tensor | np.ndarray,
        pred_masks: torch.Tensor | np.ndarray,
    ) -> None:
        """Encode one image's ground truth and predictions into compact COCO structures."""
        img_id = int(image_id)
        self.coco_images.append({"id": img_id, "height": int(height), "width": int(width)})

        g_boxes = np.asarray(
            gt_boxes.detach().cpu().numpy() if isinstance(gt_boxes, torch.Tensor) else gt_boxes,
            dtype=np.float64,
        )
        g_labels = np.asarray(
            gt_labels.detach().cpu().numpy() if isinstance(gt_labels, torch.Tensor) else gt_labels,
            dtype=np.int64,
        )
        g_masks = np.asarray(
            gt_masks.detach().cpu().numpy() if isinstance(gt_masks, torch.Tensor) else gt_masks,
            dtype=np.uint8,
        )

        for box, lbl, m in zip(g_boxes, g_labels, g_masks):
            x1, y1, x2, y2 = [float(v) for v in box]
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            bin_m = (m > 0).astype(np.uint8)
            area = float(bin_m.sum())
            if area <= 0.0:
                area = bw * bh
            self.coco_annotations.append(
                {
                    "id": self._ann_id,
                    "image_id": img_id,
                    "category_id": int(lbl),
                    "bbox": [x1, y1, bw, bh],
                    "area": area,
                    "iscrowd": 0,
                    "segmentation": _encode_binary_mask_rle(bin_m),
                }
            )
            self._ann_id += 1

        p_boxes = np.asarray(
            pred_boxes.detach().cpu().numpy() if isinstance(pred_boxes, torch.Tensor) else pred_boxes,
            dtype=np.float64,
        )
        p_scores = np.asarray(
            pred_scores.detach().cpu().numpy() if isinstance(pred_scores, torch.Tensor) else pred_scores,
            dtype=np.float64,
        )
        p_labels = np.asarray(
            pred_labels.detach().cpu().numpy() if isinstance(pred_labels, torch.Tensor) else pred_labels,
            dtype=np.int64,
        )
        p_masks = np.asarray(
            pred_masks.detach().cpu().numpy() if isinstance(pred_masks, torch.Tensor) else pred_masks,
            dtype=np.float32,
        )
        if p_masks.ndim == 4 and p_masks.shape[1] == 1:
            p_masks = p_masks[:, 0, :, :]

        for box, score, lbl, m in zip(p_boxes, p_scores, p_labels, p_masks):
            if int(lbl) != 1:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            self.coco_dt_boxes.append(
                {
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [x1, y1, bw, bh],
                    "score": float(score),
                }
            )
            bin_m = (m >= self.mask_prob_threshold).astype(np.uint8)
            self.coco_dt_masks.append(
                {
                    "image_id": img_id,
                    "category_id": 1,
                    "segmentation": _encode_binary_mask_rle(bin_m),
                    "score": float(score),
                }
            )

    def compute(self) -> dict[str, float]:
        """Run pycocotools COCOeval on accumulated compact RLE records."""
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        if len(self.coco_annotations) == 0 or len(self.coco_dt_boxes) == 0:
            return {
                "box_ap50": 0.0,
                "box_ap50_95": 0.0,
                "mask_ap50": 0.0,
                "mask_ap50_95": 0.0,
                "num_images": float(len(self.coco_images)),
                "num_detections": float(len(self.coco_dt_boxes)),
            }

        gt_dict = {
            "info": {"description": "Oxford-IIIT Pet Instance Segmentation (single class: pet)"},
            "licenses": [],
            "images": self.coco_images,
            "annotations": self.coco_annotations,
            "categories": [{"id": 1, "name": "pet"}],
        }

        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt = COCO()
            coco_gt.dataset = gt_dict
            coco_gt.createIndex()

            coco_dt_b = coco_gt.loadRes(self.coco_dt_boxes)
            eval_bbox = COCOeval(coco_gt, coco_dt_b, iouType="bbox")
            eval_bbox.evaluate()
            eval_bbox.accumulate()
            eval_bbox.summarize()

            coco_dt_m = coco_gt.loadRes(self.coco_dt_masks)
            eval_segm = COCOeval(coco_gt, coco_dt_m, iouType="segm")
            eval_segm.evaluate()
            eval_segm.accumulate()
            eval_segm.summarize()

        return {
            "box_ap50_95": float(max(0.0, eval_bbox.stats[0])),
            "box_ap50": float(max(0.0, eval_bbox.stats[1])),
            "mask_ap50_95": float(max(0.0, eval_segm.stats[0])),
            "mask_ap50": float(max(0.0, eval_segm.stats[1])),
            "num_images": float(len(self.coco_images)),
            "num_detections": float(len(self.coco_dt_boxes)),
        }


def evaluate_instance_coco_ap(
    predictions: Sequence[dict[str, Any]],
    ground_truths: Sequence[dict[str, Any]],
    mask_prob_threshold: float = 0.5,
) -> dict[str, float]:
    """Compute COCO Box AP@0.50, Box AP@0.50:0.95, Mask AP@0.50, Mask AP@0.50:0.95."""
    if len(predictions) != len(ground_truths):
        raise ValueError(
            f"predictions ({len(predictions)}) and ground_truths ({len(ground_truths)}) length mismatch."
        )
    evaluator = IncrementalCocoEvaluator(mask_prob_threshold=mask_prob_threshold)
    for pred, gt in zip(predictions, ground_truths):
        evaluator.update(
            image_id=int(gt["image_id"]),
            height=int(gt["height"]),
            width=int(gt["width"]),
            gt_boxes=gt["boxes"],
            gt_labels=gt["labels"],
            gt_masks=gt["masks"],
            pred_boxes=pred["boxes"],
            pred_scores=pred["scores"],
            pred_labels=pred["labels"],
            pred_masks=pred["masks"],
        )
    return evaluator.compute()


# ---------------------------------------------------------------------------
# D. Semantic vs. Instance Segmentation Matched Pet-Class IoU Comparison
# ---------------------------------------------------------------------------
def combine_instance_pet_mask(
    pred_masks: np.ndarray,
    pred_scores: np.ndarray,
    pred_labels: np.ndarray,
    target_hw: tuple[int, int],
    score_threshold: float = 0.5,
    mask_prob_threshold: float = 0.5,
    multi_detection_policy: str = "union",
) -> tuple[np.ndarray, int]:
    """Convert raw Mask R-CNN outputs into a single binary pet mask at ``target_hw``.

    Policy details (explicitly documented for the report):
    - Filter detections to class ``1`` (pet) with ``score >= score_threshold``.
    - Threshold soft mask probabilities at ``mask_prob_threshold``.
    - Multiple detections:
      * ``"union"`` (default): logical OR across all qualifying pet masks.
      * ``"top1"``: only the highest-scoring qualifying pet mask.
    - Missed detections (0 qualifying detections): returns an all-zero mask
      (resulting in IoU = 0.0 when ground truth contains a pet; failed predictions
      are NEVER discarded).
    """
    h, w = target_hw
    if pred_masks.size == 0 or pred_scores.size == 0:
        return np.zeros((h, w), dtype=np.uint8), 0

    masks_arr = np.asarray(pred_masks, dtype=np.float32)
    if masks_arr.ndim == 4 and masks_arr.shape[1] == 1:
        masks_arr = masks_arr[:, 0, :, :]

    scores_arr = np.asarray(pred_scores, dtype=np.float32)
    labels_arr = np.asarray(pred_labels, dtype=np.int64)

    keep = (labels_arr == 1) & (scores_arr >= score_threshold)
    kept_indices = np.where(keep)[0]
    if kept_indices.size == 0:
        return np.zeros((h, w), dtype=np.uint8), 0

    # Sort descending by confidence score
    order = kept_indices[np.argsort(-scores_arr[kept_indices])]
    policy = multi_detection_policy.lower()
    if policy == "top1":
        selected = order[:1]
    elif policy == "union":
        selected = order
    else:
        raise ValueError(
            f"Unsupported multi_detection_policy '{multi_detection_policy}'. Expected 'union' or 'top1'."
        )

    combined = np.zeros((h, w), dtype=np.uint8)
    for idx in selected:
        m_bin = (masks_arr[idx] >= mask_prob_threshold).astype(np.uint8)
        if m_bin.shape != (h, w):
            m_pil = Image.fromarray(m_bin * 255).resize((w, h), resample=Image.NEAREST)
            m_bin = (np.asarray(m_pil) > 127).astype(np.uint8)
        combined = np.maximum(combined, m_bin)

    return combined, int(len(kept_indices))


def compute_binary_iou(pred_bin: np.ndarray, gt_bin: np.ndarray) -> tuple[float, int, int]:
    """Compute binary IoU plus (intersection, union) pixel counts."""
    p = np.asarray(pred_bin) > 0
    g = np.asarray(gt_bin) > 0
    if p.shape != g.shape:
        raise ValueError(f"Mask shape mismatch: pred {p.shape} vs gt {g.shape}.")
    inter = int(np.logical_and(p, g).sum())
    union = int(np.logical_or(p, g).sum())
    iou = float(inter / union) if union > 0 else 1.0
    return iou, inter, union


def compare_semantic_vs_instance_pet_iou(
    image_ids: Sequence[str],
    gt_trimaps_256: Sequence[np.ndarray],
    semantic_preds_256: Sequence[np.ndarray],
    instance_pet_masks_256: Sequence[np.ndarray],
    instance_detection_counts: Sequence[int] | None = None,
    merge_border: bool = DEFAULT_MERGE_BORDER,
    eval_size: int = SEMANTIC_IMAGE_SIZE,
) -> dict[str, Any]:
    """Compare semantic U-Net vs instance Mask R-CNN pet-class IoU on identical image IDs.

    Both models are scored against the exact same ground-truth binary pet masks at
    ``eval_size x eval_size`` under the exact same ``merge_border`` convention.
    Missed detections remain included (IoU = 0.0 when GT has pet pixels).
    """
    n = len(image_ids)
    if not (len(gt_trimaps_256) == n == len(semantic_preds_256) == len(instance_pet_masks_256)):
        raise ValueError("All input sequences must have identical length matching image_ids.")

    det_counts = (
        list(instance_detection_counts)
        if instance_detection_counts is not None
        else [-1] * n
    )

    per_image_rows: list[dict[str, Any]] = []
    sem_inter_total = 0
    sem_union_total = 0
    inst_inter_total = 0
    inst_union_total = 0
    missed_detections = 0

    for img_id, raw_trimap, sem_pred, inst_pred, n_det in zip(
        image_ids, gt_trimaps_256, semantic_preds_256, instance_pet_masks_256, det_counts
    ):
        gt_pet = trimap_to_pet_binary_mask(raw_trimap, merge_border=merge_border)
        if merge_border:
            # Semantic classes: 0=pet, 1=background, 2=border
            sem_pet = ((sem_pred == 0) | (sem_pred == 2)).astype(np.uint8)
        else:
            sem_pet = (sem_pred == 0).astype(np.uint8)
        inst_pet = (inst_pred > 0).astype(np.uint8)

        if n_det == 0 or inst_pet.sum() == 0:
            missed_detections += 1

        sem_iou, s_inter, s_union = compute_binary_iou(sem_pet, gt_pet)
        inst_iou, i_inter, i_union = compute_binary_iou(inst_pet, gt_pet)

        sem_inter_total += s_inter
        sem_union_total += s_union
        inst_inter_total += i_inter
        inst_union_total += i_union

        per_image_rows.append(
            {
                "image_id": str(img_id),
                "semantic_pet_iou": sem_iou,
                "instance_pet_iou": inst_iou,
                "iou_diff_instance_minus_semantic": inst_iou - sem_iou,
                "instance_num_detections": int(n_det),
                "instance_missed": bool(n_det == 0 or inst_pet.sum() == 0),
            }
        )

    sem_ious = [r["semantic_pet_iou"] for r in per_image_rows]
    inst_ious = [r["instance_pet_iou"] for r in per_image_rows]

    return {
        "num_images": n,
        "eval_resolution": [eval_size, eval_size],
        "merge_border": bool(merge_border),
        "semantic_mean_per_image_pet_iou": float(np.mean(sem_ious)) if sem_ious else 0.0,
        "instance_mean_per_image_pet_iou": float(np.mean(inst_ious)) if inst_ious else 0.0,
        "semantic_global_pet_iou": (
            float(sem_inter_total / sem_union_total) if sem_union_total > 0 else 0.0
        ),
        "instance_global_pet_iou": (
            float(inst_inter_total / inst_union_total) if inst_union_total > 0 else 0.0
        ),
        "instance_missed_detections": int(missed_detections),
        "instance_missed_rate": float(missed_detections / n) if n > 0 else 0.0,
        "per_image": per_image_rows,
    }


# ---------------------------------------------------------------------------
# E. Consistent Inference Timing Benchmark
# ---------------------------------------------------------------------------
def benchmark_inference(
    forward_fn: Callable[[Any], Any],
    sample_inputs: Sequence[Any],
    device: torch.device,
    warmup_runs: int = 3,
    timed_runs: int = 10,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Measure synchronized wall-clock inference latency (ms/image) and peak VRAM."""
    if not sample_inputs:
        raise ValueError("sample_inputs must be non-empty.")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        for i in range(warmup_runs):
            _ = forward_fn(sample_inputs[i % len(sample_inputs)])
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for i in range(timed_runs):
            _ = forward_fn(sample_inputs[i % len(sample_inputs)])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_s = time.perf_counter() - t0

    total_images = timed_runs * batch_size
    ms_per_image = (elapsed_s * 1000.0) / max(1, total_images)
    return {
        "device": str(device),
        "batch_size": int(batch_size),
        "timed_runs": int(timed_runs),
        "total_images": int(total_images),
        "total_time_s": round(elapsed_s, 4),
        "ms_per_image": round(ms_per_image, 4),
        "images_per_sec": round(total_images / max(elapsed_s, 1e-9), 2),
        "peak_gpu_memory_mb": get_peak_gpu_memory_mb(device),
    }
