"""Unit & synthetic tests for all 5 M2 models, forward/backward steps, and all evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.m2.config import CLASSIFIER_MODELS, NUM_CLASSES
from src.m2.metrics import (
    SemanticMetricsAccumulator,
    combine_instance_pet_mask,
    compare_semantic_vs_instance_pet_iou,
    compute_classification_metrics,
    evaluate_instance_coco_ap,
)
from src.m2.models import build_classifier, build_instance_model, build_semantic_model


@pytest.mark.parametrize("model_key", CLASSIFIER_MODELS)
def test_classifiers_init_freezing_forward_backward_and_step(model_key: str) -> None:
    """Verify init, layer freezing counts, forward pass, CE loss, backprop, and optimizer update."""
    model_early, sum_early = build_classifier(
        model_key, num_classes=NUM_CLASSES, pretrained=False, dropout=0.2, freeze_stage="early"
    )
    _, sum_none = build_classifier(
        model_key, num_classes=NUM_CLASSES, pretrained=False, dropout=0.2, freeze_stage="none"
    )
    _, sum_bb = build_classifier(
        model_key, num_classes=NUM_CLASSES, pretrained=False, dropout=0.2, freeze_stage="backbone"
    )

    assert sum_none.trainable_params == sum_none.total_params
    assert sum_bb.trainable_params < sum_early.trainable_params < sum_none.trainable_params
    assert sum_early.frozen_params > 0 and len(sum_early.frozen_layers) > 0
    assert sum_early.model_size_mb > 0

    model_early.train()
    trainable = [p for p in model_early.parameters() if p.requires_grad]
    frozen = [p for p in model_early.parameters() if not p.requires_grad]
    head_before = trainable[-1].detach().clone()
    frozen_before = frozen[0].detach().clone()

    opt = torch.optim.AdamW(trainable, lr=1e-2)
    x = torch.randn(2, 3, 224, 224)
    y = torch.tensor([0, 15], dtype=torch.long)
    logits = model_early(x)
    assert logits.shape == (2, NUM_CLASSES)

    loss = nn.CrossEntropyLoss()(logits, y)
    assert torch.isfinite(loss)
    opt.zero_grad()
    loss.backward()
    opt.step()

    assert not torch.allclose(head_before, trainable[-1].detach())
    assert torch.equal(frozen_before, frozen[0].detach())


def test_unet_semantic_forward_backward_and_step() -> None:
    """Verify U-Net ResNet-34 init, 256x256 output logits, pixel CE loss, and parameter update."""
    model, summary = build_semantic_model(
        encoder_name="resnet34", pretrained=False, num_classes=3, freeze_encoder=False
    )
    assert summary.total_params > 20_000_000
    assert summary.output_shape == ["B", 3, 256, 256]

    model.train()
    param_ref = next(p for p in model.segmentation_head.parameters() if p.requires_grad)
    before = param_ref.detach().clone()

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randn(2, 3, 256, 256)
    y = torch.randint(0, 3, (2, 256, 256), dtype=torch.long)

    logits = model(x)
    assert logits.shape == (2, 3, 256, 256)
    loss = nn.CrossEntropyLoss()(logits, y)
    assert torch.isfinite(loss)
    opt.zero_grad()
    loss.backward()
    opt.step()

    assert not torch.allclose(before, param_ref.detach())


def test_maskrcnn_instance_forward_backward_eval_and_step() -> None:
    """Verify Mask R-CNN R50-FPN multi-task loss training step and inference output structure."""
    model, summary = build_instance_model(
        pretrained=False, num_classes=2, trainable_backbone_layers=3
    )
    assert summary.total_params > 40_000_000
    assert summary.frozen_params > 0 and summary.trainable_params > 0

    images = [torch.rand(3, 128, 128), torch.rand(3, 128, 128)]
    masks = torch.zeros((1, 128, 128), dtype=torch.uint8)
    masks[0, 20:90, 25:95] = 1
    targets = [
        {
            "boxes": torch.tensor([[25.0, 20.0, 95.0, 90.0]], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.int64),
            "masks": masks.clone(),
        },
        {
            "boxes": torch.tensor([[25.0, 20.0, 95.0, 90.0]], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.int64),
            "masks": masks.clone(),
        },
    ]

    model.train()
    head_param = model.roi_heads.box_predictor.cls_score.weight
    before = head_param.detach().clone()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)

    loss_dict = model(images, targets)
    assert {"loss_classifier", "loss_box_reg", "loss_mask", "loss_objectness", "loss_rpn_box_reg"}.issubset(
        loss_dict.keys()
    )
    total_loss = sum(loss_dict.values())
    assert torch.isfinite(total_loss)
    opt.zero_grad()
    total_loss.backward()
    opt.step()
    assert not torch.allclose(before, head_param.detach())

    model.eval()
    with torch.inference_mode():
        preds = model([images[0]])
    assert len(preds) == 1
    assert {"boxes", "labels", "scores", "masks"}.issubset(preds[0].keys())


def test_classification_metrics_known_example() -> None:
    """Verify exact classification accuracy, macro-F1, and confusion matrix."""
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 2])
    res = compute_classification_metrics(y_true, y_pred, num_classes=3)
    assert res["accuracy"] == pytest.approx(5.0 / 6.0)
    # Class 0: TP=1, FP=0, FN=1 -> F1 = 2/3
    # Class 1: TP=2, FP=1, FN=0 -> F1 = 4/5
    # Class 2: TP=2, FP=0, FN=0 -> F1 = 1.0
    expected_f1 = (2.0 / 3.0 + 0.8 + 1.0) / 3.0
    assert res["macro_f1"] == pytest.approx(expected_f1)
    assert res["confusion_matrix"].shape == (3, 3)


def test_semantic_metrics_known_example() -> None:
    """Verify exact hand-calculated per-class IoU, mean IoU, and pixel accuracy."""
    gt = np.array([[0, 0, 1, 2], [0, 1, 1, 2]], dtype=np.int64)
    pr = np.array([[0, 1, 1, 2], [0, 1, 2, 2]], dtype=np.int64)
    acc = SemanticMetricsAccumulator(num_classes=3)
    acc.update(pr, gt)
    m = acc.compute()
    # Total 8 pixels, 6 correct -> pixel_acc = 0.75
    # Class 0 (pet): TP=2, FP=0, FN=1 -> IoU = 2/3
    # Class 1 (bg):  TP=2, FP=1, FN=1 -> IoU = 2/4 = 0.5
    # Class 2 (brd): TP=2, FP=1, FN=0 -> IoU = 2/3
    assert m["pixel_accuracy"] == pytest.approx(0.75)
    assert m["pet_iou"] == pytest.approx(2.0 / 3.0)
    assert m["background_iou"] == pytest.approx(0.5)
    assert m["border_iou"] == pytest.approx(2.0 / 3.0)
    assert m["mean_iou"] == pytest.approx((2.0 / 3.0 + 0.5 + 2.0 / 3.0) / 3.0)


def test_instance_coco_ap_and_matched_pet_iou_comparison() -> None:
    """Verify COCO Box/Mask AP and matched semantic vs instance pet IoU including missed detections."""
    h, w = 64, 64
    gt_mask = np.zeros((1, h, w), dtype=np.uint8)
    gt_mask[0, 10:50, 12:52] = 1
    gt = [
        {
            "image_id": 1,
            "height": h,
            "width": w,
            "boxes": np.array([[12.0, 10.0, 52.0, 50.0]], dtype=np.float32),
            "labels": np.array([1], dtype=np.int64),
            "masks": gt_mask,
        }
    ]
    perfect_pred = [
        {
            "image_id": 1,
            "boxes": np.array([[12.0, 10.0, 52.0, 50.0]], dtype=np.float32),
            "scores": np.array([0.99], dtype=np.float32),
            "labels": np.array([1], dtype=np.int64),
            "masks": gt_mask[:, None, :, :].astype(np.float32),
        }
    ]
    ap = evaluate_instance_coco_ap(perfect_pred, gt)
    assert ap["box_ap50"] == pytest.approx(1.0, abs=1e-3)
    assert ap["box_ap50_95"] == pytest.approx(1.0, abs=1e-3)
    assert ap["mask_ap50"] == pytest.approx(1.0, abs=1e-3)
    assert ap["mask_ap50_95"] == pytest.approx(1.0, abs=1e-3)

    # Multi-detection union vs top1 policy
    m1 = np.zeros((h, w), dtype=np.float32)
    m1[10:30, 12:52] = 0.9
    m2 = np.zeros((h, w), dtype=np.float32)
    m2[30:50, 12:52] = 0.9
    stacked = np.stack([m1, m2], axis=0)[:, None, :, :]
    union_mask, n_det = combine_instance_pet_mask(
        stacked, np.array([0.9, 0.7]), np.array([1, 1]), (h, w), multi_detection_policy="union"
    )
    top1_mask, _ = combine_instance_pet_mask(
        stacked, np.array([0.9, 0.7]), np.array([1, 1]), (h, w), multi_detection_policy="top1"
    )
    assert n_det == 2
    assert union_mask.sum() > top1_mask.sum()

    # Matched semantic vs instance comparison MUST keep missed detections (IoU = 0.0)
    tri_a = np.full((h, w), 2, dtype=np.uint8)
    tri_a[10:50, 12:52] = 1
    sem_perfect = np.where(tri_a == 1, 0, 1).astype(np.uint8)
    inst_missed = np.zeros((h, w), dtype=np.uint8)

    comp = compare_semantic_vs_instance_pet_iou(
        image_ids=["img_perfect", "img_missed"],
        gt_trimaps_256=[tri_a, tri_a],
        semantic_preds_256=[sem_perfect, sem_perfect],
        instance_pet_masks_256=[gt_mask[0], inst_missed],
        instance_detection_counts=[1, 0],
        merge_border=False,
        eval_size=h,
    )
    assert comp["semantic_mean_per_image_pet_iou"] == pytest.approx(1.0)
    assert comp["instance_mean_per_image_pet_iou"] == pytest.approx(0.5)  # (1.0 + 0.0) / 2
    assert comp["instance_missed_detections"] == 1
    assert comp["num_images"] == 2
