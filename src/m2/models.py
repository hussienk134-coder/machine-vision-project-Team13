"""Milestone 2 model builders, freezing policies, and architectural introspection.

Milestone 2 Component Owners:
- Classifiers & Freeze Policies: Yasmine Ahmad Fergany (2200797)
- Semantic U-Net Builder:       Hussein Khaled Hussein (2201055)
- Instance Mask R-CNN Builder: Yassin Hussein Mustafa (2200843)

Covers all five Milestone 2 neural architectures:
1. EfficientNet-B0  (CNN classifier, 224x224 -> 37 breeds)
2. Swin-Tiny        (Transformer classifier, 224x224 -> 37 breeds)
3. ConvNeXt-Tiny    (Modern CNN classifier, 224x224 -> 37 breeds)
4. U-Net + ResNet34 (Semantic segmentation, 256x256 -> 3 trimap classes)
5. Mask R-CNN R50-FPN (Instance segmentation, COCO-pretrained -> background + pet)

Pretrained weights are NEVER silently replaced with random initialization when
``pretrained=True`` is requested: any download/cache failure raises an explicit error.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torchvision
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    EfficientNet_B0_Weights,
    Swin_T_Weights,
)
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)
from torchvision.models.detection._utils import overwrite_eps
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNN, MaskRCNNPredictor
from torchvision.models.resnet import resnet50
from torchvision.ops import misc as misc_nn_ops

from src.m2.config import (
    CLASSIFIER_IMAGE_SIZE,
    CLASSIFIER_MODELS,
    NUM_CLASSES,
    NUM_INSTANCE_CLASSES,
    NUM_SEMANTIC_CLASSES,
    SEMANTIC_IMAGE_SIZE,
)


@dataclass(frozen=True)
class ModelArchitectureSummary:
    """Structured model metadata required by page 5 of the official project brief."""

    model_key: str
    display_name: str
    family: str
    weights_source: str
    pretrained: bool
    freeze_policy: str
    input_shape: list[int | str]
    output_shape: list[int | str]
    head_description: str
    pretrained_layers: list[str]
    frozen_layers: list[str]
    finetuned_layers: list[str]
    new_layers: list[str]
    total_params: int
    trainable_params: int
    frozen_params: int
    new_head_params: int
    model_size_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_model_size_mb(model: nn.Module) -> float:
    """Compute exact parameter + buffer memory footprint in MiB (float32 baseline)."""
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return round((param_bytes + buffer_bytes) / (1024.0 ** 2), 3)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total, trainable, and frozen parameter counts."""
    total = sum(int(p.numel()) for p in model.parameters())
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": total - trainable,
    }


def _set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


# ---------------------------------------------------------------------------
# A. ImageNet-Pretrained Classifiers (224x224 -> 37 Breeds)
# ---------------------------------------------------------------------------
def build_classifier(
    model_key: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.2,
    freeze_stage: str = "early",
) -> tuple[nn.Module, ModelArchitectureSummary]:
    """Build one of the three ImageNet-pretrained classifiers with documented freezing.

    Freeze stages:
    - ``"none"``:     All backbone + head layers fine-tuned.
    - ``"early"``:    Early stem & initial stages frozen; upper semantic stages + new head trained.
    - ``"most"``:     All backbone stages except the last stage frozen; last stage + new head trained.
    - ``"backbone"``: Entire pretrained backbone frozen; only the new 37-class head is trained.
    """
    key = model_key.lower()
    if key not in CLASSIFIER_MODELS:
        raise ValueError(
            f"Unsupported classifier '{model_key}'. Choose from {CLASSIFIER_MODELS}."
        )
    stage = freeze_stage.lower()
    if stage not in ("none", "early", "most", "backbone"):
        raise ValueError(
            f"Unsupported freeze_stage '{freeze_stage}'. Expected 'none', 'early', 'most', or 'backbone'."
        )
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

    frozen_layers: list[str] = []
    finetuned_layers: list[str] = []

    if key == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = torchvision.models.efficientnet_b0(weights=weights)
        in_features = int(model.classifier[1].in_features)
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=False),
            nn.Linear(in_features, num_classes),
        )
        head_module = model.classifier
        display_name = "EfficientNet-B0"
        family = "CNN (Mobile Inverted Bottleneck + SE)"
        weights_source = (
            "torchvision:EfficientNet_B0_Weights.IMAGENET1K_V1" if pretrained else "random_init"
        )
        head_desc = f"Dropout(p={dropout:.2f}) -> Linear({in_features} -> {num_classes})"
        pretrained_layers = [f"features.{i}" for i in range(len(model.features))]
        new_layers = ["classifier.0 (Dropout)", "classifier.1 (Linear)"]

        # features has 9 blocks: 0 (stem), 1..7 (MBConv stages), 8 (top 1x1 conv)
        if stage == "none":
            _set_requires_grad(model.features, True)
            finetuned_layers = list(pretrained_layers)
        elif stage == "early":
            for i in range(len(model.features)):
                train_block = i >= 5
                _set_requires_grad(model.features[i], train_block)
                (finetuned_layers if train_block else frozen_layers).append(f"features.{i}")
        elif stage == "most":
            for i in range(len(model.features)):
                train_block = i >= 7
                _set_requires_grad(model.features[i], train_block)
                (finetuned_layers if train_block else frozen_layers).append(f"features.{i}")
        else:  # backbone
            _set_requires_grad(model.features, False)
            frozen_layers = list(pretrained_layers)

        _set_requires_grad(head_module, True)

    elif key == "swin_tiny":
        weights = Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        model = torchvision.models.swin_t(weights=weights)
        in_features = int(model.head.in_features)
        model.head = nn.Sequential(
            nn.Dropout(p=dropout, inplace=False),
            nn.Linear(in_features, num_classes),
        )
        head_module = model.head
        display_name = "Swin-Tiny"
        family = "Hierarchical Shifted-Window Vision Transformer"
        weights_source = (
            "torchvision:Swin_T_Weights.IMAGENET1K_V1" if pretrained else "random_init"
        )
        head_desc = f"Dropout(p={dropout:.2f}) -> Linear({in_features} -> {num_classes})"
        pretrained_layers = [f"features.{i}" for i in range(len(model.features))] + ["norm"]
        new_layers = ["head.0 (Dropout)", "head.1 (Linear)"]

        # features has 8 entries: 0 (patch embed), 1 (stage1), 2 (merge), 3 (stage2),
        # 4 (merge), 5 (stage3), 6 (merge), 7 (stage4)
        if stage == "none":
            _set_requires_grad(model.features, True)
            _set_requires_grad(model.norm, True)
            finetuned_layers = list(pretrained_layers)
        elif stage == "early":
            for i in range(len(model.features)):
                train_block = i >= 4
                _set_requires_grad(model.features[i], train_block)
                (finetuned_layers if train_block else frozen_layers).append(f"features.{i}")
            _set_requires_grad(model.norm, True)
            finetuned_layers.append("norm")
        elif stage == "most":
            for i in range(len(model.features)):
                train_block = i >= 6
                _set_requires_grad(model.features[i], train_block)
                (finetuned_layers if train_block else frozen_layers).append(f"features.{i}")
            _set_requires_grad(model.norm, True)
            finetuned_layers.append("norm")
        else:  # backbone
            _set_requires_grad(model.features, False)
            _set_requires_grad(model.norm, False)
            frozen_layers = list(pretrained_layers)

        _set_requires_grad(head_module, True)

    else:  # convnext_tiny
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = torchvision.models.convnext_tiny(weights=weights)
        in_features = int(model.classifier[2].in_features)
        # Preserve LayerNorm2d and Flatten, attach Dropout + 37-class Linear head
        norm_layer = model.classifier[0]
        flatten_layer = model.classifier[1]
        model.classifier = nn.Sequential(
            norm_layer,
            flatten_layer,
            nn.Dropout(p=dropout, inplace=False),
            nn.Linear(in_features, num_classes),
        )
        head_module = nn.ModuleList([model.classifier[2], model.classifier[3]])
        display_name = "ConvNeXt-Tiny"
        family = "Modernised Pure-ConvNet (7x7 Depthwise + LayerNorm)"
        weights_source = (
            "torchvision:ConvNeXt_Tiny_Weights.IMAGENET1K_V1" if pretrained else "random_init"
        )
        head_desc = (
            f"LayerNorm2d({in_features}) -> Flatten -> Dropout(p={dropout:.2f}) "
            f"-> Linear({in_features} -> {num_classes})"
        )
        pretrained_layers = [f"features.{i}" for i in range(len(model.features))] + [
            "classifier.0 (LayerNorm2d)"
        ]
        new_layers = ["classifier.2 (Dropout)", "classifier.3 (Linear)"]

        # features has 8 entries: 0 (stem), 1 (stage1), 2 (down), 3 (stage2),
        # 4 (down), 5 (stage3), 6 (down), 7 (stage4)
        if stage == "none":
            _set_requires_grad(model.features, True)
            _set_requires_grad(model.classifier[0], True)
            finetuned_layers = list(pretrained_layers)
        elif stage == "early":
            for i in range(len(model.features)):
                train_block = i >= 4
                _set_requires_grad(model.features[i], train_block)
                (finetuned_layers if train_block else frozen_layers).append(f"features.{i}")
            _set_requires_grad(model.classifier[0], True)
            finetuned_layers.append("classifier.0 (LayerNorm2d)")
        elif stage == "most":
            for i in range(len(model.features)):
                train_block = i >= 6
                _set_requires_grad(model.features[i], train_block)
                (finetuned_layers if train_block else frozen_layers).append(f"features.{i}")
            _set_requires_grad(model.classifier[0], True)
            finetuned_layers.append("classifier.0 (LayerNorm2d)")
        else:  # backbone
            _set_requires_grad(model.features, False)
            _set_requires_grad(model.classifier[0], False)
            frozen_layers = list(pretrained_layers)

        _set_requires_grad(model.classifier[2], True)
        _set_requires_grad(model.classifier[3], True)

    counts = count_parameters(model)
    new_head_params = sum(int(p.numel()) for p in head_module.parameters())
    summary = ModelArchitectureSummary(
        model_key=key,
        display_name=display_name,
        family=family,
        weights_source=weights_source,
        pretrained=bool(pretrained),
        freeze_policy=stage,
        input_shape=["B", 3, CLASSIFIER_IMAGE_SIZE, CLASSIFIER_IMAGE_SIZE],
        output_shape=["B", num_classes],
        head_description=head_desc,
        pretrained_layers=pretrained_layers,
        frozen_layers=frozen_layers,
        finetuned_layers=finetuned_layers,
        new_layers=new_layers,
        total_params=counts["total_params"],
        trainable_params=counts["trainable_params"],
        frozen_params=counts["frozen_params"],
        new_head_params=new_head_params,
        model_size_mb=compute_model_size_mb(model),
    )
    return model, summary


# ---------------------------------------------------------------------------
# B. Semantic Segmentation (U-Net + Pretrained ResNet-34 Encoder, 256x256 -> 3)
# ---------------------------------------------------------------------------
def build_semantic_model(
    encoder_name: str = "resnet34",
    pretrained: bool = True,
    num_classes: int = NUM_SEMANTIC_CLASSES,
    freeze_encoder: bool = False,
) -> tuple[nn.Module, ModelArchitectureSummary]:
    """Build U-Net with a pretrained ResNet-34 encoder via segmentation_models_pytorch."""
    import segmentation_models_pytorch as smp

    encoder_weights = "imagenet" if pretrained else None
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
        activation=None,  # Raw logits for pixel-wise CrossEntropyLoss
    )

    if freeze_encoder:
        _set_requires_grad(model.encoder, False)
        frozen_layers = [f"encoder ({encoder_name})"]
        finetuned_layers: list[str] = []
    else:
        _set_requires_grad(model.encoder, True)
        frozen_layers = []
        finetuned_layers = [f"encoder ({encoder_name})"]

    _set_requires_grad(model.decoder, True)
    _set_requires_grad(model.segmentation_head, True)

    counts = count_parameters(model)
    new_params = sum(int(p.numel()) for p in model.decoder.parameters()) + sum(
        int(p.numel()) for p in model.segmentation_head.parameters()
    )
    summary = ModelArchitectureSummary(
        model_key="unet_resnet34",
        display_name=f"U-Net ({encoder_name})",
        family="Encoder-Decoder Semantic Segmentation (U-Net)",
        weights_source=f"smp:{encoder_name}:imagenet" if pretrained else "random_init",
        pretrained=bool(pretrained),
        freeze_policy="encoder_frozen" if freeze_encoder else "full_finetune",
        input_shape=["B", 3, SEMANTIC_IMAGE_SIZE, SEMANTIC_IMAGE_SIZE],
        output_shape=["B", num_classes, SEMANTIC_IMAGE_SIZE, SEMANTIC_IMAGE_SIZE],
        head_description=(
            f"U-Net Decoder (256->128->64->32->16) + 3x3 Conv Segmentation Head -> {num_classes} logits "
            "(0=pet, 1=background, 2=border)"
        ),
        pretrained_layers=[f"encoder ({encoder_name}: conv1, bn1, layer1..layer4)"],
        frozen_layers=frozen_layers,
        finetuned_layers=finetuned_layers,
        new_layers=["decoder (5 upsampling skip blocks)", "segmentation_head (3x3 Conv -> 3)"],
        total_params=counts["total_params"],
        trainable_params=counts["trainable_params"],
        frozen_params=counts["frozen_params"],
        new_head_params=new_params,
        model_size_mb=compute_model_size_mb(model),
    )
    return model, summary


# ---------------------------------------------------------------------------
# C. Instance Segmentation (COCO-Pretrained Mask R-CNN ResNet-50 FPN)
# ---------------------------------------------------------------------------
def checkpoint_uses_frozen_bn(state_dict: dict[str, Any]) -> bool:
    """Detect whether a Mask R-CNN ``state_dict`` uses ``FrozenBatchNorm2d`` vs ``BatchNorm2d``.

    ``FrozenBatchNorm2d`` stores ``weight``, ``bias``, ``running_mean``, and ``running_var``
    as buffers without ``num_batches_tracked``, whereas ``nn.BatchNorm2d`` includes
    ``*.num_batches_tracked`` buffers (53 keys in ResNet-50) and exposes trainable BN
    parameters. Detecting this explicitly prevents both silent ``BatchNorm2d`` fallback
    during evaluation and optimizer parameter-group mismatch crashes on resume.
    """
    backbone_keys = [k for k in state_dict.keys() if k.startswith("backbone.body.")]
    if not backbone_keys:
        return True
    has_num_batches_tracked = any(k.endswith(".num_batches_tracked") for k in backbone_keys)
    return not has_num_batches_tracked


def _build_maskrcnn_r50_fpn_offline(
    trainable_backbone_layers: int = 3,
    use_frozen_bn: bool = True,
    frozen_bn_eps: float = 0.0,
) -> nn.Module:
    """Construct Mask R-CNN ResNet-50 FPN strictly offline (no weight downloads).

    When ``use_frozen_bn=True``, reproduces torchvision's exact ``COCO_V1`` training
    architecture: ``resnet50(..., norm_layer=FrozenBatchNorm2d)`` +
    ``_resnet_fpn_extractor(..., trainable_backbone_layers)`` + ``MaskRCNN(..., num_classes=91)``
    + ``overwrite_eps(model, 0.0)`` so parameter counts, parameter ordering, optimizer groups,
    ``FrozenBatchNorm2d.eps``, and forward numerics match ``COCO_V1`` bit-for-bit.
    """
    t_layers = int(trainable_backbone_layers)
    if t_layers < 0 or t_layers > 5:
        raise ValueError(
            f"trainable_backbone_layers must be in [0, 5], got {trainable_backbone_layers}."
        )
    if use_frozen_bn:
        backbone = resnet50(
            weights=None,
            progress=False,
            norm_layer=misc_nn_ops.FrozenBatchNorm2d,
        )
        backbone = _resnet_fpn_extractor(backbone, t_layers)
        model = MaskRCNN(backbone, num_classes=91)
        overwrite_eps(model, float(frozen_bn_eps))
        return model

    # Ordinary nn.BatchNorm2d offline architecture (used for random-init / unit-test models)
    model = maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
    )
    backbone_stages_for_freeze = ["conv1", "layer1", "layer2", "layer3", "layer4"]
    n_freeze = max(0, 5 - t_layers)
    for stage_name in backbone_stages_for_freeze[:n_freeze]:
        if hasattr(model.backbone.body, stage_name):
            _set_requires_grad(getattr(model.backbone.body, stage_name), False)
        if stage_name == "conv1" and hasattr(model.backbone.body, "bn1"):
            _set_requires_grad(model.backbone.body.bn1, False)
    return model


def build_instance_model(
    pretrained: bool = True,
    num_classes: int = NUM_INSTANCE_CLASSES,
    trainable_backbone_layers: int = 3,
    hidden_mask_dim: int = 256,
    use_frozen_bn: bool | None = None,
    frozen_bn_eps: float = 0.0,
) -> tuple[nn.Module, ModelArchitectureSummary]:
    """Build Mask R-CNN ResNet-50 FPN for background (0) + pet (1).

    Parameters
    ----------
    pretrained:
        When ``True``, loads ``MaskRCNN_ResNet50_FPN_Weights.COCO_V1`` (which uses
        ``FrozenBatchNorm2d`` with ``eps=0.0``).
        When ``False``, builds offline with zero network access; pass
        ``use_frozen_bn=True`` (or use ``checkpoint_uses_frozen_bn(state_dict)``)
        to reconstruct the exact ``COCO_V1`` ``FrozenBatchNorm2d(eps=0.0)``
        architecture for checkpoint resume and official TEST evaluation.
    """
    if pretrained:
        if use_frozen_bn is False:
            raise ValueError(
                "COCO_V1 pretrained Mask R-CNN always uses FrozenBatchNorm2d; "
                "cannot combine pretrained=True with use_frozen_bn=False."
            )
        model = maskrcnn_resnet50_fpn(
            weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1,
            trainable_backbone_layers=trainable_backbone_layers,
        )
        effective_frozen_bn = True
        weights_source = "torchvision:MaskRCNN_ResNet50_FPN_Weights.COCO_V1"
    else:
        effective_frozen_bn = bool(use_frozen_bn) if use_frozen_bn is not None else False
        model = _build_maskrcnn_r50_fpn_offline(
            trainable_backbone_layers=trainable_backbone_layers,
            use_frozen_bn=effective_frozen_bn,
            frozen_bn_eps=frozen_bn_eps,
        )
        weights_source = (
            f"offline_coco_v1_arch (FrozenBatchNorm2d, eps={float(frozen_bn_eps)})"
            if effective_frozen_bn
            else "random_init (BatchNorm2d)"
        )

    # Replace box predictor head for (background + pet)
    in_features_box = int(model.roi_heads.box_predictor.cls_score.in_features)
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features_box, num_classes)

    # Replace mask predictor head for (background + pet)
    in_features_mask = int(model.roi_heads.mask_predictor.conv5_mask.in_channels)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask, hidden_mask_dim, num_classes
    )

    counts = count_parameters(model)
    new_head_params = sum(
        int(p.numel()) for p in model.roi_heads.box_predictor.parameters()
    ) + sum(int(p.numel()) for p in model.roi_heads.mask_predictor.parameters())

    # Identify frozen vs fine-tuned ResNet-50 backbone stages
    backbone_stages = ["conv1", "layer1", "layer2", "layer3", "layer4"]
    frozen_count = max(0, 5 - int(trainable_backbone_layers))
    frozen_layers = [f"backbone.body.{s}" for s in backbone_stages[:frozen_count]]
    finetuned_layers = [f"backbone.body.{s}" for s in backbone_stages[frozen_count:]] + [
        "backbone.fpn",
        "rpn",
        "roi_heads.box_head",
        "roi_heads.mask_head",
    ]

    summary = ModelArchitectureSummary(
        model_key="maskrcnn_resnet50_fpn",
        display_name="Mask R-CNN (ResNet-50 FPN)",
        family="Two-Stage Instance Segmentation (RPN + RoIAlign + Box/Mask Heads)",
        weights_source=weights_source,
        pretrained=bool(pretrained),
        freeze_policy=f"trainable_backbone_layers={trainable_backbone_layers}",
        input_shape=["list[Tensor(3, H, W)] in [0, 1]"],
        output_shape=[
            "list[dict(boxes:(N,4), labels:(N,), scores:(N,), masks:(N,1,H,W))]"
        ],
        head_description=(
            f"FastRCNNPredictor({in_features_box} -> {num_classes} classes) + "
            f"MaskRCNNPredictor({in_features_mask} -> {hidden_mask_dim} -> {num_classes} masks)"
        ),
        pretrained_layers=[
            "backbone.body (ResNet-50)",
            "backbone.fpn",
            "rpn",
            "roi_heads.box_head",
            "roi_heads.mask_head",
        ],
        frozen_layers=frozen_layers,
        finetuned_layers=finetuned_layers,
        new_layers=[
            "roi_heads.box_predictor (FastRCNNPredictor)",
            "roi_heads.mask_predictor (MaskRCNNPredictor)",
        ],
        total_params=counts["total_params"],
        trainable_params=counts["trainable_params"],
        frozen_params=counts["frozen_params"],
        new_head_params=new_head_params,
        model_size_mb=compute_model_size_mb(model),
    )
    return model, summary
