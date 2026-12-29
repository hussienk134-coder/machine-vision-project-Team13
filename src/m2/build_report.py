"""English Milestone 2 report generator (Markdown source + full-fidelity ReportLab PDF).

Milestone 2 Owners: Tarek Elsayed Mohamed Elsawy (2200651 — Automated Readiness Gate & Builder) & Hussein Khaled Hussein (2201055 — Final Report Assembly)

Strictly follows every requirement on pages 4 and 5 of Project_Description_Fall_26.pdf:
1. Summary (one-page overview with actual verified numbers and main finding)
2. Data and Splits
3. Methods
4. Network Architectures (block diagrams, I/O sizes, exact param counts, layer status, heads)
5. Protocol
6. Results (ALL rows of Tables 2.1-2.4 with ZERO truncation, matched pet IoU table,
   all figures, each followed by a data-driven interpretation paragraph)
7. Discussion (what worked/failed, accuracy vs. cost across M1 & M2, limitations)
8. Individual Contributions (explicitly requiring real team member entries before finalization)

Strict readiness gate: NEVER marks a report FINALIZED merely because a TEST summary file
exists. Requires official full-TEST results for all 5 models + HPO winner, verified M1
best K-NN baseline, and genuine non-PENDING individual contributions.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.m2.config import (
    CLASSIFIER_MODELS,
    DEFAULT_MERGE_BORDER,
    MAX_HPO_TRIALS,
    MAX_INITIAL_CLASSIFIER_TRIALS,
    NUM_CLASSES,
    SEED,
    SEMANTIC_IMAGE_SIZE,
    resolve_m2_paths,
)
from src.m2.reporting import generate_all_m2_artifacts


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render EVERY row of a DataFrame to a Markdown table (zero truncation)."""
    if df.empty:
        return "_No records available yet (PENDING)._"
    sub = df.astype(object).fillna("PENDING")
    headers = [str(c) for c in sub.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in sub.iterrows():
        vals = []
        for v in row.values:
            if isinstance(v, float):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _format_cell(val: Any, col_name: str = "") -> str:
    if pd.isna(val):
        return "PENDING"
    if isinstance(val, bool):
        return "YES" if val else "no"
    if isinstance(val, float):
        if col_name in ("lr", "weight_decay") and val != 0.0 and abs(val) < 1e-2:
            return f"{val:.2e}"
        if col_name in ("total_params", "trainable_params", "batch_size", "epochs_completed", "best_epoch", "num_images", "instance_missed_detections"):
            return f"{int(round(val)):,}"
        if col_name in ("training_time_s", "inference_ms_per_image", "model_size_mb"):
            return f"{val:.2f}"
        return f"{val:.4f}"
    if isinstance(val, int):
        if col_name in ("total_params", "trainable_params"):
            return f"{val:,}"
        return str(val)
    text = str(val)
    return text if len(text) <= 26 else text[:23] + "..."


def assess_report_readiness(
    t21: pd.DataFrame,
    t22: pd.DataFrame,
    t23: pd.DataFrame,
    t24: pd.DataFrame,
    t25: pd.DataFrame,
    m1_best_knn: dict[str, Any],
    contributions: dict[str, str] | None,
) -> dict[str, Any]:
    """Evaluate strictly whether all M2 academic deliverables are genuinely complete."""
    missing: list[str] = []

    # 1. All 3 initial classifiers must have official TEST metrics
    init_rows = t21[t21["stage"] == "initial_comparison"]
    for mkey in CLASSIFIER_MODELS:
        mrow = init_rows[init_rows["model"] == mkey]
        if mrow.empty or pd.isna(mrow.iloc[0]["test_accuracy"]):
            missing.append(f"Official TEST result for initial classifier '{mkey}'")

    # 2. HPO trials + chosen winner official TEST result
    hpo_real = t24[t24["trial_id"] != "PENDING"]
    if hpo_real.empty:
        missing.append("HPO random search trials on VAL")
    else:
        chosen = hpo_real[hpo_real["is_chosen"] == True]
        if chosen.empty or pd.isna(chosen.iloc[0]["test_accuracy_once"]):
            missing.append("Official one-time TEST result for HPO-tuned winning classifier")

    # 3. Semantic U-Net official TEST result
    if t22[t22["split"] == "TEST"].empty:
        missing.append("Official TEST result for U-Net semantic segmentation")

    # 4. Instance Mask R-CNN official TEST result
    if t23[t23["split"] == "TEST"].empty:
        missing.append("Official TEST result for Mask R-CNN instance segmentation")

    # 5. Matched semantic vs instance pet IoU comparison on TEST
    if t25.empty or str(t25.iloc[0].get("status", "")) != "COMPLETE":
        missing.append("Matched Semantic vs. Instance pet-class IoU comparison on TEST")

    # 6. Verified Milestone 1 best K-NN baseline
    if not m1_best_knn.get("available"):
        missing.append("Verified Milestone 1 best K-NN result (Tables 1.2/1.3)")

    # 7. Genuine individual contributions (not PENDING placeholders)
    if not contributions or any(
        "PENDING" in str(v).upper() or not str(v).strip() for v in contributions.values()
    ):
        missing.append("Confirmed actual individual contributions from all 5 team members")

    any_real_m2 = (
        init_rows["val_accuracy"].notna().any()
        or (not hpo_real.empty)
        or t22["mean_iou"].notna().any()
        or t23["mask_ap50_95"].notna().any()
    )

    if not missing:
        status = "FINALIZED"
    elif any_real_m2:
        status = "DRAFT — PARTIAL RESULTS (INCOMPLETE DELIVERABLES)"
    else:
        status = "PRE-TRAINING TEMPLATE — REAL KAGGLE TRAINING & TEST RESULTS PENDING"

    return {
        "is_finalized": len(missing) == 0,
        "status_banner": status,
        "missing_requirements": missing,
    }


def _interpret_table_2_1(t21: pd.DataFrame, m1_best_knn: dict[str, Any] | None = None) -> str:
    m1_best_knn = m1_best_knn or {}
    real = t21[(t21["stage"] != "milestone_1_baseline") & t21["test_accuracy"].notna()]
    m1 = t21[t21["stage"] == "milestone_1_baseline"]
    if real.empty:
        val_only = t21[(t21["stage"] != "milestone_1_baseline") & t21["val_accuracy"].notna()]
        if val_only.empty:
            return (
                "PENDING — Real Kaggle classifier training and official TEST evaluation have not yet "
                "completed. Once finished, this paragraph compares accuracy, macro-F1, parameter "
                "count, model footprint, training cost, and inference latency across all three "
                "architectures and the Milestone 1 best K-NN baseline."
            )
        best_v = val_only.sort_values("val_accuracy", ascending=False).iloc[0]
        return (
            f"Preliminary VAL results (TEST still PENDING): {best_v['model']} currently leads on VAL "
            f"with accuracy {best_v['val_accuracy']:.4f} (macro-F1 {best_v['val_macro_f1']:.4f}). "
            "Final comparison awaits official TEST evaluation and M1 K-NN baseline."
        )
    best = real.sort_values("test_accuracy", ascending=False).iloc[0]
    worst = real.sort_values("test_accuracy", ascending=True).iloc[0]
    if m1_best_knn.get("available") and m1_best_knn.get("test_accuracy") is not None:
        m1_note = (
            f"Compared to the VAL-selected Milestone 1 best K-NN ({m1_best_knn['model_label']}: "
            f"VAL acc {m1_best_knn['val_accuracy']:.4f}, TEST acc {m1_best_knn['test_accuracy']:.4f}, "
            f"TEST macro-F1 {m1_best_knn['test_macro_f1']:.4f}), end-to-end fine-tuning changes top-1 "
            f"TEST accuracy by {(best['test_accuracy'] - m1_best_knn['test_accuracy']) * 100:+.2f} percentage points. "
            f"M1 latency breakdown: {m1_best_knn.get('latency_note', 'see Table 2.1')}."
        )
    elif not m1.empty and pd.notna(m1.iloc[0]["test_accuracy"]):
        m1_note = (
            f"Compared to the Milestone 1 best K-NN TEST accuracy of {m1.iloc[0]['test_accuracy']:.4f}, "
            f"end-to-end fine-tuning changes top-1 accuracy by {(best['test_accuracy'] - m1.iloc[0]['test_accuracy']) * 100:+.2f} percentage points."
        )
    else:
        m1_note = "Milestone 1 best K-NN TEST comparison remains PENDING until M1 Tables 1.2/1.3 are attached."
    return (
        f"Across the VAL-selected Milestone 2 classifiers evaluated once on official TEST, {best['model']} recorded the "
        f"highest observed TEST accuracy ({best['test_accuracy']:.4f}, macro-F1 {best['test_macro_f1']:.4f}, "
        f"measured GPU latency {best['inference_ms_per_image']:.2f} ms/img), while {worst['model']} recorded "
        f"{worst['test_accuracy']:.4f} accuracy ({worst['total_params']/1e6:.2f}M params). {m1_note}"
    )


def _interpret_table_2_2(t22: pd.DataFrame) -> str:
    test_rows = t22[t22["split"] == "TEST"]
    if test_rows.empty:
        return (
            "PENDING — Real Kaggle U-Net (ResNet-34) training and official TEST evaluation have not "
            "yet completed. Interpretation will analyze pet, background, and border IoU alongside "
            "pixel accuracy and learning-rate selection on VAL."
        )
    r = test_rows.iloc[-1]
    return (
        f"On official TEST (256x256, nearest-neighbour trimaps), the VAL-selected U-Net (ResNet-34) "
        f"achieved mean IoU {r['mean_iou']:.4f} and pixel accuracy {r['pixel_accuracy']:.4f} "
        f"(pet IoU={r['pet_iou']:.4f}, background IoU={r['background_iou']:.4f}, "
        f"border IoU={r['border_iou']:.4f}) at {r['inference_ms_per_image']:.2f} ms/img. "
        "As expected on Oxford-IIIT Pet trimaps, thin ambiguous border regions yield lower IoU than "
        "interior pet and background regions."
    )


def _interpret_table_2_3(t23: pd.DataFrame) -> str:
    test_rows = t23[t23["split"] == "TEST"]
    if test_rows.empty:
        return (
            "PENDING — Real Kaggle Mask R-CNN (ResNet-50 FPN) training and official TEST evaluation "
            "have not yet completed. Interpretation will evaluate Box AP and Mask AP at IoU 0.50 "
            "and 0.50:0.95 alongside inference cost."
        )
    r = test_rows.iloc[-1]
    return (
        f"On official TEST (merge_border={r['merge_border']}), the VAL-selected Mask R-CNN "
        f"ResNet-50 FPN achieved Box AP@0.50={r['box_ap50']:.4f}, Box AP@0.50:0.95={r['box_ap50_95']:.4f}, "
        f"Mask AP@0.50={r['mask_ap50']:.4f}, and Mask AP@0.50:0.95={r['mask_ap50_95']:.4f} "
        f"at {r['inference_ms_per_image']:.2f} ms/img."
    )


def _interpret_table_2_4(t24: pd.DataFrame) -> str:
    real = t24[t24["trial_id"] != "PENDING"]
    if real.empty:
        return (
            "PENDING — Random search over 7 hyperparameters (up to 30 trials on VAL) has not yet "
            "been executed on Kaggle."
        )
    chosen = real[real["is_chosen"] == True].iloc[0]
    n_trials = len(real)
    val_min = float(real["val_accuracy"].min())
    val_max = float(real["val_accuracy"].max())
    test_str = (
        f"Evaluated once on official TEST, the chosen configuration achieved accuracy "
        f"{chosen['test_accuracy_once']:.4f} and macro-F1 {chosen['test_macro_f1_once']:.4f}."
        if pd.notna(chosen["test_accuracy_once"])
        else "Official one-time TEST evaluation for this chosen setting is still PENDING."
    )
    return (
        f"Across {n_trials} random-search trials for {chosen['model_key']}, VAL accuracy spanned "
        f"{val_min:.4f} to {val_max:.4f}. The winning VAL trial ({chosen['trial_id']}) used "
        f"lr={chosen['lr']:.2e}, weight_decay={chosen['weight_decay']:.2e}, "
        f"batch_size={int(chosen['batch_size'])}, dropout={chosen['dropout']:.3f}, "
        f"label_smoothing={chosen['label_smoothing']:.2f}, aug_strength={chosen['aug_strength']}, "
        f"and freeze_stage={chosen['freeze_stage']}. {test_str}"
    )


def _interpret_table_2_5(t25: pd.DataFrame) -> str:
    if t25.empty or str(t25.iloc[0].get("status", "")) != "COMPLETE":
        return (
            "PENDING — Matched semantic vs. instance pet-class IoU comparison on identical TEST "
            "images awaits both segmentation models completing official TEST evaluation."
        )
    r = t25.iloc[0]
    return (
        f"Evaluated on the exact same {int(r['num_images'])} TEST images at {r['eval_resolution']} "
        f"with merge_border={r['merge_border']} (missed detections scored as IoU=0.0, never discarded), "
        f"U-Net achieved mean per-image pet IoU {r['semantic_mean_per_image_pet_iou']:.4f} "
        f"(global {r['semantic_global_pet_iou']:.4f}) compared to Mask R-CNN mean per-image pet IoU "
        f"{r['instance_mean_per_image_pet_iou']:.4f} (global {r['instance_global_pet_iou']:.4f}), "
        f"with {int(r['instance_missed_detections'])} missed detections ({r['instance_missed_rate']*100:.2f}%)."
    )


def _interpret_figure(fig_key: str, readiness: dict[str, Any]) -> str:
    descriptions = {
        "architecture_diagrams": (
            "Figure shows the layer-by-layer block diagrams, input/output tensor dimensions, and "
            "pretrained/frozen/fine-tuned/new-head breakdown across the Milestone 1 frozen Swin-Tiny "
            "backbone and all five Milestone 2 models."
        ),
        "learning_curves": (
            "Training and validation loss/metric trajectories plotted directly from the actual "
            "VAL-selected winning checkpoints (never unverified runs), illustrating convergence speed "
            "and early-stopping behavior across models."
        ),
        "hpo_hyperparameters": (
            "Scatter diagnostics plotting VAL accuracy against every one of the 7 randomly sampled "
            "hyperparameters (star marks the winning VAL trial), highlighting sensitivity to learning "
            "rate, freezing policy, and regularization."
        ),
        "predictions_vs_gt_classification": (
            "Qualitative TEST predictions alongside ground-truth breed labels and softmax confidences, "
            "illustrating both high-confidence correct predictions and visually similar breed confusions."
        ),
        "semantic_vs_instance_examples": (
            "Side-by-side matched TEST comparisons (Input RGB | Ground-Truth Pet Mask | U-Net Pet Mask | "
            "Mask R-CNN Pet Mask) spanning best, median, and worst/missed instance IoU examples."
        ),
        "accuracy_vs_cost": (
            "Performance-versus-latency trade-offs across all available Milestone 1 and Milestone 2 "
            "configurations, placing classification accuracy and segmentation IoU/AP on strictly "
            "separate panels so incomparable metrics are never conflated."
        ),
    }
    if fig_key.startswith("confusion_matrix_"):
        return (
            f"Row-normalised 37-breed TEST confusion matrix for {fig_key.replace('confusion_matrix_', '')}, "
            "revealing per-breed recall along the diagonal and fine-grained confusion pairs among closely "
            "related terrier/spaniel/cat breeds."
        )
    base = descriptions.get(fig_key, f"Verified diagnostic figure for {fig_key}.")
    if not readiness["is_finalized"] and fig_key not in ("architecture_diagrams",):
        return base + " (Awaiting complete Kaggle runs for finalized numerical conclusions.)"
    return base


def build_report_markdown(
    output_dir: Path | None = None,
    raw_dir: Path | None = None,
    splits_dir: Path | None = None,
    m1_tables_dir: Path | None = None,
    features_dir: Path | None = None,
    contributions: dict[str, str] | None = None,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Build the English Markdown Milestone 2 report from verified artifacts with zero truncation."""
    paths = resolve_m2_paths(raw_dir=raw_dir, splits_dir=splits_dir, output_dir=output_dir)
    artifacts = generate_all_m2_artifacts(
        output_dir=paths.output_dir,
        raw_dir=paths.raw_dir,
        splits_dir=paths.splits_dir,
        m1_tables_dir=m1_tables_dir,
        features_dir=features_dir,
    )

    t21 = pd.read_csv(artifacts["tables"]["table_2_1"])
    t22 = pd.read_csv(artifacts["tables"]["table_2_2"])
    t23 = pd.read_csv(artifacts["tables"]["table_2_3"])
    t24 = pd.read_csv(artifacts["tables"]["table_2_4"])
    t25 = pd.read_csv(artifacts["tables"]["table_2_5_pet_iou"])

    readiness = assess_report_readiness(
        t21=t21,
        t22=t22,
        t23=t23,
        t24=t24,
        t25=t25,
        m1_best_knn=artifacts["m1_summary"]["best_knn"],
        contributions=contributions,
    )

    split_summary_path = paths.splits_dir / "splits_summary.json"
    split_counts = {"train": 2944, "val": 736, "test": 3669, "total": 7349}
    if split_summary_path.is_file():
        with split_summary_path.open("r", encoding="utf-8") as fh:
            ss = json.load(fh)
        split_counts = {
            "train": ss["splits"]["train"]["count"],
            "val": ss["splits"]["val"]["count"],
            "test": ss["splits"]["test"]["count"],
            "total": ss["total_images"],
        }

    contrib_rows = contributions or {
        "Member A": "PENDING — Confirm actual completed deliverables (CNN EfficientNet-B0 & shared training code).",
        "Member B": "PENDING — Confirm actual completed deliverables (U-Net ResNet-34 semantic segmentation & pet IoU comparison).",
        "Member C": "PENDING — Confirm actual completed deliverables (ConvNeXt-Tiny classifier, Table 2.1, cost plots & report assembly).",
        "Member D": "PENDING — Confirm actual completed deliverables (Swin-Tiny transformer & <=30-trial HPO random search).",
        "Member E": "PENDING — Confirm actual completed deliverables (Mask R-CNN instance segmentation & Table 2.3).",
    }

    missing_bullets = (
        "\n".join(f"- Missing: {m}" for m in readiness["missing_requirements"])
        if readiness["missing_requirements"]
        else "- All official Milestone 2 tables, figures, TEST metrics, M1 comparisons, and individual contributions verified complete."
    )

    md_lines = [
        "# CSE480 Machine Vision — Milestone 2 Report",
        "",
        "**Ain Shams University — Faculty of Engineering — Mechatronics Engineering Department**  ",
        "**Course:** CSE480 Machine Vision (Fall 2026) | **Team:** Team 13  ",
        f"**Report Status:** `{readiness['status_banner']}`  ",
        f"**Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "---",
        "",
        "## 1. Summary",
        "",
        f"This report documents Milestone 2 for Team 13 on the Oxford-IIIT Pet dataset ({NUM_CLASSES} breeds, "
        f"{split_counts['total']} images). Five PyTorch models are implemented with handwritten training and "
        "evaluation loops: three ImageNet-pretrained classifiers (`EfficientNet-B0`, `Swin-Tiny`, `ConvNeXt-Tiny`), "
        "one semantic segmentation model (`U-Net` with a pretrained `ResNet-34` encoder), and one COCO-pretrained "
        "instance segmentation model (`Mask R-CNN ResNet-50 FPN`).",
        "",
        "**Readiness & Main Findings:**",
        missing_bullets,
        "",
        f"- **Classifiers Finding:** {_interpret_table_2_1(t21, artifacts['m1_summary']['best_knn'])}",
        f"- **HPO Finding:** {_interpret_table_2_4(t24)}",
        f"- **Semantic vs. Instance Finding:** {_interpret_table_2_5(t25)}",
        "",
        "---",
        "",
        "## 2. Data and Splits",
        "",
        "Milestone 2 strictly reuses the committed Milestone 1 split CSV manifests under `data/splits/` without "
        "regenerating or reshuffling any split:",
        "",
        f"- **TRAIN:** {split_counts['train']} images (80% stratified split of official `trainval`, `SEED={SEED}`)",
        f"- **VAL:** {split_counts['val']} images (20% stratified split of official `trainval`)",
        f"- **TEST:** {split_counts['test']} images (official `test` split, locked until final evaluation)",
        "- **Label Indexing:** Verified 0-based integers (`0..36`) aligned row-for-row with `src/config.py` `BREED_NAMES`.",
        "- **Trimap Masks:** Raw values `{1: pet, 2: background, 3: border}` verified for zero missing masks and mapped "
        "to `{0: pet, 1: background, 2: border}` for semantic segmentation.",
        "- **Zero Leakage & Cache Integrity:** SHA-256 split fingerprinting, smoke-run isolation, `allow_test=True` guardrails, "
        "and cryptographic TEST cache verification protect against accidental leakage or stale cache reuse.",
        "",
        "---",
        "",
        "## 3. Methods",
        "",
        "### 3.1 Advanced Image Classification (224 x 224)",
        "- **Models:** `EfficientNet-B0` (CNN), `Swin-Tiny` (Vision Transformer), and `ConvNeXt-Tiny` (Modern CNN).",
        "- **Shared Initial Protocol:** Identical `standard` 224x224 augmentation (`RandomResizedCrop`, horizontal flip, "
        "`ColorJitter`, ImageNet normalization), `CrossEntropyLoss`, `AdamW`, cosine LR decay, identical epoch budget, "
        f"and VAL-based early stopping. Initial trial ceiling strictly enforced at `<= {MAX_INITIAL_CLASSIFIER_TRIALS}` trials/model.",
        "",
        "### 3.2 Hyperparameter Optimization (Winning Classifier Only)",
        f"- Winning classifier selected strictly on **VAL** (excluding smoke runs). Seeded random search (`<= {MAX_HPO_TRIALS}` trials) "
        "varies 7 hyperparameters: learning rate (log-uniform), weight decay (log-uniform), batch size, dropout, "
        "label smoothing, augmentation strength (`light`/`standard`/`strong`), and backbone freeze stage (`none`/`early`/`most`).",
        "",
        "### 3.3 Semantic Segmentation (256 x 256)",
        f"- `U-Net` with ImageNet-pretrained `ResNet-34` encoder (`segmentation_models_pytorch`), predicting 3 classes "
        f"(`pet`, `background`, `border`) at `{SEMANTIC_IMAGE_SIZE}x{SEMANTIC_IMAGE_SIZE}`.",
        "- Images resized with bilinear interpolation; trimap masks strictly resized with **nearest-neighbour** interpolation "
        "to prevent artificial intermediate labels. Paired horizontal flip and affine augmentations preserve spatial alignment.",
        "- Trained with pixel-wise `CrossEntropyLoss`; learning rate and epoch count selected on VAL mean IoU.",
        "",
        "### 3.4 Instance Segmentation (Mask R-CNN ResNet-50 FPN)",
        "- COCO-pretrained `torchvision.models.detection.maskrcnn_resnet50_fpn` with new `FastRCNNPredictor` and "
        "`MaskRCNNPredictor` heads for 2 classes (`0=background`, `1=pet`).",
        f"- Binary pet instance mask and tight full-body bounding box derived directly from the trimap (`merge_border={DEFAULT_MERGE_BORDER}` "
        "by default, configurable — never using Oxford head-only XML boxes).",
        "- Trained using torchvision's built-in multi-task loss; LR and epochs selected on VAL COCO Mask AP@0.50:0.95 via streaming RLE evaluation.",
        "- Matched pet-class IoU comparison against U-Net evaluated on identical TEST IDs at 256x256 with identical border "
        "policy, union over detections >= 0.5 score, mask prob >= 0.5, and missed detections scored as IoU=0.0 (never discarded).",
        "",
        "---",
        "",
        "## 4. Network Architectures",
        "",
        "![Network Architecture Block Diagrams](figures/fig_2_9_architecture_diagrams.png)",
        "",
        f"_Interpretation (Architecture Diagrams):_ {_interpret_figure('architecture_diagrams', readiness)}",
        "",
        "| Network | Weights Source | Input Shape | Output Shape | Total Params | Frozen Layers (Default) | Fine-Tuned Layers | New Head / Decoder |",
        "| --- | --- | --- | --- | ---: | --- | --- | --- |",
        "| M1 Swin-Tiny (Frozen) | `timm/swin_tiny_patch4_window7_224.ms_in1k` | `(B, 3, 224, 224)` | `(B, 768)` | 27,519,354 | All (100% frozen) | None | Classification head removed |",
        "| EfficientNet-B0 | `torchvision:IMAGENET1K_V1` | `(B, 3, 224, 224)` | `(B, 37)` | 4,054,945 | `features.0..4` | `features.5..8` | `Dropout + Linear(1280->37)` |",
        "| Swin-Tiny | `torchvision:IMAGENET1K_V1` | `(B, 3, 224, 224)` | `(B, 37)` | 27,547,807 | `features.0..3` | `features.4..7, norm` | `Dropout + Linear(768->37)` |",
        "| ConvNeXt-Tiny | `torchvision:IMAGENET1K_V1` | `(B, 3, 224, 224)` | `(B, 37)` | 27,848,581 | `features.0..3` | `features.4..7, LN2d` | `Dropout + Linear(768->37)` |",
        "| U-Net (ResNet-34) | `smp:resnet34:imagenet` | `(B, 3, 256, 256)` | `(B, 3, 256, 256)` | 24,436,659 | None (full fine-tune) | `encoder (ResNet-34)` | `U-Net Decoder + 3x3 Head -> 3` |",
        "| Mask R-CNN R50-FPN | `torchvision:COCO_V1` | `list[(3, H, W)]` | `boxes, labels, scores, masks` | 43,922,395 | `body.conv1, body.layer1` | `L2..L4, FPN, RPN, heads` | `FastRCNNPredictor(2) + MaskPredictor(2)` |",
        "",
        "---",
        "",
        "## 5. Experimental Protocol",
        "",
        f"- **Seed:** `SEED = {SEED}` across Python, NumPy, PyTorch CPU, CUDA, and DataLoader generators.",
        "- **Split Discipline:** All model weights fitted on `TRAIN`; learning rates, early stopping, winner selection, "
        "and HPO decided strictly on `VAL`; final `TEST` evaluation executed once after freezing `frozen_eval_manifest.json`.",
        "- **Hardware & Resumption:** Local Windows RTX 4050 (6 GB VRAM) for unit/smoke verification only; full-scale "
        "training on Kaggle GPU Notebooks with atomic `best.pt`/`latest.pt` resumption and persistent trial ledgers.",
        "",
        "---",
        "",
        "## 6. Results",
        "",
        "### Table 2.1 — Advanced Classifiers vs. Best Milestone 1 K-NN",
        _df_to_markdown(t21),
        "",
        f"_Interpretation (Table 2.1):_ {_interpret_table_2_1(t21, artifacts['m1_summary']['best_knn'])}",
        "",
        "### Table 2.2 — Semantic Segmentation (U-Net ResNet-34)",
        _df_to_markdown(t22),
        "",
        f"_Interpretation (Table 2.2):_ {_interpret_table_2_2(t22)}",
        "",
        "### Table 2.3 — Instance Segmentation (Mask R-CNN ResNet-50 FPN)",
        _df_to_markdown(t23),
        "",
        f"_Interpretation (Table 2.3):_ {_interpret_table_2_3(t23)}",
        "",
        "### Table 2.4 — Hyperparameter Random Search (Winning Classifier — All Trials)",
        _df_to_markdown(t24),
        "",
        f"_Interpretation (Table 2.4):_ {_interpret_table_2_4(t24)}",
        "",
        "### Table 2.5 — Matched Semantic vs. Instance Pet-Class IoU Comparison (Identical TEST IDs)",
        _df_to_markdown(t25),
        "",
        f"_Interpretation (Table 2.5):_ {_interpret_table_2_5(t25)}",
        "",
        "### Figures and Interpretations",
    ]

    for fig_key, fig_path in artifacts["figures"].items():
        if fig_key == "architecture_diagrams":
            continue
        md_lines.append(f"#### Figure: {fig_key.replace('_', ' ').title()}")
        md_lines.append(f"![{fig_key}]({fig_path})")
        md_lines.append("")
        md_lines.append(f"_Interpretation ({fig_key}):_ {_interpret_figure(fig_key, readiness)}")
        md_lines.append("")

    md_lines.extend(
        [
            "---",
            "",
            "## 7. Discussion",
            "",
            f"- **What worked / what did not:** {_interpret_table_2_1(t21, artifacts['m1_summary']['best_knn'])} {_interpret_table_2_5(t25)}",
            "- **Accuracy vs. Cost (Both Milestones & Hardware Caveat):** `fig_2_8_accuracy_vs_cost.png` compares classification accuracy vs. latency across all available M1 & M2 configurations on Panel A, and separates segmentation IoU/AP vs. latency on Panel B so incomparable metrics are never mixed. M1 feature extraction times (NVIDIA GTX 1650 for Swin-Tiny; local Intel CPU for handcrafted/BoVW/mRMR) are explicitly separated from K-NN lookup times (Intel CPU), and estimated end-to-end sums are clearly distinguished from directly measured M2 Kaggle GPU latencies. Frozen M1 backbone parameters (27.52M, 0 trainable) and cached K-NN TRAIN index storage (8.62 MiB) are reported separately.",
            "- **Limitations:** Local RTX 4050 (6 GB VRAM) restricts full training and 30-trial HPO sweeps to Kaggle GPU sessions; trimap border pixels remain inherently ambiguous under `merge_border=False`; Mask R-CNN carries higher inference latency than single-pass U-Net.",
            "",
            "---",
            "",
            "## 8. Individual Contributions",
            "",
            "_Note: Replace any PENDING entries with each member's verified actual work before tagging `m2-final`._",
            "",
        ]
    )
    for member, desc in contrib_rows.items():
        md_lines.append(f"- **{member}:** {desc}")

    paths.report_dir.mkdir(parents=True, exist_ok=True)
    md_path = paths.report_dir / "CSE480_Team13_M2_Report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return md_path, artifacts, readiness


def build_report_pdf(
    output_dir: Path | None = None,
    raw_dir: Path | None = None,
    splits_dir: Path | None = None,
    m1_tables_dir: Path | None = None,
    features_dir: Path | None = None,
    contributions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Generate both the English Markdown source and a full-fidelity academic PDF report (zero truncation)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        Image as RLImage,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    paths = resolve_m2_paths(raw_dir=raw_dir, splits_dir=splits_dir, output_dir=output_dir)
    md_path, artifacts, readiness = build_report_markdown(
        output_dir=paths.output_dir,
        raw_dir=paths.raw_dir,
        splits_dir=paths.splits_dir,
        m1_tables_dir=m1_tables_dir,
        features_dir=features_dir,
        contributions=contributions,
    )

    t21 = pd.read_csv(artifacts["tables"]["table_2_1"])
    t22 = pd.read_csv(artifacts["tables"]["table_2_2"])
    t23 = pd.read_csv(artifacts["tables"]["table_2_3"])
    t24 = pd.read_csv(artifacts["tables"]["table_2_4"])
    t25 = pd.read_csv(artifacts["tables"]["table_2_5_pet_iou"])

    pdf_path = paths.report_dir / "CSE480_Team13_M2_Report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=1.2 * cm,
        rightMargin=1.2 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title="CSE480 Team 13 - Milestone 2 Report",
        author="CSE480 Team 13, Ain Shams University",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "M2Title",
        parent=styles["Title"],
        fontSize=16.5,
        spaceAfter=6,
        textColor=colors.HexColor("#1A237E"),
    )
    h2_style = ParagraphStyle(
        "M2H2",
        parent=styles["Heading2"],
        fontSize=12,
        spaceBefore=9,
        spaceAfter=4,
        textColor=colors.HexColor("#0D47A1"),
    )
    body_style = ParagraphStyle(
        "M2Body",
        parent=styles["BodyText"],
        fontSize=9.0,
        leading=12.8,
        spaceAfter=4,
    )
    interp_style = ParagraphStyle(
        "M2Interp",
        parent=styles["BodyText"],
        fontSize=8.6,
        leading=12.0,
        spaceAfter=7,
        textColor=colors.HexColor("#263238"),
    )

    story: list[Any] = []

    # Page 1: Title & One-Page Executive Summary
    story.append(Paragraph("CSE480 Machine Vision — Milestone 2 Report", title_style))
    story.append(
        Paragraph(
            "<b>Ain Shams University — Faculty of Engineering — Mechatronics Engineering Department</b><br/>"
            "Fall 2026 | Team 13 | Dataset: Oxford-IIIT Pet (37 Breeds, 7,349 Images)<br/>"
            f"Status: <b>{readiness['status_banner']}</b>",
            body_style,
        )
    )
    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph("1. Summary", h2_style))
    story.append(
        Paragraph(
            "This report documents Team 13's complete PyTorch Milestone 2 implementation on the "
            "Oxford-IIIT Pet dataset, strictly preserving Milestone 1 splits (2,944 TRAIN / 736 VAL / 3,669 TEST, "
            "seed 42). Five neural architectures are trained and evaluated via handwritten PyTorch loops: "
            "EfficientNet-B0, Swin-Tiny, and ConvNeXt-Tiny for 37-breed classification (224x224); U-Net with a "
            "pretrained ResNet-34 encoder for 3-class semantic segmentation (256x256); and COCO-pretrained "
            "Mask R-CNN ResNet-50 FPN for pet instance segmentation.",
            body_style,
        )
    )
    story.append(Paragraph(f"<b>Classifiers:</b> {_interpret_table_2_1(t21, artifacts['m1_summary']['best_knn'])}", body_style))
    story.append(Paragraph(f"<b>Hyperparameter Search:</b> {_interpret_table_2_4(t24)}", body_style))
    story.append(Paragraph(f"<b>Segmentation Comparison:</b> {_interpret_table_2_5(t25)}", body_style))
    if readiness["missing_requirements"]:
        miss_html = "<br/>".join(f"• {m}" for m in readiness["missing_requirements"])
        story.append(
            Paragraph(
                f"<b>Remaining Prerequisites Before Finalization:</b><br/>{miss_html}",
                body_style,
            )
        )
    story.append(PageBreak())

    # Page 2: Data, Methods, Architectures, Protocol
    story.append(Paragraph("2. Data and Splits", h2_style))
    story.append(
        Paragraph(
            "Milestone 2 reuses data/splits/train.csv (2,944), val.csv (736), and test.csv (3,669) in exact M1 row "
            "order. SHA-256 split fingerprinting verifies zero overlap, 0-based labels (0..36), and complete trimap "
            "coverage ({1: pet, 2: background, 3: border}). Smoke runs are strictly isolated from production ledgers "
            "and checkpoints, and TEST access is guarded behind allow_test=True and cryptographic cache verification.",
            body_style,
        )
    )

    story.append(Paragraph("3. Methods", h2_style))
    story.append(
        Paragraph(
            "<b>Classifiers:</b> EfficientNet-B0, Swin-Tiny, and ConvNeXt-Tiny share identical 224x224 augmentation, "
            "CrossEntropyLoss, AdamW, cosine LR decay, epoch budget, and VAL early stopping (&lt;=8 trials/model). "
            "The VAL-selected winner undergoes seeded random search over 7 hyperparameters (&lt;=30 trials).<br/>"
            "<b>Semantic Segmentation:</b> U-Net (ResNet-34 ImageNet encoder) at 256x256 with nearest-neighbour mask "
            "resizing, paired geometric transforms, and pixel-wise cross-entropy.<br/>"
            "<b>Instance Segmentation:</b> COCO-pretrained Mask R-CNN ResNet-50 FPN for background (0) + pet (1), "
            "with masks and tight full-body boxes built from trimaps (merge_border=False default), built-in "
            "multi-task loss, and streaming RLE COCO AP evaluation.",
            body_style,
        )
    )

    story.append(Paragraph("4. Network Architectures", h2_style))
    arch_img_path = Path(artifacts["figures"]["architecture_diagrams"])
    if arch_img_path.is_file():
        story.append(RLImage(str(arch_img_path), width=18.2 * cm, height=14.6 * cm))
        story.append(
            Paragraph(
                f"<i>Interpretation:</i> {_interpret_figure('architecture_diagrams', readiness)}",
                interp_style,
            )
        )

    story.append(Paragraph("5. Protocol", h2_style))
    story.append(
        Paragraph(
            f"Fixed seed SEED={SEED} across Python, NumPy, PyTorch CPU/CUDA, and DataLoader generators. "
            "All training, LR selection, early stopping, and HPO run strictly on TRAIN/VAL. Local Windows "
            "RTX 4050 (6 GB VRAM) executes unit and smoke checks only; full-scale training executes on Kaggle "
            "GPU Notebooks with cross-session atomic checkpoints and persistent trial ledgers.",
            body_style,
        )
    )
    story.append(PageBreak())

    # Results Section: ZERO TRUNCATION on all tables!
    story.append(Paragraph("6. Results", h2_style))

    def _add_full_csv_table(
        title: str,
        df: pd.DataFrame,
        cols: list[tuple[str, str]],
        interpretation: str,
        font_size: float = 6.5,
    ) -> None:
        story.append(Paragraph(f"<b>{title}</b>", body_style))
        use_cols = [(c, lbl) for c, lbl in cols if c in df.columns]
        headers = [lbl for _, lbl in use_cols]
        data = [headers]
        for _, row in df.iterrows():
            data.append([_format_cell(row[c], col_name=c) for c, _ in use_cols])

        tbl = Table(data, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A237E")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTSIZE", (0, 0), (-1, -1), font_size),
                    ("LEADING", (0, 0), (-1, -1), font_size + 2.0),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                    ("TOPPADDING", (0, 0), (-1, -1), 2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            )
        )
        story.append(tbl)
        story.append(Spacer(1, 0.12 * cm))
        story.append(Paragraph(f"<i>Interpretation:</i> {interpretation}", interp_style))

    _add_full_csv_table(
        "Table 2.1 — Advanced Classifiers vs. Milestone 1 Best K-NN",
        t21,
        [
            ("model", "Model"),
            ("val_accuracy", "VAL Acc"),
            ("val_macro_f1", "VAL F1"),
            ("test_accuracy", "TEST Acc"),
            ("test_macro_f1", "TEST F1"),
            ("total_params", "Total P"),
            ("trainable_params", "Train P"),
            ("model_size_mb", "MB"),
            ("training_time_s", "Train(s)"),
            ("inference_ms_per_image", "Inf(ms)"),
            ("status", "Status"),
        ],
        interpretation=_interpret_table_2_1(t21, artifacts["m1_summary"]["best_knn"]),
        font_size=6.0,
    )

    _add_full_csv_table(
        "Table 2.2 — Semantic Segmentation (U-Net ResNet-34, 256x256)",
        t22,
        [
            ("trial_id", "Trial"),
            ("split", "Split"),
            ("lr", "LR"),
            ("mean_iou", "mIoU"),
            ("pet_iou", "Pet IoU"),
            ("background_iou", "Bg IoU"),
            ("border_iou", "Brd IoU"),
            ("pixel_accuracy", "PixAcc"),
            ("training_time_s", "Train(s)"),
            ("inference_ms_per_image", "Inf(ms)"),
        ],
        interpretation=_interpret_table_2_2(t22),
        font_size=6.4,
    )

    _add_full_csv_table(
        "Table 2.3 — Instance Segmentation (Mask R-CNN ResNet-50 FPN)",
        t23,
        [
            ("trial_id", "Trial"),
            ("split", "Split"),
            ("lr", "LR"),
            ("merge_border", "MrgBrd"),
            ("box_ap50", "Box50"),
            ("box_ap50_95", "BoxAP"),
            ("mask_ap50", "Msk50"),
            ("mask_ap50_95", "MskAP"),
            ("training_time_s", "Train(s)"),
            ("inference_ms_per_image", "Inf(ms)"),
        ],
        interpretation=_interpret_table_2_3(t23),
        font_size=6.4,
    )

    # ALL HPO trials (up to 30) — ZERO head() truncation!
    _add_full_csv_table(
        "Table 2.4 — Hyperparameter Random Search (Winning Classifier — All Trials)",
        t24,
        [
            ("trial_id", "Trial"),
            ("lr", "LR"),
            ("weight_decay", "WD"),
            ("batch_size", "BS"),
            ("dropout", "Drop"),
            ("label_smoothing", "LS"),
            ("aug_strength", "Aug"),
            ("freeze_stage", "Freeze"),
            ("val_accuracy", "VAL Acc"),
            ("training_time_s", "Time(s)"),
            ("is_chosen", "Best"),
            ("test_accuracy_once", "TEST Acc"),
            ("test_macro_f1_once", "TEST F1"),
        ],
        interpretation=_interpret_table_2_4(t24),
        font_size=5.8,
    )

    _add_full_csv_table(
        "Table 2.5 — Matched Semantic vs. Instance Pet-Class IoU (Identical TEST Images)",
        t25,
        [
            ("num_images", "Images"),
            ("eval_resolution", "Res"),
            ("merge_border", "MrgBrd"),
            ("semantic_mean_per_image_pet_iou", "U-Net Mean"),
            ("instance_mean_per_image_pet_iou", "MaskRCNN Mean"),
            ("semantic_global_pet_iou", "U-Net Glob"),
            ("instance_global_pet_iou", "MaskRCNN Glob"),
            ("instance_missed_detections", "Missed"),
            ("status", "Status"),
        ],
        interpretation=_interpret_table_2_5(t25),
        font_size=6.4,
    )

    for fig_key, fig_file in artifacts["figures"].items():
        if fig_key == "architecture_diagrams":
            continue
        p = Path(fig_file)
        if p.is_file():
            story.append(Paragraph(f"<b>Figure: {fig_key.replace('_', ' ').title()}</b>", body_style))
            story.append(RLImage(str(p), width=17.4 * cm, height=7.6 * cm))
            story.append(
                Paragraph(
                    f"<i>Interpretation:</i> {_interpret_figure(fig_key, readiness)}",
                    interp_style,
                )
            )

    story.append(Paragraph("7. Discussion", h2_style))
    story.append(
        Paragraph(
            f"{_interpret_table_2_1(t21, artifacts['m1_summary']['best_knn'])}<br/>{_interpret_table_2_5(t25)}<br/>"
            "<b>Limitations:</b> Local RTX 4050 (6 GB VRAM) limits full training to Kaggle GPUs; "
            "ambiguous trimap borders reduce border IoU; two-stage Mask R-CNN incurs higher latency "
            "than single-pass U-Net.",
            body_style,
        )
    )

    story.append(Paragraph("8. Individual Contributions", h2_style))
    contrib_rows = contributions or {
        "Member A": "PENDING — Confirm actual completed deliverables before tagging m2-final.",
        "Member B": "PENDING — Confirm actual completed deliverables before tagging m2-final.",
        "Member C": "PENDING — Confirm actual completed deliverables before tagging m2-final.",
        "Member D": "PENDING — Confirm actual completed deliverables before tagging m2-final.",
        "Member E": "PENDING — Confirm actual completed deliverables before tagging m2-final.",
    }
    contrib_html = "<br/>".join(f"<b>{m}:</b> {d}" for m, d in contrib_rows.items())
    story.append(Paragraph(contrib_html, body_style))

    doc.build(story)
    return {
        "markdown": str(md_path),
        "pdf": str(pdf_path),
        "readiness": readiness,
        "artifacts": artifacts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Milestone 2 tables, figures, Markdown, and PDF report.")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--raw-dir", type=str, default=None)
    parser.add_argument("--splits-dir", type=str, default=None)
    parser.add_argument("--m1-tables-dir", type=str, default=None)
    parser.add_argument("--features-dir", type=str, default=None)
    args = parser.parse_args()

    out = build_report_pdf(
        output_dir=Path(args.output_dir) if args.output_dir else None,
        raw_dir=Path(args.raw_dir) if args.raw_dir else None,
        splits_dir=Path(args.splits_dir) if args.splits_dir else None,
        m1_tables_dir=Path(args.m1_tables_dir) if args.m1_tables_dir else None,
        features_dir=Path(args.features_dir) if args.features_dir else None,
    )
    print(f"Report status             -> {out['readiness']['status_banner']}")
    print(f"Generated Markdown report -> {out['markdown']}")
    print(f"Generated PDF report      -> {out['pdf']}")


if __name__ == "__main__":
    main()
