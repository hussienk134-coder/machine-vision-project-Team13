# CSE480 Machine Vision Project — Team 13 (Fall 2026)

**Course:** CSE480 Machine Vision — Faculty of Engineering, Ain Shams University (Mechatronics Department)  
**Dataset:** Oxford-IIIT Pet (`7,349` colour images, **37 cat & dog breeds**)  
**Fixed Splits (`SEED = 42`):** `TRAIN = 2,944` | `VAL = 736` | `TEST = 3,669` ([`data/splits/`](data/splits/))

---

## Milestone 1 — Team Work Distribution & Module Ownership

Every member can locate their exact code modules, unit tests, walkthrough notebooks, and report deliverables below:

| Team Member (ID) | Assigned Milestone 1 Responsibilities | Code Modules & Tests | Key Deliverables |
| --- | --- | --- | --- |
| **Hussein Khaled Hussein (`2201055`)** | Stage 1 From-Scratch Preprocessing Pipeline & Table 1.1 Ablation; Method 1 Family A Colour Descriptors; Descriptor Breed Visualisations & Walkthrough Notebooks. | [`src/m1/preprocessing.py`](src/m1/preprocessing.py), [`src/m1/preprocessing_ablation.py`](src/m1/preprocessing_ablation.py), [`src/m1/color_descriptors.py`](src/m1/color_descriptors.py)<br>[`test_preprocessing.py`](tests/m1_tests/test_preprocessing.py), [`test_preprocessing_ablation.py`](tests/m1_tests/test_preprocessing_ablation.py), [`test_color_descriptors.py`](tests/m1_tests/test_color_descriptors.py) | [Table 1.1](results/m1_results/tables/table_1_1_preprocessing.csv) (`size_64` winner), [Fig 1.1](results/m1_results/figures/fig_1_1_preprocessing_examples_histograms.png), [Fig 1.2](results/m1_results/figures/fig_1_2_preprocessing_1nn_accuracy.png), [Fig 1.3](results/m1_results/figures/fig_1_3_handcrafted_breed_examples.png), [Fig 1.8](results/m1_results/figures/fig_1_8_hog_lbp_keypoint_examples.png), Notebooks [`01`](notebooks/m1_notebooks/01_preprocessing_cells.ipynb), [`02`](notebooks/m1_notebooks/02_color_descriptors_cells.ipynb), [`06`](notebooks/m1_notebooks/06_table1_1_preprocessing_cells.ipynb), Report Draft |
| **Mahmoud Ahmed Elgazzar (`2200928`)** | Stage 0 Repository Setup, Central Config & Leakage-Free Stratified Splits; Stage 4 Vectorised NumPy 1-NN, K-NN, `StandardScalerNP` & Metrics. | [`src/config.py`](src/config.py), [`src/splits.py`](src/splits.py), [`src/m1/knn.py`](src/m1/knn.py)<br>[`test_splits.py`](tests/test_splits.py), [`test_knn.py`](tests/m1_tests/test_knn.py) | [`data/splits/*.csv`](data/splits/) (`2944`/`736`/`3669`), Cosine vs Euclidean K-NN Engine, Notebook [`05`](notebooks/m1_notebooks/05_knn_cells.ipynb) |
| **Yassin Hussein Mustafa (`2200843`)** | Method 1 Family B From-Scratch Texture Descriptors (Uniform LBP Global + 4×4 Grid & GLCM); Feature Fusion Pipeline & JSON Feature Dictionary. | [`src/m1/texture_descriptors.py`](src/m1/texture_descriptors.py), [`src/m1/feature_pipeline.py`](src/m1/feature_pipeline.py)<br>[`test_texture_descriptors.py`](tests/m1_tests/test_texture_descriptors.py), [`test_feature_pipeline.py`](tests/m1_tests/test_feature_pipeline.py) | 1,043-D LBP+GLCM, 2,667-D `ALL` Concatenation, [`feature_dictionary.json`](features/m1_features/feature_dictionary.json), Notebooks [`03`](notebooks/m1_notebooks/03_texture_descriptors_cells.ipynb), [`09`](notebooks/m1_notebooks/09_feature_pipeline_cells.ipynb) |
| **Yasmine Ahmad Fergany (`2200797`)** | Method 2 Frozen Swin-Tiny Backbone Feature Extraction & Architecture Spec; Stage 4 Final Locked-TEST Evaluation & Error Analysis. | [`src/m1/backbone.py`](src/m1/backbone.py), [`src/m1/evaluate_m1.py`](src/m1/evaluate_m1.py)<br>[`test_backbone.py`](tests/m1_tests/test_backbone.py), [`test_evaluate_m1.py`](tests/m1_tests/test_evaluate_m1.py) | 768-D Swin-Tiny Features (`89.21%` TEST), Tables [1.2](results/m1_results/tables/table_1_2_feature_sets.csv) / [1.3](results/m1_results/tables/table_1_3_knn_grid.csv) / [1.5](results/m1_results/tables/table_1_5_cost.csv), [Confusion Matrices](results/m1_results/figures/fig_1_6_confusion_matrix_backbone_knn.png), Notebooks [`07`](notebooks/m1_notebooks/07_backbone_cells.ipynb), [`11`](notebooks/m1_notebooks/11_evaluate_m1_cells.ipynb) |
| **Tarek Elsayed Mohamed Elsawy (`2200651`)** | Method 1 Family C From-Scratch HOG & Pooled HOG; Method 3 OpenCV SIFT BoVW & Vocabulary Tuning; Stage 3 mRMR Feature Selection. | [`src/m1/hog_descriptors.py`](src/m1/hog_descriptors.py), [`src/m1/bovw.py`](src/m1/bovw.py), [`src/m1/mrmr_selection.py`](src/m1/mrmr_selection.py)<br>[`test_hog_descriptors.py`](tests/m1_tests/test_hog_descriptors.py), [`test_bovw.py`](tests/m1_tests/test_bovw.py), [`test_mrmr_selection.py`](tests/m1_tests/test_mrmr_selection.py) | 324-D HOG, 100-D BoVW (`k*=100`), [Table 1.4](results/m1_results/tables/table_1_4_mrmr.csv) mRMR (`k*=100`, `88.58%` TEST), Notebooks [`04`](notebooks/m1_notebooks/04_hog_descriptors_cells.ipynb), [`08`](notebooks/m1_notebooks/08_bovw_cells.ipynb), [`10`](notebooks/m1_notebooks/10_mrmr_selection_cells.ipynb) |

---

## Milestone 2 — Team Work Distribution & Module Ownership

Each Milestone 2 pillar continues the corresponding member's Milestone 1 work with balanced implementation, experimentation, and testing difficulty:

| Team Member (ID) | Assigned Milestone 2 Responsibilities (M1 Continuity) | Code Modules, Scripts & Tests | Key Deliverables |
| --- | --- | --- | --- |
| **Hussein Khaled Hussein (`2201055`)** | Semantic Segmentation (`U-Net + ResNet-34`, 256×256 3-class trimap & border IoU analysis); Cross-Milestone Figures & M2 Report Assembly *(from M1 preprocessing & visualisations)*. | [`src/m2/train_semantic.py`](src/m2/train_semantic.py), [`src/m2/reporting.py`](src/m2/reporting.py), [`models.py`](src/m2/models.py) (`build_semantic_model`), [`metrics.py`](src/m2/metrics.py) (`SemanticMetricsAccumulator`)<br>[`test_semantic_cold_cache.py`](tests/m2_tests/test_semantic_cold_cache.py) | [Table 2.2](results/m2_results/tables/table_2_2_semantic_segmentation.csv) (`81.67%` mIoU, `61.41%` border IoU), [Figures `2.1–2.9`](results/m2_results/figures/), Notebook [`03`](notebooks/m2_notebooks/03_train_semantic.ipynb), [`Milestone2_Report_Team13.pdf`](report/m2_report/Milestone2_Report_Team13.pdf) |
| **Mahmoud Ahmed Elgazzar (`2200928`)** | Anti-Leakage Data/Trimap Pipeline (`allow_test`, `split_fingerprint`, tight bbox/mask derivation); Atomic Checkpointing & `TrialLedger`; Kaggle Bundle, Table Demo & Live Demo *(from M1 splits & K-NN engine)*. | [`src/m2/config.py`](src/m2/config.py), [`m2_defaults.json`](configs/m2_defaults.json), [`src/m2/data.py`](src/m2/data.py), [`src/m2/checkpoints.py`](src/m2/checkpoints.py), [`src/m2/demo.py`](src/m2/demo.py), [`src/m2/live_demo.py`](src/m2/live_demo.py), [`build_kaggle_bundle.py`](scripts/build_kaggle_bundle.py), [`live_demo.py`](scripts/live_demo.py)<br>[`test_m2_data_and_splits.py`](tests/m2_tests/test_m2_data_and_splits.py), [`test_m2_multisession_and_demo.py`](tests/m2_tests/test_m2_multisession_and_demo.py), [`test_live_demo.py`](tests/m2_tests/test_live_demo.py) | Verified Kaggle Bundle, Read-Only Table Demo & Offline Live Demo, Notebooks [`00`](notebooks/m2_notebooks/00_smoke.ipynb), [`06`](notebooks/m2_notebooks/06_demo_reproduce_table.ipynb), [`07`](notebooks/m2_notebooks/07_live_demo.ipynb) |
| **Yassin Hussein Mustafa (`2200843`)** | Instance Segmentation (`Mask R-CNN R50-FPN`, `FrozenBatchNorm2d` offline parity); Gradient-Accumulation Local Training & Post-Hoc Packaging; Streaming COCO RLE AP & Matched Pet IoU Comparison *(from M1 spatial LBP grid & feature fusion)*. | [`src/m2/train_instance.py`](src/m2/train_instance.py), [`models.py`](src/m2/models.py) (`build_instance_model`), [`metrics.py`](src/m2/metrics.py) (`IncrementalCocoEvaluator`, `combine_instance_pet_mask`, `compare_semantic_vs_instance_pet_iou`), [`train_instance_trial02_local.py`](scripts/train_instance_trial02_local.py), [`package_instance_trial02_posthoc.py`](scripts/package_instance_trial02_posthoc.py), [`run_local_smoke_tests.py`](scripts/run_local_smoke_tests.py)<br>[`test_m2_m1_integration_and_maskrcnn_compat.py`](tests/m2_tests/test_m2_m1_integration_and_maskrcnn_compat.py) | [Table 2.3](results/m2_results/tables/table_2_3_instance_segmentation.csv) (`82.73%` Box / `77.49%` Mask AP), [Table 2.5](results/m2_results/tables/table_2_5_pet_iou_comparison.csv), [Fig 2.7](results/m2_results/figures/fig_2_7_semantic_vs_instance_pet_iou.png), Notebook [`04`](notebooks/m2_notebooks/04_train_instance.ipynb) |
| **Yasmine Ahmad Fergany (`2200797`)** | 3-Classifier Fine-Tuning (`EfficientNet-B0`, `Swin-Tiny`, `ConvNeXt-Tiny`) & Layer-Freezing Policies; Cryptographic Locked-TEST Evaluation & Cache Integrity *(from M1 Swin-Tiny backbone & locked-TEST evaluation)*. | [`src/m2/train_classifiers.py`](src/m2/train_classifiers.py), [`src/m2/evaluate_test.py`](src/m2/evaluate_test.py), [`models.py`](src/m2/models.py) (`build_classifier`), [`metrics.py`](src/m2/metrics.py) (`compute_classification_metrics`, `benchmark_inference`)<br>[`test_m2_models_and_metrics.py`](tests/m2_tests/test_m2_models_and_metrics.py) | [Table 2.1](results/m2_results/tables/table_2_1_classifiers.csv), [`frozen_eval_manifest.json`](results/m2_results/logs/frozen_eval_manifest.json), [Confusion Matrices](results/m2_results/figures/fig_2_3_cm_hpo_winner_convnext_tiny.png), [Fig 2.4](results/m2_results/figures/fig_2_4_predictions_vs_gt_classification.png), Notebooks [`01`](notebooks/m2_notebooks/01_train_classifiers.ipynb), [`05`](notebooks/m2_notebooks/05_final_test_and_artifacts.ipynb) |
| **Tarek Elsayed Mohamed Elsawy (`2200651`)** | 7-D Random Search HPO (`ConvNeXt-Tiny`, 10 trials); Cross-Session Kaggle Artifact Aggregation & Path Relocation; Automated Report Readiness & Audit Regression Gates *(from M1 BoVW/mRMR tuning)*. | [`src/m2/hpo.py`](src/m2/hpo.py), [`src/m2/aggregate.py`](src/m2/aggregate.py), [`src/m2/build_report.py`](src/m2/build_report.py)<br>[`test_m2_checkpoints_hpo_and_reporting.py`](tests/m2_tests/test_m2_checkpoints_hpo_and_reporting.py), [`test_m2_audit_regressions.py`](tests/m2_tests/test_m2_audit_regressions.py) | [Table 2.4](results/m2_results/tables/table_2_4_hyperparameter_tuning.csv) (`hpo_convnext_tiny_t04`: `96.06%` VAL / `94.17%` TEST), [Fig 2.2](results/m2_results/figures/fig_2_2_hpo_hyperparameters.png), [`aggregation_summary.json`](results/m2_results/logs/aggregation_summary.json), Notebook [`02`](notebooks/m2_notebooks/02_tune_winner.ipynb) |

---

## Quick Key Results (Milestone 1 & Milestone 2)

| Milestone & Task | Best Configuration (Selected on VAL) | VAL | TEST |
| --- | --- | --- | --- |
| **M1** Best Classifier | Frozen `Swin-Tiny` (`768-D`) + `3-NN` (Cosine) | `91.71%` acc | **`89.21%` acc** (`89.01%` F1) |
| **M1** mRMR Subset (`ALL` `2,667-D`) | `k* = 100` (all 100 from `Swin-Tiny`) + `15-NN` (Cosine) | `90.35%` acc | **`88.58%` acc** (`88.22%` F1) |
| **M2** Breed Classification | Fine-tuned `ConvNeXt-Tiny` (HPO Trial 04) | `96.06%` acc | **`94.17%` acc** (`94.08%` F1) |
| **M2** Semantic Segmentation | `U-Net` + `ResNet-34` (`256×256`, 3 trimap classes) | `81.53%` mIoU | **`81.67%` mIoU** (`89.24%` Pet IoU) |
| **M2** Instance Segmentation | `Mask R-CNN` (`ResNet-50 FPN`, `merge_border=False`) | `82.12%` Box / `77.92%` Mask AP | **`82.73%` Box / `77.49%` Mask AP** |

For complete Milestone 1 details, see **[`Milestone1_Report_Team13.pdf`](report/m1_report/Milestone1_Report_Team13.pdf)**. For complete Milestone 2 details, see **[`README_M2.md`](README_M2.md)** and the M2 technical report at [`report/m2_report/Milestone2_Report_Team13.pdf`](report/m2_report/Milestone2_Report_Team13.pdf).

---

## Repository Structure

```text
machine-vision-project-Team13/
├── configs/                 # M2 declarative defaults (m2_defaults.json)
├── data/
│   ├── raw/                 # Local only (gitignored) — Oxford-IIIT Pet images & trimaps
│   └── splits/              # Committed shared splits: train.csv (2,944), val.csv (736), test.csv (3,669)
├── features/
│   └── m1_features/         # feature_dictionary.json & metadata JSONs (.npy matrices gitignored)
├── notebooks/
│   ├── m1_notebooks/        # M1 walkthrough notebooks (01–11)
│   └── m2_notebooks/        # M2 training, table reproduction (06), and live demo (07)
├── report/
│   ├── m1_report/           # Milestone1_Report_Team13.pdf
│   └── m2_report/           # Milestone2_Report_Team13.{pdf,docx}
├── results/
│   ├── m1_results/          # M1 tables (1.1–1.5) & figures
│   └── m2_results/          # M2 tables (2.1–2.5), figures, logs, histories & cached TEST predictions
├── scripts/                 # Local smoke tests, Kaggle bundle builder, and live demo runner
├── src/
│   ├── config.py            # Shared paths, SEED=42, 37 breed names
│   ├── splits.py            # Stratified split builder & validator
│   ├── m1/                  # Milestone 1 modules (from-scratch preprocessing/features/KNN + ViT + BoVW + mRMR)
│   └── m2/                  # Milestone 2 modules (fine-tuning, HPO, U-Net, Mask R-CNN, eval, live demo)
└── tests/                   # pytest unit & integration tests (test_splits.py, m1_tests/, m2_tests/)
```

---

## Running Tests & Demos Locally

```powershell
# Run unit & integration tests
.\.venv\Scripts\python.exe -m pytest

# Reproduce M2 official Tables 2.1–2.5 from saved predictions (no retraining)
# Open and run: notebooks/m2_notebooks/06_demo_reproduce_table.ipynb

# Run live classification + semantic + instance segmentation demo (requires extracted checkpoints/)
.\.venv\Scripts\python.exe scripts\live_demo.py --interactive
# Or open and run: notebooks/m2_notebooks/07_live_demo.ipynb
```
