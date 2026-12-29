# CSE480 Machine Vision Project — Agent Context & Engineering Specification

**Repository:** `machine-vision-project-Team13` (Private, Team of 5, ASU Fall 2026)  
**Dataset:** Oxford-IIIT Pet Dataset (~7,349 images, **37 pet breeds / classes** — cats & dogs)  
**Role of this file:** Single source of truth for AI coding agents (Antigravity / Gemini) and team members. Always read and strictly follow every constraint in this document before writing or modifying code.

---

## 1. Environment & Hardware
- **OS / Shell:** Windows (PowerShell), virtual environment at `.venv/` (excluded in `.gitignore`).
- **GPU:** NVIDIA GeForce GTX 1650 (`CUDA: True`, `torch==2.14.1+cu126`).
- **Pinned Dependencies (`requirements.txt` — already committed to `main`):**
  - Core: `numpy==2.5.5`, `scipy==1.18.1`, `pillow==13.0.0`, `opencv-python==5.1.0.95`, `pandas==3.1.2`, `scikit-learn==1.10.0`, `tqdm==4.70.2`, `matplotlib==3.11.2`
  - Milestone 1: `timm==1.0.32`, `mrmr_selection==0.2.8`
  - Milestone 2: `segmentation-models-pytorch==0.6.0`, `torchmetrics==1.9.0`, `pycocotools==2.0.11`
  - Testing & Submission: `pytest==9.2.0`, `ipykernel`, `jupyter`

---

## 2. Repository Structure (Already Created on `main`)
```text
machine-vision-project-Team13/
├── data/
│   ├── raw/                # Local only (gitignored) — Oxford-IIIT Pet images & annotations
│   └── splits/             # COMMITTED to Git — shared fixed TRAIN / VAL / TEST CSV/JSON
├── features/
│   ├── m1_features/        # M1 gitignored .npy feature matrices + tracked metadata JSON
│   └── m2_features/        # M2 placeholder directory
├── notebooks/
│   ├── m1_notebooks/       # M1 cell-by-cell demonstration notebooks (01–11)
│   └── m2_notebooks/       # M2 placeholder directory
├── report/
│   ├── m1_report/          # Milestone 1 PDF report
│   └── m2_report/          # Milestone 2 PDF report
├── results/
│   ├── m1_results/         # M1 CSV/JSON tables, confusion matrices & figures
│   └── m2_results/         # M2 CSV/JSON tables & figures
├── src/
│   ├── config.py           # Central paths, SEED = 42, constants, 37 breed names
│   ├── splits.py           # Shared dataset download & stratified split generator
│   ├── m1/                 # Milestone 1 modules
│   └── m2/                 # Milestone 2 modules
├── tests/
│   ├── test_splits.py      # Shared data/splits tests
│   ├── m1_tests/           # Milestone 1 pytest unit tests
│   └── m2_tests/           # Milestone 2 pytest unit tests
├── .gitignore
├── README.md
├── requirements.txt
└── PROJECT_CONTEXT.md      # This file
```

---

## 3. Non-Negotiable Rules (MUST FOLLOW)

### A. Strict "From Scratch" vs. "Allowed Libraries" Boundary (Milestone 1)
- **MUST BE WRITTEN FROM SCRATCH (NumPy / pure Python — NO `cv2` / `skimage` / `sklearn` shortcuts):**
  1. **Preprocessing:** Mean filter, Gaussian filter, Median filter, Contrast Stretching, Histogram Equalisation (using custom histogram computation), Normalization (min-max / Z-score), Resizing pipeline.
  2. **Method 1 — Handcrafted Feature Extractors:**
     - **Family A (Color):** RGB & HSV statistics and histograms.
     - **Family B (Texture):** Uniform LBP (8-neighbor, $\le 2$ circular transitions $\rightarrow$ 59 bins; both Global and Grid) and GLCM (Contrast, Homogeneity, Energy, Correlation).
     - **Family C (Shape/Edges):** HOG (gradients $G_x, G_y$, magnitude, unsigned orientation 9 bins, cells, $2 \times 2$ block L2 normalization) and Pooled HOG.
  3. **Classifiers (`1-NN` and `K-NN`):**
     - **MUST** be implemented from scratch using **vectorized NumPy** (e.g., matrix multiplication `A @ B.T` for fast distance computation).
     - **NEVER** import `KNeighborsClassifier` from `scikit-learn`.
     - Support both **Euclidean** and **Cosine** distances, with deterministic tie-breaking.

- **EXPLICITLY ALLOWED LIBRARIES (Milestone 1):**
  - `torchvision.datasets.OxfordIIITPet` (or direct download) for fetching the dataset.
  - `cv2.SIFT_create()` (OpenCV) for SIFT keypoint detection & 128-D descriptors in Method 3 (BoVW).
  - `sklearn.cluster.KMeans` (or `MiniBatchKMeans`) for building the BoVW visual vocabulary.
  - `timm` + `torch` for loading a **pretrained frozen ViT backbone** (e.g., `vit_base_patch16_224` or `swin_tiny_patch4_window7_224`) in Method 2.
  - `mrmr_selection==0.2.8` (`mrmr.mrmr_classif`) for mRMR feature selection.
  - `sklearn.model_selection.StratifiedShuffleSplit` for creating the initial `TRAIN` / `VAL` split.

### B. Anti-Data-Leakage & Reproducibility Rules
1. **Fixed Seed:** `SEED = 42` everywhere (NumPy, Python `random`, PyTorch, `k-means`, splits).
2. **Centralized Splits:**
   - Official `trainval` split $\rightarrow$ Stratified split into **`TRAIN`** and **`VAL`** (saved once to `data/splits/` and committed).
   - Official `test` split $\rightarrow$ Locked as **`TEST`**.
   - Every script MUST load image paths and labels strictly in the exact row order of `data/splits/` so `.npy` feature matrices align row-for-row across all team members.
3. **`Fit` on `TRAIN` ONLY; `Transform` on `TRAIN`, `VAL`, `TEST`:**
   - Z-score normalization mean/std $\rightarrow$ Fit on `TRAIN` only.
   - BoVW `k-means` vocabulary $\rightarrow$ Fit on `TRAIN` SIFT descriptors only (max 200 descriptors/image).
   - `mRMR` feature selection indices $\rightarrow$ Fit on `TRAIN` features & labels only.
4. **`TEST` Lock:** All hyperparameter tuning and design choices (Preprocessing, BoVW $k$, mRMR $k$, K-NN $K$ & distance metric) MUST be decided using **`VAL` only**. Evaluate on **`TEST` ONCE** at the very end for final reporting.

### C. Code Contract for Team Parallelism
- Every feature extractor function takes an image (or batch) and returns a **1D `np.ndarray` of `dtype=np.float32`** with no `NaN`/`Inf` values.
- All extracted feature matrices are saved as `.npy` files of shape `(N_split, D)` in `features/`.
- Every module in `src/m1/` must have a corresponding unit test file in `tests/` runnable via `pytest`.

---

## 4. Milestone 1 Full Pipeline Specification
Milestone 1 is a comparative benchmark of feature extraction methods using a Nearest Neighbour classifier on the 37-breed Oxford-IIIT Pet dataset.

1. **Stage 0 — Data & Splits (`src/config.py`, `src/splits.py`):**
   - Download Oxford-IIIT Pet, create stratified `TRAIN` / `VAL` from official `trainval`, keep official `test` as `TEST`.
   - Save split manifests (`train.csv`, `val.csv`, `test.csv`) in `data/splits/`.
2. **Stage 1 — Preprocessing Ablation (`src/m1/preprocessing.py` $\rightarrow$ Table 1.1):**
   - Implement from scratch: Mean, Gaussian, Median filters; Contrast Stretching; Histogram Equalisation; Normalization; Resizing (`128x128`, `96x96`, `64x64`).
   - Evaluate each preprocessing choice on `VAL` using `1-NN` (Euclidean) to select the winning preprocessing pipeline for Handcrafted features.
3. **Stage 2 — Feature Extraction (3 Methods + Combined `ALL` + JSON Feature Dictionary):**
   - **Method 1 (Handcrafted — on winning preprocessed images):**
     - `color_descriptors.py`: RGB & HSV stats + histograms.
     - `texture_descriptors.py`: Uniform LBP (59-bin global & grid) + GLCM properties.
     - `hog_descriptors.py`: HOG & Pooled HOG.
   - **Method 2 (Pretrained Frozen ViT — `backbone.py`):**
     - Resize to `224x224`, ImageNet normalization, frozen weights (`torch.no_grad()`), remove classification head, extract embeddings on GPU (GTX 1650) and save `.npy`.
   - **Method 3 (BoVW — `bovw.py`):**
     - Extract OpenCV SIFT descriptors (original or `224x224`, max 200 keypoints/image).
     - Fit `k-means` on `TRAIN` descriptors only; tune vocabulary size $k \in \{100, 200, 500\}$ on `VAL`.
     - Quantize each image into a $k$-bin histogram + **L1-normalisation**.
     - Generate SIFT keypoint visualisations for the report.
   - **Feature Fusion & Metadata (`feature_pipeline.py`):**
     - Concatenate all feature families horizontally into `ALL` (`.npy`).
     - Generate a **Feature Dictionary JSON** documenting every column index, family name, and parameters.
4. **Stage 3 — Feature Selection (`mrmr_selection.py` $\rightarrow$ Table 1.4):**
   - Run `mrmr_classif` (`mrmr_selection==0.2.8`) on `ALL` (`TRAIN` only).
   - Tune $k \in \{20, 50, 100\}$ on `VAL`.
5. **Stage 4 — Classification & Evaluation (`knn.py`, `evaluate_m1.py` $\rightarrow$ Tables 1.2, 1.3, 1.5):**
   - Vectorized NumPy `1-NN` (Euclidean, no tuning — pure feature quality baseline).
   - Vectorized NumPy `K-NN`: tune $K \in \{3, 5, 9, 15\}$ and distance $\in \{\text{Euclidean}, \text{Cosine}\}$ on `VAL` for each feature set independently.
   - Final single evaluation on `TEST`: Accuracy, per-class metrics, **37×37 Confusion Matrix**, and analysis plots.

---

## 5. Milestone 2 Overview & Module Ownership
- Uses the **exact same `data/splits/`** (`TRAIN` / `VAL` / `TEST`) created in Milestone 1.
- Fine-tuned deep classifiers (3 models, early stopping on `VAL`, HPO random search) + Semantic Segmentation (`U-Net ResNet-34`) + Instance Segmentation (`Mask R-CNN R50-FPN`).
- **Milestone 2 Module Ownership (Balanced with M1 Continuity):**
  - **Hussein Khaled Hussein (2201055):** `src/m2/train_semantic.py`, `src/m2/reporting.py`, `build_semantic_model`, `SemanticMetricsAccumulator`, `test_semantic_cold_cache.py`, Notebook `03`, M2 Figures & `Milestone2_Report_Team13.{docx,pdf}`.
  - **Mahmoud Ahmed Elgazzar (2200928):** `src/m2/config.py`, `configs/m2_defaults.json`, `src/m2/data.py`, `src/m2/checkpoints.py`, `src/m2/demo.py`, `src/m2/live_demo.py`, `scripts/build_kaggle_bundle.py`, `scripts/live_demo.py`, `test_m2_data_and_splits.py`, `test_m2_multisession_and_demo.py`, `test_live_demo.py`, Notebooks `00`, `06`, `07`.
  - **Yassin Hussein Mustafa (2200843):** `src/m2/train_instance.py`, `build_instance_model`, `IncrementalCocoEvaluator`, `combine/compare_pet_iou`, `scripts/train_instance_trial02_local.py`, `scripts/package_instance_trial02_posthoc.py`, `scripts/run_local_smoke_tests.py`, `test_m2_m1_integration_and_maskrcnn_compat.py`, Notebook `04`.
  - **Yasmine Ahmad Fergany (2200797):** `src/m2/train_classifiers.py`, `src/m2/evaluate_test.py`, `build_classifier`, `compute_classification_metrics`, `benchmark_inference`, `test_m2_models_and_metrics.py`, Notebooks `01`, `05`.
  - **Tarek Elsayed Mohamed Elsawy (2200651):** `src/m2/hpo.py`, `src/m2/aggregate.py`, `src/m2/build_report.py`, `test_m2_checkpoints_hpo_and_reporting.py`, `test_m2_audit_regressions.py`, Notebook `02`.

---

## 6. Git Workflow & Team Division (5 Members)
- **Branching:** `main` is protected/clean. After `src/config.py` and `src/splits.py` are merged to `main`, every member works on their own feature branch (e.g., `m1-preprocessing`, `m1-hog`, `m1-knn`) and merges via Pull Request.
- **Milestone 1 Module Ownership (Confirmed):**
  - **Hussein Khaled Hussein (2201055):** `src/m1/preprocessing.py`, `src/m1/preprocessing_ablation.py`, `src/m1/color_descriptors.py`, `tests/m1_tests/test_preprocessing*.py`, `tests/m1_tests/test_color_descriptors.py` (Table 1.1, Fig 1.1, 1.2, 1.3, 1.8, Notebooks 01, 02, 06, Report Draft).
  - **Mahmoud Ahmed Elgazzar (2200928):** `src/config.py`, `src/splits.py`, `src/m1/knn.py`, `tests/test_splits.py`, `tests/m1_tests/test_knn.py` (`data/splits/*.csv`, Cosine vs Euclidean K-NN Engine, Notebook 05).
  - **Yassin Hussein Mustafa (2200843):** `src/m1/texture_descriptors.py`, `src/m1/feature_pipeline.py`, `tests/m1_tests/test_texture_descriptors.py`, `tests/m1_tests/test_feature_pipeline.py` (1,043-D LBP+GLCM, 2,667-D `ALL` Concatenation, `feature_dictionary.json`, Notebooks 03, 09).
  - **Yasmine Ahmad Fergany (2200797):** `src/m1/backbone.py`, `src/m1/evaluate_m1.py`, `tests/m1_tests/test_backbone.py`, `tests/m1_tests/test_evaluate_m1.py` (768-D Swin-Tiny Features, Tables 1.2/1.3/1.5, Confusion Matrices, Notebooks 07, 11).
  - **Tarek Elsayed Mohamed Elsawy (2200651):** `src/m1/hog_descriptors.py`, `src/m1/bovw.py`, `src/m1/mrmr_selection.py`, `tests/m1_tests/test_hog_descriptors.py`, `tests/m1_tests/test_bovw.py`, `tests/m1_tests/test_mrmr_selection.py` (324-D HOG, 100-D BoVW, Table 1.4 mRMR, Notebooks 04, 08, 10).

---

## 7. Current Project Status & Immediate Next Step
- **Completed:** GitHub repo setup, folder structure, `.gitignore`, `.venv` with CUDA GTX 1650 verified, `requirements.txt` pinned and pushed to `main`.
- **Current Step (START HERE):**
  1. Implement **`src/config.py`** (central paths, `SEED = 42`, constants).
  2. Implement **`src/splits.py`** (download Oxford-IIIT Pet, create stratified `TRAIN`/`VAL` from `trainval` + locked `TEST`, save CSV manifests to `data/splits/`, and verify zero overlap and balanced class distribution).
  3. Add unit tests in `tests/test_splits.py` and run `pytest`.
