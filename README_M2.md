# Team 13 · CSE480 Machine Vision · Milestone 2

This branch adds the M2 work to the M1 snapshot at `bbf8443`. No tracked M1 file is replaced. The original index files in `data/splits/` define TRAIN (2,944), VAL (736) and TEST (3,669). The M2 bundle uses the same split files.

## Reading the results

| Task | Model selected on VAL | TEST |
| --- | --- | --- |
| M1 baseline | Frozen Swin-Tiny and 3-NN, cosine | 89.21% accuracy |
| Breed classification | ConvNeXt-Tiny, search trial 04 | 94.17% accuracy, 94.08% macro-F1 |
| Semantic segmentation | U-Net / ResNet-34, trial 00 | 81.67% mIoU |
| Instance segmentation | Mask R-CNN / ResNet-50 FPN, trial 00 | 82.73% box AP, 77.49% mask AP |

- [Technical report](report/m2_report/Milestone2_Report_Team13.pdf) and [editable source](report/m2_report/Milestone2_Report_Team13.docx).
- [Five result tables](results/m2_results/tables) and [plots](results/m2_results/figures). The learning-by-epoch and validation cost panels supplement the original run plots.
- [25 training histories](results/m2_results/aggregated_histories) cover 9 classifier trials, 10 random-search trials, 3 semantic trials and 3 detector trials.
- [Selection manifest](results/m2_results/logs/frozen_eval_manifest.json), [ledgers](results/m2_results/logs) and [official evaluation cache](results/m2_results/final_test_cache). Recorded absolute paths describe the original run. Use repository-relative paths to find the archived outputs. The local Windows home prefix has been removed from one training summary.
- [Source](src/m2), [settings](configs/m2_defaults.json), [local utilities](scripts), [tests](tests/m2_tests) and [notebooks](notebooks/m2_notebooks).

## Reproducibility & Local Setup

The Python modules and configuration come from the v4 Kaggle bundle. The repository supplies the shared config, split utilities and package initializers. The integration test uses the repository notebook paths and looks in the repository for M1 results by default. The recovered 00–04 notebooks are training templates from the team review archive; they are not executed copies from each individual job. Use each trial's `summary.json` for the exact settings and runtime.

### Local environment setup

1. Install compatible PyTorch and torchvision for your hardware (CUDA 12.6 for NVIDIA GPU training, or CPU wheels for unit tests and offline verification):
   ```sh
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   ```
2. Install the Milestone 2 local dependencies:
   ```sh
   pip install -r requirements-m2-local.txt
   ```
   On Kaggle, keep the preinstalled PyTorch/torchvision stack and install only the minimal extras in `requirements-m2-kaggle.txt` (recorded Kaggle stack: PyTorch 2.11.0, torchvision 0.26.0, `segmentation-models-pytorch` 0.6.0).

### Local reproducibility utilities (`scripts/`)

All local utilities default to portable directories under `~/m2_dev` (configurable via `--raw-dir`, `--output-dir`, `--cache-root`, or the `M2_LOCAL_DEV_ROOT`, `M2_RAW_DATA_DIR`, `M2_CACHE_ROOT`, and `M2_TRIAL02_OUTPUT_DIR` environment variables):

- `scripts/train_instance_trial02_local.py`: Isolated local production training script for Mask R-CNN Trial 02 (`maskrcnn_r50_t02_lr3e-04`, `lr=3e-4`, `physical_batch_size=2`, `gradient_accumulation_steps=2`, `effective_batch_size=4`, FP32, 12 epochs on TRAIN/VAL only) as run on a 6 GB RTX 4050 Laptop GPU. Supports `--verify-grad-accum` (offline gradient-accumulation equivalence check) and `--resume`.
- `scripts/package_instance_trial02_posthoc.py`: CPU-only post-training verifier and Kaggle upload packager for Trial 02 checkpoints (verifies split fingerprint, `FrozenBatchNorm2d(eps=0.0)` reload with `strict=True`, optimizer state, and Windows-to-Kaggle path relocation).
- `scripts/run_local_smoke_tests.py`: Lightweight real-data 1-epoch smoke runner on small TRAIN/VAL subsets (never TEST) covering all 5 M2 models plus checkpoint reload and resume verification.
- `scripts/build_kaggle_bundle.py`: Allowlist-based builder and self-verifier for the v4 private Kaggle code bundle (`src/m2/*.py`, `tests/m2_tests/*.py`, `configs/m2_defaults.json`, `requirements-m2-kaggle.txt`, and `data/splits/`), excluding raw datasets, checkpoints, and credentials.

### Verification commands

Run the unit and integration tests from the repository root:

```sh
python -m pytest tests/m2_tests
```

Verify the Trial 02 gradient accumulation math and the v4 Kaggle bundle builder without retraining or touching TEST:

```sh
python scripts/train_instance_trial02_local.py --verify-grad-accum
python scripts/build_kaggle_bundle.py --output /tmp/team13_m2_kaggle_bundle_v4.zip --verify
```

The official TEST evaluation has already been recorded. Keep `CONFIRM_FROZEN_TEST_EVAL = False` in notebook 05. Notebook 06 (`notebooks/m2_notebooks/06_demo_reproduce_table.ipynb`) rebuilds Tables 2.1–2.5 from saved predictions under `results/m2_results` in read-only mode without retraining or re-running TEST inference. Run from the repository root or set the notebook root override. No new live demo is included.

The raw image dataset, model weights, optimizer states and M1 feature matrices are external. Cached predictions are sufficient to inspect the reported scores. For new-image inference, obtain the corresponding trained weights from the original training outputs. The JSON files record the selected checkpoint identifiers and hashes.

## Before release

Confirm all five members' contributions in the editable report and export the matching PDF. Confirm the presentation notebook before merging. Apply the course tag `m2-final` only to the approved milestone commit. Preserve `m1-final`.
