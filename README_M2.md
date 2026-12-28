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
- [Source](src/m2), [settings](configs/m2_defaults.json), [tests](tests/m2_tests) and [notebooks](notebooks/m2_notebooks).

## Reproducibility

The Python modules and configuration come from the v4 Kaggle bundle. The repository supplies the shared config, split utilities and package initializers. The integration test uses the repository notebook paths and looks in the repository for M1 results by default. The recovered 00–04 notebooks are training templates from the team review archive. They are not executed copies from each individual job. Use each trial's summary JSON for the actual settings and runtime. In particular, detector trial 02 used a local RTX 4050 with gradient accumulation. The trial-specific local launcher is not included.

Run tests from the repository root with compatible PyTorch and torchvision installed, the project requirements and the M2 extras in `requirements-m2-kaggle.txt`. The recorded Kaggle stack includes PyTorch 2.11.0, torchvision 0.26.0 and segmentation-models-pytorch 0.6.0. Avoid reinstalling the base PyTorch stack on Kaggle.

```sh
python -m pytest tests/m2_tests
```

The official TEST evaluation has already been recorded. Keep `CONFIRM_FROZEN_TEST_EVAL = False` in notebook 05. The existing notebook 06 from the earlier integration archive rebuilds tables from saved predictions. Its local input path now points to `results/m2_results`. Run from the repository root or set the notebook root override. No new live demo is included.

The raw image dataset, model weights, optimizer states and M1 feature matrices are external. Cached predictions are sufficient to inspect the reported scores. For new-image inference, obtain the corresponding trained weights from the original training outputs. The JSON files record the selected checkpoint identifiers and hashes.

## Before release

Confirm all five members' contributions in the editable report and export the matching PDF. The team should check the presentation notebook and any remaining local-only training utilities before merging. Apply the course tag `m2-final` only to the approved milestone commit. Preserve `m1-final`.
