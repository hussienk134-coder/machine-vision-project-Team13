"""Central configuration, paths, constants, and seed utilities for CSE480 Project.

Milestone 1 Owner: Mahmoud Ahmed Elgazzar (2200928)
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Reproducibility & Split Configuration
# ---------------------------------------------------------------------------
SEED: int = 42
TRAIN_RATIO: float = 0.80
VAL_RATIO: float = 0.20  # 80% TRAIN (2,944) / 20% VAL (736) from official trainval (3,680)

# ---------------------------------------------------------------------------
# Repository Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
OXFORD_PET_DIR: Path = RAW_DATA_DIR / "oxford-iiit-pet"
IMAGES_DIR: Path = OXFORD_PET_DIR / "images"
ANNOTATIONS_DIR: Path = OXFORD_PET_DIR / "annotations"
TRIMAPS_DIR: Path = ANNOTATIONS_DIR / "trimaps"

SPLITS_DIR: Path = DATA_DIR / "splits"
TRAIN_SPLIT_CSV: Path = SPLITS_DIR / "train.csv"
VAL_SPLIT_CSV: Path = SPLITS_DIR / "val.csv"
TEST_SPLIT_CSV: Path = SPLITS_DIR / "test.csv"
SPLITS_SUMMARY_JSON: Path = SPLITS_DIR / "splits_summary.json"

FEATURES_DIR: Path = PROJECT_ROOT / "features"
M1_FEATURES_DIR: Path = FEATURES_DIR / "m1_features"
M2_FEATURES_DIR: Path = FEATURES_DIR / "m2_features"
FEATURE_DICT_JSON: Path = M1_FEATURES_DIR / "feature_dictionary.json"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
M1_RESULTS_DIR: Path = RESULTS_DIR / "m1_results"
M2_RESULTS_DIR: Path = RESULTS_DIR / "m2_results"
M1_TABLES_DIR: Path = M1_RESULTS_DIR / "tables"
M1_FIGURES_DIR: Path = M1_RESULTS_DIR / "figures"
M2_TABLES_DIR: Path = M2_RESULTS_DIR / "tables"
M2_FIGURES_DIR: Path = M2_RESULTS_DIR / "figures"

# Milestone 1 backward-compatible directory aliases
TABLES_DIR: Path = M1_TABLES_DIR
FIGURES_DIR: Path = M1_FIGURES_DIR

REPORT_DIR: Path = PROJECT_ROOT / "report"
M1_REPORT_DIR: Path = REPORT_DIR / "m1_report"
M2_REPORT_DIR: Path = REPORT_DIR / "m2_report"

NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
M1_NOTEBOOKS_DIR: Path = NOTEBOOKS_DIR / "m1_notebooks"
M2_NOTEBOOKS_DIR: Path = NOTEBOOKS_DIR / "m2_notebooks"

# ---------------------------------------------------------------------------
# Oxford-IIIT Pet Dataset Metadata (37 Breeds, verified against torchvision)
# ---------------------------------------------------------------------------
NUM_CLASSES: int = 37

BREED_NAMES: tuple[str, ...] = (
    "Abyssinian",
    "American Bulldog",
    "American Pit Bull Terrier",
    "Basset Hound",
    "Beagle",
    "Bengal",
    "Birman",
    "Bombay",
    "Boxer",
    "British Shorthair",
    "Chihuahua",
    "Egyptian Mau",
    "English Cocker Spaniel",
    "English Setter",
    "German Shorthaired",
    "Great Pyrenees",
    "Havanese",
    "Japanese Chin",
    "Keeshond",
    "Leonberger",
    "Maine Coon",
    "Miniature Pinscher",
    "Newfoundland",
    "Persian",
    "Pomeranian",
    "Pug",
    "Ragdoll",
    "Russian Blue",
    "Saint Bernard",
    "Samoyed",
    "Scottish Terrier",
    "Shiba Inu",
    "Siamese",
    "Sphynx",
    "Staffordshire Bull Terrier",
    "Wheaten Terrier",
    "Yorkshire Terrier",
)

BREED_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(BREED_NAMES)}
IDX_TO_BREED: dict[int, str] = {idx: name for idx, name in enumerate(BREED_NAMES)}

SPECIES_NAMES: tuple[str, ...] = ("Cat", "Dog")
TRIMAP_CLASS_VALUES: dict[str, int] = {"pet": 1, "background": 2, "border": 3}

# ---------------------------------------------------------------------------
# Milestone 1 & 2 Pipeline Constants
# ---------------------------------------------------------------------------
PREPROC_RESOLUTIONS: tuple[int, ...] = (128, 96, 64)
BACKBONE_IMAGE_SIZE: int = 224
SEG_IMAGE_SIZE: int = 256

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

BOVW_MAX_DESCRIPTORS_PER_IMAGE: int = 200
BOVW_VOCAB_SIZES: tuple[int, ...] = (100, 200, 500)
MRMR_K_VALUES: tuple[int, ...] = (20, 50, 100)
KNN_K_VALUES: tuple[int, ...] = (3, 5, 9, 15)
KNN_DISTANCES: tuple[str, ...] = ("euclidean", "cosine")


def ensure_project_dirs() -> None:
    """Create all standard project directories if they do not already exist."""
    for directory in (
        RAW_DATA_DIR,
        SPLITS_DIR,
        M1_FEATURES_DIR,
        M2_FEATURES_DIR,
        M1_TABLES_DIR,
        M1_FIGURES_DIR,
        M2_TABLES_DIR,
        M2_FIGURES_DIR,
        M1_REPORT_DIR,
        M2_REPORT_DIR,
        M1_NOTEBOOKS_DIR,
        M2_NOTEBOOKS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Set deterministic random seeds for Python, NumPy, and PyTorch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
