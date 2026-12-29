"""Dataset loading, stratified TRAIN/VAL/TEST split generation, and split validation.

Milestone 1 Owner: Mahmoud Ahmed Elgazzar (2200928)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision.datasets import OxfordIIITPet

from src.config import (
    BREED_NAMES,
    NUM_CLASSES,
    RAW_DATA_DIR,
    SEED,
    SPLITS_DIR,
    VAL_RATIO,
)

SPLIT_COLUMNS: tuple[str, ...] = (
    "image_id",
    "image_path",
    "mask_path",
    "label",
    "breed",
    "binary_label",
    "species",
)

SPLIT_FILES: dict[str, str] = {
    "train": "train.csv",
    "val": "val.csv",
    "test": "test.csv",
}


def build_split_records(
    raw_dir: Path = RAW_DATA_DIR,
    split: str = "trainval",
    download: bool = False,
) -> pd.DataFrame:
    """Load an official Oxford-IIIT Pet split into a deterministic manifest DataFrame."""
    dataset = OxfordIIITPet(root=str(raw_dir), split=split, download=download)
    if tuple(dataset.classes) != BREED_NAMES:
        raise ValueError("Dataset breed ordering does not match BREED_NAMES in src.config.")

    raw_root = Path(raw_dir).resolve()
    records: list[dict[str, Any]] = []
    for img_path, seg_path, label, bin_label in zip(
        dataset._images,
        dataset._segs,
        dataset._labels,
        dataset._bin_labels,
    ):
        label_int = int(label)
        bin_int = int(bin_label)
        records.append(
            {
                "image_id": img_path.stem,
                "image_path": img_path.resolve().relative_to(raw_root).as_posix(),
                "mask_path": seg_path.resolve().relative_to(raw_root).as_posix(),
                "label": label_int,
                "breed": dataset.classes[label_int],
                "binary_label": bin_int,
                "species": dataset.bin_classes[bin_int],
            }
        )

    df = pd.DataFrame.from_records(records, columns=list(SPLIT_COLUMNS))
    return df.sort_values(["label", "image_id"], kind="mergesort").reset_index(drop=True)


def create_stratified_splits(
    trainval_df: pd.DataFrame,
    val_ratio: float = VAL_RATIO,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split trainval into stratified TRAIN and VAL manifests using a fixed seed."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}.")

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    train_idx, val_idx = next(splitter.split(trainval_df, trainval_df["label"]))

    train_df = (
        trainval_df.iloc[train_idx]
        .sort_values(["label", "image_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    val_df = (
        trainval_df.iloc[val_idx]
        .sort_values(["label", "image_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    return train_df, val_df


def _summarize_split(df: pd.DataFrame) -> dict[str, Any]:
    """Compute per-split size, class count range, and species breakdown."""
    class_counts = df["label"].value_counts().sort_index()
    species_counts = df["species"].value_counts().to_dict()
    return {
        "count": int(len(df)),
        "num_classes": int(df["label"].nunique()),
        "min_per_class": int(class_counts.min()),
        "max_per_class": int(class_counts.max()),
        "species_counts": {str(k): int(v) for k, v in species_counts.items()},
        "class_counts": {BREED_NAMES[int(idx)]: int(cnt) for idx, cnt in class_counts.items()},
    }


def validate_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    raw_dir: Path = RAW_DATA_DIR,
    check_files: bool = True,
) -> dict[str, Any]:
    """Validate schema, class coverage, zero data leakage, and on-disk asset paths."""
    splits = {"train": train_df, "val": val_df, "test": test_df}
    expected_labels = set(range(NUM_CLASSES))

    for name, df in splits.items():
        if list(df.columns) != list(SPLIT_COLUMNS):
            raise ValueError(f"{name} split columns mismatch: {list(df.columns)}")
        if df.isna().any().any():
            raise ValueError(f"{name} split contains missing values.")
        if df["image_id"].duplicated().any():
            raise ValueError(f"{name} split contains duplicate image_id entries.")
        if set(df["label"].astype(int)) != expected_labels:
            raise ValueError(f"{name} split does not cover all {NUM_CLASSES} classes.")
        expected_breeds = df["label"].map(lambda idx: BREED_NAMES[int(idx)])
        if not (df["breed"] == expected_breeds).all():
            raise ValueError(f"{name} split has inconsistent label-to-breed mapping.")

    train_ids = set(train_df["image_id"])
    val_ids = set(val_df["image_id"])
    test_ids = set(test_df["image_id"])

    if train_ids & val_ids:
        raise ValueError(f"TRAIN and VAL overlap on {len(train_ids & val_ids)} images.")
    if train_ids & test_ids:
        raise ValueError(f"TRAIN and TEST overlap on {len(train_ids & test_ids)} images.")
    if val_ids & test_ids:
        raise ValueError(f"VAL and TEST overlap on {len(val_ids & test_ids)} images.")

    if check_files:
        raw_root = Path(raw_dir)
        for name, df in splits.items():
            missing_images = [p for p in df["image_path"] if not (raw_root / p).is_file()]
            missing_masks = [p for p in df["mask_path"] if not (raw_root / p).is_file()]
            if missing_images:
                raise FileNotFoundError(
                    f"{name} split has {len(missing_images)} missing image files (e.g. {missing_images[0]})."
                )
            if missing_masks:
                raise FileNotFoundError(
                    f"{name} split has {len(missing_masks)} missing mask files (e.g. {missing_masks[0]})."
                )

    return {
        "seed": SEED,
        "val_ratio": VAL_RATIO,
        "total_images": int(len(train_df) + len(val_df) + len(test_df)),
        "overlap_counts": {
            "train_val": 0,
            "train_test": 0,
            "val_test": 0,
        },
        "splits": {name: _summarize_split(df) for name, df in splits.items()},
    }


def generate_and_save_splits(
    raw_dir: Path = RAW_DATA_DIR,
    splits_dir: Path = SPLITS_DIR,
    val_ratio: float = VAL_RATIO,
    seed: int = SEED,
    download: bool = False,
) -> dict[str, Any]:
    """Generate stratified TRAIN/VAL/TEST CSV manifests and summary JSON on disk."""
    raw_path = Path(raw_dir)
    out_dir = Path(splits_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trainval_df = build_split_records(raw_dir=raw_path, split="trainval", download=download)
    test_df = build_split_records(raw_dir=raw_path, split="test", download=False)
    train_df, val_df = create_stratified_splits(trainval_df, val_ratio=val_ratio, seed=seed)

    summary = validate_splits(train_df, val_df, test_df, raw_dir=raw_path, check_files=True)
    summary["val_ratio"] = float(val_ratio)
    summary["seed"] = int(seed)

    train_df.to_csv(out_dir / SPLIT_FILES["train"], index=False)
    val_df.to_csv(out_dir / SPLIT_FILES["val"], index=False)
    test_df.to_csv(out_dir / SPLIT_FILES["test"], index=False)

    with (out_dir / "splits_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


def load_split(
    split_name: str,
    splits_dir: Path = SPLITS_DIR,
    raw_dir: Path = RAW_DATA_DIR,
    resolve_paths: bool = True,
) -> pd.DataFrame:
    """Load a saved split CSV in exact row order, optionally resolving file paths."""
    key = split_name.lower()
    if key not in SPLIT_FILES:
        raise ValueError(f"Invalid split_name '{split_name}'. Expected one of {tuple(SPLIT_FILES)}.")

    csv_path = Path(splits_dir) / SPLIT_FILES[key]
    if not csv_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if resolve_paths:
        raw_root = Path(raw_dir)
        df["abs_image_path"] = df["image_path"].map(lambda p: raw_root / p)
        df["abs_mask_path"] = df["mask_path"].map(lambda p: raw_root / p)
    return df


def main() -> None:
    """CLI entrypoint to generate and verify Oxford-IIIT Pet splits."""
    parser = argparse.ArgumentParser(description="Generate stratified Oxford-IIIT Pet splits.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the Oxford-IIIT Pet dataset if not already present.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=VAL_RATIO,
        help=f"Fraction of official trainval reserved for VAL (default: {VAL_RATIO}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed for stratified splitting (default: {SEED}).",
    )
    args = parser.parse_args()

    summary = generate_and_save_splits(
        raw_dir=RAW_DATA_DIR,
        splits_dir=SPLITS_DIR,
        val_ratio=args.val_ratio,
        seed=args.seed,
        download=args.download,
    )
    print(f"Total images: {summary['total_images']} (seed={summary['seed']}, val_ratio={summary['val_ratio']})")
    for split_name, info in summary["splits"].items():
        print(
            f"  {split_name.upper():<5} -> {info['count']:>4} images | "
            f"{info['num_classes']} classes (min={info['min_per_class']}, max={info['max_per_class']}) | "
            f"species={info['species_counts']}"
        )


if __name__ == "__main__":
    main()
