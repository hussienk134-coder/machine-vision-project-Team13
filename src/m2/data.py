"""Milestone 2 dataset loaders, split integrity verification, trimap handling, and transforms.

Milestone 2 Owner: Mahmoud Ahmed Elgazzar (2200928)

Strict M1 compatibility & anti-leakage contract:
- Reuses exact M1 splits from data/splits/{train,val,test}.csv without regenerating them.
- Enforces zero-based breed labels (0..36) and zero overlap across splits.
- Protects TEST behind an explicit ``allow_test=True`` guard so training, validation,
  early stopping, and HPO can never accidentally access TEST.
- Resizes semantic masks strictly with nearest-neighbour interpolation.
- Builds instance segmentation masks and tight full-body bounding boxes strictly from
  Oxford-IIIT Pet trimaps (never from head bounding boxes).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from src.m2.config import (
    BREED_NAMES,
    CLASSIFIER_IMAGE_SIZE,
    DEFAULT_MERGE_BORDER,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
    SEMANTIC_CLASS_NAMES,
    SEMANTIC_IMAGE_SIZE,
    TRIMAP_CLASS_VALUES,
    TRIMAP_TO_SEMANTIC_MAP,
)
from src.splits import SPLIT_COLUMNS, load_split, validate_splits


# ---------------------------------------------------------------------------
# Path Resolution & TEST Data Protection
# ---------------------------------------------------------------------------
def resolve_asset_path(raw_dir: Path, rel_path: str) -> Path:
    """Resolve a split CSV relative path against local or Kaggle dataset layouts.

    Supports both:
    - Standard M1 layout: ``<raw_dir>/oxford-iiit-pet/images/X.jpg``
    - Direct Kaggle layout: ``<raw_dir>/images/X.jpg`` (when the dataset root itself
      is mounted directly without the ``oxford-iiit-pet/`` wrapper folder).
    """
    direct = raw_dir / rel_path
    if direct.is_file():
        return direct
    prefix = "oxford-iiit-pet/"
    if rel_path.startswith(prefix):
        stripped = raw_dir / rel_path[len(prefix) :]
        if stripped.is_file():
            return stripped
    return direct


def assert_test_allowed(split_name: str, allow_test: bool = False) -> None:
    """Guardrail preventing accidental TEST access outside final frozen evaluation."""
    if split_name.lower() == "test" and not allow_test:
        raise PermissionError(
            "Access to TEST split is blocked during training, validation, early stopping, "
            "and hyperparameter tuning. Pass allow_test=True ONLY from the frozen final "
            "evaluation entrypoint (src.m2.evaluate_test)."
        )


def load_m2_split(
    split_name: str,
    splits_dir: Path,
    raw_dir: Path,
    allow_test: bool = False,
    limit: int | None = None,
) -> pd.DataFrame:
    """Load an M1 split manifest in exact row order with TEST protection and portable paths."""
    assert_test_allowed(split_name, allow_test=allow_test)
    df = load_split(split_name, splits_dir=splits_dir, raw_dir=raw_dir, resolve_paths=False)
    df = df.copy()
    df["abs_image_path"] = df["image_path"].map(lambda p: resolve_asset_path(raw_dir, str(p)))
    df["abs_mask_path"] = df["mask_path"].map(lambda p: resolve_asset_path(raw_dir, str(p)))

    if limit is not None:
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}.")
        # Stratified-like deterministic subset spread across classes for smoke testing
        if limit < len(df):
            indices = np.linspace(0, len(df) - 1, num=limit, dtype=int)
            indices = np.unique(indices)
            df = df.iloc[indices].reset_index(drop=True)
    return df


def compute_splits_fingerprint(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> str:
    """Compute a deterministic SHA-256 fingerprint covering split IDs, order, and labels."""
    hasher = hashlib.sha256()
    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        hasher.update(f"SPLIT:{name}:{len(df)}\n".encode("utf-8"))
        for img_id, lbl, breed in zip(df["image_id"], df["label"], df["breed"]):
            hasher.update(f"{img_id}|{int(lbl)}|{breed}\n".encode("utf-8"))
    return hasher.hexdigest()


def detect_label_indexing(labels: pd.Series) -> str:
    """Verify whether breed labels are 0-based (0..36) or 1-based (1..37)."""
    min_lbl = int(labels.min())
    max_lbl = int(labels.max())
    if min_lbl == 0 and max_lbl == NUM_CLASSES - 1:
        return "0-based (0..36)"
    if min_lbl == 1 and max_lbl == NUM_CLASSES:
        raise ValueError(
            "Detected 1-based labels (1..37), but Milestone 1 splits require 0-based labels (0..36)."
        )
    raise ValueError(
        f"Unexpected label range [{min_lbl}, {max_lbl}] for {NUM_CLASSES} classes."
    )


def verify_m2_splits(
    splits_dir: Path,
    raw_dir: Path,
    check_files: bool = True,
    sample_mask_checks: int = 16,
    save_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Verify M1 splits for M2 integrity, zero leakage, class mapping, and matching trimaps."""
    train_df = load_split("train", splits_dir=splits_dir, raw_dir=raw_dir, resolve_paths=False)
    val_df = load_split("val", splits_dir=splits_dir, raw_dir=raw_dir, resolve_paths=False)
    test_df = load_split("test", splits_dir=splits_dir, raw_dir=raw_dir, resolve_paths=False)

    # Reuse M1 validator for schema, coverage, and overlap (file checks handled portably below)
    summary = validate_splits(
        train_df[list(SPLIT_COLUMNS)],
        val_df[list(SPLIT_COLUMNS)],
        test_df[list(SPLIT_COLUMNS)],
        raw_dir=raw_dir,
        check_files=False,
    )

    indexing_modes = {
        name: detect_label_indexing(df["label"])
        for name, df in (("train", train_df), ("val", val_df), ("test", test_df))
    }

    missing_summary: dict[str, dict[str, int]] = {}
    verified_trimap_values: set[int] = set()

    if check_files:
        for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
            img_paths = [resolve_asset_path(raw_dir, str(p)) for p in df["image_path"]]
            mask_paths = [resolve_asset_path(raw_dir, str(p)) for p in df["mask_path"]]
            missing_imgs = [str(p) for p in img_paths if not p.is_file()]
            missing_masks = [str(p) for p in mask_paths if not p.is_file()]
            missing_summary[name] = {
                "missing_images": len(missing_imgs),
                "missing_masks": len(missing_masks),
            }
            if missing_imgs:
                raise FileNotFoundError(
                    f"{name.upper()} split is missing {len(missing_imgs)} images (first: {missing_imgs[0]})."
                )
            if missing_masks:
                raise FileNotFoundError(
                    f"{name.upper()} split is missing {len(missing_masks)} trimap masks "
                    f"(first: {missing_masks[0]}). Do not proceed with missing masks."
                )

            if name in ("train", "val") and sample_mask_checks > 0:
                step = max(1, len(mask_paths) // sample_mask_checks)
                for mpath in mask_paths[::step][:sample_mask_checks]:
                    with Image.open(mpath) as m_img:
                        arr = np.asarray(m_img)
                    vals = set(int(v) for v in np.unique(arr))
                    verify_trimap_values(arr)
                    verified_trimap_values.update(vals)

    fingerprint = compute_splits_fingerprint(train_df, val_df, test_df)
    manifest: dict[str, Any] = {
        "split_fingerprint_sha256": fingerprint,
        "label_indexing": indexing_modes,
        "total_images": summary["total_images"],
        "overlap_counts": summary["overlap_counts"],
        "split_counts": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "class_map": {str(i): name for i, name in enumerate(BREED_NAMES)},
        "trimap_raw_values": dict(TRIMAP_CLASS_VALUES),
        "trimap_to_semantic": {str(k): int(v) for k, v in TRIMAP_TO_SEMANTIC_MAP.items()},
        "semantic_classes": list(SEMANTIC_CLASS_NAMES),
        "files_checked": bool(check_files),
        "missing_files": missing_summary,
        "observed_trimap_values": sorted(verified_trimap_values),
    }

    if save_manifest_path is not None:
        save_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with save_manifest_path.open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)

    return manifest


def ensure_oxford_pet_downloaded(raw_dir: Path, allow_download: bool = False) -> Path:
    """Verify Oxford-IIIT Pet exists at raw_dir, optionally downloading via torchvision."""
    has_nested = (raw_dir / "oxford-iiit-pet" / "images").is_dir() and (
        raw_dir / "oxford-iiit-pet" / "annotations" / "trimaps"
    ).is_dir()
    has_direct = (raw_dir / "images").is_dir() and (
        raw_dir / "annotations" / "trimaps"
    ).is_dir()
    if has_nested or has_direct:
        return raw_dir

    if not allow_download:
        raise FileNotFoundError(
            f"Oxford-IIIT Pet dataset (images + trimaps) not found under {raw_dir}. "
            "Attach the dataset or pass allow_download=True when Internet is available."
        )

    from torchvision.datasets import OxfordIIITPet

    raw_dir.mkdir(parents=True, exist_ok=True)
    OxfordIIITPet(root=str(raw_dir), split="trainval", target_types=("category", "segmentation"), download=True)
    return raw_dir


# ---------------------------------------------------------------------------
# Trimap Conversion & Bounding Box Derivation
# ---------------------------------------------------------------------------
def verify_trimap_values(mask_np: np.ndarray) -> None:
    """Validate that a raw Oxford-IIIT Pet trimap contains only {1, 2, 3}."""
    if mask_np.ndim != 2:
        raise ValueError(f"Expected 2D trimap mask, got shape {mask_np.shape}.")
    unique_vals = set(int(v) for v in np.unique(mask_np))
    allowed = set(TRIMAP_CLASS_VALUES.values())  # {1, 2, 3}
    if not unique_vals.issubset(allowed):
        raise ValueError(
            f"Unexpected trimap values {sorted(unique_vals)}. Expected subset of {sorted(allowed)} "
            "(1=pet, 2=background, 3=border)."
        )


def trimap_to_semantic_mask(mask_np: np.ndarray) -> np.ndarray:
    """Map raw trimap values {1: pet, 2: background, 3: border} -> {0, 1, 2} int64."""
    verify_trimap_values(mask_np)
    out = np.empty(mask_np.shape, dtype=np.int64)
    out[mask_np == TRIMAP_CLASS_VALUES["pet"]] = 0
    out[mask_np == TRIMAP_CLASS_VALUES["background"]] = 1
    out[mask_np == TRIMAP_CLASS_VALUES["border"]] = 2
    return out


def trimap_to_pet_binary_mask(
    mask_np: np.ndarray,
    merge_border: bool = DEFAULT_MERGE_BORDER,
) -> np.ndarray:
    """Extract binary pet mask (uint8 in {0, 1}) from a raw Oxford trimap."""
    verify_trimap_values(mask_np)
    if merge_border:
        pet_bool = (mask_np == TRIMAP_CLASS_VALUES["pet"]) | (
            mask_np == TRIMAP_CLASS_VALUES["border"]
        )
    else:
        pet_bool = mask_np == TRIMAP_CLASS_VALUES["pet"]
    return pet_bool.astype(np.uint8)


def mask_to_tight_bbox(binary_mask: np.ndarray) -> tuple[float, float, float, float] | None:
    """Compute tight full-body bounding box [x_min, y_min, x_max, y_max] from a binary mask.

    Uses exclusive right/bottom edges (``x_max = max_col + 1``, ``y_max = max_row + 1``)
    so single-pixel or narrow masks always have strictly positive width and height,
    matching torchvision Mask R-CNN expectations.
    """
    if binary_mask.ndim != 2:
        raise ValueError(f"Expected 2D binary mask, got shape {binary_mask.shape}.")
    ys, xs = np.nonzero(binary_mask > 0)
    if ys.size == 0 or xs.size == 0:
        return None
    h, w = binary_mask.shape
    x_min = float(xs.min())
    y_min = float(ys.min())
    x_max = float(min(w, int(xs.max()) + 1))
    y_max = float(min(h, int(ys.max()) + 1))
    if x_max <= x_min or y_max <= y_min:
        return None
    return (x_min, y_min, x_max, y_max)


def trimap_to_instance_target(
    mask_np: np.ndarray,
    image_idx: int,
    merge_border: bool = DEFAULT_MERGE_BORDER,
) -> dict[str, torch.Tensor]:
    """Build a torchvision Mask R-CNN target dictionary from a raw trimap mask.

    Class convention:
    - 0 = background (implicit in Mask R-CNN)
    - 1 = pet (single foreground class)
    """
    pet_mask = trimap_to_pet_binary_mask(mask_np, merge_border=merge_border)
    bbox = mask_to_tight_bbox(pet_mask)
    h, w = pet_mask.shape

    if bbox is None:
        return {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "masks": torch.zeros((0, h, w), dtype=torch.uint8),
            "image_id": torch.tensor([int(image_idx)], dtype=torch.int64),
            "area": torch.zeros((0,), dtype=torch.float32),
            "iscrowd": torch.zeros((0,), dtype=torch.int64),
        }

    x_min, y_min, x_max, y_max = bbox
    area = (x_max - x_min) * (y_max - y_min)
    return {
        "boxes": torch.tensor([[x_min, y_min, x_max, y_max]], dtype=torch.float32),
        "labels": torch.tensor([1], dtype=torch.int64),
        "masks": torch.from_numpy(pet_mask[None, :, :].copy()).to(torch.uint8),
        "image_id": torch.tensor([int(image_idx)], dtype=torch.int64),
        "area": torch.tensor([float(area)], dtype=torch.float32),
        "iscrowd": torch.tensor([0], dtype=torch.int64),
    }


# ---------------------------------------------------------------------------
# Classification Transforms & Dataset (224 x 224)
# ---------------------------------------------------------------------------
def build_classification_transforms(
    is_train: bool,
    image_size: int = CLASSIFIER_IMAGE_SIZE,
    aug_strength: str = "standard",
) -> transforms.Compose:
    """Build ImageNet-normalised 224x224 transforms for classification.

    All three initial classifiers share ``aug_strength='standard'``.
    During HPO on the winning classifier, ``aug_strength`` can vary across
    ``{'light', 'standard', 'strong'}``.
    """
    if not is_train:
        return transforms.Compose(
            [
                transforms.Resize(
                    (image_size, image_size),
                    interpolation=InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    strength = aug_strength.lower()
    if strength == "light":
        aug_ops = [
            transforms.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
        ]
    elif strength == "standard":
        aug_ops = [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.8, 1.0),
                ratio=(0.9, 1.1),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
        ]
    elif strength == "strong":
        aug_ops = [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.65, 1.0),
                ratio=(0.8, 1.25),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15, interpolation=InterpolationMode.BILINEAR),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
        ]
    else:
        raise ValueError(
            f"Unsupported aug_strength '{aug_strength}'. Expected 'light', 'standard', or 'strong'."
        )

    return transforms.Compose(
        aug_ops
        + [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class PetClassificationDataset(Dataset):
    """Oxford-IIIT Pet classification dataset aligned row-for-row with M1 split CSVs."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        return_id: bool = False,
    ) -> None:
        if len(df) == 0:
            raise ValueError("Split DataFrame must not be empty.")
        self.df = df.reset_index(drop=True)
        self.transform = (
            transform
            if transform is not None
            else build_classification_transforms(is_train=False)
        )
        self.return_id = bool(return_id)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[Any, ...]:
        row = self.df.iloc[idx]
        with Image.open(row["abs_image_path"]) as img:
            rgb = img.convert("RGB")
        tensor = self.transform(rgb)
        label = int(row["label"])
        if self.return_id:
            return tensor, label, str(row["image_id"])
        return tensor, label


# ---------------------------------------------------------------------------
# Semantic Segmentation Dataset (256 x 256, Nearest-Neighbour Masks, Paired Augs)
# ---------------------------------------------------------------------------
class PairedSemanticTransform:
    """Paired image + trimap transform with strict nearest-neighbour mask resizing."""

    def __init__(
        self,
        image_size: int = SEMANTIC_IMAGE_SIZE,
        is_train: bool = False,
        hflip_prob: float = 0.5,
        affine_prob: float = 0.5,
        max_degrees: float = 12.0,
        scale_range: tuple[float, float] = (0.85, 1.15),
    ) -> None:
        self.image_size = int(image_size)
        self.is_train = bool(is_train)
        self.hflip_prob = float(hflip_prob)
        self.affine_prob = float(affine_prob)
        self.max_degrees = float(max_degrees)
        self.scale_range = scale_range
        self.color_jitter = transforms.ColorJitter(
            brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03
        )

    def __call__(self, image: Image.Image, trimap: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        # Validate raw trimap before geometric transforms
        verify_trimap_values(np.asarray(trimap))

        # Resize image (bilinear) and mask (STRICTLY nearest-neighbour)
        img_resized = TF.resize(
            image,
            [self.image_size, self.image_size],
            interpolation=InterpolationMode.BILINEAR,
        )
        mask_resized = TF.resize(
            trimap,
            [self.image_size, self.image_size],
            interpolation=InterpolationMode.NEAREST,
        )

        if self.is_train:
            if torch.rand(1).item() < self.hflip_prob:
                img_resized = TF.hflip(img_resized)
                mask_resized = TF.hflip(mask_resized)

            if torch.rand(1).item() < self.affine_prob:
                angle = float(torch.empty(1).uniform_(-self.max_degrees, self.max_degrees).item())
                scale = float(
                    torch.empty(1).uniform_(self.scale_range[0], self.scale_range[1]).item()
                )
                max_shift = int(0.06 * self.image_size)
                tx = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
                ty = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
                img_resized = TF.affine(
                    img_resized,
                    angle=angle,
                    translate=[tx, ty],
                    scale=scale,
                    shear=[0.0, 0.0],
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0,
                )
                # Fill outside area with background trimap code (2) using NEAREST interpolation
                mask_resized = TF.affine(
                    mask_resized,
                    angle=angle,
                    translate=[tx, ty],
                    scale=scale,
                    shear=[0.0, 0.0],
                    interpolation=InterpolationMode.NEAREST,
                    fill=TRIMAP_CLASS_VALUES["background"],
                )

            img_resized = self.color_jitter(img_resized)

        mask_np = np.asarray(mask_resized, dtype=np.int64)
        semantic_mask = trimap_to_semantic_mask(mask_np)

        img_tensor = TF.to_tensor(img_resized)
        img_tensor = TF.normalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        mask_tensor = torch.from_numpy(semantic_mask).long()
        return img_tensor, mask_tensor


class PetSemanticDataset(Dataset):
    """Oxford-IIIT Pet 3-class semantic segmentation dataset at 256x256."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_size: int = SEMANTIC_IMAGE_SIZE,
        is_train: bool = False,
        return_id: bool = False,
    ) -> None:
        if len(df) == 0:
            raise ValueError("Split DataFrame must not be empty.")
        self.df = df.reset_index(drop=True)
        self.transform = PairedSemanticTransform(image_size=image_size, is_train=is_train)
        self.return_id = bool(return_id)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[Any, ...]:
        row = self.df.iloc[idx]
        with Image.open(row["abs_image_path"]) as img:
            rgb = img.convert("RGB")
        with Image.open(row["abs_mask_path"]) as m:
            trimap = m.convert("L")
        img_t, mask_t = self.transform(rgb, trimap)
        if self.return_id:
            return img_t, mask_t, str(row["image_id"])
        return img_t, mask_t


# ---------------------------------------------------------------------------
# Instance Segmentation Dataset (Mask R-CNN, Full-Body Trimap Box & Mask)
# ---------------------------------------------------------------------------
class PetInstanceDataset(Dataset):
    """Oxford-IIIT Pet single-class instance segmentation dataset for Mask R-CNN.

    Returns ``(image_tensor_float_0_1, target_dict)`` where ``target_dict`` is built
    strictly from the trimap mask using ``merge_border`` (default ``False``).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        is_train: bool = False,
        merge_border: bool = DEFAULT_MERGE_BORDER,
        hflip_prob: float = 0.5,
        max_side: int | None = None,
    ) -> None:
        if len(df) == 0:
            raise ValueError("Split DataFrame must not be empty.")
        self.df = df.reset_index(drop=True)
        self.is_train = bool(is_train)
        self.merge_border = bool(merge_border)
        self.hflip_prob = float(hflip_prob)
        self.max_side = max_side

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, Any]]:
        row = self.df.iloc[idx]
        with Image.open(row["abs_image_path"]) as img:
            rgb = img.convert("RGB")
        with Image.open(row["abs_mask_path"]) as m:
            trimap = m.convert("L")

        if self.max_side is not None:
            w, h = rgb.size
            longest = max(w, h)
            if longest > self.max_side:
                scale = self.max_side / float(longest)
                new_w = max(1, int(round(w * scale)))
                new_h = max(1, int(round(h * scale)))
                rgb = rgb.resize((new_w, new_h), resample=Image.BILINEAR)
                trimap = trimap.resize((new_w, new_h), resample=Image.NEAREST)

        if self.is_train and torch.rand(1).item() < self.hflip_prob:
            rgb = TF.hflip(rgb)
            trimap = TF.hflip(trimap)

        trimap_np = np.asarray(trimap, dtype=np.int64)
        target = trimap_to_instance_target(
            trimap_np,
            image_idx=idx,
            merge_border=self.merge_border,
        )
        target["image_id_str"] = str(row["image_id"])
        img_tensor = TF.to_tensor(rgb)  # float32 in [0, 1], shape (3, H, W)
        return img_tensor, target


def instance_collate_fn(
    batch: Sequence[tuple[torch.Tensor, dict[str, Any]]],
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Collate variable-size images and target dicts for torchvision Mask R-CNN."""
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def strip_non_tensor_targets(targets: list[dict[str, Any]]) -> list[dict[str, torch.Tensor]]:
    """Strip metadata string keys before passing targets into Mask R-CNN training forward."""
    return [
        {k: v for k, v in t.items() if isinstance(v, torch.Tensor)}
        for t in targets
    ]
