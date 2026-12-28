"""Unit & synthetic tests for Milestone 2 data loading, splits, transforms, masks, and boxes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from src.config import RAW_DATA_DIR, SPLITS_DIR
from src.m2.data import (
    PairedSemanticTransform,
    PetClassificationDataset,
    PetInstanceDataset,
    PetSemanticDataset,
    assert_test_allowed,
    build_classification_transforms,
    detect_label_indexing,
    instance_collate_fn,
    load_m2_split,
    mask_to_tight_bbox,
    trimap_to_instance_target,
    trimap_to_pet_binary_mask,
    trimap_to_semantic_mask,
    verify_m2_splits,
    verify_trimap_values,
)


def _create_synthetic_pet_assets(tmp_path: Path, count: int = 6) -> pd.DataFrame:
    """Create synthetic RGB images + valid {1,2,3} trimaps on disk for dataset tests."""
    img_dir = tmp_path / "oxford-iiit-pet" / "images"
    mask_dir = tmp_path / "oxford-iiit-pet" / "annotations" / "trimaps"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    rng = np.random.default_rng(42)
    for i in range(count):
        h, w = 120 + 10 * i, 140 + 8 * i
        rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        trimap = np.full((h, w), 2, dtype=np.uint8)  # background = 2
        trimap[25:85, 30:100] = 3  # border = 3
        trimap[30:80, 35:95] = 1   # pet = 1

        img_id = f"SynthPet_{i}"
        img_path = img_dir / f"{img_id}.jpg"
        mask_path = mask_dir / f"{img_id}.png"
        Image.fromarray(rgb).save(img_path)
        Image.fromarray(trimap).save(mask_path)

        rows.append(
            {
                "image_id": img_id,
                "image_path": f"oxford-iiit-pet/images/{img_id}.jpg",
                "mask_path": f"oxford-iiit-pet/annotations/trimaps/{img_id}.png",
                "abs_image_path": img_path,
                "abs_mask_path": mask_path,
                "label": i % 37,
                "breed": "Abyssinian",
                "binary_label": 0,
                "species": "Cat",
            }
        )
    return pd.DataFrame(rows)


def test_real_m1_splits_verification_and_fingerprint() -> None:
    """Verify committed M1 splits match exact counts, 0-based labels, and deterministic fingerprint."""
    m1 = verify_m2_splits(SPLITS_DIR, RAW_DATA_DIR, check_files=False)
    m2 = verify_m2_splits(SPLITS_DIR, RAW_DATA_DIR, check_files=False)
    assert m1["split_fingerprint_sha256"] == m2["split_fingerprint_sha256"]
    assert m1["split_counts"] == {"train": 2944, "val": 736, "test": 3669}
    assert m1["total_images"] == 7349
    assert m1["overlap_counts"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert m1["label_indexing"]["train"] == "0-based (0..36)"


def test_detect_label_indexing_rejects_one_based() -> None:
    """Ensure 1-based labels (1..37) are caught immediately."""
    assert detect_label_indexing(pd.Series(range(37))) == "0-based (0..36)"
    with pytest.raises(ValueError, match="1-based"):
        detect_label_indexing(pd.Series(range(1, 38)))


def test_test_split_protection_guardrail() -> None:
    """Ensure TEST split cannot be loaded without explicit allow_test=True."""
    with pytest.raises(PermissionError, match="blocked"):
        assert_test_allowed("test", allow_test=False)
    with pytest.raises(PermissionError, match="blocked"):
        load_m2_split("test", splits_dir=SPLITS_DIR, raw_dir=RAW_DATA_DIR, allow_test=False)

    # TRAIN and VAL load freely
    tr = load_m2_split("train", splits_dir=SPLITS_DIR, raw_dir=RAW_DATA_DIR, limit=10)
    assert len(tr) <= 10
    # Explicit unlock works for final evaluation
    te = load_m2_split("test", splits_dir=SPLITS_DIR, raw_dir=RAW_DATA_DIR, allow_test=True, limit=5)
    assert len(te) <= 5


def test_trimap_mapping_and_nearest_neighbour_resizing() -> None:
    """Verify trimap {1,2,3}->{0,1,2} mapping and that 256x256 resizing introduces NO invalid labels."""
    raw = np.full((113, 177), 2, dtype=np.uint8)
    raw[20:90, 30:140] = 3
    raw[25:85, 35:135] = 1

    verify_trimap_values(raw)
    sem = trimap_to_semantic_mask(raw)
    assert set(np.unique(sem).tolist()) == {0, 1, 2}
    assert sem[50, 80] == 0  # pet
    assert sem[0, 0] == 1    # background
    assert sem[21, 80] == 2  # border

    # Invalid trimap value must fail
    bad = raw.copy()
    bad[0, 0] = 4
    with pytest.raises(ValueError, match="Unexpected trimap"):
        verify_trimap_values(bad)

    # Paired semantic transform preserves strict {0,1,2} values at 256x256
    rgb_pil = Image.fromarray(np.zeros((113, 177, 3), dtype=np.uint8))
    tri_pil = Image.fromarray(raw)
    for is_train in (False, True):
        tf = PairedSemanticTransform(image_size=256, is_train=is_train)
        img_t, mask_t = tf(rgb_pil, tri_pil)
        assert img_t.shape == (3, 256, 256)
        assert mask_t.shape == (256, 256)
        assert mask_t.dtype == torch.int64
        assert set(torch.unique(mask_t).tolist()).issubset({0, 1, 2})


def test_instance_mask_and_tight_bbox_derivation() -> None:
    """Verify tight full-body boxes and merge_border=False vs True policies."""
    trimap = np.full((100, 120), 2, dtype=np.uint8)
    trimap[15:75, 20:90] = 3  # border
    trimap[20:70, 25:85] = 1  # pet

    t_no_merge = trimap_to_instance_target(trimap, image_idx=7, merge_border=False)
    assert t_no_merge["boxes"].shape == (1, 4)
    assert t_no_merge["boxes"][0].tolist() == [25.0, 20.0, 85.0, 70.0]
    assert t_no_merge["labels"].tolist() == [1]
    assert t_no_merge["masks"].shape == (1, 100, 120)
    assert int(t_no_merge["masks"].sum()) == (70 - 20) * (85 - 25)

    t_merge = trimap_to_instance_target(trimap, image_idx=7, merge_border=True)
    assert t_merge["boxes"][0].tolist() == [20.0, 15.0, 90.0, 75.0]
    assert int(t_merge["masks"].sum()) == (75 - 15) * (90 - 20)

    # Single-pixel mask still produces valid positive box width/height
    single = np.full((20, 20), 2, dtype=np.uint8)
    single[5, 8] = 1
    bbox = mask_to_tight_bbox(trimap_to_pet_binary_mask(single, merge_border=False))
    assert bbox == (8.0, 5.0, 9.0, 6.0)

    # Empty pet mask produces 0 boxes safely
    empty = np.full((20, 20), 2, dtype=np.uint8)
    t_empty = trimap_to_instance_target(empty, image_idx=9, merge_border=False)
    assert t_empty["boxes"].shape == (0, 4)
    assert t_empty["labels"].shape == (0,)


def test_synthetic_datasets_and_transforms(tmp_path: Path) -> None:
    """Test all 3 Milestone 2 Dataset classes end-to-end on synthetic assets."""
    df = _create_synthetic_pet_assets(tmp_path, count=4)

    for strength in ("light", "standard", "strong"):
        cls_ds = PetClassificationDataset(
            df,
            transform=build_classification_transforms(is_train=True, aug_strength=strength),
            return_id=True,
        )
        img, lbl, img_id = cls_ds[0]
        assert img.shape == (3, 224, 224)
        assert torch.isfinite(img).all()
        assert isinstance(lbl, int) and img_id == "SynthPet_0"

    sem_ds = PetSemanticDataset(df, image_size=256, is_train=True, return_id=True)
    s_img, s_mask, s_id = sem_ds[0]
    assert s_img.shape == (3, 256, 256)
    assert s_mask.shape == (256, 256)
    assert s_id == "SynthPet_0"

    inst_ds = PetInstanceDataset(df, is_train=True, merge_border=False)
    batch = [inst_ds[0], inst_ds[1]]
    images, targets = instance_collate_fn(batch)
    assert len(images) == 2 and len(targets) == 2
    assert images[0].min() >= 0.0 and images[0].max() <= 1.0
    assert targets[0]["boxes"].shape == (1, 4)
