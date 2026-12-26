"""Unit and integration tests for src.m1.backbone."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.config import BACKBONE_IMAGE_SIZE, M1_FEATURES_DIR, IMAGENET_MEAN, IMAGENET_STD
from src.m1.backbone import (
    DEFAULT_BACKBONE_MODEL,
    PetBackboneDataset,
    build_backbone_transform,
    extract_backbone_features,
    get_backbone_feature_specs,
    get_backbone_summary,
    load_cached_backbone_features,
    load_frozen_backbone,
)


def test_backbone_transform_and_dataset_shape(tmp_path: Path) -> None:
    """Verify 224x224 resizing and ImageNet normalisation tensor output."""
    rng = np.random.default_rng(42)
    paths = []
    for idx in range(3):
        arr = rng.integers(0, 256, size=(100 + idx * 10, 140, 3), dtype=np.uint8)
        p = tmp_path / f"img_{idx}.jpg"
        Image.fromarray(arr).save(p)
        paths.append(p)

    tf = build_backbone_transform(BACKBONE_IMAGE_SIZE)
    ds = PetBackboneDataset(paths, transform=tf)
    assert len(ds) == 3

    sample = ds[0]
    assert tuple(sample.shape) == (3, BACKBONE_IMAGE_SIZE, BACKBONE_IMAGE_SIZE)

    # Constant image equal to IMAGENET_MEAN * 255 should normalize close to 0
    mean_arr = np.rint(np.array(IMAGENET_MEAN) * 255.0).astype(np.uint8)
    const_img = np.broadcast_to(mean_arr, (64, 64, 3)).copy()
    const_path = tmp_path / "const.jpg"
    Image.fromarray(const_img).save(const_path, quality=100)
    const_tensor = PetBackboneDataset([const_path], transform=tf)[0]
    assert abs(float(const_tensor.mean())) < 0.05
    assert IMAGENET_STD[0] > 0.0


def test_frozen_backbone_zero_trainable_params_and_extraction(tmp_path: Path) -> None:
    """Verify backbone has 0 trainable params, no head, and outputs (N, 768) float32."""
    model, device = load_frozen_backbone(
        model_name=DEFAULT_BACKBONE_MODEL,
        pretrained=False,
        device="cpu",
    )
    assert not model.training
    summary = get_backbone_summary(model, model_name=DEFAULT_BACKBONE_MODEL, device=device)
    assert summary["trainable_params"] == 0
    assert summary["total_params"] > 20_000_000
    assert summary["embedding_dim"] == 768

    rng = np.random.default_rng(42)
    paths = []
    for idx in range(4):
        arr = rng.integers(0, 256, size=(80, 90, 3), dtype=np.uint8)
        p = tmp_path / f"sample_{idx}.jpg"
        Image.fromarray(arr).save(p)
        paths.append(p)

    feats, timing = extract_backbone_features(model, paths, device=device, batch_size=2)
    assert feats.shape == (4, 768)
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()
    assert timing["num_images"] == 4

    specs = get_backbone_feature_specs(dim=768, model_name=DEFAULT_BACKBONE_MODEL)
    assert len(specs) == 768
    assert len({s["name"] for s in specs}) == 768


def test_cached_backbone_files_if_present() -> None:
    """Verify cached .npy embedding matrices when already extracted to features/."""
    expected = {"train": 2944, "val": 736, "test": 3669}
    if not all((M1_FEATURES_DIR / f"backbone_{s}.npy").is_file() for s in expected):
        pytest.skip("Backbone features not cached on disk yet.")

    for split_name, expected_rows in expected.items():
        mat = load_cached_backbone_features(split_name, features_dir=M1_FEATURES_DIR)
        assert mat.shape == (expected_rows, 768)
        assert mat.dtype == np.float32
        assert np.isfinite(mat).all()
