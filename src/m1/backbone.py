"""Method 2: Frozen ImageNet-pretrained Vision Transformer feature extractor.

Milestone 1 Owner: Yasmine Ahmad Fergany (2200797)

Uses timm Swin-Tiny (swin_tiny_patch4_window7_224, pretrained on ImageNet-1K with standard
ImageNet mean/std normalisation) with its classification head removed (num_classes=0) and
all weights frozen. Extracts one 768-D vector per image and caches matrices to features/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image
import timm
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.config import (
    BACKBONE_IMAGE_SIZE,
    M1_FEATURES_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RAW_DATA_DIR,
    SEED,
    SPLITS_DIR,
    ensure_project_dirs,
    set_seed,
)
from src.splits import load_split

DEFAULT_BACKBONE_MODEL: str = "swin_tiny_patch4_window7_224"
BACKBONE_METADATA_JSON: Path = M1_FEATURES_DIR / "backbone_metadata.json"


# %% [Block 1] Load & Freeze Pretrained Transformer Backbone
# ---------------------------------------------------------------------------
def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve target torch device, preferring CUDA GPU when available."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_frozen_backbone(
    model_name: str = DEFAULT_BACKBONE_MODEL,
    pretrained: bool = True,
    device: str | torch.device | None = None,
) -> tuple[torch.nn.Module, torch.device]:
    """Load a timm Vision Transformer without its classification head and freeze all weights."""
    target_device = resolve_device(device)
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    model.to(target_device)
    return model, target_device


def get_backbone_summary(
    model: torch.nn.Module,
    model_name: str = DEFAULT_BACKBONE_MODEL,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Collect exact parameter counts, weights source, and I/O sizes for the report."""
    total_params = sum(int(p.numel()) for p in model.parameters())
    trainable_params = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    cfg = getattr(model, "default_cfg", {}) or {}
    hw_name = (
        torch.cuda.get_device_name(0)
        if device is not None and device.type == "cuda" and torch.cuda.is_available()
        else "CPU"
    )
    return {
        "model_name": model_name,
        "architecture": cfg.get("architecture", model_name),
        "weights_tag": cfg.get("tag", "unknown"),
        "hf_hub_id": cfg.get("hf_hub_id", ""),
        "input_size": [3, BACKBONE_IMAGE_SIZE, BACKBONE_IMAGE_SIZE],
        "embedding_dim": int(getattr(model, "num_features")),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": total_params - trainable_params,
        "imagenet_mean": list(IMAGENET_MEAN),
        "imagenet_std": list(IMAGENET_STD),
        "device": str(device) if device is not None else "unknown",
        "hardware": hw_name,
    }


# %% [Block 2] 224x224 ImageNet Transform & Ordered Dataset
# ---------------------------------------------------------------------------
def build_backbone_transform(
    image_size: int = BACKBONE_IMAGE_SIZE,
) -> transforms.Compose:
    """Build deterministic 224x224 resize + ImageNet normalisation transform."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class PetBackboneDataset(Dataset):
    """Ordered image dataset matching data/splits/*.csv row-for-row."""

    def __init__(
        self,
        image_paths: Sequence[Path | str],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.image_paths = [Path(p) for p in image_paths]
        if not self.image_paths:
            raise ValueError("image_paths must not be empty.")
        self.transform = transform if transform is not None else build_backbone_transform()

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.image_paths[idx]) as img:
            rgb = img.convert("RGB")
        return self.transform(rgb)


# %% [Block 3] Batched Embedding Extraction (torch.inference_mode)
# ---------------------------------------------------------------------------
def extract_backbone_features(
    model: torch.nn.Module,
    image_paths: Sequence[Path | str],
    device: torch.device | None = None,
    batch_size: int = 64,
    num_workers: int = 0,
    image_size: int = BACKBONE_IMAGE_SIZE,
) -> tuple[np.ndarray, dict[str, float]]:
    """Extract (N, D) float32 embeddings in exact split order with honest timing."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    target_device = resolve_device(device)
    dataset = PetBackboneDataset(
        image_paths,
        transform=build_backbone_transform(image_size=image_size),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(target_device.type == "cuda"),
    )

    chunks: list[np.ndarray] = []
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    t0 = time.perf_counter()

    with torch.inference_mode():
        for batch_imgs in loader:
            batch_imgs = batch_imgs.to(target_device, non_blocking=True)
            feats = model(batch_imgs)
            chunks.append(feats.detach().cpu().numpy().astype(np.float32, copy=False))

    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    elapsed_s = time.perf_counter() - t0

    matrix = np.vstack(chunks).astype(np.float32, copy=False)
    if not np.isfinite(matrix).all():
        raise RuntimeError("Backbone feature extraction produced NaN or Inf values.")

    n_images = len(dataset)
    timing = {
        "num_images": n_images,
        "total_time_s": round(elapsed_s, 3),
        "ms_per_image": round(elapsed_s * 1000.0 / n_images, 4),
    }
    return matrix, timing


# %% [Block 4] Disk Caching, Feature Dictionary Specs, and CLI
# ---------------------------------------------------------------------------
def get_backbone_feature_specs(
    dim: int = 768,
    model_name: str = DEFAULT_BACKBONE_MODEL,
) -> list[dict[str, str]]:
    """Return ordered metadata entries for cached frozen transformer embeddings."""
    return [
        {
            "name": f"backbone_{model_name}_d{idx}",
            "how_computed": (
                f"Frozen ImageNet-pretrained {model_name} embedding dimension {idx}/{dim} "
                f"(224x224 RGB, ImageNet normalisation, classification head removed)"
            ),
        }
        for idx in range(dim)
    ]


def cache_backbone_features(
    model_name: str = DEFAULT_BACKBONE_MODEL,
    features_dir: Path = M1_FEATURES_DIR,
    splits_dir: Path = SPLITS_DIR,
    raw_dir: Path = RAW_DATA_DIR,
    batch_size: int = 64,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract TRAIN, VAL, and TEST backbone matrices once and cache them to disk."""
    out_dir = Path(features_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "backbone_metadata.json"

    split_names = ("train", "val", "test")
    expected_paths = {s: out_dir / f"backbone_{s}.npy" for s in split_names}
    if not overwrite and meta_path.is_file() and all(p.is_file() for p in expected_paths.values()):
        with meta_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    set_seed(SEED)
    model, device = load_frozen_backbone(model_name=model_name, pretrained=True)
    summary = get_backbone_summary(model, model_name=model_name, device=device)

    split_stats: dict[str, Any] = {}
    for split_name in split_names:
        df = load_split(split_name, splits_dir=splits_dir, raw_dir=raw_dir, resolve_paths=True)
        matrix, timing = extract_backbone_features(
            model,
            df["abs_image_path"].tolist(),
            device=device,
            batch_size=batch_size,
        )
        npy_path = expected_paths[split_name]
        np.save(npy_path, matrix)
        mem_mb = round(matrix.nbytes / (1024.0 ** 2), 2)
        split_stats[split_name] = {
            "path": npy_path.name,
            "shape": list(matrix.shape),
            "dtype": str(matrix.dtype),
            "memory_mb": mem_mb,
            **timing,
        }
        print(
            f"[Backbone {split_name.upper():<5}] shape={matrix.shape} | "
            f"{mem_mb:5.2f} MB | {timing['total_time_s']:5.2f}s "
            f"({timing['ms_per_image']:.2f} ms/img)",
            flush=True,
        )

    metadata = {
        "seed": SEED,
        "backbone": summary,
        "splits": split_stats,
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    return metadata


def load_cached_backbone_features(
    split_name: str,
    features_dir: Path = M1_FEATURES_DIR,
) -> np.ndarray:
    """Load cached (N, D) float32 backbone embeddings for train, val, or test."""
    key = split_name.lower()
    if key not in ("train", "val", "test"):
        raise ValueError(f"Invalid split_name '{split_name}'. Expected train, val, or test.")
    npy_path = Path(features_dir) / f"backbone_{key}.npy"
    if not npy_path.is_file():
        raise FileNotFoundError(
            f"Cached backbone matrix not found at {npy_path}. Run python -m src.m1.backbone first."
        )
    return np.load(npy_path).astype(np.float32, copy=False)


def main() -> None:
    """CLI entrypoint to extract and cache frozen ViT embeddings for all splits."""
    parser = argparse.ArgumentParser(description="Extract and cache Method 2 ViT embeddings.")
    parser.add_argument("--model", type=str, default=DEFAULT_BACKBONE_MODEL)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ensure_project_dirs()
    meta = cache_backbone_features(
        model_name=args.model,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
    )
    print(f"\nCached backbone metadata -> {BACKBONE_METADATA_JSON}")
    print(f"Model: {meta['backbone']['model_name']} ({meta['backbone']['hf_hub_id']}) on {meta['backbone']['hardware']}")


if __name__ == "__main__":
    main()
