"""Milestone 2 configuration, Kaggle/local path resolution, seeding, and hardware utilities.

Milestone 2 Owner: Mahmoud Ahmed Elgazzar (2200928)
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import platform
import random
from typing import Any

import numpy as np
import torch

from src.config import (
    BACKBONE_IMAGE_SIZE,
    BREED_NAMES,
    BREED_TO_IDX,
    IDX_TO_BREED,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REPORT_DIR,
    RESULTS_DIR,
    SEED,
    SEG_IMAGE_SIZE,
    SPLITS_DIR,
    TRIMAP_CLASS_VALUES,
)

# ---------------------------------------------------------------------------
# Milestone 2 Protocol Constants (Official Project Description, pp. 4-5)
# ---------------------------------------------------------------------------
CLASSIFIER_IMAGE_SIZE: int = BACKBONE_IMAGE_SIZE  # 224
SEMANTIC_IMAGE_SIZE: int = SEG_IMAGE_SIZE  # 256

CLASSIFIER_MODELS: tuple[str, ...] = (
    "efficientnet_b0",
    "swin_tiny",
    "convnext_tiny",
)

MAX_INITIAL_CLASSIFIER_TRIALS: int = 8
MAX_HPO_TRIALS: int = 30

# Raw Oxford-IIIT Pet trimap pixel values: 1=pet, 2=background, 3=border
# Mapped to zero-based semantic segmentation classes: 0=pet, 1=background, 2=border
TRIMAP_TO_SEMANTIC_MAP: dict[int, int] = {
    TRIMAP_CLASS_VALUES["pet"]: 0,
    TRIMAP_CLASS_VALUES["background"]: 1,
    TRIMAP_CLASS_VALUES["border"]: 2,
}
SEMANTIC_CLASS_NAMES: tuple[str, ...] = ("pet", "background", "border")
NUM_SEMANTIC_CLASSES: int = len(SEMANTIC_CLASS_NAMES)

# Mask R-CNN class IDs: 0=background (required by torchvision), 1=pet
INSTANCE_CLASS_NAMES: tuple[str, ...] = ("background", "pet")
NUM_INSTANCE_CLASSES: int = len(INSTANCE_CLASS_NAMES)
DEFAULT_MERGE_BORDER: bool = False

DEFAULTS_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "m2_defaults.json"


@dataclass(frozen=True)
class M2Paths:
    """Resolved filesystem paths that work cleanly on both local Windows and Kaggle."""

    project_root: Path
    raw_dir: Path
    splits_dir: Path
    output_dir: Path
    checkpoints_dir: Path
    logs_dir: Path
    tables_dir: Path
    figures_dir: Path
    final_test_cache_dir: Path
    report_dir: Path
    is_kaggle: bool

    def ensure_writable_dirs(self) -> None:
        """Create all writable output directories."""
        for d in (
            self.output_dir,
            self.checkpoints_dir,
            self.logs_dir,
            self.tables_dir,
            self.figures_dir,
            self.final_test_cache_dir,
            self.report_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


def is_kaggle_environment() -> bool:
    """Return True when running inside a Kaggle Notebook environment."""
    return Path("/kaggle/working").is_dir() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def _find_oxford_pet_raw_dir(search_roots: list[Path]) -> Path | None:
    """Locate a directory containing Oxford-IIIT Pet images and trimaps.

    Returns the parent directory expected by split CSV relative paths
    (e.g. ``<raw_dir>/oxford-iiit-pet/images``), or a direct dataset folder if
    ``images/`` and ``annotations/trimaps/`` sit directly under a Kaggle input mount.
    """
    for root in search_roots:
        if not root.exists():
            continue
        # Direct match matching M1 split convention: <root>/oxford-iiit-pet/images
        nested = root / "oxford-iiit-pet"
        if (nested / "images").is_dir() and (nested / "annotations" / "trimaps").is_dir():
            return root
        # Direct folder match: <root>/images and <root>/annotations/trimaps
        if (root / "images").is_dir() and (root / "annotations" / "trimaps").is_dir():
            return root
        # One or two levels deep under /kaggle/input
        if root.is_dir():
            for child in sorted(root.iterdir()):
                if not child.is_dir():
                    continue
                if (child / "oxford-iiit-pet" / "images").is_dir() and (
                    child / "oxford-iiit-pet" / "annotations" / "trimaps"
                ).is_dir():
                    return child
                if (child / "images").is_dir() and (child / "annotations" / "trimaps").is_dir():
                    return child
                for grand in sorted(child.iterdir()):
                    if not grand.is_dir():
                        continue
                    if (grand / "images").is_dir() and (
                        grand / "annotations" / "trimaps"
                    ).is_dir():
                        return grand
    return None


def _find_splits_dir(search_roots: list[Path]) -> Path | None:
    """Locate a directory containing train.csv, val.csv, and test.csv."""
    required = ("train.csv", "val.csv", "test.csv")
    for root in search_roots:
        if not root.exists():
            continue
        if all((root / f).is_file() for f in required):
            return root
        candidate = root / "data" / "splits"
        if all((candidate / f).is_file() for f in required):
            return candidate
        if root.is_dir():
            for child in sorted(root.iterdir()):
                if not child.is_dir():
                    continue
                for sub in (child, child / "data" / "splits", child / "splits"):
                    if all((sub / f).is_file() for f in required):
                        return sub
    return None


def resolve_m2_paths(
    raw_dir: str | Path | None = None,
    splits_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    is_smoke: bool = False,
) -> M2Paths:
    """Resolve dataset, split, and writable output paths for local or Kaggle execution.

    When ``is_smoke=True``, all writable directories are strictly isolated inside a
    dedicated ``smoke/`` subdirectory so smoke runs can never contaminate production
    checkpoints, trial ledgers, tables, figures, or final TEST caches.
    """
    kaggle = is_kaggle_environment()
    env_raw = os.environ.get("M2_RAW_DATA_DIR")
    env_splits = os.environ.get("M2_SPLITS_DIR")
    env_out = os.environ.get("M2_OUTPUT_DIR")

    if raw_dir is not None:
        resolved_raw = Path(raw_dir)
    elif env_raw:
        resolved_raw = Path(env_raw)
    else:
        candidates = [RAW_DATA_DIR, Path.home() / "m2_dev" / "data_raw"]
        if kaggle:
            candidates = [Path("/kaggle/input"), Path("/kaggle/working/data_raw")] + candidates
        found_raw = _find_oxford_pet_raw_dir(candidates)
        resolved_raw = found_raw if found_raw is not None else (
            Path("/kaggle/working/data_raw") if kaggle else RAW_DATA_DIR
        )

    if splits_dir is not None:
        resolved_splits = Path(splits_dir)
    elif env_splits:
        resolved_splits = Path(env_splits)
    else:
        split_candidates = [SPLITS_DIR]
        if kaggle:
            split_candidates = [SPLITS_DIR, Path("/kaggle/input")]
        found_splits = _find_splits_dir(split_candidates)
        resolved_splits = found_splits if found_splits is not None else SPLITS_DIR

    if output_dir is not None:
        resolved_out = Path(output_dir)
    elif env_out:
        resolved_out = Path(env_out)
    elif kaggle:
        resolved_out = Path("/kaggle/working/m2_outputs")
    else:
        resolved_out = RESULTS_DIR / "m2"

    if is_smoke and resolved_out.name != "smoke":
        resolved_out = resolved_out / "smoke"

    resolved_report = (
        resolved_out / "report" if (kaggle or is_smoke) else REPORT_DIR / "m2"
    )

    return M2Paths(
        project_root=PROJECT_ROOT,
        raw_dir=resolved_raw,
        splits_dir=resolved_splits,
        output_dir=resolved_out,
        checkpoints_dir=resolved_out / "checkpoints",
        logs_dir=resolved_out / "logs",
        tables_dir=resolved_out / "tables",
        figures_dir=resolved_out / "figures",
        final_test_cache_dir=resolved_out / "final_test_cache",
        report_dir=resolved_report,
        is_kaggle=kaggle,
    )


def load_defaults_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the declarative Milestone 2 JSON defaults configuration."""
    cfg_path = Path(path) if path is not None else DEFAULTS_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def set_full_seed(seed: int = SEED, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch (CPU + CUDA) for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_rng_state() -> dict[str, Any]:
    """Capture RNG states for deterministic checkpoint resumption."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any] | None) -> None:
    """Restore RNG states captured inside a saved checkpoint."""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        cpu_state = state["torch_cpu"]
        cpu_state = torch.as_tensor(cpu_state, dtype=torch.uint8).detach().cpu()
        torch.set_rng_state(cpu_state)
    if torch.cuda.is_available() and "torch_cuda_all" in state:
        cuda_states = state["torch_cuda_all"]
        if isinstance(cuda_states, list) and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(
                [
                    torch.as_tensor(s, dtype=torch.uint8).detach().cpu()
                    for s in cuda_states
                ]
            )


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve PyTorch compute device, preferring CUDA when available."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clear_gpu_memory() -> None:
    """Force garbage collection and release cached CUDA memory between model runs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_peak_gpu_memory_mb(device: torch.device | None = None) -> float:
    """Return peak allocated CUDA memory in MiB, or 0.0 on CPU."""
    if not torch.cuda.is_available():
        return 0.0
    if device is not None and device.type != "cuda":
        return 0.0
    return round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)


def get_hardware_and_versions() -> dict[str, Any]:
    """Collect exact runtime hardware, CUDA, and library versions for honest reporting."""
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_compiled": str(torch.version.cuda),
    }
    for pkg_name in (
        "torchvision",
        "timm",
        "segmentation_models_pytorch",
        "torchmetrics",
        "pycocotools",
        "numpy",
        "pandas",
        "sklearn",
        "matplotlib",
    ):
        try:
            mod = __import__(pkg_name)
            versions[pkg_name] = str(getattr(mod, "__version__", "installed"))
        except ImportError:
            versions[pkg_name] = "not_installed"

    gpu_info: dict[str, Any] = {
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "device_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        ),
        "total_vram_mb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 2), 1)
            if torch.cuda.is_available()
            else 0.0
        ),
    }
    return {
        "environment": "kaggle" if is_kaggle_environment() else "local",
        "hardware": gpu_info,
        "versions": versions,
    }


__all__ = [
    "BREED_NAMES",
    "BREED_TO_IDX",
    "CLASSIFIER_IMAGE_SIZE",
    "CLASSIFIER_MODELS",
    "DEFAULT_MERGE_BORDER",
    "DEFAULTS_CONFIG_PATH",
    "IDX_TO_BREED",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "INSTANCE_CLASS_NAMES",
    "MAX_HPO_TRIALS",
    "MAX_INITIAL_CLASSIFIER_TRIALS",
    "M2Paths",
    "NUM_CLASSES",
    "NUM_INSTANCE_CLASSES",
    "NUM_SEMANTIC_CLASSES",
    "SEED",
    "SEMANTIC_CLASS_NAMES",
    "SEMANTIC_IMAGE_SIZE",
    "TRIMAP_CLASS_VALUES",
    "TRIMAP_TO_SEMANTIC_MAP",
    "clear_gpu_memory",
    "get_hardware_and_versions",
    "get_peak_gpu_memory_mb",
    "get_rng_state",
    "is_kaggle_environment",
    "load_defaults_config",
    "resolve_device",
    "resolve_m2_paths",
    "set_full_seed",
    "set_rng_state",
]
