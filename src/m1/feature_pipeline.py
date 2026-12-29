"""Stage 2 Feature Pipeline: cache winning Handcrafted features, build ALL, and emit JSON dictionary.

Milestone 1 Owner: Yassin Hussein Mustafa (2200843)

Combines all three Milestone 1 feature methods in exact data/splits/*.csv row order:
    1. Method 1 (Handcrafted, using winning preprocessing config from Table 1.1)
    2. Method 2 (Frozen Swin-Tiny Backbone embeddings)
    3. Method 3 (BoVW SIFT visual word histograms)

Saves .npy matrices + labels (y_{train,val,test}.npy) to features/ and generates
features/feature_dictionary.json documenting every single column.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from src.config import (
    BACKBONE_IMAGE_SIZE,
    FEATURE_DICT_JSON,
    M1_FEATURES_DIR,
    RAW_DATA_DIR,
    SEED,
    SPLITS_DIR,
    ensure_project_dirs,
    set_seed,
)
from src.m1.backbone import (
    BACKBONE_METADATA_JSON,
    DEFAULT_BACKBONE_MODEL,
    get_backbone_feature_specs,
    load_cached_backbone_features,
)
from src.m1.bovw import (
    BOVW_METADATA_JSON,
    get_bovw_feature_specs,
    load_cached_bovw_features,
)
from src.m1.color_descriptors import get_color_feature_specs
from src.m1.hog_descriptors import get_hog_feature_specs, get_pooled_hog_feature_specs
from src.m1.preprocessing import PreprocessingConfig
from src.m1.preprocessing_ablation import (
    WINNING_PREPROC_JSON,
    extract_handcrafted_matrix,
    load_winning_preprocessing_config,
    measure_per_image_timing,
)
from src.m1.texture_descriptors import get_glcm_feature_specs, get_lbp_feature_specs
from src.splits import load_split

HANDCRAFTED_METADATA_JSON: Path = M1_FEATURES_DIR / "handcrafted_metadata.json"

AVAILABLE_FEATURE_SETS: tuple[str, ...] = (
    "colour",
    "lbp",
    "glcm",
    "hog",
    "pooled_hog",
    "handcrafted",
    "backbone",
    "bovw",
    "all",
)


# %% [Block 1] Winning Handcrafted Extraction & Labels Caching
# ---------------------------------------------------------------------------
def _describe_preprocessing(cfg: PreprocessingConfig) -> str:
    """Format a concise human-readable summary of a PreprocessingConfig."""
    return (
        f"bilinear resize {cfg.size}x{cfg.size}, "
        f"filter={cfg.filter_type}, contrast={cfg.contrast_method}, norm={cfg.norm_method}"
    )


def cache_handcrafted_features(
    preproc_config: PreprocessingConfig | None = None,
    features_dir: Path = M1_FEATURES_DIR,
    splits_dir: Path = SPLITS_DIR,
    raw_dir: Path = RAW_DATA_DIR,
    max_workers: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract and cache winning Handcrafted features and integer labels for all splits."""
    out_dir = Path(features_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "handcrafted_metadata.json"

    split_names = ("train", "val", "test")
    hc_paths = {s: out_dir / f"handcrafted_{s}.npy" for s in split_names}
    y_paths = {s: out_dir / f"y_{s}.npy" for s in split_names}

    if (
        not overwrite
        and meta_path.is_file()
        and all(p.is_file() for p in hc_paths.values())
        and all(p.is_file() for p in y_paths.values())
    ):
        with meta_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    cfg = preproc_config if preproc_config is not None else load_winning_preprocessing_config(WINNING_PREPROC_JSON)
    workers = max(1, (os.cpu_count() or 2) - 2) if max_workers is None else int(max_workers)

    split_stats: dict[str, Any] = {}
    pool_ctx = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for split_name in split_names:
            df = load_split(split_name, splits_dir=splits_dir, raw_dir=raw_dir, resolve_paths=True)
            paths = df["abs_image_path"].tolist()
            labels = df["label"].to_numpy(dtype=np.int64)

            X_hc = extract_handcrafted_matrix(paths, cfg, max_workers=workers, pool=pool_ctx)
            timing = measure_per_image_timing(paths, cfg, max_samples=min(100, len(paths)))

            np.save(hc_paths[split_name], X_hc)
            np.save(y_paths[split_name], labels)

            mem_mb = round(X_hc.nbytes / (1024.0 ** 2), 2)
            split_stats[split_name] = {
                "path": hc_paths[split_name].name,
                "labels_path": y_paths[split_name].name,
                "shape": list(X_hc.shape),
                "dtype": str(X_hc.dtype),
                "memory_mb": mem_mb,
                **timing,
            }
            print(
                f"[Handcrafted {split_name.upper():<5}] shape={X_hc.shape} | "
                f"{mem_mb:5.2f} MB | {timing['total_ms_per_img']:.2f} ms/img",
                flush=True,
            )
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    metadata = {
        "seed": SEED,
        "preprocessing_config": asdict(cfg),
        "splits": split_stats,
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    return metadata


# %% [Block 2] Feature Dictionary JSON Builder
# ---------------------------------------------------------------------------
def build_feature_dictionary(
    preproc_config: PreprocessingConfig,
    backbone_model: str = DEFAULT_BACKBONE_MODEL,
    backbone_dim: int = 768,
    bovw_vocab_size: int = 100,
    extraction_times_ms: dict[str, float] | None = None,
    split_shapes: dict[str, dict[str, list[int]]] | None = None,
) -> dict[str, Any]:
    """Build complete per-column JSON schema documenting every feature in ALL."""
    hc_res = f"{preproc_config.size}x{preproc_config.size}"
    hc_prep = _describe_preprocessing(preproc_config)
    bb_res = f"{BACKBONE_IMAGE_SIZE}x{BACKBONE_IMAGE_SIZE}"
    bb_prep = f"bicubic resize {bb_res}, ImageNet mean/std normalisation"
    bv_prep = f"bicubic resize {bb_res}, RGB to uint8 grayscale"

    groups = [
        ("handcrafted", "colour", get_color_feature_specs(), hc_prep, hc_res),
        ("handcrafted", "lbp", get_lbp_feature_specs(), hc_prep, hc_res),
        ("handcrafted", "glcm", get_glcm_feature_specs(), hc_prep, hc_res),
        (
            "handcrafted",
            "hog",
            get_hog_feature_specs(image_shape=(preproc_config.size, preproc_config.size)),
            hc_prep,
            hc_res,
        ),
        ("handcrafted", "pooled_hog", get_pooled_hog_feature_specs(), hc_prep, hc_res),
        (
            "backbone",
            "swin_tiny",
            get_backbone_feature_specs(dim=backbone_dim, model_name=backbone_model),
            bb_prep,
            bb_res,
        ),
        ("bovw", "sift_bovw", get_bovw_feature_specs(vocab_size=bovw_vocab_size), bv_prep, bb_res),
    ]

    columns: list[dict[str, Any]] = []
    family_ranges: dict[str, list[int]] = {}
    cursor = 0

    for method, family, specs, prep_desc, res_str in groups:
        start = cursor
        for spec in specs:
            columns.append(
                {
                    "index": cursor,
                    "name": spec["name"],
                    "method": method,
                    "family": family,
                    "how_computed": spec["how_computed"],
                    "preprocessing_used": prep_desc,
                    "resolution": res_str,
                }
            )
            cursor += 1
        family_ranges[family] = [start, cursor]

    hc_end = family_ranges["pooled_hog"][1]
    bb_start, bb_end = family_ranges["swin_tiny"]
    bv_start, bv_end = family_ranges["sift_bovw"]

    method_ranges = {
        "colour": family_ranges["colour"],
        "lbp": family_ranges["lbp"],
        "glcm": family_ranges["glcm"],
        "hog": family_ranges["hog"],
        "pooled_hog": family_ranges["pooled_hog"],
        "handcrafted": [0, hc_end],
        "backbone": [bb_start, bb_end],
        "bovw": [bv_start, bv_end],
        "all": [0, cursor],
    }

    return {
        "schema_version": "1.0",
        "description": (
            "Column-level metadata for concatenated Oxford-IIIT Pet Milestone 1 feature matrices "
            "(Handcrafted + Frozen Swin-Tiny Backbone + SIFT BoVW)."
        ),
        "column_schema": {
            "index": "0-based integer column index in the concatenated ALL matrix",
            "name": "Unique deterministic column identifier",
            "method": "Top-level feature extraction method: handcrafted | backbone | bovw",
            "family": "Descriptor sub-family within method",
            "how_computed": "Exact mathematical/algorithmic definition of the feature",
            "preprocessing_used": "Exact preprocessing pipeline applied prior to extraction",
            "resolution": "Spatial image resolution (HxW) fed to the extractor",
        },
        "total_features": cursor,
        "method_ranges": method_ranges,
        "extraction_time_ms_per_img": extraction_times_ms or {},
        "split_shapes": split_shapes or {},
        "columns": columns,
    }


# %% [Block 3] Build ALL Concatenated Matrices & Persist Feature Dictionary
# ---------------------------------------------------------------------------
def run_feature_pipeline(
    features_dir: Path = M1_FEATURES_DIR,
    splits_dir: Path = SPLITS_DIR,
    raw_dir: Path = RAW_DATA_DIR,
    preproc_config: PreprocessingConfig | None = None,
    max_workers: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Ensure all 3 methods are cached, build ALL matrices, and save feature_dictionary.json."""
    set_seed(SEED)
    out_dir = Path(features_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hc_meta = cache_handcrafted_features(
        preproc_config=preproc_config,
        features_dir=out_dir,
        splits_dir=splits_dir,
        raw_dir=raw_dir,
        max_workers=max_workers,
        overwrite=overwrite,
    )
    cfg = PreprocessingConfig(**hc_meta["preprocessing_config"])

    bb_meta_path = out_dir / "backbone_metadata.json"
    bv_meta_path = out_dir / "bovw_metadata.json"
    bb_meta = json.loads(bb_meta_path.read_text(encoding="utf-8")) if bb_meta_path.is_file() else {}
    bv_meta = json.loads(bv_meta_path.read_text(encoding="utf-8")) if bv_meta_path.is_file() else {}

    split_shapes: dict[str, dict[str, list[int]]] = {}
    backbone_dim = 0
    bovw_dim = 0

    for split_name in ("train", "val", "test"):
        X_hc = np.load(out_dir / f"handcrafted_{split_name}.npy").astype(np.float32, copy=False)
        X_bb = load_cached_backbone_features(split_name, features_dir=out_dir)
        X_bv = load_cached_bovw_features(split_name, features_dir=out_dir)

        if not (X_hc.shape[0] == X_bb.shape[0] == X_bv.shape[0]):
            raise ValueError(
                f"Row count mismatch in {split_name}: "
                f"hc={X_hc.shape[0]}, backbone={X_bb.shape[0]}, bovw={X_bv.shape[0]}"
            )

        X_all = np.hstack([X_hc, X_bb, X_bv]).astype(np.float32, copy=False)
        if not np.isfinite(X_all).all():
            raise RuntimeError(f"Concatenated ALL matrix for {split_name} contains NaN/Inf.")

        all_path = out_dir / f"all_{split_name}.npy"
        np.save(all_path, X_all)

        backbone_dim = int(X_bb.shape[1])
        bovw_dim = int(X_bv.shape[1])
        split_shapes[split_name] = {
            "handcrafted": list(X_hc.shape),
            "backbone": list(X_bb.shape),
            "bovw": list(X_bv.shape),
            "all": list(X_all.shape),
        }
        print(
            f"[ALL {split_name.upper():<5}] shape={X_all.shape} | "
            f"{X_all.nbytes / (1024.0 ** 2):5.2f} MB",
            flush=True,
        )

    hc_ms = float(hc_meta["splits"]["train"]["total_ms_per_img"])
    bb_ms = float(bb_meta.get("splits", {}).get("train", {}).get("ms_per_image", 0.0))
    bv_ms = float(bv_meta.get("splits", {}).get("train", {}).get("ms_per_image", 0.0))
    times_ms = {
        "handcrafted": round(hc_ms, 3),
        "backbone": round(bb_ms, 3),
        "bovw": round(bv_ms, 3),
        "all": round(hc_ms + bb_ms + bv_ms, 3),
    }

    bb_model = bb_meta.get("backbone", {}).get("model_name", DEFAULT_BACKBONE_MODEL)
    feature_dict = build_feature_dictionary(
        preproc_config=cfg,
        backbone_model=bb_model,
        backbone_dim=backbone_dim,
        bovw_vocab_size=bovw_dim,
        extraction_times_ms=times_ms,
        split_shapes=split_shapes,
    )

    if feature_dict["total_features"] != split_shapes["train"]["all"][1]:
        raise RuntimeError(
            f"Feature dictionary count ({feature_dict['total_features']}) != "
            f"ALL columns ({split_shapes['train']['all'][1]})."
        )

    dict_path = out_dir / "feature_dictionary.json"
    with dict_path.open("w", encoding="utf-8") as fh:
        json.dump(feature_dict, fh, indent=2)
    return feature_dict


# %% [Block 4] Unified Feature Set Loader & CLI
# ---------------------------------------------------------------------------
def load_feature_dictionary(features_dir: Path = M1_FEATURES_DIR) -> dict[str, Any]:
    """Load features/feature_dictionary.json."""
    dict_path = Path(features_dir) / "feature_dictionary.json"
    if not dict_path.is_file():
        raise FileNotFoundError(
            f"Feature dictionary not found at {dict_path}. Run python -m src.m1.feature_pipeline first."
        )
    with dict_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_feature_set(
    feature_set: str,
    split_name: str = "train",
    features_dir: Path = M1_FEATURES_DIR,
) -> tuple[np.ndarray, np.ndarray]:
    """Load (X, y) for any Table 1.2 feature set and split ('train' | 'val' | 'test')."""
    set_key = feature_set.lower()
    if set_key not in AVAILABLE_FEATURE_SETS:
        raise ValueError(
            f"Unknown feature_set '{feature_set}'. Expected one of {AVAILABLE_FEATURE_SETS}."
        )
    split_key = split_name.lower()
    if split_key not in ("train", "val", "test"):
        raise ValueError(f"Invalid split_name '{split_name}'. Expected train, val, or test.")

    fdir = Path(features_dir)
    y = np.load(fdir / f"y_{split_key}.npy").astype(np.int64, copy=False)

    if set_key in ("handcrafted", "backbone", "bovw", "all"):
        X = np.load(fdir / f"{set_key}_{split_key}.npy").astype(np.float32, copy=False)
        return X, y

    fdict = load_feature_dictionary(fdir)
    start, end = fdict["method_ranges"][set_key]
    X_hc = np.load(fdir / f"handcrafted_{split_key}.npy").astype(np.float32, copy=False)
    return X_hc[:, start:end].copy(), y


def load_all_splits_for_feature_set(
    feature_set: str,
    features_dir: Path = M1_FEATURES_DIR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load (X_train, y_train, X_val, y_val, X_test, y_test) for a feature set."""
    X_tr, y_tr = load_feature_set(feature_set, "train", features_dir=features_dir)
    X_va, y_va = load_feature_set(feature_set, "val", features_dir=features_dir)
    X_te, y_te = load_feature_set(feature_set, "test", features_dir=features_dir)
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def main() -> None:
    """CLI entrypoint to generate cached Handcrafted, ALL matrices, and JSON dictionary."""
    parser = argparse.ArgumentParser(description="Build Milestone 1 feature matrices & dictionary.")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ensure_project_dirs()
    fdict = run_feature_pipeline(max_workers=args.workers, overwrite=args.overwrite)
    print(f"\nSaved feature dictionary -> {FEATURE_DICT_JSON}")
    print(f"Total features in ALL: {fdict['total_features']}")
    print("Method column ranges:", fdict["method_ranges"])


if __name__ == "__main__":
    main()
