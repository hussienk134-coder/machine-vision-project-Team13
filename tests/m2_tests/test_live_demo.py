"""Tests for the offline live demonstration inference and visualization pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.config import PROJECT_ROOT
from src.m2.live_demo import (
    DEFAULT_CLASSIFIER_CKPT,
    DEFAULT_INSTANCE_CKPT,
    DEFAULT_SEMANTIC_CKPT,
    load_live_models,
    render_live_demo_figure,
    run_live_inference,
)

_HAVE_LOCAL_CHECKPOINTS = (
    DEFAULT_CLASSIFIER_CKPT.is_file()
    and DEFAULT_SEMANTIC_CKPT.is_file()
    and DEFAULT_INSTANCE_CKPT.is_file()
)


@pytest.mark.skipif(
    not _HAVE_LOCAL_CHECKPOINTS,
    reason="Extracted winning checkpoints under checkpoints/ not present in this environment.",
)
def test_live_demo_end_to_end_on_synthetic_image_and_trimap(tmp_path: Path) -> None:
    """Load the 3 real winning M2 checkpoints offline and verify full live inference + plot."""
    img_path = tmp_path / "synthetic_pet.jpg"
    tri_path = tmp_path / "synthetic_trimap.png"

    rng = np.random.default_rng(42)
    img_arr = rng.integers(0, 256, size=(280, 320, 3), dtype=np.uint8)
    Image.fromarray(img_arr, mode="RGB").save(img_path)

    tri_arr = np.full((280, 320), 2, dtype=np.uint8)  # 2=background
    tri_arr[60:220, 80:240] = 1  # 1=pet
    tri_arr[58:62, 80:240] = 3  # 3=border
    Image.fromarray(tri_arr, mode="L").save(tri_path)

    models = load_live_models(device="cpu", include_m1=False)
    res = run_live_inference(
        models=models,
        image_path=img_path,
        trimap_path=tri_path,
        gt_breed="Bengal",
        gt_species="Cat",
        image_id="synthetic_01",
    )

    assert res["classifier"]["trial_id"] == "hpo_convnext_tiny_t04"
    assert len(res["classifier"]["top_k"]) == 5
    assert 0.0 <= res["classifier"]["confidence"] <= 1.0
    assert res["semantic"]["pred_mask_256"].shape == (256, 256)
    assert res["instance"]["pet_mask_256"].shape == (256, 256)
    assert res["ground_truth"]["semantic_metrics"] is not None
    assert 0.0 <= res["ground_truth"]["instance_pet_iou_256"] <= 1.0

    out_png = tmp_path / "live_panel.png"
    render_live_demo_figure(res, output_path=out_png, show=False)
    assert out_png.is_file() and out_png.stat().st_size > 10_000
