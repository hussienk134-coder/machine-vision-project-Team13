"""Regression for a new U-Net cache and a second read without Mask R-CNN or real data."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd
import src.m2.evaluate_test as ev


def test_semantic_cold_and_warm_cache(tmp_path):
    path = tmp_path / "fixture.pt"
    path.write_bytes(b"synthetic-only")
    ids = pd.DataFrame({"image_id": ["fixture"]})
    y = (np.arange(256 * 256).reshape(1, 256, 256) % 3).astype(np.uint8)
    model = MagicMock()
    model.return_value.argmax.return_value.cpu.return_value.numpy.return_value = y
    builder = MagicMock(return_value=(model, SimpleNamespace(to_dict=lambda: {})))
    with patch.multiple(
        ev,
        load_checkpoint=MagicMock(return_value={"model_state_dict": {}, "trial_id": "fixture"}),
        build_semantic_model=builder,
        PetSemanticDataset=MagicMock(),
        DataLoader=MagicMock(return_value=[(MagicMock(), y)]),
        clear_gpu_memory=MagicMock(),
        get_hardware_and_versions=MagicMock(return_value={}),
    ):
        def run():
            return ev.evaluate_segmentation_pair_on_test(
                path, None, ids, tmp_path, SimpleNamespace(type="cpu"), "synthetic",
                expected_semantic_trial_id="fixture", is_official_test=False,
            )["semantic"]

        first = run()
        assert first["test_mean_iou"] == 1.0
        assert not first["is_official_test"]
        assert "frozen_bn_eps" not in first
        assert "backbone_norm_layer" not in first
        assert run() == first
        builder.assert_called_once()
        model.assert_called_once()
