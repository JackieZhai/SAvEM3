"""SAEM2 image prediction and decoder interfaces."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('torch')
from saem2.predictor import SAEM2Predictor


@pytest.mark.parametrize('directory,module', [('.', 'saem2.modeling'), ('saem2', 'modeling')])
def test_decoder_import_in_a_fresh_process(directory, module):
    result = subprocess.run([sys.executable, '-c', f'from {module} import MaskDecoderHQ'],
                            cwd=Path(__file__).resolve().parents[1] / directory,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_resized_prompts_remain_float32():
    import torch

    class StopAtEncoder(Exception):
        pass

    def encode(points, boxes, masks):
        assert points[0].dtype == boxes.dtype == torch.float32
        assert points[1].dtype == torch.int64
        raise StopAtEncoder

    predictor = object.__new__(SAEM2Predictor)
    predictor.backbone = SimpleNamespace(
        is_image_set=True, original_size=(20, 30), device='cpu',
        transform=SimpleNamespace(apply_coords=lambda array, _: array.astype(np.float64),
                                  apply_boxes=lambda array, _: array.astype(np.float64)),
        model=SimpleNamespace(prompt_encoder=encode))
    with pytest.raises(StopAtEncoder):
        predictor.predict(point_coords=[[3, 4]], point_labels=[1], box=[0, 0, 10, 10])


def test_native_mask_prior_matches_top_left_encoder_padding():
    import torch

    class StopAtEncoder(Exception):
        pass

    def encode(points, boxes, masks):
        assert points is None and boxes is not None
        assert masks.dtype == torch.float32 and masks.shape == (1, 1, 4, 4)
        assert torch.all(masks[..., :2, :] == 3)
        assert torch.all(masks[..., 2:, :] < 0)
        raise StopAtEncoder

    encode.mask_input_size = (4, 4)
    predictor = object.__new__(SAEM2Predictor)
    predictor.backbone = SimpleNamespace(
        is_image_set=True, original_size=(4, 8), device='cpu',
        transform=SimpleNamespace(apply_boxes=lambda array, _: array),
        model=SimpleNamespace(prompt_encoder=encode))
    for bad in (np.ones((8, 4)), np.full((4, 8), np.nan)):
        with pytest.raises(ValueError, match='Mask logits'):
            predictor.predict(box=[0, 0, 8, 4], mask_logits=bad)
    with pytest.raises(StopAtEncoder):
        predictor.predict(box=[0, 0, 8, 4], mask_logits=np.full((4, 8), 3.))


def test_membrane_seed_fills_internal_structure_without_crossing_membrane():
    from saem2.membrane import seeded_component
    membrane = np.zeros((20, 30), np.float32)
    membrane[[2, 17], 2:18] = 1
    membrane[2:18, [2, 17]] = 1
    membrane[7:10, 7:10] = 1
    valid = np.ones_like(membrane, bool)
    mask, report = seeded_component(membrane, [5, 5], valid)
    assert mask[8, 8] and mask.sum() == 14*14 and not mask[:, 18:].any()
    assert not report['touches_valid_roi_boundary']
    outside, report = seeded_component(membrane, [25, 5], valid)
    assert report['touches_valid_roi_boundary'] and outside[5, 25]
    mask, report = seeded_component(membrane, [2, 2], valid)
    assert not mask.any() and report['status'] == 'prompt_on_predicted_boundary'
    valid[:, :2] = False
    with pytest.raises(ValueError, match='outside'):
        seeded_component(membrane, [1, 1], valid)


def test_predictor_requires_image_and_explicit_valid_prompts():
    predictor = object.__new__(SAEM2Predictor)
    predictor.backbone = SimpleNamespace(is_image_set=False)
    with pytest.raises(RuntimeError, match='set_image'):
        predictor.predict(point_coords=[[1, 1]], point_labels=[1])
    predictor.backbone = SimpleNamespace(is_image_set=True, original_size=(20, 30))
    with pytest.raises(ValueError, match='explicitly'):
        predictor.predict()
    for points, labels in [([[1, 1]], None), ([[1, np.nan]], [1]), ([[30, 1]], [1]),
                           ([[-1, 1]], [1]), ([[1, 1]], [2]), ([], [])]:
        with pytest.raises(ValueError):
            predictor.predict(point_coords=points, point_labels=labels)
    with pytest.raises(ValueError):
        predictor.set_image(np.zeros((20, 30), np.uint8))
