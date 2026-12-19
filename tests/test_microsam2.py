"""Prediction presets, verified local weights and rectangular MicroSAM2 geometry."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
import hashlib
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'probe-em'))
from probe_em.model_catalog import (DEFAULT_MODEL, PRESETS, WindowModels, prediction_label,
                                    sam2_options, verified_checkpoint)


def test_default_and_explicit_checkpoints_remain_distinct(tmp_path):
    options = sam2_options()
    assert options == sam2_options('microsam2') == sam2_options('microsam2-tiny')
    assert options['backend'] == 'microsam2'
    assert options['model_config'] == 'configs/sam2.1/sam2.1_hiera_t.yaml'
    assert PRESETS[DEFAULT_MODEL].filename == 'hvit_t_cells.pt'
    assert PRESETS['microsam2-em-nuclei'].filename == 'hvit_s_em_nuclei.pt'
    assert sam2_options('microsam2-em-nuclei')['model_config'].endswith('hiera_s.yaml')
    with pytest.raises(ValueError, match='requires'):
        sam2_options(DEFAULT_MODEL, model_config='sam2_hiera_t.yaml')
    local = sam2_options(checkpoint=tmp_path/'local.pt')
    assert local['backend'] == 'sam2' and local['model_config'] == 'sam2_hiera_t.yaml'
    assert 'preset' not in local
    assert sam2_options('sam2')['preset'] == 'sam2-tiny'
    assert prediction_label({'weights': {'checkpoint': {'sha256': PRESETS['sam2-tiny'].sha256}}}) == 'SAM2 Tiny'


def test_sam2_resource_layout_matches_the_active_package(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    from probe_em.device import sam2_config_name
    package, legacy = tmp_path/'sam2', tmp_path/'sam2_configs'
    legacy.mkdir()
    (legacy/'sam2_hiera_t.yaml').touch()
    monkeypatch.setitem(sys.modules, 'sam2', SimpleNamespace(__file__=str(package/'__init__.py')))
    old = SimpleNamespace(origin=str(legacy/'__init__.py'))
    monkeypatch.setitem(sys.modules, 'sam2_configs', SimpleNamespace(__spec__=old))
    assert sam2_config_name('sam2_hiera_t.yaml') == 'sam2_hiera_t.yaml'
    for version in ('sam2', 'sam2.1'):
        filename = f'{version}_hiera_t.yaml'
        folder = package/'configs'/version
        folder.mkdir(parents=True)
        (folder/filename).touch()
        assert sam2_config_name(filename) == f'configs/{version}/{filename}'


def test_menu_is_lazy_and_single_export_is_bound_to_one_checkpoint(tmp_path):
    pytest.importorskip('torch')
    models = WindowModels(model_dir=tmp_path, device='cpu')
    assert list(models.labels.values()) == ['MicroSAM2 Tiny', 'MicroSAM2 EM nuclei (Small)', 'SAM2 Tiny']
    assert models.initial == DEFAULT_MODEL and models.labels[models.initial] == 'MicroSAM2 Tiny'
    tiny = models.get(DEFAULT_MODEL)
    assert models.get(DEFAULT_MODEL) is tiny
    assert tiny.model_type == 'hvit_t_cells' and tiny.sam2_cache is None
    small = models.get('microsam2-em-nuclei')
    assert small is not tiny and small.lock is tiny.lock
    assert small.model_type == 'hvit_s_em_nuclei'
    assert not list(tmp_path.iterdir())
    single = WindowModels(sam2_runtime='onnx', onnx_dir=tmp_path)
    assert list(single.labels) == [DEFAULT_MODEL]
    with pytest.raises(ValueError, match='No ONNX export'):
        single.get(DEFAULT_MODEL)
    for key in ('sam2-tiny', '../../other.pt'):
        with pytest.raises(ValueError, match='Unknown prediction model'):
            single.get(key)


def test_onnx_collection_resolves_each_encoder_separately(tmp_path):
    pytest.importorskip('torch')
    for key in PRESETS:
        (tmp_path/key).mkdir()
        (tmp_path/key/'manifest.json').write_text('{}')
    models = WindowModels(sam2_runtime='onnx', onnx_dir=tmp_path, device='cpu')
    assert list(models.labels) == list(PRESETS)
    for key in models.labels:
        model = models.get(key)
        assert model.preset == key and model.runtime_options['onnx_dir'] == tmp_path/key
        assert model.model_config == PRESETS[key].config
        assert 'float32' in model.runtime_label
    (tmp_path/'sam2-tiny'/'manifest.json').write_text('{"precision": "int8"}')
    quantized = WindowModels(sam2_runtime='onnx', onnx_dir=tmp_path, device='cpu')
    assert 'int8' in quantized.get('sam2-tiny').runtime_label
    gpu = WindowModels(sam2_runtime='onnx', onnx_dir=tmp_path, onnx_provider='cuda', device='cuda')
    with pytest.raises(ValueError, match='requires --onnx-provider cpu'):
        gpu.get('sam2-tiny')
    (tmp_path/DEFAULT_MODEL/'manifest.json').unlink()
    with pytest.raises(ValueError, match='No ONNX export'):
        WindowModels(sam2_runtime='onnx', onnx_dir=tmp_path)
    partial = WindowModels('sam2-tiny', sam2_runtime='onnx', onnx_dir=tmp_path)
    assert DEFAULT_MODEL not in partial.labels


def test_auto_cache_budget_for_process_windows_and_nucleus_workers(monkeypatch, tmp_path):
    pytest.importorskip('torch')
    from probe_em.prompt_models import PointModel
    monkeypatch.setattr(PointModel, 'prepare_weights', lambda self: None)
    models = WindowModels(model_dir=tmp_path, device='cpu')
    for key in PRESETS:
        model = models.get(key)
        assert model.runtime_options['feature_cache_mb'] == 512
        options = model.worker_options(2)
        assert options['sam2_runtime'] == 'auto'
        assert options['feature_cache_mb'] == (256 if key == 'sam2-tiny' else 0)
    local = tmp_path/'weights.pt'
    local.touch()
    custom = WindowModels(checkpoint=local, device='cpu')
    assert len(custom.labels) == 3 and custom.get(custom.initial).paths['checkpoint'] == str(local.resolve())
    assert WindowModels(device='cuda:1').get(DEFAULT_MODEL).worker_options(2)['feature_cache_mb'] == 0


def test_only_verified_weights_are_published_and_local_files_are_never_replaced(tmp_path, monkeypatch):
    requests = pytest.importorskip('requests')
    spec = PRESETS[DEFAULT_MODEL]
    path = tmp_path/spec.filename
    response = SimpleNamespace(raise_for_status=lambda: None, iter_content=lambda _: [b'corrupt'])
    monkeypatch.setattr(requests, 'get', lambda *args, **kwargs: nullcontext(response))
    with pytest.raises(ValueError, match='checksum mismatch'):
        verified_checkpoint(spec, path, download=True)
    assert not list(tmp_path.iterdir())
    path.write_bytes(b'existing')
    with pytest.raises(ValueError, match='checksum mismatch'):
        verified_checkpoint(spec, path, download=True)
    assert path.read_bytes() == b'existing'
    with pytest.raises(FileNotFoundError):
        verified_checkpoint(spec, tmp_path/'missing.pt', download=False)


def test_nucleus_workers_share_one_download_and_keep_the_model_identity(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    requests = pytest.importorskip('requests')
    from probe_em.prompt_models import PointModel
    key = 'microsam2-em-nuclei'
    spec = replace(PRESETS[key], sha256=hashlib.sha256(b'weights').hexdigest())
    monkeypatch.setitem(PRESETS, key, spec)
    monkeypatch.setattr('probe_em.device.sam2_config_name', lambda name: name)
    downloads = []

    def download(url, **kwargs):
        downloads.append(url)
        return nullcontext(SimpleNamespace(raise_for_status=lambda: None, iter_content=lambda _: [b'we', b'ights']))

    monkeypatch.setattr(requests, 'get', download)
    model = WindowModels(model_dir=tmp_path, device='cpu', feature_cache_mb=128).get(key)
    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(model.worker_options, (2, 2))
    assert downloads == [spec.url] and first == second
    assert first['feature_cache_mb'] == 64 and first['backend'] == 'microsam2'
    assert first['preset'] == key and first['model_config'] == spec.config
    child = PointModel(**first)
    child.prepare_weights()
    assert child.metadata['weights'] == model.metadata['weights']
    assert prediction_label(child.metadata) == spec.label
    assert downloads == [spec.url]


@pytest.mark.parametrize('height, width', [(4, 8), (8, 4)])
def test_microsam2_keeps_aspect_ratio_and_removes_padding(height, width):
    torch = pytest.importorskip('torch')
    from probe_em.microsam2 import ImageTransforms, video_state
    transform = ImageTransforms(8)
    image = np.arange(height*width, dtype=np.uint8).reshape(height, width)
    rgb = np.repeat(image[..., None], 3, axis=2)
    result = transform(rgb)
    assert result.shape == (3, 8, 8) and torch.isfinite(result).all()
    points = torch.tensor([[width/2, height/2]])
    torch.testing.assert_close(transform.transform_coords(points, True, image.shape), points)
    scores = torch.zeros(1, 1, 8, 8)
    scores[..., :height, :width] = 1
    assert transform.postprocess_masks(scores, image.shape).shape == (1, 1, height, width)
    assert transform.postprocess_masks(scores, image.shape).min() == 1
    # The same intensity in two different sections must encode identically.
    state, shape = video_state(SimpleNamespace(image_size=8, device='cpu'),
                               np.stack((image, image+1)), True, threading.Event())
    assert shape == (height, width) and state['video_height'] == state['video_width'] == 8
    first, second = state['images'][0], state['images'][1]
    torch.testing.assert_close(first[:, 1, 2], second[:, 1, 1])
    assert first.shape == second.shape == (3, 8, 8)


def test_image_percentiles_use_float32_at_quantization_boundaries():
    torch = pytest.importorskip('torch')
    from probe_em.microsam2 import ImageTransforms
    image = np.full((8, 8, 3), 128, np.uint8)
    image[0], image[-1] = 5, 251
    normalized = ImageTransforms(8)(image)
    midpoint = (128 / 255 - .485) / .229
    torch.testing.assert_close(normalized[0, 3, 3], torch.tensor(midpoint))


def test_lossless_propagation_crops_square_video_predictions_to_the_native_grid(tmp_path):
    torch = pytest.importorskip('torch')
    from probe_em.prompt_models import PointModel
    from probe_em.propagation import PropagationGrid
    raw = np.arange(8 * 4 * 3, dtype=np.uint8).reshape(8, 4, 3)
    cancel = threading.Event()
    frames = tmp_path/'frames'
    files = PropagationGrid(raw, [0, 0, 0], 0, 2).encode(frames, cancel, lossless=True)
    assert all(row['file'].endswith('.png') for row in files)
    anchor = raw[:, :, 1].T > 40

    class Video:
        image_size = 8
        device = 'cpu'

        def add_new_points_or_box(self, *args, **kwargs):
            pytest.fail('A corrected section must use its binary mask for conditioning')

        def add_new_mask(self, state, frame_idx, obj_id, mask):
            assert (frame_idx, obj_id) == (1, 1)
            np.testing.assert_array_equal(state['images'].volume[..., 0], raw.transpose(2, 1, 0))
            np.testing.assert_array_equal(mask[:4], anchor)
            assert mask.shape == (8, 8) and not mask[4:].any()

        def propagate_in_video(self, state, start_frame_idx, max_frame_num_to_track, reverse):
            for index in (1, 0 if reverse else 2):
                yield index, [1], torch.ones((1, 1, 8, 8))

        def reset_state(self, state):
            state.clear()

    model = PointModel('microsam2', model_dir=tmp_path, device='cpu')
    model.sam2_cache = SimpleNamespace(video=Video, acceleration=SimpleNamespace(info=dict))
    predictions = dict(model.propagate(frames, {}, mask_inputs={1: anchor}, cancel=cancel))
    assert list(predictions) == [1, 2, 0]
    np.testing.assert_array_equal(predictions[1], anchor)
    assert all(mask.shape == anchor.shape for mask in predictions.values())
