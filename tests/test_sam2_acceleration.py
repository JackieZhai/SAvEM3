"""Feature-cache isolation, provider selection and shared predictor concurrency."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np
import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'probe-em'))
from probe_em.sam2_acceleration import EncoderRuntime, FeatureStore, provider_settings


def test_lru_budget_and_caller_mutation_cannot_change_saved_features():
    store = FeatureStore(32/1024**2)
    features = [torch.arange(4, dtype=torch.float32)]
    store.put('a', features)
    store.put('b', features)
    copy = store.get('a', 'cpu')
    copy[0][:] = -1
    torch.testing.assert_close(store.get('a', 'cpu')[0], features[0])
    store.put('c', features)
    assert store.get('b', 'cpu') is None
    assert store.bytes == 32 and store.evictions == 1
    store.put('large', [torch.zeros(100)])
    assert store.bytes == 32 and 'large' not in store.entries


def test_cache_uses_pixels_and_never_reuses_temporal_outputs():
    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward_image(self, image):
            self.calls += 1
            features = [image+1, image+2, image+3]
            return {'backbone_fpn': features, 'vision_pos_enc': [torch.zeros_like(image)]*3,
                    'vision_features': features[-1]}

    runtime = EncoderRuntime('unused', 'unused', feature_cache_mb=1)
    first, second = Encoder().eval(), Encoder().eval()
    runtime.install(first); runtime.install(second)
    image = torch.zeros(1, 3, 2, 2)
    result = first.forward_image(image)
    result['backbone_fpn'][0][:] = 99
    cached = second.forward_image(image.clone())
    assert first.calls == 1 and second.calls == 0
    assert torch.all(cached['backbone_fpn'][0] == 1)
    image[:, :, 0, 0] = 7
    changed = second.forward_image(image)
    assert second.calls == 1 and torch.all(changed['backbone_fpn'][0][:, :, 0, 0] == 8)
    assert runtime.info()['feature_cache']['hits'] == 1


def test_missing_provider_fails_instead_of_silently_using_cpu():
    assert provider_settings('cpu', ['CPUExecutionProvider']) == [('CPUExecutionProvider', {})]
    assert provider_settings('directml', ['DmlExecutionProvider', 'CPUExecutionProvider'])[0][0] == 'DmlExecutionProvider'
    with pytest.raises(RuntimeError, match='unavailable'):
        provider_settings('cuda', ['CPUExecutionProvider'])
    with pytest.raises(ValueError):
        FeatureStore(float('nan'))


def test_cuda_provider_receives_the_chosen_torch_device_and_stream():
    from types import SimpleNamespace
    stream = SimpleNamespace(device=torch.device('cuda:1'), cuda_stream=12288)
    providers = provider_settings('cuda', ['CUDAExecutionProvider', 'CPUExecutionProvider'], cuda_stream=stream)
    assert providers[0] == ('CUDAExecutionProvider', {'device_id': '1', 'user_compute_stream': '12288'})
    assert providers[1] == ('CPUExecutionProvider', {})


def test_cuda_autocast_checks_native_precision_on_the_selected_device(monkeypatch):
    from contextlib import contextmanager
    from probe_em.device import autocast_dtype

    active = []

    @contextmanager
    def select(device):
        active.append(device)
        try:
            yield
        finally:
            active.pop()

    def supports(including_emulation=True):
        return including_emulation or active[-1] == 'cuda:1'

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device', select)
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', supports)
    assert autocast_dtype('cuda:1') == torch.bfloat16
    assert autocast_dtype('cuda:0') == torch.float16
    assert not active


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
def test_rotary_encoding_repeats_frequency_grids_and_preserves_input_dtype(dtype):
    from probe_em.mps_patch import _apply_rotary_enc_real
    q = torch.linspace(-1, 1, 96, dtype=dtype).reshape(2, 2, 3, 8)
    k = q.repeat(1, 1, 4, 1)
    angles = torch.arange(12, dtype=torch.float32).reshape(3, 4) * .14
    freqs = torch.polar(torch.ones_like(angles), angles)
    expected = torch.view_as_real(torch.view_as_complex(q.float().reshape(2, 2, 3, 4, 2)) * freqs)
    expected = expected.reshape(q.shape).to(dtype)
    a, b = _apply_rotary_enc_real(q, k, freqs, True)
    torch.testing.assert_close(a, expected)
    torch.testing.assert_close(b, expected.repeat(1, 1, 4, 1))
    _, empty = _apply_rotary_enc_real(q, k[:, :, :0], freqs)
    assert empty.shape == (2, 2, 0, 8) and empty.dtype == dtype


def test_automatic_precision_is_scoped_to_mps_memory():
    from probe_em.sam2_acceleration import memory_precision
    assert memory_precision('cpu', 'auto') == 'float32'
    assert memory_precision('mps', 'auto') == 'float16'
    assert memory_precision('mps', 'torch') == 'float32'
    assert memory_precision('mps', 'onnx') == 'float32'


def test_static_position_grids_are_per_model_and_per_resolution():
    from types import SimpleNamespace
    from probe_em.sam2_acceleration import _reuse_position_grids

    def make_model():
        position = SimpleNamespace(cache={(2, 2): torch.ones(8, 2, 2)}, forward=lambda image: 'fallback')
        encoder = SimpleNamespace(trunk=SimpleNamespace(_get_pos_embed=lambda shape: torch.ones(shape)),
                                  neck=SimpleNamespace(position_encoding=position))
        model = SimpleNamespace(image_encoder=encoder, sam_prompt_encoder=SimpleNamespace(get_dense_pe=object))
        _reuse_position_grids(model)
        return model

    first, second = make_model(), make_model()
    grid = first.image_encoder.trunk._get_pos_embed
    assert grid((2, 3)) is grid((2, 3))
    assert grid((2, 3)) is not second.image_encoder.trunk._get_pos_embed((2, 3))
    assert grid((4, 5)).shape == (4, 5)
    assert first.sam_prompt_encoder.get_dense_pe() is first.sam_prompt_encoder.get_dense_pe()
    position = first.image_encoder.neck.position_encoding
    out = position.forward(torch.zeros(1, 1, 2, 2))
    assert out.data_ptr() == position.cache[(2, 2)].data_ptr()
    assert position.forward(torch.zeros(2, 1, 2, 2)) == 'fallback'
    assert position.forward(torch.zeros(1, 1, 3, 3)) == 'fallback'


def test_onnx_io_binding_writes_to_torch_buffers_on_cpu():
    onnx = pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    from probe_em.sam2_acceleration import FEATURE_NAMES, _bound_features
    shape = [1, 3, 4, 4]
    helper = onnx.helper
    nodes = [helper.make_node('Identity', ['image'], [name]) for name in FEATURE_NAMES]
    image = helper.make_tensor_value_info('image', onnx.TensorProto.FLOAT, shape)
    outputs = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name in FEATURE_NAMES]
    graph = helper.make_graph(nodes, 'features', [image], outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)], ir_version=9)
    session = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
    data = torch.arange(48, dtype=torch.float32).reshape(shape).transpose(2, 3)
    features = _bound_features(session, data, [shape]*3)
    assert len({feature.data_ptr() for feature in features}) == 3
    for feature in features:
        torch.testing.assert_close(feature, data)


def test_encoder_rejects_mismatched_checkpoint_and_corrupt_artifacts(tmp_path, monkeypatch):
    from probe_em import device
    from probe_em.prompt_models import file_digest
    from probe_em.sam2_acceleration import SCHEMA
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace())
    monkeypatch.setattr(device, 'sam2_config_name', lambda name: name)
    checkpoint = tmp_path/'weights.pt'
    checkpoint.write_bytes(b'decoder weights')
    encoder = tmp_path/'encoder.onnx'
    encoder.write_bytes(b'encoder fixture')
    positions = tmp_path/'positions.npz'
    positions.write_bytes(b'position fixture')
    manifest = dict(schema=SCHEMA, status='validated', model_config='tiny', checkpoint_sha256='incorrect',
                    files={path.name: file_digest(path) for path in [encoder, positions]})
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    runtime = EncoderRuntime(checkpoint, 'tiny', runtime='onnx', onnx_dir=tmp_path)
    with pytest.raises(ValueError, match='checkpoint differs'):
        runtime._load_onnx()
    manifest['checkpoint_sha256'] = file_digest(checkpoint)
    (tmp_path/'manifest.json').write_text(json.dumps(dict(manifest, precision='int8')))
    with pytest.raises(ValueError, match='requires --onnx-provider cpu'):
        EncoderRuntime(checkpoint, 'tiny', runtime='onnx', onnx_dir=tmp_path, provider='cuda')._load_onnx()
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    encoder.write_bytes(b'changed after validation')
    with pytest.raises(ValueError, match='checksum mismatch'):
        runtime._load_onnx()
    assert runtime.session is None


@pytest.mark.parametrize('refined', [False, True])
def test_shared_model_keeps_each_window_image_and_points_together(tmp_path, monkeypatch, refined):
    from probe_em.prompt_models import PointModel
    path = tmp_path/'checkpoint.pt'
    path.write_bytes(b'local predictor fixture')
    model = PointModel('sam2', path, model_config='sam2_hiera_t.yaml', device='cpu')

    class Predictor:
        def set_image(self, image):
            self.value = bool(image[0, 0, 0])

        def predict(self, **_):
            time.sleep(.002)
            mask = np.full((1,3,4), self.value, bool)
            mask[0,1,1] = True
            return mask, np.array([.8]), np.full((1,256,256),self.value,np.float32)

    monkeypatch.setattr(model, '_load', lambda: setattr(model, 'predictor', Predictor()))

    def run(index):
        value = bool(index % 2)
        arguments = (np.full((3,4,3),value,np.uint8),np.array([[1,1]]),np.array([1]))
        mask = model.predict_refined(*arguments)['mask'] if refined else model.predict(*arguments)[0]
        return bool(mask[0,0] == value and mask[1,1])

    with ThreadPoolExecutor(max_workers=4) as executor:
        assert all(executor.map(run, range(24)))
