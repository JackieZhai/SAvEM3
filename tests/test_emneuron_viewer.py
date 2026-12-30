"""Opt-in local SAEM² section prediction through the Fish-X model selector."""
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'probe-em'))
from probe_em.emneuron_models import IMAGE_PRESETS
from repro.emneuron import weights
from repro.emneuron.weights import Checkpoints, ENCODER, MODELS, PRESETS as SECTION_PRESETS
from probe_em.model_catalog import DEFAULT_MODEL, PRESETS, WindowModels, prediction_label
from probe_em.window_browser import WindowCollection


DECODERS = {key: MODELS[key] for key in SECTION_PRESETS.values()}


def install(root, *names):
    for record in [ENCODER, *(DECODERS[name] for name in names)]:
        path = root / record.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'fake checkpoint')
    return root


def test_local_models_require_opt_in_and_matching_weights(tmp_path):
    with pytest.raises(ValueError, match='emneuron-dir'):
        WindowModels('saem2-profile')
    with pytest.raises(ValueError, match='emneuron-dir'):
        WindowModels('saem2-profile', checkpoint='other.pt', emneuron_dir=tmp_path)
    with pytest.raises(ValueError, match='emneuron-dir'):
        WindowModels(emneuron_dir=tmp_path)
    install(tmp_path, 'C1')
    with pytest.raises(ValueError, match='No supported'):
        WindowModels(emneuron_dir=tmp_path)


def test_partial_install_is_lazy_and_corrupt_files_never_load(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    from saem2 import predictor

    root = install(tmp_path / 'emneuron_runs', 'P2')
    with pytest.raises(ValueError, match='Missing decoder'):
        WindowModels('saem2-signed', emneuron_dir=root)
    models = WindowModels(emneuron_dir=tmp_path, device='cpu')
    assert list(models.labels) == [*PRESETS, 'saem2-profile']
    assert models.initial == models.video_initial == DEFAULT_MODEL
    assert models.images.predictor is None and not models.images.heads
    monkeypatch.setattr(predictor, 'SAEM2Predictor', lambda *args: pytest.fail('Loaded unchecked weights'))
    p2 = models.get('saem2-profile')
    raw = np.zeros((11, 17, 3), np.uint8)
    with pytest.raises(ValueError, match='positive point'):
        p2.predict_section(raw, [[2, 5]], [0])
    with pytest.raises(ValueError, match='checksum mismatch.*P2'):
        p2.predict_section(raw, [[2, 5]], [1])
    monkeypatch.setattr(weights, 'digest', lambda _: DECODERS['P2'].sha256)
    with pytest.raises(ValueError, match='checksum mismatch.*sam_hq'):
        p2.predict_section(raw, [[2, 5]], [1])
    assert not models.images.heads and models.images.predictor is None


def test_onnx_exports_only_restrict_video_choices(tmp_path):
    pytest.importorskip('torch')
    root = install(tmp_path / 'local', 'ZF2_contrast', 'C1')
    (tmp_path / 'manifest.json').write_text('{}')
    models = WindowModels(emneuron_dir=root, sam2_runtime='onnx', onnx_dir=tmp_path, device='cpu')
    assert list(models.video_labels) == [DEFAULT_MODEL]
    assert set(models.labels) == {DEFAULT_MODEL, 'saem2-signed', 'saem2-specialist'}
    assert 'ONNX' in models.get(DEFAULT_MODEL).runtime_label
    assert 'float32' in models.get('saem2-signed').runtime_label
    assert 'ONNX' not in models.get('saem2-signed').runtime_label


def test_section_and_nucleus_models_stay_distinct(tmp_path):
    pytest.importorskip('torch')
    models = WindowModels('saem2-signed', emneuron_dir=install(tmp_path, *DECODERS), device='cpu')
    assert models.initial == 'saem2-signed'
    assert models.video_initial == DEFAULT_MODEL
    assert models.get(DEFAULT_MODEL).preset == DEFAULT_MODEL
    assert set(models.labels) == set(PRESETS) | set(IMAGE_PRESETS)
    assert models.get('saem2-signed').images is models.get('saem2-profile').images

    def build(i, _):
        session = SimpleNamespace(lock=threading.RLock(), future=None, close=lambda: None,
                                  model=models.get(models.initial if i else models.video_initial))
        if not i:
            session.object_label = 'nucleus'
        session.set_model = lambda model: setattr(session, 'model', model)
        return SimpleNamespace(probe_em_interactive=session, get_viewer_url=lambda: 'http://localhost/viewer')

    windows = WindowCollection([{'name': 'nuclei'}, {'name': 'process'}], build, models=models)
    try:
        for i in range(2):
            windows.request(i)
            windows.futures[i].result(timeout=5)
        assert list(windows.status(0)['review']['models']) == list(PRESETS)
        assert windows.status(1)['review']['image_only']
        with pytest.raises(ValueError, match='Nucleus tracing'):
            windows.review_action(0, 'model-saem2-signed')
        assert windows.status(0)['review']['model'] == DEFAULT_MODEL
        assert windows.review_action(1, 'model-saem2-profile')['review']['model'] == 'saem2-profile'
        video = windows.review_action(1, 'model-sam2-tiny')['review']
        assert video['model'] == 'sam2-tiny' and not video.get('image_only')
        assert windows.status(0)['review']['model'] == DEFAULT_MODEL
    finally:
        windows.close()


def test_shared_backbone_and_saved_decoder_identity(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    from repro.savem3 import export_teacher
    from saem2 import predictor

    models = WindowModels(emneuron_dir=install(tmp_path, *DECODERS), device='cpu')
    log = []
    paths = {v.path: k for k, v in DECODERS.items()}
    monkeypatch.setattr(Checkpoints, 'checked', lambda self, key: self.records[key].path)

    class Fake:
        def __init__(self, encoder, decoder, kind, device):
            assert (encoder, kind, device) == (ENCODER.path, 'vit_h', 'cpu')
            self.decoder = self.refiner = paths[decoder]
            log.append('encoder')

        def set_image(self, image):
            self.size = image.shape[:2]
            log.append('encode')
            if image[0, 0, 0] == 2:
                raise RuntimeError('failed embedding')

        def predict(self, point_coords, point_labels):
            assert self.decoder == self.refiner
            log.append(self.decoder)
            return {'mask': np.zeros(self.size, bool)}

    monkeypatch.setattr(predictor, 'SAEM2Predictor', Fake)
    monkeypatch.setattr(export_teacher, 'load_decoder', lambda path, *a, **k: (paths[path], paths[path]))
    image = np.zeros((12, 14, 3), np.uint8)
    signed = models.get('saem2-signed')
    profile = models.get('saem2-profile')
    _, first = signed.predict_section(image, [[3, 5]], [1])
    _, second = signed.predict_section(image, [[3, 5], [7, 4]], [1, 0])
    _, last = profile.predict_section(image, [[2, 8]], [1])
    assert log == ['encoder', 'encode', 'ZF2_contrast', 'C1', 'P2']
    assert first['active_decoder'] == 'ZF2_contrast'
    assert second['active_decoder'] == 'C1' and last['active_decoder'] == 'P2'
    assert second['weights']['decoder_checkpoint']['sha256'] == DECODERS['C1'].sha256
    assert prediction_label(first) == signed.label and prediction_label(last) == profile.label
    with pytest.raises(RuntimeError, match='failed embedding'):
        profile.predict_section(image + 2, [[2, 8]], [1])
    signed.predict_section(image, [[3, 5]], [1])
    assert log[-3:] == ['encode', 'encode', 'ZF2_contrast']


@pytest.mark.skipif(not os.environ.get('PROBE_EM_EMNEURON_DIR'), reason='No extracted EMNeuron bundle')
def test_real_fishx_section_matches_all_packaged_decoders():
    folder = Path(os.environ['PROBE_EM_EMNEURON_DIR'])
    models = WindowModels(emneuron_dir=folder, device=os.environ.get('SAVEM3_TEST_DEVICE', 'cpu'))
    assert set(IMAGE_PRESETS).issubset(models.labels)
    from repro.emneuron.example import example
    # The decoder reference masks use a fixed plane independent of the demo prompt.
    image = np.repeat(example(section_z=212)[0][..., None], 3, axis=2)
    reference = Path(os.environ.get('PROBE_EM_EMNEURON_REFERENCE', folder))
    # Mask areas for neuron 30003 on native section 212.
    areas = {'recommended': (781, 6013, 4845, 6671), 'profile': (4786, 7764, 7865, 9100),
             'specialist': (2081, 4791, 5251, 6847), 'signed': (2081, 6573, 6013, 6847)}
    points = [[322, 222], [324, 163], [258, 310], [279, 211], [346, 183], [283, 329]]
    box = [214, 121, 349, 370]
    labels = [1, 1, 1, 0, 0, 0]
    for key in IMAGE_PRESETS:
        model = models.get(key)
        preset = key.removeprefix('saem2-')
        path = reference / 'metadata' / preset / 'neuron_30003_z212.npz'
        prompts = [('point', 1, 0), ('positives', 3, 1), ('corrected', 6, 2), ('box', 0, 3), ('point', 1, 0)]
        for name, count, index in prompts:
            mask, meta = model.predict_section(image, points[:count], labels[:count], box if name == 'box' else None)
            assert mask.sum() == pytest.approx(areas[preset][index], rel=.01), (key, name)
            if path.exists() or 'PROBE_EM_EMNEURON_REFERENCE' in os.environ:
                with np.load(path, allow_pickle=False) as ref:
                    iou = (mask & ref[name]).sum() / (mask | ref[name]).sum()
                    assert iou > .99, (key, name, iou)
            if key == 'saem2-signed':
                assert meta['active_decoder'] == ('ZF2_contrast' if count < 2 else 'C1')
    assert set(models.images.heads) == set(DECODERS)
