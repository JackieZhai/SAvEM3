"""Prompted image and video models available in the Fish-X window browser."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import tempfile
import threading
import weakref

from probe_em.emneuron_models import EMNeuronImages, EMNeuronModel, IMAGE_PRESETS


SAM2_BACKENDS = ('sam2', 'microsam2')
DEFAULT_MODEL = 'microsam2-tiny'
DEFAULT_MODEL_DIR = Path.home() / '.cache' / 'probe-em' / 'models'


@dataclass(frozen=True)
class Preset:
    label: str
    backend: str
    filename: str
    config: str
    url: str
    sha256: str


def _micro(label, name, size, share, digest):
    return Preset('MicroSAM2 ' + label, 'microsam2', name + '.pt',
                  f'configs/sam2.1/sam2.1_hiera_{size}.yaml',
                  f'https://owncloud.gwdg.de/index.php/s/{share}/download', digest)


# The interactive checkpoints in micro_sam.v2.util.FINETUNED_URLS contain
# the image encoder, prompt decoder and video memory. No UniSAM2 decoder is used.
PRESETS = {
    'microsam2-tiny': _micro('Tiny', 'hvit_t_cells', 't', 'XZuc5IqxQ1AlWaN',
        'db5d41fdad7bf81572138beff4a83530b768b455ef577325094a7345d519d01b'),
    'microsam2-em-nuclei': _micro('EM nuclei (Small)', 'hvit_s_em_nuclei', 's', '0fxQ0upPSOWA0CB',
        '342da46b3b1ebf71f0ed275921256e948d38212efdce1670d655484902c7b30e'),
    'sam2-tiny': Preset('SAM2 Tiny', 'sam2', 'sam2_hiera_tiny.pt', 'sam2_hiera_t.yaml',
        'https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt',
        '65b50056e05bcb13694174f51bb6da89c894b57b75ccdf0ba6352c597c5d1125'),
}


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prediction_label(metadata):
    """Identify a saved prediction even if it predates the model selector."""
    if not isinstance(metadata, dict):
        return ''
    if metadata.get('backend') == 'saem2' and metadata.get('preset') in IMAGE_PRESETS:
        return IMAGE_PRESETS[metadata['preset']][0]
    digest = metadata.get('weights', {}).get('checkpoint', {}).get('sha256')
    for spec in PRESETS.values():
        if digest == spec.sha256:
            return spec.label
    return {'sam2': 'SAM2 (local)', 'microsam2': 'MicroSAM2'}.get(metadata.get('backend'), '')


def verified_checkpoint(preset, path, *, download):
    """Check user files in place. Publish a new cache entry only after verification."""
    path = Path(path)
    if path.exists() or not download:
        if file_digest(path) != preset.sha256:
            raise ValueError(f'Checkpoint checksum mismatch for {preset.label} at {path}')
        return preset.sha256

    import requests
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        with temporary.open('wb') as output:
            digest = hashlib.sha256()
            with requests.get(preset.url, stream=True, timeout=(10, 60)) as response:
                response.raise_for_status()
                for block in response.iter_content(1024 * 1024):
                    output.write(block)
                    digest.update(block)
        if digest.hexdigest() != preset.sha256:
            raise ValueError(f'Download checksum mismatch for {preset.label}')
        temporary.replace(path)
    return preset.sha256


def sam2_options(model=None, checkpoint=None, model_config=None, model_dir=None, **runtime):
    """Preserve the original SAM2 semantics of an explicit local checkpoint."""
    if model is None and (checkpoint or model_config):
        model = 'sam2'
    if model == 'sam2' and checkpoint:
        return dict(backend='sam2', checkpoint=checkpoint, model_config=model_config or 'sam2_hiera_t.yaml',
                    model_dir=model_dir, **runtime)
    key = {'microsam2': DEFAULT_MODEL, 'sam2': 'sam2-tiny'}.get(model, model or DEFAULT_MODEL)
    if key not in PRESETS:
        raise ValueError('Unknown prediction model')
    preset = PRESETS[key]
    if model_config and Path(model_config).name != Path(preset.config).name:
        raise ValueError(f'{preset.label} requires {preset.config}')
    return dict(backend=preset.backend, preset=key, checkpoint=checkpoint, model_config=preset.config,
                model_dir=model_dir, **runtime)


class WindowModels:
    """Share a lazy predictor across windows using the same weights."""

    def __init__(self, model=None, checkpoint=None, model_config=None, model_dir=None,
                 *, emneuron_dir=None, saem2_feature_cache=None, saem2_tracker='auto', **runtime):
        image_preset = model if model in IMAGE_PRESETS else None
        if image_preset:
            if emneuron_dir is None:
                raise ValueError(f'{image_preset} requires --emneuron-dir')
            if checkpoint or model_config:
                raise ValueError('Use --emneuron-dir alone for a local SAEM² model')
            # Keep the default video model for the nucleus overview.
            model = None
        runtime.setdefault('sam2_runtime', 'auto')
        runtime.setdefault('feature_cache_mb', None)
        self.options = sam2_options(model, checkpoint, model_config, model_dir, **runtime)
        self.initial = self.options.get('preset', 'sam2')
        self.labels = {key: preset.label for key, preset in PRESETS.items()}
        if self.initial == 'sam2':
            # A custom SAM2 checkpoint occupies the SAM2 slot in this session.
            self.labels.pop('sam2-tiny')
            self.labels['sam2'] = 'SAM2 (local)'
        # A collection has a separate validated encoder for each preset.
        # Preserve the single-directory interface for existing exports.
        if runtime.get('sam2_runtime') == 'onnx':
            if runtime.get('onnx_dir') is None:
                raise ValueError('ONNX requires --sam2-onnx-dir')
            root = Path(runtime['onnx_dir']).expanduser()
            available = {key: label for key, label in self.labels.items()
                         if (root/key/'manifest.json').is_file()}
            if not available or (root/'manifest.json').is_file():
                self.labels = {self.initial: self.labels[self.initial]}
            elif self.initial not in available:
                raise ValueError(f'No ONNX export for {self.initial} in {root}')
            else:
                self.labels = available
        self.models = weakref.WeakValueDictionary()
        self.lock = threading.RLock()
        # Hydra and the MPS shader cache are process-wide. Nucleus workers
        # have their own process, but foreground windows share this lock.
        self.inference_lock = threading.RLock()
        self.video_initial = self.initial
        self.video_labels = dict(self.labels)
        if saem2_tracker == 'auto':
            saem2_tracker = 'sam2-tiny' if 'sam2-tiny' in self.video_labels else self.video_initial
        if saem2_tracker != 'adjacent' and saem2_tracker not in self.video_labels:
            raise ValueError(f'No video model available for SAEM² box tracking with {saem2_tracker}')
        self.saem2_tracker = saem2_tracker
        if emneuron_dir is not None:
            self.images = EMNeuronImages(emneuron_dir, runtime.get('device', 'auto'), self.inference_lock,
                                         cache=saem2_feature_cache)
            self.labels.update(self.images.labels)
        if image_preset:
            if image_preset not in self.labels:
                raise ValueError(f'Missing decoder weights for {image_preset} in --emneuron-dir')
            self.initial = image_preset

    def get(self, key):
        from probe_em.prompt_models import PointModel
        if key not in self.labels:
            raise ValueError('Unknown prediction model')
        with self.lock:
            model = self.models.get(key)
            if model is None:
                if key in IMAGE_PRESETS:
                    tracker = None if self.saem2_tracker == 'adjacent' else self.get(self.saem2_tracker)
                    model = self.models[key] = EMNeuronModel(self.images, key, tracker)
                    return model
                options = self.options
                if key != self.video_initial:
                    options = dict(options, backend=PRESETS[key].backend, preset=key, checkpoint=None,
                                   model_config=PRESETS[key].config)
                model = self.models[key] = PointModel(**options)
                model.lock = self.inference_lock
            return model
