"""Local SAEM² predictors for point, box and cross-section requests."""
import hashlib
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np

# The second decoder, when present, receives every point from the second click on.
IMAGE_PRESETS = {
    'saem2-profile': ('SAEM² P2 · zebrafish', ('P2',)),
    'saem2-signed': ('SAEM² ZF2 + C1 · corrections', ('ZF2_contrast', 'C1')),
    'saem2-specialist': ('SAEM² ZF2 · zebrafish', ('ZF2_contrast',)),
    'saem2-recommended': ('SAEM² J4 · general', ('J4_refined',)),
}


class EMNeuronImages:
    """One lazy ViT-H, one native image embedding and the heads used in this session."""

    def __init__(self, path, device, lock, cache=None):
        from repro.emneuron.weights import Checkpoints

        self.files = Checkpoints(path)
        self.root = self.files.root
        if not self.files.path('encoder').is_file():
            raise ValueError(f"--emneuron-dir needs the HQ-SAM ViT-H encoder at {self.files.path('encoder')}")
        self.labels = {key: label for key, (label, heads) in IMAGE_PRESETS.items()
                       if all(self.files.path(name).is_file() for name in heads)}
        if not self.labels:
            raise ValueError('No supported SAEM² decoders found in --emneuron-dir')
        from probe_em.device import resolve_device
        self.device = resolve_device(device)
        self.lock = lock
        self.predictor = None
        self.heads = {}
        self.image_key = None
        self.cache = Path(cache).expanduser().resolve() if cache is not None else None

    def _select(self, name):
        from repro.savem3.export_teacher import load_decoder
        from saem2.predictor import SAEM2Predictor

        if name not in self.heads:
            decoder = self.files.checked(name)
            if self.predictor is None:
                model = SAEM2Predictor(self.files.checked('encoder'), decoder, 'vit_h', self.device)
                self.heads[name] = (model.decoder, model.refiner)
                self.predictor = model
            else:
                self.heads[name] = load_decoder(decoder, 'vit_h', self.device, with_refiner=True)
        self.predictor.decoder, self.predictor.refiner = self.heads[name]

    def _set_image(self, image, digest):
        """Cache the two frozen ViT-H tensors used by all four decoders."""
        import torch

        model = self.predictor
        if self.cache is None:
            model.set_image(image)
            return
        directory = self.cache / ('vit-h-v1-' + self.files.records['encoder'].sha256[:16])
        path = directory / (digest + '.npz')
        encoder = model.backbone
        if path.is_file():
            try:
                with np.load(path, allow_pickle=False) as data:
                    features, early = data['features'], data['early']
                if (features.shape == (1, 256, 64, 64) and early.shape == (1, 64, 64, 1280)
                        and features.dtype == early.dtype == np.float32
                        and np.isfinite(features).all() and np.isfinite(early).all()):
                    encoder.reset_image()
                    encoder.original_size = image.shape[:2]
                    encoder.input_size = encoder.transform.get_preprocess_shape(*image.shape[:2], 1024)
                    encoder.features = torch.from_numpy(features).to(encoder.device)
                    encoder.interm_features = [torch.from_numpy(early).to(encoder.device)]
                    encoder.is_image_set = True
                    model.gray = torch.as_tensor(image.mean(axis=-1, dtype=np.float32), device=encoder.device)
                    return
            except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile):
                pass
        model.set_image(image)
        # A full cache disk should not discard a successful prediction.
        try:
            directory.mkdir(exist_ok=True, parents=True)
            if shutil.disk_usage(directory).free < 1024**3:
                return
            with tempfile.TemporaryDirectory(dir=directory) as work:
                temp = Path(work) / path.name
                np.savez(temp, features=encoder.features.cpu().numpy(), early=encoder.interm_features[0].cpu().numpy())
                temp.replace(path)
        except OSError:
            pass

    def predict(self, name, image, points, labels, box=None, *, mask_logits=None):
        import torch

        # Use the same FP32 path as the released image predictors. Each call supplies
        # the complete set of prompts. Only the image embedding is reused.
        key = hashlib.sha256(str(image.shape).encode()+image.tobytes()).hexdigest()
        with self.lock, torch.inference_mode():
            self._select(name)
            if key != self.image_key:
                self.image_key = None
                self._set_image(image, key)
                self.image_key = key
            prompts = dict(point_coords=points if len(labels) else None, point_labels=labels if len(labels) else None)
            if box is not None:
                prompts['box'] = box
            if mask_logits is not None:
                prompts['mask_logits'] = mask_logits
            return self.predictor.predict(**prompts)['mask']


class EMNeuronModel:
    """Pin the selected preset per window and the active decoder per saved result."""

    backend = 'saem2'
    supports_box_tracking = True
    supports_dense_prompts = True

    def __init__(self, images, preset, tracker=None):
        self.images, self.preset = images, preset
        self.tracker = tracker
        self.label, self.heads = IMAGE_PRESETS[preset]
        self.device = images.device
        source = tracker.label if tracker else 'adjacent sections'
        self.runtime_label = f'PyTorch {self.device.upper()} · float32 · boxes from {source}'

    def predict_section(self, image, points, labels, box=None, *, mask_logits=None):
        if box is None and not any(label == 1 for label in labels):
            raise ValueError('Supply a positive point or a box on this section')
        name = self.heads[0] if len(labels) < 2 else self.heads[-1]
        extra = {} if mask_logits is None else {'mask_logits': mask_logits}
        mask = self.images.predict(name, image, points, labels, box, **extra)
        # Another window can use a different head immediately after inference.
        # Return the metadata with this result, never as shared mutable state.
        files = self.images.files
        weights = {kind: {'path': str(files.path(key)), 'sha256': files.records[key].sha256}
                   for kind, key in [('checkpoint', 'encoder'), ('decoder_checkpoint', name)]}
        return mask, dict(backend=self.backend, preset=self.preset, device=self.device, model_type='vit_h',
                          active_decoder=name, weights=weights, multimask_output=False,
                          inference_space='original_native_xy')
