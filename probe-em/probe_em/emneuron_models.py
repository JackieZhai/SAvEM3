"""Local SAEM² section predictors for the Fish-X process windows."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Weight:
    path: str
    sha256: str


# Paths are relative to emneuron_runs in either the study or the extracted bundle.
ENCODER = Weight('weights/sam_hq_vit_h.pth',
                 'a7ac14a085326d9fa6199c8c698c4f0e7280afdbb974d2c4660ec60877b45e35')
DECODERS = {
    'P2': Weight('saem2_tune/specialist/profiles/full/P2/best.pth',
                 'e6806dda950469c369e30bbae557e9f388767617bf599360dd535e89b3a6dec5'),
    'ZF2_contrast': Weight('saem2_tune/specialist/full/ZF2_contrast/best.pth',
                           '817fcdee1415574768a22e8423027131835543a4d7899b9e38897287afd98445'),
    'C1': Weight('saem2_tune/specialist/signed/full/C1/best.pth',
                 '88c2326010f1defa22e29a1010e3583e33521f3ad996110f18f5af07c20ad0f9'),
    'J4_refined': Weight('saem2_tune/trials/J4_refined/best.pth',
                         '78481f2a79b467850bae9c6410ec5600905b80a736e87aecdd7e5cbb340dde11'),
}
# The second decoder, when present, receives every point from the second click on.
IMAGE_PRESETS = {
    'saem2-profile': ('SAEM² P2 · zebrafish', ('P2',)),
    'saem2-signed': ('SAEM² ZF2 + C1 · corrections', ('ZF2_contrast', 'C1')),
    'saem2-specialist': ('SAEM² ZF2 · zebrafish', ('ZF2_contrast',)),
    'saem2-recommended': ('SAEM² J4 · general', ('J4_refined',)),
}


class EMNeuronImages:
    """One lazy ViT-H, one native image embedding and the heads used in this session."""

    def __init__(self, path, device, lock):
        self.root = Path(path).expanduser().resolve()
        if (self.root / 'emneuron_runs').is_dir():
            self.root /= 'emneuron_runs'
        if not (self.root / ENCODER.path).is_file():
            raise ValueError(f'--emneuron-dir needs the extracted bundle or emneuron_runs with {ENCODER.path}')
        self.labels = {key: label for key, (label, heads) in IMAGE_PRESETS.items()
                       if all((self.root / DECODERS[name].path).is_file() for name in heads)}
        if not self.labels:
            raise ValueError('No supported SAEM² decoders found in --emneuron-dir')
        from probe_em.device import resolve_device
        self.device = resolve_device(device)
        self.lock = lock
        self.predictor = None
        self.heads = {}
        self.image_key = None

    def _checked(self, entry):
        from probe_em.model_catalog import file_digest
        path = self.root / entry.path
        if file_digest(path) != entry.sha256:
            raise ValueError(f'Checkpoint checksum mismatch for {entry.path}')
        return path

    def _select(self, name):
        from repro.savem3.export_teacher import load_decoder
        from saem2.predictor import SAEM2Predictor

        if name not in self.heads:
            decoder = self._checked(DECODERS[name])
            if self.predictor is None:
                model = SAEM2Predictor(self._checked(ENCODER), decoder, 'vit_h', self.device)
                self.heads[name] = (model.decoder, model.refiner)
                self.predictor = model
            else:
                self.heads[name] = load_decoder(decoder, 'vit_h', self.device, with_refiner=True)
        self.predictor.decoder, self.predictor.refiner = self.heads[name]

    def predict(self, name, image, points, labels):
        import hashlib
        import torch

        # Use the same FP32 path as the released image predictors. Each call supplies
        # the complete set of prompts. Only the image embedding is reused.
        key = (image.shape, hashlib.sha256(image.tobytes()).digest())
        with self.lock, torch.inference_mode():
            self._select(name)
            if key != self.image_key:
                self.image_key = None
                self.predictor.set_image(image)
                self.image_key = key
            return self.predictor.predict(point_coords=points, point_labels=labels)['mask']


class EMNeuronModel:
    """Pin the selected preset per window and the active decoder per saved result."""

    backend = 'saem2'

    def __init__(self, images, preset):
        self.images, self.preset = images, preset
        self.label, self.heads = IMAGE_PRESETS[preset]
        self.device = images.device
        self.runtime_label = f'PyTorch {self.device.upper()} · float32 · single sections (I)'

    def predict_section(self, image, points, labels):
        if not len(labels) or not any(label == 1 for label in labels):
            raise ValueError('Supply a positive point on this section')
        name = self.heads[0] if len(labels) == 1 else self.heads[-1]
        mask = self.images.predict(name, image, points, labels)
        # Another window can use a different head immediately after inference.
        # Return the metadata with this result, never as shared mutable state.
        weights = {key: {'path': str(self.images.root / entry.path), 'sha256': entry.sha256}
                   for key, entry in [('checkpoint', ENCODER), ('decoder_checkpoint', DECODERS[name])]}
        return mask, dict(backend=self.backend, preset=self.preset, device=self.device, model_type='vit_h',
                          active_decoder=name, weights=weights, multimask_output=False,
                          inference_space='original_native_xy')
