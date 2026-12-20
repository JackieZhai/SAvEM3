"""Local SAEM² section predictors for the Fish-X process windows."""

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
        files = self.images.files
        weights = {kind: {'path': str(files.path(key)), 'sha256': files.records[key].sha256}
                   for kind, key in [('checkpoint', 'encoder'), ('decoder_checkpoint', name)]}
        return mask, dict(backend=self.backend, preset=self.preset, device=self.device, model_type='vit_h',
                          active_decoder=name, weights=weights, multimask_output=False,
                          inference_space='original_native_xy')
