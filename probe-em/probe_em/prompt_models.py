"""Lazy local image predictors for explicitly triggered point-prompt sessions."""
import hashlib
import json
from pathlib import Path
import threading

import numpy as np

from probe_em.model_catalog import (DEFAULT_MODEL, DEFAULT_MODEL_DIR, PRESETS, SAM2_BACKENDS,
                                    file_digest, verified_checkpoint)
from probe_em.sam2_acceleration import RUNTIMES, memory_precision


class BaseSAMPredictor:
    """Original SAM decoder with the repository's tuple-returning image encoder."""

    def __init__(self, checkpoint, model_type, device):
        import torch
        from saem2.segment_anything_training import sam_model_registry
        from saem2.segment_anything_training.utils.transforms import ResizeLongestSide
        self.model = sam_model_registry[model_type]()
        self.model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        self.model = self.model.to(device).eval()
        self.device = device
        self.transform = ResizeLongestSide(self.model.image_encoder.img_size)

    def set_image(self, image):
        import torch
        self.original_size = image.shape[:2]
        resized = self.transform.apply_image(image)
        self.input_size = resized.shape[:2]
        tensor = torch.as_tensor(resized, device=self.device).permute(2, 0, 1)[None]
        self.features, _ = self.model.image_encoder(self.model.preprocess(tensor))

    def predict(self, point_coords, point_labels, multimask_output=False):
        import torch
        coords = self.transform.apply_coords(point_coords, self.original_size)
        points = (torch.as_tensor(coords, dtype=torch.float32, device=self.device)[None],
                  torch.as_tensor(point_labels, dtype=torch.int64, device=self.device)[None])
        sparse, dense = self.model.prompt_encoder(points=points, boxes=None, masks=None)
        masks, scores = self.model.mask_decoder(
            image_embeddings=self.features, image_pe=self.model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            multimask_output=multimask_output)
        masks = self.model.postprocess_masks(masks, self.input_size, self.original_size)
        return (masks[0] > self.model.mask_threshold).cpu().numpy(), scores[0].cpu().numpy(), None


class PointModel:
    """Serialized model access for independent interactive review controllers.

    Image prediction uses native raw pixels. Video uses the display grid selected
    at task start, with fresh temporal memory and optional cached image features.
    """

    def __init__(self, backend, checkpoint=None, *, model_type='vit_b', model_config=None,
                 decoder_checkpoint=None, device='auto', sam2_runtime='torch', onnx_dir=None,
                 onnx_provider='cpu', onnx_threads=0, feature_cache_mb=0, preset=None, model_dir=None):
        if backend not in ('sam', 'hq_sam', 'saem2', *SAM2_BACKENDS):
            raise ValueError('Expected sam, hq_sam, sam2, microsam2 or saem2 backend')
        if backend not in SAM2_BACKENDS and model_type not in ('vit_b', 'vit_l', 'vit_h'):
            raise ValueError('Expected a ViT-B/L/H model type')
        if backend == 'microsam2' and preset is None:
            preset = DEFAULT_MODEL
        self.preset = preset
        self.label = 'SAM2 (local)' if backend == 'sam2' else backend
        self.download = preset is not None and checkpoint is None
        if preset is not None:
            spec = PRESETS.get(preset)
            if spec is None or spec.backend != backend:
                raise ValueError('Model preset does not match the selected backend')
            if model_config and Path(model_config).name != Path(spec.config).name:
                raise ValueError(f'{spec.label} requires {spec.config}')
            self.label = spec.label
            model_config, model_type = spec.config, Path(spec.filename).stem
            if self.download:
                checkpoint = Path(model_dir or DEFAULT_MODEL_DIR) / spec.filename
        if backend in SAM2_BACKENDS and not model_config:
            raise ValueError('SAM 2 requires a model config matching its checkpoint')
        if backend == 'saem2' and not decoder_checkpoint:
            raise ValueError('SAEM2 requires both HQ and trained decoder checkpoints')
        if backend not in SAM2_BACKENDS and (sam2_runtime == 'onnx' or onnx_dir is not None):
            raise ValueError('ONNX acceleration requires SAM2 or MicroSAM2')
        if sam2_runtime not in RUNTIMES or (sam2_runtime == 'onnx' and onnx_dir is None):
            raise ValueError('Use auto, torch, or onnx with an exported --sam2-onnx-dir')
        if sam2_runtime == 'onnx':
            onnx_dir = Path(onnx_dir).expanduser()
            if preset and not (onnx_dir/'manifest.json').is_file() and (onnx_dir/preset/'manifest.json').is_file():
                onnx_dir = onnx_dir/preset
            manifest = onnx_dir/'manifest.json'
            if not manifest.is_file():
                raise ValueError(f'No ONNX export in {onnx_dir}. Run export_sam2_onnx.py first.')
            # The encoder verifies the checkpoint and export hashes before loading.
            self.onnx_precision = json.loads(manifest.read_text()).get('precision', 'float32')
            if self.onnx_precision == 'int8' and onnx_provider != 'cpu':
                raise ValueError('An INT8 encoder requires --onnx-provider cpu')
        paths = {'checkpoint': checkpoint}
        if backend == 'saem2':
            paths['decoder_checkpoint'] = decoder_checkpoint
        self.paths = {}
        for key, path in paths.items():
            if path is None or (not self.download and not Path(path).expanduser().is_file()):
                raise FileNotFoundError(f'Local {key} missing: {path}')
            self.paths[key] = str(Path(path).expanduser().resolve())
        from probe_em.device import resolve_device
        self.device = resolve_device(device)
        self.backend, self.model_type, self.model_config = backend, model_type, model_config
        self.predictor = None
        self.sam2_cache = None
        self.image_key = None
        self.lock = threading.RLock()
        self.weights_lock = threading.Lock()
        self.default_cache = feature_cache_mb is None
        if self.default_cache:
            # Hashing every CUDA input on the host defeats device-bound inference.
            feature_cache_mb = 0 if self.device.startswith('cuda') else 512
        self.runtime_options = dict(sam2_runtime=sam2_runtime, onnx_dir=onnx_dir,
                                    onnx_provider=onnx_provider, onnx_threads=onnx_threads,
                                    feature_cache_mb=feature_cache_mb)
        self.metadata = {'backend': backend, 'device': self.device, 'model_type': model_type,
                         'model_config': model_config, 'weights': {},
                         'multimask_output': False, 'inference_space': 'original_native_xy'}
        if preset is not None:
            self.metadata['preset'] = preset

    @property
    def runtime_label(self):
        runtime = self.runtime_options['sam2_runtime']
        device = self.device.upper()
        if runtime == 'onnx':
            provider = self.runtime_options['onnx_provider']
            return f'ONNX Runtime ({provider}, {self.onnx_precision}) and PyTorch {device}'
        precision = memory_precision(self.device, runtime)
        if precision != 'float32':
            return f'PyTorch {device} · {precision} memory attention'
        return f'PyTorch {device} · float32'

    def prepare_weights(self):
        """Resolve the selected weights once, including before spawning nucleus workers."""
        with self.weights_lock:
            if self.metadata['weights']:
                return
            if self.preset:
                from probe_em.device import sam2_config_name
                try:
                    sam2_config_name(self.model_config)
                except (ImportError, FileNotFoundError) as error:
                    raise ValueError(f'{self.label} needs a SAM 2.1 installation with {self.model_config}. '
                                     'See probe-em/INSTALL.md.') from error
                path = self.paths['checkpoint']
                digest = verified_checkpoint(PRESETS[self.preset], path, download=self.download)
                self.metadata['weights'] = {'checkpoint': {'path': path, 'sha256': digest}}
            else:
                self.metadata['weights'] = {name: {'path': path, 'sha256': file_digest(path)}
                                            for name, path in self.paths.items()}

    def worker_options(self, workers):
        """Return serializable local settings, with a share of the feature budget."""
        if self.backend not in SAM2_BACKENDS:
            raise ValueError('Nucleus propagation requires SAM2 or MicroSAM2')
        self.prepare_weights()
        options = dict(self.runtime_options)
        if self.default_cache and options['sam2_runtime'] == 'auto' and self.backend == 'microsam2':
            # Each block has its own contrast. The same section rarely has
            # identical encoder input in adjacent blocks of a one-pass trace.
            options['feature_cache_mb'] = 0
        else:
            options['feature_cache_mb'] /= workers
        return dict(backend=self.backend, preset=self.preset, checkpoint=self.paths['checkpoint'],
                    model_config=self.model_config, model_type=self.model_type, device=self.device, **options)

    def _load(self):
        if self.backend in SAM2_BACKENDS:
            self.predictor = self._sam2().image()
            return
        self.prepare_weights()
        if self.backend == 'saem2':
            from saem2.predictor import SAEM2Predictor
            self.predictor = SAEM2Predictor(self.paths['checkpoint'], self.paths['decoder_checkpoint'],
                                            self.model_type, self.device)
        elif self.backend == 'hq_sam':
            from repro.sam import load_predictor
            self.predictor = load_predictor(self.paths['checkpoint'], self.model_type, self.device)
        else:
            self.predictor = BaseSAMPredictor(self.paths['checkpoint'], self.model_type, self.device)

    def predict(self, image, points, labels):
        import torch
        from probe_em.device import inference_autocast
        key = (image.shape, hashlib.sha256(image.tobytes()).hexdigest())
        with self.lock, torch.inference_mode(), inference_autocast(self.device):
            if self.predictor is None:
                self._load()
            if key != self.image_key:
                self.predictor.set_image(image)
                self.image_key = key
            prompts = dict(point_coords=np.asarray(points, np.float32), point_labels=np.asarray(labels, np.int32))
            if self.backend == 'saem2':
                result = self.predictor.predict(**prompts)
                return result['mask'], None
            masks, scores, _ = self.predictor.predict(**prompts, multimask_output=False)
            masks, scores = np.asarray(masks), np.asarray(scores).reshape(-1)
            if masks.shape != (1, *image.shape[:2]) or scores.shape != (1,) or not np.isfinite(scores).all():
                raise ValueError('Predictor returned an invalid single-mask result')
            if self.sam2_cache is not None:
                self.metadata['acceleration'] = self.sam2_cache.acceleration.info()
            return masks[0], float(scores[0])

    def _sam2(self):
        if self.backend not in SAM2_BACKENDS:
            raise ValueError('Cross-section propagation requires SAM2 or MicroSAM2')
        if self.sam2_cache is None:
            from probe_em.runtime import PredictorCache
            self.prepare_weights()
            self.sam2_cache = PredictorCache(self.paths['checkpoint'], self.model_config, self.device,
                                             microsam2=self.backend == 'microsam2',
                                             **self.runtime_options)
        return self.sam2_cache

    def predict_refined(self, image, points, labels, mask_input=None, *, box=None):
        """Run SAM2 image correction with controller-owned refinement logits."""
        if self.backend not in SAM2_BACKENDS:
            raise ValueError('Iterative mask refinement requires SAM2 or MicroSAM2')
        import torch
        from probe_em.device import inference_autocast
        from probe_em.point_refinement import predict_refined
        key = (image.shape, hashlib.sha256(image.tobytes()).hexdigest())
        with self.lock, torch.inference_mode(), inference_autocast(self.device):
            if self.predictor is None:
                self._load()
            if key != self.image_key:
                self.predictor.set_image(image)
                self.image_key = key
            result = predict_refined(self.predictor, image.shape, points, labels, mask_input, box=box)
            if self.sam2_cache is not None:
                self.metadata['acceleration'] = self.sam2_cache.acceleration.info()
            return result

    def propagate(self, video_path, prompts, *, cancel, progress=None, mask_inputs=None):
        """Yield one native-video-grid mask per frame using real SAM2 memory.

        Prompts map frame indices to (XY points, labels). Optional binary masks
        condition those frames directly, preserving a corrected image result.
        Each run has fresh video memory; weights are reused. Track from the earliest input,
        then backward to the range start. Never duplicate the anchor output.
        """
        import torch
        from probe_em.device import inference_autocast
        from probe_em.propagation import check_cancelled
        mask_inputs = {} if mask_inputs is None else mask_inputs
        conditioned_frames = sorted(set(prompts) | set(mask_inputs))
        if not conditioned_frames:
            raise ValueError('Propagation requires at least one conditioning section')
        state = None
        with self.lock, torch.inference_mode(), inference_autocast(self.device):
            check_cancelled(cancel)
            predictor = self._sam2().video()
            try:
                check_cancelled(cancel)
                # Legacy SAM2 consolidates offloaded masks with CPU operations
                # after nonblocking device copies. Keep masks/memory on MPS to
                # avoid reading an unfinished MPS-to-CPU transfer.
                offload_state = torch.device(self.device).type != 'mps'
                if self.backend == 'microsam2':
                    from probe_em.microsam2 import video_state
                    state, (height, width) = video_state(predictor, video_path, offload_state, cancel)
                else:
                    state = predictor.init_state(video_path=str(video_path), offload_video_to_cpu=True,
                                                 offload_state_to_cpu=offload_state, async_loading_frames=False)
                    height, width = state['video_height'], state['video_width']
                add_points = getattr(predictor, 'add_new_points_or_box', None)
                if add_points is None:
                    add_points = predictor.add_new_points
                for index in conditioned_frames:
                    check_cancelled(cancel)
                    if not 0 <= index < state['num_frames']:
                        raise ValueError('Conditioning section is outside the video range')
                    if index in mask_inputs:
                        mask = np.asarray(mask_inputs[index])
                        if mask.shape != (height, width) or not np.isin(mask, [0, 1]).all():
                            raise ValueError('Conditioning mask must be binary and match the video frame')
                        if mask.shape != (state['video_height'], state['video_width']):
                            mask = np.pad(mask, ((0, state['video_height']-height), (0, state['video_width']-width)))
                        predictor.add_new_mask(state, frame_idx=index, obj_id=1, mask=mask.astype(bool))
                        continue
                    points, labels = prompts[index]
                    if not np.any(np.asarray(labels) == 1):
                        raise ValueError('Each prompted video section needs a positive point inside the range')
                    add_points(state, frame_idx=index, obj_id=1, points=np.asarray(points, np.float32),
                               labels=np.asarray(labels, np.int32))
                anchor = conditioned_frames[0]
                visited = set()
                for reverse, steps in ((False, state['num_frames']-1-anchor), (True, anchor)):
                    if reverse and not anchor:
                        continue
                    check_cancelled(cancel)
                    for index, ids, logits in predictor.propagate_in_video(
                            state, start_frame_idx=anchor, max_frame_num_to_track=steps, reverse=reverse):
                        check_cancelled(cancel)
                        if index in visited:
                            continue
                        if list(ids) != [1] or logits.shape != (1, 1, state['video_height'], state['video_width']):
                            raise ValueError('Unexpected SAM2 video object or mask geometry')
                        if not torch.isfinite(logits).all():
                            raise ValueError('SAM2 returned nonfinite video logits')
                        mask = (np.asarray(mask_inputs[index], dtype=bool).copy() if index in mask_inputs
                                else (logits[0, 0, :height, :width] > 0).cpu().numpy())
                        visited.add(index)
                        if progress is not None:
                            progress(index, len(visited), state['num_frames'])
                        yield index, mask
                check_cancelled(cancel)
            finally:
                if state is not None:
                    predictor.reset_state(state)
                self.metadata['acceleration'] = self.sam2_cache.acceleration.info()
