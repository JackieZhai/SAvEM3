"""Device-aware inference and optional ONNX image features for SAM2."""
from collections import OrderedDict
from functools import lru_cache, wraps
import hashlib
import json
from pathlib import Path

import numpy as np

from probe_em.model_catalog import file_digest


SCHEMA = 'probe-em-sam2-encoder-v1'
RUNTIMES = ('auto', 'torch', 'onnx')
FEATURE_NAMES = ['feature_0', 'feature_1', 'feature_2']
PROVIDERS = {'cpu': 'CPUExecutionProvider', 'coreml': 'CoreMLExecutionProvider',
             'cuda': 'CUDAExecutionProvider', 'directml': 'DmlExecutionProvider'}


def memory_precision(device, runtime):
    """Keep automatic MPS casting local to temporal attention."""
    if str(device).startswith('cuda'):
        from probe_em.device import autocast_dtype
        return str(autocast_dtype(device)).removeprefix('torch.')
    if str(device).startswith('mps') and runtime == 'auto':
        return 'float16'
    return 'float32'


def _accelerate_mps_attention(module):
    import torch
    forward = module.forward

    @wraps(forward)
    def mixed(*args, **kwargs):
        with torch.autocast(device_type='mps', dtype=torch.float16):
            output = forward(*args, **kwargs)
        return output.float()

    module.forward = mixed


def _reuse_position_grids(model):
    """Reuse fixed grids within one inference model, independently of its image content."""
    encoder = model.image_encoder
    trunk = encoder.trunk
    if hasattr(trunk, '_get_pos_embed'):
        # Hiera otherwise interpolates and tiles the same learned grid on every frame.
        trunk._get_pos_embed = lru_cache(maxsize=1)(trunk._get_pos_embed)
    prompt = model.sam_prompt_encoder
    prompt.get_dense_pe = lru_cache(maxsize=1)(prompt.get_dense_pe)
    position = encoder.neck.position_encoding
    if not isinstance(getattr(position, 'cache', None), dict):
        return
    forward = position.forward

    @wraps(forward)
    def reuse(image):
        # SAM2 keeps an unbatched grid and normally copies it with repeat(),
        # even for a single image. The predictors only read these tensors.
        grid = position.cache.get(tuple(image.shape[-2:]))
        if image.shape[0] == 1 and grid is not None and grid.ndim == 3:
            return grid.unsqueeze(0).to(image.device)
        return forward(image)

    position.forward = reuse


def provider_settings(name, available, *, cuda_stream=None):
    if name not in PROVIDERS:
        raise ValueError('ONNX provider must be cpu, coreml, cuda or directml')
    primary = PROVIDERS[name]
    if primary not in available:
        raise RuntimeError(f'{primary} is unavailable; installed providers: {list(available)}')
    options = {'ModelFormat': 'MLProgram', 'MLComputeUnits': 'ALL', 'RequireStaticInputShapes': '1'} if name == 'coreml' else {}
    if name == 'cuda' and cuda_stream is not None:
        options = {'device_id': str(cuda_stream.device.index),
                   'user_compute_stream': str(cuda_stream.cuda_stream)}
    providers = [(primary, options)]
    if name != 'cpu':
        providers.append(('CPUExecutionProvider', {}))
    return providers


def _bound_features(session, image, shapes):
    """Keep inputs and outputs in PyTorch-owned buffers on the same device."""
    import torch
    binding = session.io_binding()
    pixels = image.detach().float().contiguous()
    device, index = pixels.device.type, pixels.device.index or 0
    binding.bind_input('image', device, index, np.float32, tuple(pixels.shape), pixels.data_ptr())
    features = []
    for name, shape in zip(FEATURE_NAMES, shapes, strict=True):
        output = torch.empty(shape, dtype=torch.float32, device=pixels.device)
        binding.bind_output(name, device, index, np.float32, shape, output.data_ptr())
        features.append(output)
    session.run_with_iobinding(binding)
    return features


class FeatureStore:
    """LRU of detached feature tensors on CPU; never stores temporal memory."""

    def __init__(self, megabytes):
        if not np.isfinite(megabytes) or megabytes < 0:
            raise ValueError('Feature cache size must be finite and nonnegative')
        self.limit = int(megabytes*1024**2)
        self.entries = OrderedDict()
        self.bytes = self.hits = self.misses = self.evictions = 0

    def get(self, key, device):
        value = self.entries.pop(key, None)
        if value is None:
            self.misses += 1
            return None
        self.hits += 1
        self.entries[key] = value
        # A caller must not mutate the stored features, including on CPU.
        return [tensor.to(device=device, copy=True) for tensor in value]

    def put(self, key, features):
        size = sum(tensor.numel()*tensor.element_size() for tensor in features)
        if size > self.limit or not self.limit:
            return
        previous = self.entries.pop(key, None)
        if previous is not None:
            self.bytes -= sum(t.numel()*t.element_size() for t in previous)
        while self.entries and self.bytes+size > self.limit:
            _, previous = self.entries.popitem(last=False)
            self.bytes -= sum(t.numel()*t.element_size() for t in previous)
            self.evictions += 1
        self.entries[key] = [tensor.detach().to(device='cpu', copy=True) for tensor in features]
        self.bytes += size

    def info(self):
        return dict(limit_bytes=self.limit, bytes=self.bytes, entries=len(self.entries),
                    hits=self.hits, misses=self.misses, evictions=self.evictions)


class EncoderRuntime:
    def __init__(self, checkpoint, model_config, *, runtime='torch', onnx_dir=None,
                 provider='cpu', threads=0, feature_cache_mb=0, device='cpu'):
        if runtime not in RUNTIMES:
            raise ValueError('SAM2 runtime must be auto, torch or onnx')
        if runtime == 'onnx' and onnx_dir is None:
            raise ValueError('ONNX runtime requires a local exported model directory')
        if threads < 0:
            raise ValueError('ONNX thread count must be nonnegative')
        self.device, self.requested = str(device), runtime
        self.runtime = 'torch' if runtime == 'auto' else runtime
        self.provider, self.threads = provider, int(threads)
        self.memory_precision = memory_precision(device, runtime)
        self.directory = Path(onnx_dir).resolve() if onnx_dir is not None else None
        self.checkpoint, self.model_config = checkpoint, model_config
        self.store = FeatureStore(feature_cache_mb)
        self.session = self.manifest = None
        self.cuda_stream = self.output_shapes = None
        self.positions = None
        self.positions_by_grid = {}
        self.calls = 0

    def _load_onnx(self):
        import onnxruntime as ort
        import torch
        from probe_em.device import sam2_config_name
        manifest = json.loads((self.directory/'manifest.json').read_text())
        if manifest.get('schema') != SCHEMA or manifest.get('status') != 'validated':
            raise ValueError('ONNX encoder manifest is incompatible or was not validated')
        precision = manifest.get('precision', 'float32')
        if precision not in ('float32', 'int8'):
            raise ValueError('Unsupported ONNX encoder precision')
        if precision == 'int8' and self.provider != 'cpu':
            raise ValueError('An INT8 encoder requires --onnx-provider cpu')
        if manifest['checkpoint_sha256'] != file_digest(self.checkpoint):
            raise ValueError('ONNX encoder checkpoint differs from the PyTorch decoder checkpoint')
        if manifest['model_config'] != sam2_config_name(self.model_config):
            raise ValueError('ONNX encoder config differs from the PyTorch decoder config')
        for name in ('encoder.onnx', 'positions.npz'):
            if manifest['files'][name] != file_digest(self.directory/name):
                raise ValueError(f'ONNX artifact checksum mismatch: {name}')
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_BASIC if self.provider == 'coreml'
                                             else ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
        if self.provider == 'directml':
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if self.provider == 'cuda' and self.device.startswith('cuda'):
            self.cuda_stream = torch.cuda.current_stream(self.device)
        providers = provider_settings(self.provider, ort.get_available_providers(), cuda_stream=self.cuda_stream)
        session = ort.InferenceSession(str(self.directory/'encoder.onnx'), sess_options=options, providers=providers)
        if PROVIDERS[self.provider] not in session.get_providers():
            raise RuntimeError('Requested ONNX provider failed to initialize; refusing a silent provider change')
        session.disable_fallback()
        if self.cuda_stream is not None or (self.provider == 'cpu' and self.device == 'cpu'):
            outputs = {out.name: out for out in session.get_outputs()}
            shapes = [outputs[name].shape for name in FEATURE_NAMES]
            if (any(outputs[name].type != 'tensor(float)' for name in FEATURE_NAMES)
                    or any(len(shape) != 4 or any(type(n) is not int or n <= 0 for n in shape) for shape in shapes)
                    or shapes != [item['shape'] for item in manifest['validation']]):
                raise ValueError('ONNX encoder output shape or dtype differs from the validated features')
            self.output_shapes = shapes
        with np.load(self.directory/'positions.npz', allow_pickle=False) as data:
            self.positions = [torch.from_numpy(data[f'position_{i}'].copy()) for i in range(3)]
        self.manifest = manifest
        self.session = session

    def _onnx_features(self, image):
        import torch
        if self.output_shapes is None:
            host = image.detach().float().cpu().contiguous().numpy()
            values = self.session.run(FEATURE_NAMES, {'image': host})
            features = [torch.from_numpy(value).to(image.device) for value in values]
        elif self.cuda_stream is None:
            features = _bound_features(self.session, image, self.output_shapes)
        else:
            # The predictor may be reused from another window's thread.
            caller = torch.cuda.current_stream(image.device)
            self.cuda_stream.wait_stream(caller)
            image.record_stream(self.cuda_stream)
            with torch.cuda.stream(self.cuda_stream):
                features = _bound_features(self.session, image, self.output_shapes)
            caller.wait_stream(self.cuda_stream)
            for value in features:
                value.record_stream(caller)
        if not torch.stack([torch.isfinite(value).all() for value in features]).all():
            raise ValueError('ONNX encoder returned nonfinite image features')
        return features

    def install(self, model):
        if model.training:
            raise ValueError('Encoder acceleration is only supported for inference')
        if self.requested == 'auto':
            _reuse_position_grids(model)
        if self.device.startswith('mps') and self.memory_precision == 'float16':
            _accelerate_mps_attention(model.memory_attention)
        original = model.forward_image

        def forward(image):
            import torch
            self.calls += 1
            if self.runtime == 'torch' and not self.store.limit:
                return original(image)
            if self.runtime == 'onnx' and self.session is None:
                self._load_onnx()
            if self.runtime == 'onnx' and list(image.shape) != self.manifest['input_shape']:
                raise ValueError('ONNX encoder requires the exported batch-one image geometry')
            key = features = None
            if self.store.limit:
                host = image.detach().float().cpu().contiguous().numpy()
                precision = (str(image.dtype), torch.is_autocast_enabled(image.device.type),
                             str(torch.get_autocast_dtype(image.device.type)))
                key = (host.shape, str(image.device), precision, hashlib.sha256(host).digest())
                features = self.store.get(key, image.device)
            position_key = (str(image.device), tuple(image.shape))
            if features is None:
                if self.runtime == 'onnx':
                    features = self._onnx_features(image)
                else:
                    result = original(image)
                    features = result['backbone_fpn']
                    self.positions_by_grid[position_key] = result['vision_pos_enc']
                self.store.put(key, features)
            if position_key not in self.positions_by_grid:
                if self.runtime == 'onnx':
                    self.positions_by_grid[position_key] = [value.to(image.device) for value in self.positions]
                else:
                    raise RuntimeError('Cached features are missing their positional geometry')
            return {'backbone_fpn': features, 'vision_features': features[-1],
                    'vision_pos_enc': self.positions_by_grid[position_key]}

        model.forward_image = forward

    def info(self):
        return {'requested_runtime': self.requested, 'device': self.device,
                'memory_attention_precision': self.memory_precision,
                'encoder_runtime': self.runtime, 'decoder_and_memory_runtime': 'torch',
                'onnx_precision': self.manifest.get('precision', 'float32') if self.manifest else None,
                'requested_provider': self.provider if self.runtime == 'onnx' else None,
                'io_binding': self.output_shapes is not None,
                'session_providers': self.session.get_providers() if self.session else [],
                'encoder_calls': self.calls, 'feature_cache': self.store.info()}
