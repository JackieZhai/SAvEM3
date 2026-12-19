"""Export verified SAM2 or MicroSAM2 image features for ONNX Runtime."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probe_em.device import sam2_config_name
from probe_em.model_catalog import PRESETS, file_digest, sam2_options
from probe_em.prompt_models import PointModel
from probe_em.sam2_acceleration import FEATURE_NAMES, SCHEMA


class ImageFeatures(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return tuple(self.model.forward_image(image)['backbone_fpn'])


def validate(path, image, reference, threads, *, quantized=False):
    """Check all levels of the exported feature pyramid against the Torch model."""
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    values = session.run(FEATURE_NAMES, {'image': image.numpy()})
    validation = []
    for expected, actual in zip(reference, values, strict=True):
        expected = expected.numpy()
        if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError('Invalid ONNX image features')
        delta = actual - expected
        relative_error = float(np.linalg.norm(delta) / max(np.linalg.norm(expected), 1e-12))
        if quantized:
            # This detects a broken export. Compare masks on the target data separately.
            if not np.isfinite(relative_error) or relative_error > .1:
                raise ValueError(f'INT8 encoder relative L2 error is too large ({relative_error:.4f})')
        else:
            np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)
        validation.append(dict(shape=list(actual.shape), max_abs_error=float(np.abs(delta).max()),
                               rmse=float(np.sqrt(np.mean(delta**2))), relative_l2_error=relative_error))
    return validation


def export_one(args, preset, output):
    import onnx
    import onnxruntime as ort
    from sam2.build_sam import build_sam2

    options = sam2_options(preset, args.checkpoint, args.model_config, args.model_dir)
    predictor = PointModel(**options, device='cpu')
    predictor.prepare_weights()
    checkpoint = predictor.paths['checkpoint']
    config = sam2_config_name(predictor.model_config)
    model = build_sam2(config, checkpoint, device='cpu',
                       apply_postprocessing=predictor.backend != 'microsam2').eval()
    shape = [1, 3, model.image_size, model.image_size]
    image = torch.from_numpy(np.random.default_rng(8).standard_normal(shape).astype(np.float32))
    manifest = dict(schema=SCHEMA, preset=preset, checkpoint_sha256=predictor.metadata['weights']['checkpoint']['sha256'],
                    model_config=config, input_shape=shape, torch_version=torch.__version__,
                    onnx_version=onnx.__version__, onnxruntime_version=ort.__version__, opset=18,
                    precision='int8' if args.int8 else 'float32')
    output.mkdir()
    encoder = output/'encoder.onnx'
    with torch.inference_mode():
        reference = model.forward_image(image)
        if len(reference['backbone_fpn']) != 3:
            raise ValueError('This exporter requires a three-level SAM2 image pyramid')
        np.savez_compressed(output/'positions.npz', **{f'position_{i}': value.numpy()
                            for i, value in enumerate(reference['vision_pos_enc'])})
        torch.onnx.export(ImageFeatures(model), (image,), str(encoder),
                          input_names=['image'], output_names=FEATURE_NAMES, opset_version=18,
                          dynamo=False, external_data=False)
    validation = validate(encoder, image, reference['backbone_fpn'], args.threads)
    if args.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantized = output/'quantized.onnx'
        quantize_dynamic(str(encoder), str(quantized), op_types_to_quantize=['MatMul'], per_channel=True,
                         weight_type=QuantType.QInt8, extra_options={'MatMulConstBOnly': True})
        manifest['float32_validation'] = validation
        validation = validate(quantized, image, reference['backbone_fpn'], args.threads, quantized=True)
        quantized.replace(encoder)
    manifest.update(status='validated', validation=validation,
                    files={name: file_digest(output/name) for name in ('encoder.onnx', 'positions.npz')})
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['all', *PRESETS], help='Export one named model or all toolbar models')
    parser.add_argument('--model-dir', type=Path, help='Cache for the official weights')
    parser.add_argument('--checkpoint', type=Path, help='Existing local checkpoint')
    parser.add_argument('--model-config', help='Hydra config for a custom SAM2 checkpoint')
    parser.add_argument('--int8', action='store_true', help='Dynamically quantize constant MatMul weights for CPU')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error('Provide a positive thread count')
    if not args.model and not args.checkpoint:
        parser.error('Choose --model or provide a local --checkpoint')
    if args.model == 'all' and (args.checkpoint or args.model_config):
        parser.error('Use --model-dir with --model all. Each preset has its own checkpoint and configuration.')
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        parser.error('Choose a new --output-dir for the export')
    torch.set_num_threads(args.threads)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp)/'export'
        if args.model == 'all':
            staged.mkdir()
            for preset in PRESETS:
                export_one(args, preset, staged/preset)
        else:
            export_one(args, args.model, staged)
        staged.rename(output)


if __name__ == '__main__':
    main()
