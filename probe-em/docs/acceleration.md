# Interactive inference on CPU, CUDA and Apple Silicon

The [window browser](../README_windows.md) and [single-window viewer](../README_interactive.md)
default to `--sam2-runtime auto`. Choose **MicroSAM2 Tiny** (default),
**MicroSAM2 EM nuclei (Small)** or **SAM2 Tiny**. The first prediction
downloads and checks the matching weights. Hover over the model selector or
expand the status in the window browser to see the active runtime.

These runtime options apply to SAM 2 and MicroSAM2. The
[SAEM² section models](../README_windows.md#local-saem2-section-models)
use PyTorch float32 and share a single HQ-SAM ViT-H encoder.

## Automatic mode

Install [Probe-EM with SAM 2.1](../INSTALL.md) and run from the repository root.

```bash
python probe-em/scripts/demo_windows.py \
  --dataset examples --output-dir .cache/fish-x-review --open
```

The device priority is CUDA, Apple MPS, then CPU. Override it with `--device`
in `demo_windows.py` or `--prompt-device` in `demo.py`.

| Device | Automatic inference |
| --- | --- |
| `cuda` or `cuda:N` | PyTorch mixed precision uses BF16 when supported and FP16 otherwise. The host feature cache is off by default to avoid transferring each image to the CPU. |
| `mps` on Apple Silicon | PyTorch uses FP16 autocasting during SAM2 memory attention. The image predictor, rotary arithmetic and mask decoder retain FP32 precision. |
| `cpu` | PyTorch uses FP32. Concurrent nucleus workers divide the available Torch threads. |

The three models reuse their fixed position grids across slices. A new
propagation run starts with a fresh SAM2 memory state. Use `--sam2-runtime torch`
for the original PyTorch settings, including FP32 on MPS and CPU and
mixed precision on CUDA. Small changes in numerical precision can affect
mask boundaries and the stopping section of a trace. Inspect previews before
accepting them. These options apply to interactive inference. The tracing
and training commands keep their own settings.

SAM2 Tiny uses an optional CUDA extension to fill small holes in propagated masks.
On CPU and MPS, SAM2 can report that it skipped this step. Both MicroSAM2
models run without this postprocessing step.

## Export ONNX encoders

ONNX Runtime is optional. It runs the image encoder for both **I** and **V**.
The prompt decoder, memory encoder and propagation run in PyTorch.
The pinned ONNX packages require Python 3.11 or newer.

```bash
python -m pip install -r probe-em/requirements-onnx.txt
python -m pip check
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
python probe-em/scripts/export_sam2_onnx.py \
  --model all --output-dir .cache/encoders-fp32
```

The exporter creates one subdirectory per toolbar model. Each contains
`encoder.onnx`, `positions.npz` and `manifest.json`. The viewer checks the
checkpoint SHA-256, configuration and artifact hashes before inference.
Choose a new output directory for each export. Re-export if you change the
checkpoint or SAM2 source.

```bash
python probe-em/scripts/demo_windows.py \
  --dataset examples --output-dir .cache/fish-x-review --open \
  --device cpu --sam2-runtime onnx --onnx-provider cpu \
  --sam2-onnx-dir .cache/encoders-fp32
```

For one model, replace `all` with `microsam2-tiny`, `microsam2-em-nuclei`
or `sam2-tiny` during export. Pass the same `--model` to the viewer.
A single export locks the selector to its checkpoint. For custom SAM2 weights,
use `--checkpoint FILE --model-config CONFIG` in both commands. Use
`--model-dir PATH` to locate cached preset weights offline.

| Host | `--onnx-provider` | Runtime package | Torch device |
| --- | --- | --- | --- |
| macOS, Windows, Linux | `cpu` | `onnxruntime` | `cpu` |
| Apple Silicon | `coreml` | `onnxruntime` with CoreML | `mps` |
| Windows or Linux with NVIDIA GPU | `cuda` | `onnxruntime-gpu` | `cuda` or `cuda:N` |
| Windows with compatible DirectX 12 GPU | `directml` | `onnxruntime-directml` | `cpu` |

Install one ONNX Runtime package per environment. For GPU packages, follow
the [ONNX Runtime installation instructions](https://onnxruntime.ai/docs/install/)
and install `onnx==1.23.2` separately. The requested provider must be present.
Individual unsupported operations may still run on CPU.

Matching CPU and CUDA configurations use [I/O binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)
to write the three feature levels into PyTorch tensors. CUDA uses the chosen
device and [PyTorch stream](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#user_compute_stream).
[CoreML](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)
uses a static MLProgram. [DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)
uses sequential execution. Both use host buffers. Compare warm latency with
automatic mode on the deployment hardware.

## Optional CPU INT8

```bash
python probe-em/scripts/export_sam2_onnx.py \
  --model all --int8 --output-dir .cache/encoders-int8
```

Use `--sam2-onnx-dir .cache/encoders-int8 --sam2-runtime onnx --onnx-provider cpu`
to run these encoders. [Dynamic quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
uses per-channel INT8 weights for constant matrix multiplications. Other
operations remain in floating point. Smaller files can reduce storage. Speed
and mask agreement depend on the processor and data.

Both exports use a fixed batch of one normalized 1024 × 1024 RGB image.
The FP32 check compares each feature level with PyTorch at `atol=rtol=0.001`.
The INT8 check also requires finite values and relative L2 error at most
0.10 per level on the exporter input. These checks cover encoder output.
Compare masks on representative images before choosing INT8 for a project.

## Feature cache and workers

The default process-window host cache is 512 MiB on CPU and MPS, and zero on
CUDA. A 1024 × 1024 FP32 feature pyramid occupies about 16 MiB. The cache
identifies normalized pixels, geometry, precision and device within each model.
It returns independent copies to the predictor. Model weights, position grids
and propagation state use additional memory.

The [nuclei view](../README_nuclei.md) uses two isolated workers by default.
Automatic MicroSAM2 workers skip the feature cache because contrast is
normalized separately for each block of sections. Other workers divide the cache
budget. Set `--feature-cache-mb N` to override it, including zero to disable
caching. Use `--nuclei-workers 1` to reduce peak memory. Idle workers exit
after two minutes. With multiple workers, `--onnx-threads 0` divides the Torch
thread budget across workers. A positive value sets the ORT threads per worker.

## Measure latency and mask agreement

The following example uses a point in the bundled 30003 process window.
Each run needs a fresh output directory.

```bash
python probe-em/scripts/demo_windows.py \
  --dataset examples --prepare-only --output-dir .cache/fish-x-review

python probe-em/scripts/benchmark_sam2_runtime.py \
  --local-dir .cache/fish-x-review/dataset/process_windows/neuron_30003/cache \
  --point 6446 622 212 --model microsam2-tiny --device cpu \
  --runtime torch --output-dir .cache/bench-torch

python probe-em/scripts/benchmark_sam2_runtime.py \
  --local-dir .cache/fish-x-review/dataset/process_windows/neuron_30003/cache \
  --point 6446 622 212 --model microsam2-tiny --device cpu \
  --runtime auto --reference .cache/bench-torch --output-dir .cache/bench-auto
```

To compare an export, use `--runtime onnx --provider cpu --onnx-dir .cache/encoders-int8`
and a new output directory. Set `--threads`, `--slices`, `--repeats` and
`--feature-cache-mb` consistently across runs. The benchmark synchronizes
the selected device, times the first prediction separately, alternates among
three image sections and repeats bidirectional propagation. `report.json`
records warm timings, speed ratios, Dice agreement and differing voxels.
References must use the same model, raw pixels, encoded frames and prompt.
Dice here measures agreement with the reference run. Ground-truth accuracy
requires independent labels.
