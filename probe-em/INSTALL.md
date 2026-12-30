# Install Probe-EM

Use a separate Python 3.12 environment for the viewer. Run commands from
the repository root. For section or volume inference without Neuroglancer,
use the smaller [prediction environment](../docs/EMNEURON_INFERENCE.md#environment).

## Conda environment

With Git and Conda installed, open a terminal in the repository root.
If you still need the source, run `git clone https://github.com/JackieZhai/SAvEM3.git`
and `cd SAvEM3` first.

~~~bash
conda create -n ntracing python=3.12 pip
conda activate ntracing
python -m pip install --upgrade pip setuptools wheel
~~~

## PyTorch

Use the [PyTorch installation selector](https://pytorch.org/get-started/locally/)
to choose a wheel index for your platform. The repository pins this pair.

~~~bash
python -m pip install torch==2.14.1 torchvision==0.29.1
~~~

For a CPU-only Linux or Windows environment add
`--index-url https://download.pytorch.org/whl/cpu` to that command.
Use the default macOS wheels on Apple Silicon.

## SAM 2.1 and MicroSAM2

Install the [SAM 2 source](https://github.com/facebookresearch/sam2) with the
Hiera configurations used by both SAM 2 and MicroSAM2.

~~~bash
python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
python -c "from importlib.resources import files; assert (files('sam2') / 'configs/sam2.1/sam2.1_hiera_t.yaml').is_file()"
~~~

## Probe-EM dependencies

~~~bash
python -m pip install -r probe-em/requirements.txt
python -m pip check
python probe-em/scripts/demo_windows.py --dataset examples \
  --output-dir .cache/fish-x-review --prepare-only
~~~

Replace `--prepare-only` with `--open` to [start the viewer](README_windows.md).
The first prediction downloads and verifies [MicroSAM2 Tiny](https://computational-cell-analytics.github.io/micro-sam/micro_sam.html#finetuned-models)
unless you select another model. The viewer supports CPU, CUDA and MPS.
See [inference settings](docs/acceleration.md) for optional ONNX Runtime and CPU INT8.

## Optional SAEM2 section models

For [local neuron tracing](README_windows.md#local-saem2-section-models),
install the extra packages below and follow the [weight setup](../models/README.md#installation).
The four decoders share a single HQ-SAM ViT-H file. For Fish-X tracing
with P2, you need only `saem2-p2.pth` and `sam_hq_vit_h.pth`. If you have
the complete kit, verify it with `python -m repro.emneuron.weights ../SAvEM3-models --encoder`.

~~~bash
python -m pip install -r probe-em/requirements-saem2.txt
python -m pip check
python probe-em/scripts/demo_windows.py --dataset examples \
  --emneuron-dir ../SAvEM3-models --model saem2-profile \
  --output-dir .cache/fish-x-review --open
~~~

This selects SAEM² P2 for neuron tracing. By default, SAM2 Tiny
[tracks masks across EM sections](README_windows.md#tracing-across-em-sections)
to place the next boxes for SAEM². Add `--saem2-tracker adjacent` to estimate
motion between adjacent sections without downloading SAM2 weights.
An optional `--saem2-feature-cache PATH` reuses the ViT-H features of
identical image crops across sessions. Budget about 24 MiB per distinct
section when enabling this cache. The saved examples are visible without
loading any model weights.

## Configuration

The bundled demo needs no configuration file. For seed-based tracing,
[set paths and seed IDs](configs/README.md) in `probe-em/configs/config.json`.
Install [the optional SOFIMA worker](docs/sofima.md#install-the-optional-worker)
separately to compute new registration fields. The supplied fields work with
the viewer dependencies above.

## Apple Silicon / MPS

Use `auto` to select the available device. If a PyTorch operator needs CPU
fallback, set this before launching the server.

~~~bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
~~~

For runtime tests and optional environment checks, see [testing](../docs/TESTING.md).
