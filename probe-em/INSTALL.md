# Install Probe-EM

Use these steps for Windows or a Conda installation. If you already
installed the viewer from the [project README](../README.md#try-fish-x-lc-ne-test),
skip to [optional SAEM² models](#optional-saem2-section-models).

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
~~~

## Open the viewer

~~~bash
python -m pip install -r probe-em/requirements.txt
python -m pip check
python probe-em/scripts/demo_windows.py --output-dir .cache/fish-x-review --open
~~~

The [bundled demo](README_windows.md) opens without weights. Your first
prediction downloads [MicroSAM2 Tiny](https://computational-cell-analytics.github.io/micro-sam/micro_sam.html#finetuned-models)
unless you select a different model. See [inference settings](docs/acceleration.md)
for CPU, CUDA, MPS and ONNX Runtime.

## Optional SAEM2 section models

For Fish-X tracing with P2, put `saem2-p2.pth` and `sam_hq_vit_h.pth`
in the [model directory](../models/README.md#installation).
Install the additional dependencies in the viewer environment.

~~~bash
python -m pip install -r probe-em/requirements-saem2.txt
python -m pip check
python probe-em/scripts/demo_windows.py --emneuron-dir ../SAvEM3-models --model saem2-profile --output-dir .cache/fish-x-review --open
~~~

By default, SAM2 Tiny [tracks masks across sections](README_windows.md#tracing-across-em-sections)
to supply boxes for P2. For repeated work on the same crops, use
`--saem2-feature-cache PATH` to reuse encoder features across sessions.
Allow about 24 MiB per distinct section crop.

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
