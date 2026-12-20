# Installation

Install Probe-EM in a separate Python environment.
Python 3.12 is recommended; the pinned Torch pair requires Python >=3.10.
Commands below run from the repository root unless stated otherwise.
See [dependencies](../docs/DEPENDENCIES.md) for environment maintenance.

## Conda Environment

```bash
conda create -n ntracing python=3.12 pip
conda activate ntracing
python -m pip install --upgrade pip setuptools wheel
```

## PyTorch

For Linux/Windows with a compatible NVIDIA driver, choose the CUDA 12.6 wheels:

```bash
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

For Linux/Windows CPU-only machines, use `--index-url https://download.pytorch.org/whl/cpu`.
For macOS Apple Silicon, omit the index option. The macOS wheels require macOS 14+.
Do not keep an old cu118/cu124 wheel index or install mismatched Torchvision wheels.
Other accelerator builds must follow the [official version matrix](https://pytorch.org/get-started/previous-versions/).
Torchaudio is not required by this repository or SAM 2 and is intentionally omitted.

## SAM 2.1 and MicroSAM2

Install [SAM 2.1](https://github.com/facebookresearch/sam2) in the Torch
environment. The following revision includes the Hiera configurations for
both SAM2 and MicroSAM2.

```bash
python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
python -c "from importlib.resources import files; assert (files('sam2') / 'configs/sam2.1/sam2.1_hiera_t.yaml').is_file()"
```

The interactive viewer loads [MicroSAM2](https://computational-cell-analytics.github.io/micro-sam/micro_sam.html#finetuned-models) weights through SAM 2.1.
It needs no separate annotation application or automatic segmentation decoder.
The first prediction downloads **MicroSAM2 Tiny** (about 149 MiB) unless you
choose another [prediction model](README_windows.md#prediction-models).
Automatic inference supports CPU, NVIDIA CUDA and Apple MPS. See the
[runtime guide](README_acceleration.md) for optional ONNX Runtime and CPU INT8.
The seed-based tracing CLI still reads local model paths from `configs/config.json`.

## Probe-EM Dependencies

Install the repository requirements without downgrading the pinned Torch pair:

```bash
python -m pip install -r probe-em/requirements.txt
python -m pip check
```

## Optional SAEM2 section models

To use [local Fish-X section models](README_windows.md#local-saem2-section-models),
run this in the viewer environment after installing the dependencies above.

```bash
python -m pip install -r probe-em/requirements-saem2.txt
python -m pip check
```

The viewer reads model files from a separate local folder. See the
[inference guide](../docs/EMNEURON_INFERENCE.md) for the expected layout.

## Configuration

For optional SOFIMA registration, follow the [separate worker installation](README_sofima.md#install-the-optional-worker).
Do not install `requirements-sofima.txt` into the Torch environment; it pins a
separate tested JAX/NumPy/OpenCV stack. Saved fields do not require that worker to view.

```bash
cp probe-em/configs/config.example.json probe-em/configs/config.json
```

Edit `probe-em/configs/config.json` and set local paths for `raw_path`, `seg_path`,
`checkpoint_sam`, and other output paths.


## Apple Silicon / MPS

Create a separate Python 3.12 environment and install the macOS arm64 wheels:

```bash
python3.12 -m venv probe-em-env
source probe-em-env/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r probe-em/requirements.txt
python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
python -m pip check
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

Set `"device": "auto"` in `probe-em/configs/config.json`. Probe-EM will use MPS when no
CUDA device is available.

For the SAEM2/HQ-SAM comparison, also install `probe-em/requirements-saem2.txt`.
Run `python -m pytest -q tests/` from the repository root after installing pytest
and configuring the optional real-checkpoint environment variables documented in
[the testing guide](../docs/TESTING.md). Native ELF/WaterZ tests belong in
the separate postprocessing environment, not this Torch environment.
