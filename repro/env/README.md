# Training and postprocessing environments

Choose the environment for the command you plan to run. The viewer and
pretrained inference have smaller, separate installations.

| Task | Setup |
| --- | --- |
| Inspect or trace Fish-X data | [Probe-EM installation](../../probe-em/INSTALL.md) |
| Predict with an existing checkpoint | [Prediction environment](../../docs/EMNEURON_INFERENCE.md#environment) |
| Train SAEM² or SAvEM³ | [Python virtual environment](../../docs/DEPENDENCIES.md#training-environment) or [Conda](#training-with-conda) |
| Run WaterZ, ELF, multicut or ERL | [Native postprocessing](#native-postprocessing) |

## Training with Conda

From the repository root, [setup.sh](setup.sh) creates a Python 3.12
environment and installs [requirements-train.txt](../../requirements-train.txt).
The first argument selects the environment name. Activate it in your shell.

~~~bash
./repro/env/setup.sh savem3
conda activate savem3
~~~

Set `CONDA` to a different Conda executable if needed. The default PyTorch
index targets CUDA 12.6. For CPU-only Linux, set
`SAVEM3_TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu` before setup.
On Apple Silicon, use the [virtual environment instructions](../../docs/DEPENDENCIES.md#training-environment)
and the standard macOS wheels.

## Native postprocessing

WaterZ and ELF require compiled dependencies. Install Conda, Git and a C++
toolchain first. On macOS, install the Xcode command line tools. The setup
script reads [environment-post.yml](environment-post.yml) for the Conda
packages and [requirements-post.txt](../../requirements-post.txt) for the
Python packages.

~~~bash
./repro/env/setup_postprocess.sh
./repro/env/run_postprocess.sh repro/savem3/distill_postprocess.py --help
~~~

Use [run_postprocess.sh](run_postprocess.sh) in front of each native command.
The launcher uses `.conda-envs/savem3-post` in the checkout, then checks the
parent directory. Set `SAVEM3_POST_ENV` to an absolute prefix to select an
installation explicitly. Setup also honors that variable.

The first WaterZ call may compile C++ templates. `WITTY_CACHE_DIR` and
`MPLCONFIGDIR` can point to writable cache directories outside the checkout.
The macOS launcher obtains its SDK from `xcrun` unless `SDKROOT` is already set.

Continue with [neuron instance segmentation](../savem3/README.md#inference-and-postprocessing)
or [dense and skeleton evaluation](../evaluate/README.md).
