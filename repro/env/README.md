# Environment scripts

For the five pretrained models, use the [prediction environment](../../docs/EMNEURON_INFERENCE.md#environment).
For decoder or student training, follow the [training setup](../../docs/DEPENDENCIES.md#training-environment).
The viewer has its own [installation guide](../../probe-em/INSTALL.md).

## Training with Conda

[setup.sh](setup.sh) creates a Python 3.12 training environment. It leaves
the calling shell unchanged. Check that the selected PyTorch index matches
the machine. For a Linux CPU environment set
`SAVEM3_TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu` before setup.

## Native postprocessing

Create the compiled ELF and WaterZ environment and verify the launcher.

~~~bash
./repro/env/setup_postprocess.sh
./repro/env/run_postprocess.sh repro/savem3/distill_postprocess.py --help
~~~

The launcher looks for `.conda-envs/savem3-post` in this checkout and then in its
parent directory. Set `SAVEM3_POST_ENV` to an absolute path for another location.
On macOS it adds SDK and C++ flags while preserving existing compiler flags.

The first WaterZ run can compile C++ templates in `.cache/`.
Record package versions, accelerator, driver and configuration with each
quantitative experiment. See [training and inference](../../docs/WORKFLOW.md)
for the postprocessing and instance export commands.
