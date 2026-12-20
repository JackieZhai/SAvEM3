# Dependencies

Use a separate environment for each task. The [inference setup](EMNEURON_INFERENCE.md#environment)
is enough for the five checkpoints. Choose Python 3.12 and the appropriate
[PyTorch wheels](https://pytorch.org/get-started/locally/) for your platform.

| Task | Install | Additional requirements |
| --- | --- | --- |
| 2D and 3D prediction | [models/requirements.txt](../models/requirements.txt) | [Model files](../models/README.md#installation) |
| Training and teacher export | [requirements-train.txt](../requirements-train.txt) | Data bank and SAM checkpoints for training |
| Interactive review | [Probe-EM installation](../probe-em/INSTALL.md) | SAM 2, optional [SAEM²](../probe-em/requirements-saem2.txt) and [ONNX](../probe-em/docs/acceleration.md) |
| Instance postprocessing and ERL | [Native dependencies](../repro/env/README.md) | ELF, WaterZ and skeleton tools |
| Compute local elastic fields | [SOFIMA worker](../probe-em/docs/sofima.md) | Isolated JAX environment |

## Training environment

~~~bash
python3.12 -m venv .venvs/train
source .venvs/train/bin/activate
python -m pip install torch==2.14.1 torchvision==0.29.1
python -m pip install -r requirements-train.txt
python -m pip check
~~~

Continue with the [training workflow](WORKFLOW.md). For an existing Conda
installation, see [environment scripts](../repro/env/README.md).

## Maintenance

Keep Torch and torchvision paired across the installation examples and
requirements files. Run `python -m pip check`, the [regression suite](TESTING.md)
and the applicable real-model checks after changes. Review dependency alerts
and editable checkouts separately. Keep training data and model binaries
outside the source tree. Use trusted checkpoints and verify their digests.
