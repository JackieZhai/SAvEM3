# EMNeuron section prediction

These SAEM² presets predict one 2D mask on an EM section. Use a trained decoder
with the matching HQ-SAM ViT-H encoder. The checkpoints and study records are
distributed separately from the source.

| Task | `--preset` | Decoder |
| --- | --- | --- |
| Fish-X LC profile, one interior point or a tight box | `profile` | P2 |
| Fish-X LC profile, multiple points or corrections | `signed` | ZF2 for one positive or a box, C1 for two or more points |
| Original MiRA-ZF specialist | `specialist` | ZF2 |
| General EMNeuron section | `recommended` | J4 |

For a correction session use `signed` from the first click and pass all the
points on the section each time. The second point can be positive or negative.
P2 was selected for single prompts. Extra clicks can lower its accuracy.

## Setup

Use Python 3.12 with PyTorch and torchvision for your device. The
[viewer installation](../probe-em/INSTALL.md) lists the tested Torch pair.
From the repository root, install the standard and HQ-SAM dependencies.

```bash
python -m pip install -r probe-em/requirements.txt
python -m pip install -r probe-em/requirements-saem2.txt
python -m pip check
```

Extract the separate `EMNeuron-Recommended.zip` beside the repository.
The examples expect `../EMNeuron-Recommended/section.npy` and an
`emneuron_runs` subdirectory containing `weights/sam_hq_vit_h.pth`,
`saem2_tune/finalists.json`, decoder weights and selection records.
Keep that layout intact. For an existing study, pass its `emneuron_runs`
directory directly to `--run`. The loader checks the selected weights against
the records before inference. The full study has additional experimental
presets. The four above are in the recommended bundle.

## Examples

Run each command from the repository root with a new output filename. The
first command uses a saved Fish-X point. The others use a box and a set of
three positive and three negative points on the same section.

```bash
python -m repro.emneuron.tune.predict --run ../EMNeuron-Recommended/emneuron_runs \
  --preset profile --example 0 --device cpu --output fish-point.npz

python -m repro.emneuron.tune.predict --run ../EMNeuron-Recommended/emneuron_runs \
  --preset profile --image ../EMNeuron-Recommended/section.npy \
  --box 264 25 440 255 --device cpu --output fish-box.npz

python -m repro.emneuron.tune.predict --run ../EMNeuron-Recommended/emneuron_runs \
  --preset signed --image ../EMNeuron-Recommended/section.npy \
  --point 346 98 --point 339 170 --point 386 65 \
  --negative 401 202 --negative 261 94 --negative 241 113 \
  --device cpu --output fish-corrected.npz
```

Use `--device cuda` for NVIDIA inference. Supply your own single grayscale
uint8 TIFF or NPY with coordinates on the original image, in X Y order.
Choose a box in left, top, right, bottom order or a set of points with at
least one positive. The NPZ contains `mask`, `logits`, `membrane` and JSON
`metadata`. The membrane probability is a separate prediction.

## Reading the Fish-X results

MiRA-ZF (vEM2) and Fish-X are crops from the same zebrafish acquisition.
The specialist uses MiRA-ZF supervision. Fish-X ground truth is reserved
for evaluation in these experiments. Even with spatial separation, this
measures transfer within one acquisition. Keep it separate from MiRA-ZF
scores. Simulated interior points, saved user prompts and corrections
generated from ground-truth errors answer different questions. The
recommended ZIP includes the protocols, reports and saved examples.
