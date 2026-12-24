# Predict masks and membranes

Use [the model guide](../models/README.md) to choose between general EMNeuron
sections, zebrafish outlines and 3D membranes. All commands start at the
repository root. Choose fresh output paths to keep earlier predictions.

## Environment

Use Python 3.12. This setup runs the section and volume commands without
Neuroglancer, SAM 2 or the compiled postprocessing tools.

~~~bash
python3.12 -m venv .venvs/inference
source .venvs/inference/bin/activate
python -m pip install torch==2.14.1 torchvision==0.29.1
python -m pip install -r models/requirements.txt
python -m pip check
~~~

Install [the five checkpoints](../models/README.md#installation) in
`../SAvEM3-models/`. Include the separate `sam_hq_vit_h.pth` for 2D prediction.
For a different location, change `--models` in each command. The viewer uses
`--emneuron-dir` for the same folder. An existing combined kit or its
`emneuron_runs` directory is also accepted when it contains the same files.

## Example inputs

The following command reads the raw data from [Fish-X window 30003](DEMO_REGIONS.md).
It checks the archive and writes two arrays into a **new** directory.
Skip this step if you already created it in the main quickstart.

~~~bash
python -m repro.emneuron.example .cache/fish-x-inputs
~~~

| File | Array shape | Location |
| --- | --- | --- |
| `section.npy` | 512 × 512 | Native section at dataset Z = 212 |
| `volume.npy` | 30 × 240 × 240 | Local Z 0–29, Y 48–287 and X 176–415 |

Both arrays are grayscale uint8. The images use the dataset alignment before
the viewer's optional local realignment. Coordinates below are zero-based XY
positions on `section.npy`. The volume uses ZYX axis order.

## Single section

Use P2 for a single positive point on the LC 30003 profile in this section.

~~~bash
python -m repro.emneuron --models ../SAvEM3-models \
  --image .cache/fish-x-inputs/section.npy --preset profile \
  --point 322 222 --output .cache/fish-point.npz
~~~

To run P2 on the same profile, use overview box 221 in local coordinates.
The four values are the left, top, right and bottom edges on `section.npy`.

~~~bash
python -m repro.emneuron --models ../SAvEM3-models \
  --image .cache/fish-x-inputs/section.npy --preset profile \
  --box 214 121 349 370 --output .cache/fish-box.npz
~~~

For general EM sections choose `--preset recommended` (J4). For native
MiRA-ZF outlines choose `--preset specialist` (ZF2). Supply a single
grayscale uint8 TIFF or NPY. Choose either a box or a set of points.

## Corrections

Use `--preset signed` from the start. Include every point each time.
ZF2 handles the first positive. C1 handles two or more points, including
positive-only sets. A negative point requires at least one positive.

~~~bash
python -m repro.emneuron --models ../SAvEM3-models \
  --image .cache/fish-x-inputs/section.npy --preset signed \
  --point 322 222 --point 324 163 --point 258 310 \
  --negative 279 211 --negative 346 183 --negative 283 329 \
  --output .cache/fish-corrected.npz
~~~

The NPZ contains the Boolean `mask`, object `logits`, separate `membrane`
probabilities and JSON `metadata` with the active decoder and checkpoint digest.

~~~python
import json
import numpy as np

with np.load(".cache/fish-corrected.npz", allow_pickle=False) as result:
    print(result["mask"].shape, json.loads(result["metadata"].item())["active_decoder"])
~~~

The example prints `(512, 512) C1`. For interactive correction, follow the
[Fish-X viewer instructions](../probe-em/README_windows.md#local-saem2-section-models).
Use SAM 2 or MicroSAM2 for propagation and nuclei.

## Volume

The all-source SAvEM³ student takes a grayscale uint8 ZYX array. It requires
neither prompts nor the HQ-SAM encoder. This command uses the evaluation tile
and overlap sizes, both in ZYX order.

~~~bash
python repro/savem3/distill.py infer --models ../SAvEM3-models \
  --raw .cache/fish-x-inputs/volume.npy --output .cache/membranes.h5 \
  --patch 18 144 144 --overlap 6 48 48 --channels-last-3d
~~~

Inputs may be NPY, TIFF or HDF5. The default HDF5 input key is `main`.
Use `--raw-key` to change it. The output HDF5 dataset `main` holds a
float32 membrane probability for each voxel. The [postprocessing guide](../repro/savem3/README.md#inference-and-postprocessing)
covers conversion to instances. For a separately trained student, use
`--checkpoint PATH` in place of `--models DIR`.

Both commands detect the available device. Set `--device cpu`, `--device cuda`
or `--device mps` to select one explicitly. Floating-point differences near
a mask threshold can change a few pixels.

## Interpretation

The examples verify that prediction runs. For evaluation protocols, annotation
width, saved clicks and the shared tissue between MiRA-ZF and Fish-X, see
[model evaluation](../models/README.md#evaluation). Cite
[HQ-SAM](../sam-hq/README.md#citation), [SegNeuron](../README.md#segneuron-and-emneuron)
and [Fish-X](../README.md#fish-x-and-mira-zf) when you use these resources.
