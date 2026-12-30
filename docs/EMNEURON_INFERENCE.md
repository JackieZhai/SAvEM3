# Predict section masks and segment neurons in 3D

Use [the model guide](../models/README.md) to choose a section decoder or
follow the [3D neuron segmentation example](#volume) to turn a raw volume
into instance labels. Run all commands from the repository root. Choose
fresh output paths to keep earlier predictions.

## Environment

Use Python 3.12 for section masks and 3D membrane prediction. To generate
3D neuron labels, also set up the [native postprocessing environment](../repro/env/README.md#native-postprocessing).
The launcher selects that environment for the segmentation step.

~~~bash
python3.12 -m venv .venvs/inference
source .venvs/inference/bin/activate
python -m pip install torch==2.14.1 torchvision==0.29.1
python -m pip install -r models/requirements.txt
python -m pip check
~~~

Place the [weights for your task](../models/README.md#installation) in
`../SAvEM3-models/` or change `--models` to your directory. SAEM² also
needs `sam_hq_vit_h.pth`.

## Example inputs

Extract two raw arrays from a [bundled Fish-X crop](DEMO_REGIONS.md).
Choose a new directory for the output.

~~~bash
python -m repro.emneuron.example .cache/fish-x-inputs
~~~

| File | Array shape | Location |
| --- | --- | --- |
| `section.npy` | 512 × 512 | A section through the neurite |
| `volume.npy` | 30 × 240 × 240 | Local Z 0–29, Y 48–287 and X 176–415 |

Both arrays are grayscale uint8. The images use the dataset alignment before
the viewer's optional local realignment. Coordinates below are zero-based XY
positions on `section.npy`. The volume uses ZYX axis order.

## Single section

Draw a box around the neurite. The four values below are the left, top,
right and bottom edges in local pixels on `section.npy`.

~~~bash
python -m repro.emneuron --models ../SAvEM3-models \
  --image .cache/fish-x-inputs/section.npy --preset profile \
  --box 328 53 371 143 --output .cache/fish-box.npz
~~~

To compare a single positive point with the box, run P2 at an interior
pixel. Check the ends of the process for leakage into adjacent profiles.

~~~bash
python -m repro.emneuron --models ../SAvEM3-models \
  --image .cache/fish-x-inputs/section.npy --preset profile \
  --point 353 99 --output .cache/fish-point.npz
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
  --point 353 99 --point 351 69 --point 343 128 \
  --negative 353 39 --negative 330 60 --negative 360 139 \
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

Start with the [inference environment](#environment) and a grayscale uint8
volume in ZYX order. The commands below use the [example volume](#example-inputs).

### Predict membranes

SAvEM³ runs without prompts. It needs only `savem3-emneuron.pt`.

~~~bash
python repro/savem3/distill.py infer --models ../SAvEM3-models \
  --raw .cache/fish-x-inputs/volume.npy --output .cache/membranes.h5 \
  --patch 18 144 144 --overlap 6 48 48 --channels-last-3d
~~~

Inputs may be NPY, TIFF or HDF5. The default HDF5 input key is `main`.
Use `--raw-key` to change it. The output HDF5 dataset `main` holds a
float32 membrane probability for each voxel. For a separately trained
student, use `--checkpoint PATH` in place of `--models DIR`.

The section and volume predictors detect the available device. Set
`--device cpu`, `--device cuda` or `--device mps` to select one explicitly.
Floating-point differences near a mask threshold can change a few pixels.

### Segment neurons in 3D

Pass the membrane map to the [postprocessing launcher](../repro/env/README.md#native-postprocessing).
The option `--input-kind boundary` tells the script that high values mark
membranes. It derives affinities between neighboring voxels, applies
watershed to each XY section and merges fragments with a 2D multicut.

~~~bash
./repro/env/run_postprocess.sh repro/savem3/distill_postprocess.py \
  --affs .cache/membranes.h5 --input-kind boundary \
  --out-dir .cache/neuron-instances --method both
~~~

Both 3D methods start from the same fragments. Use `--method multicut`
for the local 3D multicut, `--method waterz` for WaterZ, or `--method both`
to compare them. Each [segmentation file](../repro/savem3/README.md#segmentation-outputs)
contains a `uint64` label array on the input grid. For the Fish-X crop,
the shape is 30 × 240 × 240 in ZYX order.

~~~python
import h5py

with h5py.File(".cache/neuron-instances/seg_lmc.hdf", "r") as f:
    labels = f["main"][:]
print(labels.shape, labels.dtype)
~~~

For evaluation protocols and data attribution, see the
[model guide](../models/README.md#evaluation).
