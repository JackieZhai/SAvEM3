# SAvEM³ training and 3D neuron segmentation

For pretrained inference, start with the [EMNeuron volume example](../../docs/EMNEURON_INFERENCE.md#volume).
To train a student from raw sections, use the [training environment](../env/README.md)
and run the commands below from the repository root. The native postprocessing step
uses a separate environment.

| Stage | Entry point | Result |
| --- | --- | --- |
| Prepare supervision | [export_teacher.py](export_teacher.py) | One aligned HDF5 bundle per raw block |
| Train the student | [distill.py train](distill.py) | `last.pt` with the weights and training state |
| Predict membranes | [distill.py infer](distill.py) | A boundary probability volume |
| Segment neurons | [distill_postprocess.py](distill_postprocess.py) | Fragments, affinities, instance labels and a run report |

For separate AC4 files, use the [AC4 training guide](../../savem3/README.md#ac4-experiments).
[precompute_teacher.py](precompute_teacher.py) prepares features and embeddings for
a data bank. The single-file workflow below also requires the trained membrane decoder.

## Teacher contract

Supply a `uint8` stack of 1024 × 1024 sections in ZYX order, the full HQ-SAM
checkpoint and a trained [SAEM² decoder](../saem2/README.md).
The frozen HQ model supplies feature targets. The trained decoder supplies the boundary map.

~~~bash
python repro/savem3/export_teacher.py \
  --raw encoder_raw.h5 --checkpoint /models/sam_hq_vit_h.pth \
  --saem2-checkpoint /models/saem2_decoder.pth \
  --resolution 4 4 30 --output outputs/teacher.h5 --device auto
~~~

`--resolution` gives the encoder input spacing in XYZ nanometres.
`--offset` gives the input origin in XYZ voxels. The exporter halves the XY
dimensions and offsets and doubles XY spacing. In this example, the student
receives 8 × 8 × 30 nm data. The number of sections stays the same.

| HDF5 key | Shape | Type |
| --- | --- | --- |
| `raw` | `Z × 512 × 512` | `uint8` |
| `boundary` | `Z × 512 × 512` | `float32` |
| `features` | `32 × Z × 256 × 256` | `float32` |
| `embeddings` | `256 × Z × 64 × 64` | `float32` |

Check the root attributes for the student geometry, checkpoint provenance and
`complete=true`. An interrupted export leaves a `.partial` file. Finish the export
before starting training.

## Training

~~~bash
python repro/savem3/distill.py train --teacher outputs/teacher.h5 \
  --output outputs/student --ablation full --steps 200000 --batch 4 --device auto
~~~

Choose `bdy` for boundary loss, `bdy_embed` to add the deep embeddings or `full`
to include the 32 HQ feature channels as well. The loader reads patches directly
from HDF5. The default patch is `18 × 160 × 160` in ZYX order. Both XY dimensions
must be divisible by eight.

To continue an interrupted run, repeat the training command with
`--resume outputs/student/last.pt`. Keep the teacher path, loss selection, patch
size, batch size and learning rate unchanged. `--steps` specifies the total number
of updates.

For motion and smoothness losses, add `--secondary-weight 0.05 --epsilon 0.1`
and supply a `flow` dataset of shape `(2, Z-1, H/2, W/2)`, where `H` and `W`
refer to the student raw volume. The two components are in HQ feature pixels.
The motion loss compares `current(x-fx, y-fy, z)` with `previous(x, y, z-1)`
and excludes out-of-bounds samples.

## Inference and postprocessing

Use an independent raw block at student resolution. The raw reader accepts HDF5
(key `main` by default), TIFF and NumPy files. The student averages overlapping
windows and accumulates the complete output block in memory.

~~~bash
python repro/savem3/distill.py infer --raw test_raw.h5 \
  --checkpoint outputs/student/last.pt --output outputs/boundary.h5 --device auto
./repro/env/run_postprocess.sh repro/savem3/distill_postprocess.py \
  --affs outputs/boundary.h5 --input-kind boundary --out-dir outputs/post --method both
~~~

To inspect the teacher block itself, pass `--raw outputs/teacher.h5 --raw-key raw`.
For the [pretrained student](../../models/README.md), replace `--checkpoint PATH`
with `--models ../SAvEM3-models` and use
`--patch 18 144 144 --overlap 6 48 48 --channels-last-3d`.

## Segmentation outputs

Watershed produces fragments in each XY section. A 2D multicut then merges
fragments within each section. With `--method both`, WaterZ and a local 3D
multicut independently group the same fragments across sections.

| File under `--out-dir` | Contents |
| --- | --- |
| `seg_lmc.hdf` | Instances from a local 3D multicut on the region adjacency graph |
| `seg_waterz_t0.3.hdf`, `seg_waterz_t0.4.hdf`, `seg_waterz_t0.5.hdf` | Instances at each default WaterZ threshold |
| `fragments_ws.h5` | Watershed fragments with distinct IDs across sections |
| `seg_mc2d.hdf` | Fragments after the 2D multicut |
| `fragments.h5` | Input fragments for both 3D methods |
| `affinities.h5` | CZYX affinities to neighbours along −Z, −Y and −X |
| `report.json` | Geometry, settings and optional metrics when `--gt` is supplied |

Read `main` from an instance file to obtain `uint64` labels in ZYX order.
Positive IDs identify instances within the block. Zero denotes background.
Use `--thresholds` to change WaterZ merge thresholds. With `--skip-2d-mc`,
`fragments.h5` contains the watershed result and `seg_mc2d.hdf` is omitted.

See the [evaluation guide](../evaluate/README.md) for dense labels and skeletons.
