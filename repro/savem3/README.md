# SAvEM³ teacher export, distillation, and postprocessing

Start with the [pretrained 3D neuron segmentation example](../../docs/EMNEURON_INFERENCE.md#volume)
to generate instance labels from a raw EM volume. Follow [training and inference](../../docs/WORKFLOW.md)
to create a student from a trained SAEM² teacher.

| Entry point | Input | Output |
| --- | --- | --- |
| `export_teacher.py` | 1024² raw ROI, HQ-SAM, trained SAEM² decoder | Three aligned teacher targets in H5 |
| `distill.py train` | Teacher H5 | `last.pt` with model, optimizer, RNG, configuration, and provenance |
| `distill.py infer` | Student-resolution raw and checkpoint | Boundary-probability H5, `main:ZYX` |
| `distill_postprocess.py` | Boundary probabilities or affinities | Fragments, affinities, WaterZ/MC instances, and report |
| `precompute_teacher.py` | Configured data bank | Separate embedding/feature H5 and optional TIFF; no boundary target |
| `gen_ablation_cfg.py` | AC4 configuration | Boundary, embedding, feature and flow ablations |

## Teacher contract

Teacher H5 contains `raw:ZYX uint8`, `boundary:ZYX float32`,
`features:32ZYX float32`, and `embeddings:256ZYX float32`. Their XY size ratio
is `8:8:4:1`. Root attributes record physical resolution, voxel offset, provenance,
and completion. A `.partial` file is an unfinished export and must not be used for training.

HQ features and membrane predictions come from separately loaded modules: frozen
HQ features retain their pretrained source, while the membrane head uses trained
SAEM² weights. `export_teacher.py --resolution` describes the input encoder raw,
not the output student raw.

## Training

~~~bash
python repro/savem3/distill.py train --teacher outputs/teacher.h5 \
  --output outputs/student --ablation full --steps 200000 --batch 4 --device auto
python repro/savem3/distill.py train --teacher outputs/teacher.h5 \
  --output outputs/student --ablation full --steps 200000 --batch 4 \
  --resume outputs/student/last.pt
~~~

`bdy` trains only boundary loss; `bdy_embed` adds deep embeddings; `full` also
aligns 32 HQ channels. Remaining shallow student channels learn through boundary loss.
The default patch is `18×160×160`; custom XY dimensions must be divisible by 8.
Targets are read as H5 patches rather than copying the whole feature volume to GPU memory.
Resume requires matching teacher path, loss selection, patch, batch, and learning rate.

Enable secondary losses with `--secondary-weight 0.05 --epsilon 0.1` and provide
`flow:(2,Z-1,Hraw/2,Wraw/2)` in HQ-feature pixel units. The convention aligns
`current(x-fx,y-fy,z)` with `previous(x,y,z-1)`. Out-of-bounds samples are excluded
from motion loss; epsilon is an explicit experiment parameter. An arbitrary optical-flow
estimator is not automatically equivalent to the paper's dual-scale cross-correlation method.

## Inference and postprocessing

Pass `--models ../SAvEM3-models` for the verified all-source student or
`--checkpoint PATH` for a custom fit. For the [five-model release](../../models/README.md),
the evaluation settings are `--patch 18 144 144 --overlap 6 48 48 --channels-last-3d`.
The command below uses the student trained in this guide.

~~~bash
python repro/savem3/distill.py infer --raw outputs/teacher.h5 --raw-key raw \
  --checkpoint outputs/student/last.pt --output outputs/boundary.h5
./repro/env/run_postprocess.sh repro/savem3/distill_postprocess.py \
  --affs outputs/boundary.h5 --input-kind boundary --out-dir outputs/post --method both
~~~

Sliding-window inference averages overlaps and pads edges. It accumulates the full
ROI in memory and is intended for demo/experiment blocks, not petabyte scheduling.
The student remains `savem3/model/model_superhuman.py::UNetST_PNI`.

Reusing teacher raw above checks connectivity of the software pipeline only.
Use independent student-resolution test ROIs for evaluation. H5/TIFF/NPY inputs
can be passed to `--raw`; the default H5 key is `main`.

## Segmentation outputs

The script applies watershed within each XY section, then uses a 2D multicut
to merge fragments within that section. With `--method both`, WaterZ and
the local 3D multicut independently group the same fragments across Z.
Each method produces its own instance labels.

| File under `--out-dir` | Contents |
| --- | --- |
| `seg_lmc.hdf` | 3D neuron instances from a Kernighan–Lin multicut on the local region adjacency graph |
| `seg_waterz_t0.3.hdf`, `seg_waterz_t0.4.hdf`, `seg_waterz_t0.5.hdf` | Alternative 3D segmentations at the default WaterZ merge thresholds |
| `fragments_ws.h5` | Watershed fragments with distinct IDs across sections |
| `seg_mc2d.hdf` | Fragments after the 2D multicut |
| `fragments.h5` | Fragments passed to the 3D methods |
| `affinities.h5` | Neighbor affinities in CZYX order with channels for −Z, −Y and −X |
| `report.json` | Input, geometry, processing settings and optional metrics from `--gt` |

Read the HDF5 dataset `main` in a 3D segmentation file to obtain a
`uint64` array in ZYX order. Each positive ID identifies a predicted
neuron instance within that volume. Zero is reserved for background.
The historical filename `seg_lmc.hdf` denotes a local multicut without
lifted edges.

Use `--thresholds` to set the WaterZ thresholds. To skip the 2D multicut,
pass `--skip-2d-mc`. In that case, `fragments.h5` contains the watershed
fragments and the script omits `seg_mc2d.hdf`.
