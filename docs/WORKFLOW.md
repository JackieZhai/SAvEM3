# Training and inference

For immediate prediction, follow [the five-model quickstart](EMNEURON_INFERENCE.md).
This guide covers training a new SAEM² section model, exporting teacher
targets, fitting a SAvEM³ volume model and creating neuron instances.
Use the [training environment](DEPENDENCIES.md#training-environment) for the
first three steps.

## Data formats

| Data | Axis order | Meaning |
| --- | --- | --- |
| EM section | YX | Grayscale uint8, XY points measured from the top left |
| EM volume | ZYX | Grayscale uint8 |
| Boundary probability | ZYX or 1ZYX | 1 means membrane |
| Affinity | 3ZYX | Same-instance probabilities for the preceding Z, Y and X voxels |
| Instance labels | ZYX | Nonnegative integer IDs, 0 for background |
| HQ features | 32ZYX | Same physical field as the encoder input |
| Precomputed volumes | XYZ with optional channels | Physical XYZ resolution in nm and absolute voxel offset |

Use different instance IDs for independent 2D sections. Preserve the physical
origin when cropping or resampling. Convert boundary probabilities to nearest
neighbor affinities with `1 - max(boundary[p], boundary[p - e])`.

## Train SAEM²

Follow [data preparation](../repro/saem2/README.md) to create membrane targets,
instance records and matched embeddings. Train the [SAEM² decoder](../saem2/README.md#training)
on a split that keeps validation regions separate. The [data engine](../repro/data_engine/README.md)
supports configured CloudVolume layers. Record specimen, region, XY spacing
and section indices for each split.

When using EMNeuron, credit the [SegNeuron paper and original sources](../models/README.md#data-and-citations).
The MiRA-ZF stacks share tissue with [Fish-X](LC_NE_TEST.md).
Keep Fish-X labels for evaluation and account for [spatial overlap](../models/README.md#zebrafish)
when reporting transfer.

## Export teacher targets and train SAvEM³

Supply a grayscale uint8 volume with a 1024 × 1024 XY field and the actual
XYZ spacing of the encoder input. The following example starts at 4 × 4 × 30 nm.

~~~bash
python repro/savem3/export_teacher.py --raw encoder_raw.h5 \
  --checkpoint /models/sam_hq_vit_h.pth \
  --saem2-checkpoint /models/saem2_decoder.pth \
  --resolution 4 4 30 --output outputs/teacher.h5 --device auto
python repro/savem3/distill.py train --teacher outputs/teacher.h5 \
  --output outputs/student --steps 200000 --batch 4 --ablation full
~~~

The export contains 512 × 512 student raw and membranes, 256 × 256 HQ
features and 64 × 64 embeddings over the same physical extent. The student's
input grid in this example is 8 × 8 × 30 nm. A trained SAEM² decoder supplies
the membrane target. Motion regularization requires flow input.
See [distillation](../repro/savem3/README.md) for losses and checkpoint resume.

## Infer and postprocess

Use grayscale input at the student resolution. Select a new output directory
for each experiment. Run the second command through the
[native postprocessing launcher](../repro/env/README.md#native-postprocessing).

~~~bash
python repro/savem3/distill.py infer --raw test_raw.h5 --raw-key main \
  --checkpoint outputs/student/last.pt --output outputs/boundary.h5
./repro/env/run_postprocess.sh repro/savem3/distill_postprocess.py \
  --affs outputs/boundary.h5 --input-kind boundary --out-dir outputs/post
~~~

Watershed and a 2D multicut produce fragments in each section. The default
`--method both` runs WaterZ and a local 3D multicut independently on these
fragments. Use `outputs/post/seg_lmc.hdf` for the multicut labels or choose
one of the [WaterZ segmentations](../repro/savem3/README.md#segmentation-outputs).
[Prompt graph cut](../repro/graph_cut/README.md) can use the same fragments.
Evaluate instance IDs with the [dense or sparse metrics](../repro/evaluate/README.md).

## Export for Neuroglancer

Use the [Probe-EM environment](../probe-em/INSTALL.md). Set the resolution
and offset for this volume, choose an existing seed ID and use a new export
directory.

~~~bash
python probe-em/scripts/export_savem3.py --raw test_raw.h5 --raw-key main \
  --seg outputs/post/seg_lmc.hdf --resolution 8 8 30 --offset 0 0 0 \
  --output outputs/probe_roi --skeletonize --seed 1 \
  --checkpoint /models/sam2_checkpoint.pt --model-config sam2_hiera_t.yaml
~~~

Check the tracing budget and model paths in the generated configuration before
starting a trace.

~~~bash
python probe-em/scripts/run_probe_em.py --config outputs/probe_roi/trace_config.json
python probe-em/scripts/demo.py --local-dir outputs/probe_roi \
  --results-dir outputs/probe_roi/trace_results --seed 1
~~~

See [the script guide](../probe-em/scripts/README.md) for viewer options.
