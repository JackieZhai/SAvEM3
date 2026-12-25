# Prepare SAEM² section records

Use this path to train a decoder on paired membrane masks and frozen
image features. For existing checkpoints, go directly to
[section prediction](../../docs/EMNEURON_INFERENCE.md#single-section).
Run commands from the repository root in the
[training environment](../../docs/DEPENDENCIES.md#training-environment).

## Weights

Place `sam_vit_h_4b8939.pth` and `sam_vit_h_maskdecoder.pth` in
`sam-hq/pretrained_checkpoint/`. The [full HQ-SAM checkpoint](../../sam-hq/README.md#checkpoints)
supplies features during preprocessing. Link the base SAM files once.

~~~bash
./repro/saem2/link_pretrained.sh
~~~

## Matched sections and features

Choose two nonoverlapping regions from the [configured data bank](../data_engine/README.md).
The example below uses `snemi` for training and `ac3` for validation. Both
exports must use the same XY spacing and centered 1024 × 1024 field.

~~~bash
export SAVEM3_DATA_ROOT=/data/em-bank
python repro/saem2/make_record2d.py --datasets snemi,ac3 --xy-nm 4
python repro/savem3/precompute_teacher.py --datasets snemi,ac3 --xy-nm 4 \
  --write-tif --checkpoint /models/sam_hq_vit_h.pth --device auto
~~~

The exporters map `snemi` to `SNEMI` and `ac3` to `AC3` for the section
directories. Each file uses a zero-based, five-digit section number.

| Directory under `SAVEM3_DATA_ROOT` | Contents |
| --- | --- |
| `prepared_segments_mul_mem/<name>/` | Binary membrane TIFFs, positive on membranes |
| `prepared_embedding/<name>/embed/` | 64 × 64 × 256 image embeddings |
| `prepared_embedding/<name>/embed_interm_0/` | Intermediate ViT features, 64 × 64 × 1280 for ViT-H |

The feature exporter also writes channel-first HDF5 arrays under
`$SAVEM3_DATA_ROOT/data/AC3-AC4_new/` or `--out-dir`. These use the configured source
name, for example `snemi_features.h5`. The training command below reads
the section TIFFs.

## Create training records

Use the **directory names** from the previous step. Supply whitespace-separated
names after `--train` and `--valid`. Each split gets its own JSON file.

~~~bash
python saem2/json2d_create.py --train SNEMI --valid AC3 \
  --output-dir "$SAVEM3_DATA_ROOT/splits"
DEVICE=cuda ./repro/saem2/run_train.sh \
  --record-train "$SAVEM3_DATA_ROOT/splits/record2d_train.json" \
  --record-valid "$SAVEM3_DATA_ROOT/splits/record2d_test.json"
~~~

[json2d_create.py](../../saem2/json2d_create.py) labels 8-connected interiors
larger than 0.01% of the section. It writes `prepared_segments_mul_2d/<name>/`
and maps each dataset and section to the retained IDs. Keep the records
with the generated labels. If you omit `--valid` and train from a single
record, the loader reserves the last tenth of each volume for validation.
That mode requires at least ten sections per volume.

See [training settings and checkpoints](../../saem2/README.md#training)
for device, batch size and output options.

## Segment a membrane slab

[segment_slab.py](segment_slab.py) takes one or more directories containing
`postprocess_inputs.npz`. Each archive needs a ZYX `boundary` probability
array, a matching Boolean `valid` mask and a three-integer `seed_zyx` inside
that mask. Use the [native launcher](../env/README.md#native-postprocessing).

~~~bash
./repro/env/run_postprocess.sh repro/saem2/segment_slab.py --input /data/slab
~~~

Slice watershed and a local 3D multicut produce `saem2_multicut/segmentation_zyx.npy`.
The seed selects a single instance in `selected_xyz.npy`. Check `status.json`
for the outcome. Each run requires a fresh output subdirectory.
