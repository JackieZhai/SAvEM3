# Prepare EM volumes for training

The data engine reads local precomputed volumes described in
[location.py](../../sam-hq/train/utils/location.py). Set `SAVEM3_DATA_ROOT`
to the absolute directory containing the data bank. [common.py](common.py)
resolves layer paths, XYZ voxel bounds and physical resolution. Source
reads require the requested chunks to exist.

## Select the input and output layers

Choose the operations your dataset needs. Each writes a separate result.
Check the paths used by the next stage before switching from original
volumes to derived layers.

| Tool | Purpose | Output |
| --- | --- | --- |
| [resample_to_8nm.py](resample_to_8nm.py) | Change XY spacing while retaining Z spacing | Sibling layers suffixed by the target spacing, such as `8nm` |
| [mask_myelin_glia.py](mask_myelin_glia.py) | Apply dataset-specific excluded labels and optional myelin or defect masks | Clean labels and a validity mask with suffix `_clean` |
| [realign_cremi.py](realign_cremi.py) | Estimate translations between adjacent CREMI sections | Image and label layers with suffix `_al` and a displacement array |
| [sam_refine.py](sam_refine.py) | Refine eroded masks using HQ-SAM | `seg_refine` and a JSONL list of low-IoU masks for review |
| [unify_iter.py](unify_iter.py) | Update boundaries of matched labels above the IoU threshold | `seg_unified` |
| [select_training_set.py](select_training_set.py) | Collect source IDs by imaging method and volume quota | A section-to-ID record and a sampling manifest |

## Example commands

Run from the repository root in the [training environment](../../docs/DEPENDENCIES.md#training-environment).
Use configured dataset names and replace the checkpoint path with your local file.

~~~bash
export SAVEM3_DATA_ROOT=/data/em-bank
python repro/data_engine/resample_to_8nm.py --datasets snemi,ac3 --target 8
python repro/data_engine/sam_refine.py --datasets snemi \
  --checkpoint /models/sam_hq_vit_h.pth --device auto
python repro/data_engine/unify_iter.py --datasets snemi --seg-layer seg \
  --pred-layer seg_refine --out-layer seg_unified --iou-threshold 0.7
~~~

The refinement command reads the configured `img` and `seg` layers.
It converts CloudVolume XY planes to YX images, assigns overlapping predictions
by confidence and lists masks with IoU below 0.5 for manual review.
The unification command keeps unmatched labels and updates accepted
boundaries. `seg_refine` and `seg_unified` resolve to the original
segmentation path with `_refine` and `_unified` appended.

## Prepare matched sections

Use the same `--xy-nm` for [membrane targets](../saem2/README.md#matched-sections-and-features)
and [encoder features](../savem3/README.md). Both use a centered 1024 × 1024
field at 4 nm by default. For 8 nm inputs, pass 8 to both commands and
choose a region covering at least 8.192 µm on each XY axis.

Check exclusions and keep training and validation tissue separate. Source
segment IDs can differ from connected-component IDs derived from membrane
TIFFs. For decoder training with those TIFFs, [generate the records from the
same masks](../saem2/README.md#create-training-records).
