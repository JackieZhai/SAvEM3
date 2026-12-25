# Prompt-guided graph cut

Use image features and prompted masks to score contacts between EM fragments.
This module follows the fragment-merging approach in SAvEM³ and draws on
[SAM-Graph](https://github.com/zju3dv/SAM-Graph) for distance-transform
point prompts and mask selection.

## Inputs

Prepare [fragments and affinities](../savem3/README.md#segmentation-outputs)
from the same region as the [teacher bundle](../savem3/README.md#teacher-contract).
Keep the fragment IDs identical in every step.

| Input | Dataset | Layout |
| --- | --- | --- |
| `fragments.h5` | `main` | ZYX integer labels with distinct IDs across sections |
| `affinities.h5` | `main` | CZYX probabilities for the preceding Z, Y and X voxels |
| `teacher.h5` | `features` | 32-channel HQ features over the same physical field |
| `teacher.h5` | `raw` | Grayscale ZYX images aligned with the labels |

## Compute edge evidence

Run from the repository root in the training environment with a
[full HQ-SAM checkpoint](../../sam-hq/README.md).

~~~bash
python repro/graph_cut/prompt_graph_cut.py \
  --fragments outputs/post/fragments.h5 --feats outputs/teacher.h5 --feats-key features \
  --img outputs/teacher.h5 --img-key raw --checkpoint sam-hq/pretrained_checkpoint/sam_hq_vit_h.pth \
  --device auto --out-dir outputs/graph
~~~

The script interpolates features to the label grid and computes a mean
feature vector per fragment. `node_feats.h5` uses the original IDs as
dataset names. `edge_feats.json` uses `"u,v"` keys for cosine similarity
and optional overlap measurements.

By default, the script erodes each mask by one pixel. If a thin mask
disappears, it uses the original. `--prompt-mode points` selects interior
points by distance transform. `--no-prompt-iou` runs the cosine-only variant.

For each edge, the script compares both predicted masks on the same target
section. It weights their overlap by the product of prediction confidences.
`n_sections` counts the sections contributing evidence.

## Merge fragments

Run one or both commands with the [native environment](../env/README.md#native-postprocessing).

~~~bash
./repro/env/run_postprocess.sh repro/graph_cut/lmc_prompt.py \
  --fragments outputs/post/fragments.h5 --affs outputs/post/affinities.h5 \
  --edge-feats outputs/graph/edge_feats.json --out-dir outputs/prompt
./repro/env/run_postprocess.sh repro/graph_cut/waterz_iou.py \
  --fragments outputs/post/fragments.h5 --affs outputs/post/affinities.h5 \
  --edge-feats outputs/graph/edge_feats.json --out-dir outputs/prompt
~~~

- **Local multicut** writes `seg_lmc_prompt.hdf`. Higher similarity raises
  the cost of cutting a contact. `--w-cos` and `--w-iou` default to 1.
  `--w-ioa` and `--w-iob` default to 0. The graph contains local contacts only.
- **WaterZ** writes `seg_waterz_iou_t<value>.hdf` per threshold. It boosts
  directional affinities at the actual interface of the two fragments
  and aggregates them using the median histogram quantile.

Tune thresholds on validation tissue. Use the [instance metrics](../evaluate/README.md)
on an independent region for the final comparison.
