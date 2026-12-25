# Evaluating 3D neuron segmentations

Choose a metric that matches the reference data. Dense labels support voxel-wise
comparisons. Skeletons support expected run length (ERL), which measures how far
one can follow a neuron through the predicted segmentation. For prompt-based
mask IoU and membrane Dice, see [model evaluation](../../models/README.md#evaluation).

Run these commands from the repository root. The instance examples use files
from [3D postprocessing](../savem3/README.md#segmentation-outputs).

## Dense instance metrics

Provide equal-size ZYX arrays of nonnegative integer IDs in HDF5 (`main`), TIFF
or NumPy format. The evaluator ignores voxels with reference label zero.

~~~bash
./repro/env/run_postprocess.sh repro/evaluate/dense_eval.py \
  --gt gt.h5 --preds outputs/post/seg_lmc.hdf outputs/post/seg_waterz_t0.5.hdf \
  --names MC WaterZ
~~~

Each row reports the split and merge components of variation of information,
their sum and the adapted Rand error. Lower values are better. Omit `--names`
to use filenames, or provide one name per prediction in the same order.
Both lists accept spaces or commas.

## Sparse ROIs

Use [sparse_eval.py](sparse_eval.py) in the training environment to predict
membranes in selected regions of a local raw volume. Save the region list as
`chunks.json`. Offsets and sizes are in ZYX voxels relative to the raw array.

~~~json
{
  "chunks": [
    {"offset": [0, 0, 0], "size": [64, 512, 512]},
    {"offset": [48, 0, 0], "size": [64, 512, 512]}
  ]
}
~~~

~~~bash
python repro/evaluate/sparse_eval.py --roi chunks.json --raw raw_student.h5 \
  --ckpt outputs/student/last.pt --out-dir outputs/sparse
~~~

The script writes `chunk_NNNN.h5` per region, averages overlaps into `boundary.h5`
and records the number of predictions per voxel in `coverage.h5`. The stitched
origin in `report.json` is the minimum offset along each axis. Exclude voxels
with zero coverage from evaluation. They have a fill probability of one.

To repeat stitching, keep the same region order and use the existing output directory.

~~~bash
python repro/evaluate/sparse_eval.py --roi chunks.json --stitch-only --out-dir outputs/sparse
~~~

The raw volume and stitched result must fit in memory. `--max-voxels` limits
the bounding volume of the stitched result to 128 million voxels by default.
Run [postprocessing](../savem3/README.md#inference-and-postprocessing) on the
boundary map to obtain instances.

## ERL

If your reference consists of instance labels, [generate reference skeletons](AxonEM-challenge/erl_wrapper/README.md#generate-a-reference-from-labels) first.
Use [erl.py](erl.py) with the [native environment](../env/README.md#native-postprocessing)
and the [bundled AxonEM evaluator](AxonEM-challenge/README.md).
Only load skeleton statistics from a trusted source. Python pickle files can
execute code when loaded.

~~~bash
./repro/env/run_postprocess.sh repro/evaluate/erl.py \
  --seg outputs/post/seg_lmc.hdf --gt-stats gt_skel_stats.p
~~~

`--gt-stats` must contain two consecutive pickle objects. The first is a skeleton
graph with `skeleton_id` and physical `x`, `y`, `z` coordinates on each node.
The second is a vector of voxel sizes in **ZYX** order. Use nanometres for
both objects to obtain ERL in nanometres. Align the graph origin to the
segmentation before evaluating a crop. Higher ERL means longer correct runs.

| Option | Purpose |
| --- | --- |
| `--num-chunk 8` | Read an HDF5 prediction in eight Z slabs to reduce peak memory |
| `--gt-mask mask.h5` | Identify non-neuronal voxels on the same grid |
| `--merge-threshold 50` | Set the minimum overlap count used for merge detection |
| `--erl-intervals 0-20000-40000-150000` | Report the overall result and results by skeleton length |

Set `SAVEM3_AXONEM_ROOT` only when using a separate compatible `erl_wrapper`
directory. See [the wrapper guide](AxonEM-challenge/erl_wrapper/README.md)
for graph conventions and volume formats.
