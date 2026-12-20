# Evaluation and sparse ROI inference

For mask IoU, membrane Dice and click simulations, see the
[model evaluation](../../models/README.md#evaluation). The commands here
evaluate instance segmentations and skeletons. Start with
[postprocessing](../savem3/README.md#inference-and-postprocessing).

## Dense instance metrics

~~~bash
./repro/env/run_postprocess.sh repro/evaluate/dense_eval.py \
  --gt gt.h5 --preds post/seg_lmc.hdf post/seg_waterz_t0.5.hdf --names MC WaterZ
~~~

The H5 dataset is `main`. GT and prediction must have equal shapes and nonnegative
integer labels; GT label 0 is ignored. Outputs are VoI split, merge, total, and
adapted Rand error; lower is better. `--preds` and `--names` accept spaces or commas.
Paper reference values printed afterward are comparison targets, not computed results.

## Sparse ROIs

`sparse_eval.py` runs tiled inference with the original student and stitches local coordinates.

~~~json
{"chunks": [{"offset": [0, 0, 0], "size": [64, 512, 512]},
            {"offset": [48, 0, 0], "size": [64, 512, 512]}]}
~~~

~~~bash
python repro/evaluate/sparse_eval.py --roi chunks.json --raw raw_student.h5 \
  --ckpt outputs/student/last.pt --out-dir outputs/sparse
python repro/evaluate/sparse_eval.py --roi chunks.json --stitch-only --out-dir outputs/sparse
~~~

Offsets and sizes are ZYX indices into the supplied raw array. Outputs include
`chunk_NNNN.h5`, `boundary.h5`, `coverage.h5`, and `report.json`. The stitched
origin is the component-wise minimum chunk offset. Uncovered voxels have
boundary probability 1 and coverage 0; do not evaluate them as neuron interiors.

The current implementation reads local raw ROIs and stitches in memory, with a
default 128M-voxel limit. It is not a remote petabyte executor. Oracle ROI generation,
global instance stitching, and target-neuron extraction still require experiment-specific
data and strategies.

## ERL

[erl.py](erl.py) uses the [bundled AxonEM wrapper](AxonEM-challenge/erl_wrapper/)
and trusted `gt_*_skel_stats.p` skeleton statistics. The wrapper reads
pickled data. Use the [native environment](../env/README.md#native-postprocessing).

~~~bash
./repro/env/run_postprocess.sh repro/evaluate/erl.py \
  --seg instances.h5 --gt-stats gt_skel_stats.p
~~~

For an installation without the bundled wrapper, point `SAVEM3_AXONEM_ROOT`
at the external `erl_wrapper` directory. The reference resolution is ZYX
in nm. Skeleton coordinates use int64 to support values above 65535.
Use `erl_approx.py` only for exploratory checks. Report ERL from the official
wrapper. See the [local patch notes](AxonEM-challenge/LOCAL_PATCHES.md).
