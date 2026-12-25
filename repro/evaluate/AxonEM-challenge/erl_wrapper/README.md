# AxonEM ERL wrapper

Use the [ERL command](../../README.md#erl) from the repository root.
The entry point [erl.py](../../erl.py) loads the graph and resolution,
converts physical coordinates to voxel indices and calls this wrapper.

## Input conventions

- Supply nonnegative integer instance IDs in ZYX order. Use a TIFF stack
  or an HDF5 file with a `main` dataset or a single dataset.
- Use consecutive zero-based node IDs. Each node needs a `skeleton_id` and
  `x`, `y` and `z` coordinates in physical units. All sampled nodes must lie
  inside the segmentation.
- Store the graph and ZYX voxel sizes as consecutive objects in one trusted
  pickle file. The optional non-neuron mask must match the instance volume.
- Use `--num-chunk` for HDF5 slabs when the complete prediction is too large
  to load at once. The lookup table retains 64-bit instance IDs.

## Modules

| Module | Responsibility |
| --- | --- |
| [data_io.py](data_io.py) | Read and write volumes and sequential pickle objects |
| [networkx_lite.py](networkx_lite.py) | Represent an AxonEM graph with array-backed node and edge data |
| [eval_erl.py](eval_erl.py) | Sample instance IDs with `compute_segment_lut` and score runs with `compute_erl` |
| [skeleton.py](skeleton.py) | Generate skeletons from labels with the optional Kimimaro dependency |

## Generate a reference from labels

The [native environment](../../../env/README.md#native-postprocessing) includes Kimimaro.
Use an independently labeled volume on the prediction grid. Supply the actual
**ZYX** spacing of that volume in nanometres.

~~~bash
./repro/env/run_postprocess.sh repro/evaluate/AxonEM-challenge/erl_wrapper/skeleton.py \
  --seg-path gt.h5 --seg-resolution 30,8,8 --output-type erl --output-path gt_skel_stats.p
./repro/env/run_postprocess.sh repro/evaluate/erl.py \
  --seg outputs/post/seg_lmc.hdf --gt-stats gt_skel_stats.p
~~~

`--output-type erl` writes a NetworkX graph with physical vertex coordinates
followed by its resolution vector. The evaluator also accepts an AxonEM compact
graph. Inspect generated skeletons for disconnected components and missing
branches before reporting ERL.

[AxonEM provenance](../README.md) · [MIT license](../LICENSE)
