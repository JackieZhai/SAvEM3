# Probe-EM command-line tools

Run from the repository root in the [viewer environment](../INSTALL.md).
Use `python probe-em/scripts/<script>.py --help` for all options.

## Open a viewer

| Script | Use it for |
| --- | --- |
| [demo_windows.py](demo_windows.py) | [Fish-X LC-NE Test](../README_windows.md) or a custom manifest of precomputed volumes |
| [demo.py](demo.py) | [One local cache](../README_interactive.md#standalone-session), optionally with a completed fragment trace |
| [verify_traces_neuroglancer.py](verify_traces_neuroglancer.py) | Annotating the segment IDs that belong to a neuron |

The bundled demo includes the overview and three process windows. Add
`--prepare-only` in place of `--open` to validate the input archives offline.

~~~bash
python probe-em/scripts/demo_windows.py --dataset examples \
  --output-dir .cache/fish-x-review --open
~~~

## Export a segmented volume

[export_savem3.py](export_savem3.py) converts a grayscale uint8 volume and
nonnegative instance IDs from ZYX arrays to XYZ precomputed volumes.
Supply the actual XYZ resolution in nanometers and absolute XYZ voxel offset.
The arrays must share a grid. HDF5 keys default to `main`. For an aligned
teacher bundle use `--raw-key raw`.

~~~bash
python probe-em/scripts/export_savem3.py \
  --raw raw.h5 --seg instances.hdf --resolution 8 8 30 --offset 0 0 0 \
  --output .cache/exported-roi --skeletonize --seed 1 \
  --checkpoint /models/sam2_checkpoint.pt --model-config sam2_hiera_t.yaml
~~~

The output contains `raw/`, `seg/` and `manifest.json`. With
`--skeletonize` it includes skeletons and `traced_skeletons.json`.
Choose a real foreground ID with a skeleton. Supplying the checkpoint
and seed also writes `trace_config.json` for a bounded run.

## Cache precomputed regions

Use [cache_regions.py](cache_regions.py) when the raw and segmented data are
already in CloudVolume. Supply local paths or URIs for single-channel mip-0
volumes. In `regions.json`, list nonoverlapping regions in absolute XYZ voxels.

~~~json
[
  {"name": "branch", "offset": [512, 512, 64], "shape": [512, 512, 63]}
]
~~~

~~~bash
python probe-em/scripts/cache_regions.py --raw-path /data/raw \
  --seg-path /data/seg --regions regions.json --output-dir .cache/regions
~~~

Use a unique directory name per region and at most 128 million voxels per
region. The tool writes `<name>/cache/`, a local alignment field and
`region.json` with source coordinates, checksums and a suggested seed.
It favors central, uncut skeletons with interior endpoints. If the region has
no suitable seed, choose a larger or differently placed crop and a fresh
output directory. Reruns verify completed caches before reuse.

## Review a fragment trace

[run_probe_em.py](run_probe_em.py) follows neighboring segments from a
seed ID. See [configuration](../configs/README.md) for the input paths,
limits and resume behavior.

~~~bash
python probe-em/scripts/run_probe_em.py --config .cache/exported-roi/trace_config.json
python probe-em/scripts/snapshot_trace.py \
  --source .cache/exported-roi/trace_results/1_results_sam \
  --output-dir .cache/trace-review
~~~

After the worker stops, [snapshot_trace.py](snapshot_trace.py) copies the
last error-free checkpoint to a new directory. It reports accepted IDs,
pending work and uncertain candidates in `review.json`. Add `--check-topology`
to recheck candidates using the source segmentation. Resume from the
original run directory.

After [annotating the reference IDs](../configs/README.md#configure-segment-review),
use [evaluate_tracing.py](evaluate_tracing.py) for a segment-set report.

~~~bash
python probe-em/scripts/evaluate_tracing.py --seg-path .cache/exported-roi/seg \
  --gt-folder gt_labels --results-dir .cache/exported-roi/trace_results \
  --suffix sam --output-dir .cache/trace-metrics
~~~

## Compare methods and runtimes

| Tool | Measurement |
| --- | --- |
| [evaluate_local_gt.py](evaluate_local_gt.py) | [Mask Dice, IoU, precision and recall](../docs/local-ground-truth.md) against local instance labels |
| [compare_alignment.py](compare_alignment.py) | [Registration comparison](../docs/sofima.md) on pixels shared by the unregistered, ECC and SOFIMA views |
| [sofima_worker.py](sofima_worker.py) | Isolated worker launched by the [SOFIMA adapter](../probe_em/sofima_registration.py) |
| [export_sam2_onnx.py](export_sam2_onnx.py) | [FP32 or CPU INT8 encoder export](../docs/acceleration.md#export-onnx-encoders) |
| [benchmark_sam2_runtime.py](benchmark_sam2_runtime.py) | Encoder timing, propagation timing and prediction agreement on a fixed crop |

For coordinate conventions, mesh sampling and session state, see the
[Python module guide](../probe_em/README.md).
