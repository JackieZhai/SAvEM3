# Fish-X LC-NE Test examples

The default Neuroglancer demo includes the LC segmentation, a saved overview
tracing of five neurons and three process windows. The windows cover neurons
**30003, 30004 and 30005**, each with 512 x 512 x 63 voxels at 8 x 8 x 30 nm.
Each archive contains raw images, instance labels, a binary reference mask, and
the supplied local realignment field. These three archives total about 46.8 MiB.

`lc.zip` contains the complete lc labels at all six resolutions and their
supplied neuron meshes, compressed to about 36 MiB. `test_windows.json` is a
Neuroglancer annotation layer with three green boxes in native dataset
coordinates. The box descriptions match the names in the window selector.
The window and nucleus reviews add about 32 MiB. The saved overview tracing
adds 18.3 MiB. The bundle totals about 156 MiB.

`lcpre.zip` and `lcsyn.zip` add about 22.3 MiB. Each contains six sharded
label scales and a mesh for every segment. Use **lcpre** for the 29
segments in that layer or **lcsyn** for the 800 segments in the other.
Both controls start off. The multiresolution Draco meshes use a
32 × 32 × 30 nm grid.

From the repository root, after [installation](../../INSTALL.md):

```bash
python probe-em/scripts/demo_windows.py --dataset examples --output-dir .cache/fish-x-review --open
```

The launcher verifies the archive hashes and extracts them under
`OUTPUT/dataset/`. Subsequent launches reuse matching files and repair missing
or damaged cached files. No dataset download or Hugging Face login is needed
for this option. The overview includes `lc`, `test_windows` and the three
native raw patches. Try a point or a box inside a patch, or select a
locally realigned process window. **Auto trace** queues one object per
gesture. Turn it off to combine a box and signed points, then press **V**.
The [model selector](../../README_windows.md#prediction-models) uses
SAEM² P2 when the local bundle is supplied and MicroSAM2 Tiny otherwise.

## Saved overview tracing

`overview_tracing.zip` contains one SAEM² prediction and the corresponding
ground truth for neurons 30001–30005. The overview loads the `ground_truth`
volume as `lc_GT`. It includes all labeled processes at least 30 µm from
each neuron’s soma center, including portions missed by the prediction.
The `lc` layer shows the complete neurons. Both bundled tracing volumes
share the native 8 × 8 × 30 nm grid, six resolutions and multiresolution
meshes starting at 32 × 32 × 30 nm.

The `saem2_boxes` layer contains 688 one-section boxes. The `saem2_points`
layer contains two positive points. In `prompts.json`, each box is
`[neuron, x0, y0, z, x1, y1]` with exclusive upper XY bounds. Each point
is `[neuron, x, y, z]`. Coordinates are absolute voxel indices. The
[overview controls](../../README_windows.md#inspect-the-saved-overview-tracing)
let you locate a prompt and switch between prediction and reference.

## Neuron traces

`starter_session.zip` contains one editable object per window. Its mask
is a native crop of the saved SAEM² overview prediction. The corresponding
binary target is cropped independently from `lc_GT`. Each process spans
all 63 sections and intersects one overview box, shown in `saem2_boxes`.
The viewer creates a manual point layer only when you place a point.

| Window | Neuron | Overview box | Box Z | Saved mask voxels | Reference voxels |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 30003 | 221 | 212 | 236,213 | 232,139 |
| 2 | 30004 | 460 | 1041 | 137,701 | 128,452 |
| 3 | 30005 | 575 | 1094 | 715,600 | 745,868 |

Box numbers are one-based indices into `prompts.json` in the overview
archive. The local annotation for box 575 stops at the left edge of window 3.
The full box remains in the overview and in the object's `source_boxes_xyxyz`
metadata. Each saved mask retains the original prediction, including voxels
outside the reference. Running a new trace from the box alone can produce
a different result because the local window covers less tissue.
The [window guide](../../../docs/DEMO_REGIONS.md) gives native bounds
and describes how to compare each object with its reference.

## Nuclei

`nuclei_session.zip` contains 600 MicroSAM2 EM nuclei (Small) mask crops
and their centers at 32 × 32 × 30 nm. The saved review has 599 labels
because ID 475 includes component 388. Both centers remain in
`nucleus_centers`. **Show nuclei** loads the example into the overview.
The viewer builds four segmentation scales and multiresolution meshes
locally. Choose the [nuclei option](../../README_nuclei.md) for an
editable review with raw data.

## Review files and source data

Existing reviews take priority. If a neuron already has a review at another
origin, a `region_<X>_<Y>_<Z>` subdirectory keeps the new crop separate.
Use `--no-starter-session` with a new `--output-dir` to start without saved objects.
The full dataset option uses the same three starter reviews. See the
[interactive controls](../../README_interactive.md) to trace another object or
accept/save a combined result.

The three windows use native voxels from `zfishlc_raw` and `zfishlc_lc` in the
[Fish-X LC-NE Test dataset](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test).
`manifest.json` records the dataset revision, the source volumes and the
bundled archive hashes. `windows.json` defines the three boxes and their initial views.
To support native Windows filesystems, lc mesh filenames use percent encoding
on disk. `info` records `probe_em_filename_encoding: "percent"`. The local server
maps standard Neuroglancer mesh URLs to these files, including its chunk cache.
See the [dataset options](../../../docs/LC_NE_TEST.md) to download
whole-volume raw images and standalone label volumes.

The examples are distributed under [Apache-2.0](../../../LICENSE). Reference
labels cover selected neurons and are not exhaustive annotations of the tissue.


## Use the raw example

From the repository root, [extract a section and a volume](../../../docs/EMNEURON_INFERENCE.md#example-inputs)
from neuron 30003 with `python -m repro.emneuron.example .cache/fish-x-inputs`.
For attribution and source revisions, see [Fish-X](../../../docs/LC_NE_TEST.md#citation).
