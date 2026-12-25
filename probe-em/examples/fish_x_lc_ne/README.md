# Fish-X LC-NE Test examples

The repository includes a label overview, a saved SAEM² trace for five LC
neurons, three raw process windows and a nucleus review. No Hugging Face
login or dataset download is needed for these examples.

After [installing Probe-EM](../../INSTALL.md), run from the repository root.

~~~bash
python probe-em/scripts/demo_windows.py --dataset examples \
  --output-dir .cache/fish-x-review --open
~~~

Select **Overlay** and **Locate window** → **2** to inspect a process.
Open the matching test window to compare the original and locally realigned
sections with **R**. See [overview controls](../../README_windows.md#inspect-the-saved-overview-tracing)
or [trace another object](../../README_interactive.md).

## Bundle contents

The launcher verifies archive hashes, extracts into `OUTPUT/dataset/` and
reuses matching files. The nine ZIPs occupy about 156 MiB in total.

| File | Contents |
| --- | --- |
| `neuron_30003.zip`, `neuron_30004.zip`, `neuron_30005.zip` | Three 512 × 512 × 63 crops with raw images, instance labels, a binary reference and a local realignment field |
| `lc.zip` | Complete neuron labels at six scales and the LC meshes |
| `lcpre.zip`, `lcsyn.zip` | Six sharded scales and multiresolution meshes for 29 and 800 segments, respectively |
| `overview_tracing.zip` | SAEM² prediction, matching reference, boxes and positive points |
| `starter_session.zip` | One editable neuron object per window |
| `nuclei_session.zip` | Nucleus centers and compressed mask crops |
| [windows.json](windows.json) · [test_windows.json](test_windows.json) | Initial views and green window annotations in native coordinates |

The overview includes raw images only inside the three green windows. For
whole-volume access, follow the [full dataset instructions](../../../docs/LC_NE_TEST.md#2-full-dataset-from-hugging-face).

## Saved overview tracing

The `saem2_prediction` and `lc_GT` layers share an 8 × 8 × 30 nm grid, six
resolutions and multiresolution meshes starting at 32 × 32 × 30 nm.
`lc_GT` includes the annotated processes at least 30 µm from each soma
center for neurons 30001–30005, including regions missed by the prediction.
The `lc` layer includes each entire neuron.

In `prompts.json`, the 688 boxes use `[neuron, x0, y0, z, x1, y1]` with
exclusive upper XY bounds. The two positive points use `[neuron, x, y, z]`.
Coordinates are absolute voxel indices. Neuroglancer displays the annotations
in `saem2_boxes` and `saem2_points`.

## Neuron traces

Each saved object is the native crop of the overview prediction. Its
`ground_truth` layer is cropped independently from `lc_GT`. All three
processes span 63 sections and intersect one overview box each.

| Window | Neuron | Overview box | Box Z | Saved mask voxels | Reference voxels |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 30003 | 221 | 212 | 236,213 | 232,139 |
| 2 | 30004 | 460 | 1041 | 137,701 | 128,452 |
| 3 | 30005 | 575 | 1094 | 715,600 | 745,868 |

Box numbers count from one. The local annotation for box 575 is clipped
at the left edge of window 3. The full box remains in the overview and
the object's `source_boxes_xyxyz` metadata. Running from the local box
alone can yield a different mask because the window covers less tissue.
See the [native bounds and process angles](../../../docs/DEMO_REGIONS.md).

## Nuclei

The saved MicroSAM2 EM nuclei (Small) review contains 600 centers at
32 × 32 × 30 nm. ID 475 includes component 388, leaving 599 labels.
Both points remain in `nucleus_centers`. **Show nuclei** displays the
read-only example in a neuron overview. The [editable nucleus view](../../README_nuclei.md)
builds four segmentation scales and multiresolution meshes locally.

## Review files and source data

The launcher preserves existing reviews. Use `--no-starter-session` with a
new output directory to start empty. A different crop of the same neuron
uses its own `region_<X>_<Y>_<Z>` subdirectory.

The [manifest](manifest.json) records archive checksums, source volumes
and the revision of [Fish-X LC-NE Test](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test).
Mesh filenames that contain reserved Windows characters use percent encoding.
The local server maps the standard mesh URLs to these files.

To use the raw example outside the viewer, [extract a section and a volume](../../../docs/EMNEURON_INFERENCE.md#example-inputs)
with `python -m repro.emneuron.example .cache/fish-x-inputs`.

## License and citation

The examples use the [Apache-2.0 license](../../../LICENSE). The reference
covers selected neurons only. See [Fish-X attribution](../../../docs/LC_NE_TEST.md#citation)
when reporting results.
