# Fish-X LC-NE Test in Neuroglancer

Use the top bar to switch between the overview and three cropped windows.
Each crop keeps its own position, prompts and results.

## Start the Fish-X LC-NE Test demo

[Install the viewer](INSTALL.md) and run a command below from the repository root.
Reuse the same `--output-dir` to resume a review.

### 1. Bundled examples

~~~bash
python probe-em/scripts/demo_windows.py --output-dir .cache/fish-x-review --open
~~~

This default mode includes the saved traces and raw EM inside the three
marked regions. You can explore them without downloading data or weights.

### 2. Full dataset

[Restore the full dataset](../docs/LC_NE_TEST.md#2-full-dataset-from-hugging-face)
to trace anywhere in the volume and edit nuclei. Switching between the neuron
and nucleus overviews preserves your physical location.

~~~bash
python probe-em/scripts/demo_windows.py --dataset full --data-root /data/Fish-X-LC-NE-Test --output-dir .cache/fish-x-review --open
~~~

### 3. Nuclei with the raw overview scale

For [nucleus tracing](README_nuclei.md), you only need the
[raw overview scale and metadata](../docs/LC_NE_TEST.md#3-nucleus-segmentation-on-the-32-nm-overview).

~~~bash
python probe-em/scripts/demo_windows.py --dataset nuclei --data-root /data/Fish-X-LC-NE-Test --output-dir .cache/fish-x-review --open
~~~

## Inspect the saved overview tracing

Choose **Overlay** to compare traces with the reference for neurites at
least 30 µm from each soma center. **Locate window** centers the overview
on a crop. **Show nuclei** displays the saved nucleus masks.

To inspect a [3D completion](examples/fish_x_lc_ne/README.md#how-the-saved-trace-was-made),
select a saved prompt and open **SAEM² · 3D**. When available, **Go to addition**
shows the extension and **Go to prompt** returns to the input.

## Trace a neuron

1. Open a crop. In the XY panel, click inside a neurite with **Points** on,
   or enable **Box** and drag around the cross-section.
2. Follow the preview with **D/F**. Press **R** to toggle
   [local realignment](docs/alignment.md), enabled by default in the crops.
3. Press **C** to save ready traces as separate objects. For corrections,
   turn off **Auto trace** and [refine one object](README_interactive.md#refine-one-object).

## Prediction models

Each window remembers its model. The first prediction downloads the selected
SAM2 or MicroSAM2 weights to `~/.cache/probe-em/models/`. Use `--model-dir PATH`
for a shared or prepopulated cache.

| Model | `--model` | Checkpoint |
| --- | --- | --- |
| MicroSAM2 Tiny (default) | `microsam2-tiny` | `hvit_t_cells.pt` |
| MicroSAM2 EM nuclei (Small) | `microsam2-em-nuclei` | `hvit_s_em_nuclei.pt` |
| SAM2 Tiny | `sam2-tiny` | `sam2_hiera_tiny.pt` |

Use `--checkpoint FILE` for a local copy. For a custom SAM2 model, supply
`--checkpoint FILE --model-config CONFIG` without a preset. Hover over the
selector to check the device. See [CPU, CUDA, MPS and ONNX options](docs/acceleration.md).

### Local SAEM2 section models

[Install SAEM²](INSTALL.md#optional-saem2-section-models) and point
`--emneuron-dir` at your [model directory](../models/README.md#installation).
Only models with the required weights appear.

| Task | `--model` | Decoder |
| --- | --- | --- |
| Fish-X point or box | `saem2-profile` | P2, selected by default when installed |
| Correct a profile with several points | `saem2-signed` | ZF2 first, then C1 from the second point on the same section |
| General EM | `saem2-recommended` | J4 |

For native MiRA-ZF outlines, launch with `--model saem2-specialist` to show
standalone ZF2. See the [decoder comparison](../models/README.md#fish-x-corrections).

### Tracing across EM sections

SAEM² outlines the marked sections. SAM2 Tiny tracks the masks and supplies
a box for SAEM² to refine on each intervening section. The default tracker
falls back to the available SAM2 or MicroSAM2 model.

Use `--saem2-tracker microsam2-tiny` to choose MicroSAM2 or
`--saem2-tracker adjacent` to estimate motion without a second model.
For custom weights, see [single-section SAEM²](docs/saem2.md).

## Display and session options

- To validate and extract inputs without opening the viewer, replace `--open` with `--prepare-only`.
- To start empty, use `--no-starter-session` with a new output directory.
- To find saved data, see [neuron reviews](README_interactive.md#saved-results) or [nucleus reviews](README_nuclei.md#saved-results).
- To cache full-volume chunks elsewhere, set `--overview-cache PATH`. Use a fresh cache when replacing the source volumes.

## Custom manifests

Pass `--windows PATH` in place of `--dataset` and use a separate output
directory. Paths are relative to the JSON file. Set `schema_version` to 1
and supply an `initial_index` and a nonempty `windows` array.
See the [example manifest](examples/fish_x_lc_ne/windows.json).

| View | Required fields | Optional fields |
| --- | --- | --- |
| Overview | `kind` set to `overview`, `name`, `seg_path` | `raw_path`, `segments`, `image_layers`, `label_layers`, `visible_layers`, `test_windows_path` |
| Crop | `name`, `local_dir`, positive integer `seed` | `kind` set to `roi`, `align_field`, `position_xyz`, `traced_ids`, `starter_session`, auxiliary layers |

A crop needs matching `raw/` and `seg/` precomputed volumes. Use absolute
native voxels for `position_xyz`. Auxiliary layers must share the raw grid.
The viewer estimates an ECC alignment field if none is supplied.

Overview layers must cover the same physical extent. The viewer maps each
crop's `raw/info` bounds to the overview grid. A supplied `test_windows_path`
must match those bounds.
