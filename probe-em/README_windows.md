# Neuroglancer test windows

Use **Previous**, **Next** or the window selector in the **SAEM² and SAvEM³** toolbar
to switch views. In an interactive view, choose the [prediction model](#prediction-models)
next to **Next**. **Open in tab** opens the current view separately. Click the
status text on the right to see prediction and local realignment details.

In the five process windows, **New object (C)** saves the current object and its
point layers before starting another in a new color. **Accept/save (Y)** combines
the window's objects after two confirmations. In the [nuclei view](README_nuclei.md),
**Confirm all (C)** saves all completed previews as separate labels in one layer.
The matching keys work inside the viewer.

## Start the Fish-X LC-NE Test demo

Install [Probe-EM with SAM 2.1](INSTALL.md). Run the commands below from the
repository root. All three options default to **MicroSAM2 Tiny**.

### 1. Bundled lc overview and five examples (default)

The repository includes the full `lc` segmentation and meshes, the five
`test_windows` bounding boxes, and all five process examples with their labels
and local fields in [examples/fish_x_lc_ne/](examples/fish_x_lc_ne/). The bundle
totals about 114 MiB. No dataset download or Hugging Face login is needed.
The launcher extracts and caches the data automatically.

```bash
python probe-em/scripts/demo_windows.py \
  --dataset examples \
  --output-dir .cache/fish-x-review --open
```

Omitting `--dataset` also selects `examples`. It starts at
**Fish-X LC-NE Test overview**, showing `lc` and `test_windows`, followed by the
five locally realigned examples. Raw images are available within each example;
the full option supplies whole-volume raw and context images.

Fresh output directories load the [bundled starter session](examples/fish_x_lc_ne/README.md):
eight saved objects and 55 annotation points across the five process windows.
Masks, object colors, visibility, camera views, and propagation ranges are restored.
The next object receives a new color. Existing reviews take priority. To start
without saved objects, add `--no-starter-session` and use a new `--output-dir`.

### 2. Full dataset: overview and five examples

[Download and extract the full dataset](../docs/LC_NE_TEST.md#2-full-dataset-from-hugging-face)
from Hugging Face first, then point `--data-root` at the directory containing the
seven extracted `zfishlc_*` volumes:

```bash
python probe-em/scripts/demo_windows.py \
  --dataset full --data-root /data/Fish-X-LC-NE-Test \
  --output-dir .cache/fish-x-review --open
```

This starts at **Fish-X LC-NE Test overview**, followed by the same five bundled
examples. Full volumes must be extracted before launch; the viewer does not
download them in the background. Keep the Python server running while using
any option.

The full overview shows the whole cropped dataset, neuron meshes, and named boxes
for the five process windows. Mito, syn, ves, lcpre, and lcsyn are available only
in the overview and start hidden. Click a layer tab to change its visibility.
Choose a process window for interactive prediction.

Each process window loads its supplied local field. **R** toggles local
realignment. **D/F** moves through Z, including while dragging. **P/N** adds
positive/negative points, **I** predicts a section, and **V** propagates through
the range set with **B/E**. See [interactive controls](README_interactive.md).
`ground_truth` uses neutral gray (`#b0b0b0`), distinct from the first five object colors.

### 3. Nucleus segmentation on the overview

Use the extracted raw volume with `--dataset nuclei`:

```bash
python probe-em/scripts/demo_windows.py \
  --dataset nuclei --data-root /data/Fish-X-LC-NE-Test \
  --output-dir .cache/fish-x-review --open
```

Click successive nucleus centers in the **32 x 32 x 30 nm** slice panels, or
press **P** at each center. Predictions run in the background with two workers by
default. Each finished mask and mesh appears in its own color. All points stay
in one `nucleus_centers` layer. Open **Queue** to find a center and use
**Hide** or **Show** to compare its mask and mesh with nearby predictions.
Use **Hide flagged** or **Show flagged** to toggle all partial previews,
possible duplicates and failed center markers together.
**Confirm all (C)** saves completed previews,
including hidden ones, in one `nuclei_saved` layer. Each nucleus keeps its
queue ID as its segment label. The viewer chooses among four segmentation
scales and streams mesh detail as you zoom.
Press **C** again to add later batches. To correct a split, open **Merge IDs**,
click the nucleus to keep, then click the other saved nucleus. Review the
direction and confirm. Both centers stay in the shared point layer.

Jobs continue while you visit any of the five process windows. See the
[nucleus guide](README_nuclei.md) for worker limits, manual batch submission
with **V**, and saved label editing.

## Prediction models

Use the model selector next to **Next** in a process window or the nuclei
view. Each window keeps its own selection while the server is running.
The overview for `examples` and `full` is for browsing and has no model selector.

| Model | `--model` | Checkpoint file |
| --- | --- | --- |
| **MicroSAM2 Tiny** (default) | `microsam2-tiny` | `hvit_t_cells.pt` |
| MicroSAM2 EM nuclei (Small) | `microsam2-em-nuclei` | `hvit_s_em_nuclei.pt` |
| SAM2 Tiny | `sam2-tiny` | `sam2_hiera_tiny.pt` |

The two [MicroSAM2 checkpoints](https://computational-cell-analytics.github.io/micro-sam/micro_sam.html#finetuned-models)
cover general microscopy (Tiny) and EM nuclei (Small). SAM2 Tiny uses the
original Meta SAM2 weights. MicroSAM2 uses per-channel
2nd and 98th percentiles for contrast, computed over one image or a video
block. Frames keep their aspect ratio. Predictions return to the native grid.

Changing models keeps existing points, masks and meshes. Press **I** or **V**
to run the new model on the current process prompts. In the nuclei view,
choose **Queue → Retry** to recompute an unconfirmed center. Each completed
job shows which model produced it. Finish or stop pending predictions and
complete or cancel any save confirmation before switching models.

Weights download on the first prediction and pass a SHA-256 check before
loading. The cache defaults to `~/.cache/probe-em/models/`. Use `--model-dir PATH`
to share a cache or supply the named files offline. You can also pair a preset
with `--checkpoint FILE` for a local copy of its official weights. For a custom
SAM2 checkpoint, use `--checkpoint FILE --model-config CONFIG` without a preset.

Hover over the model selector or expand the status text to see the device and
runtime. Automatic mode selects CUDA, Apple MPS or CPU. For [ONNX Runtime](docs/acceleration.md#export-onnx-encoders),
export all three models together to keep switching enabled. A single-model
export restricts the session to its matching model.

### Local SAEM2 section models

For point-guided review of Fish-X processes, install the [optional dependencies](INSTALL.md#optional-saem2-section-models).
Install the [five-model package and shared encoder](../models/README.md#installation).
Point `--emneuron-dir` to the extracted folder. Run from the repository root.

```bash
python probe-em/scripts/demo_windows.py --dataset examples \
  --emneuron-dir ../SAvEM3-models --model saem2-signed \
  --output-dir .cache/fish-x-saem2 --open
```

Open a **process** window. Place at least one positive point with **P**, add
negative points with **N** if needed, and press **I** to predict this section.
Each run uses all current points. The status shows the decoder used. Switch
models and press **I** again to compare on the same points. Use **C** to save
an object. The prediction metadata records the preset, actual decoder and both
weight checksums.

| Starting model | Use |
| --- | --- |
| `saem2-profile` | P2 for one interior point on a Fish-X LC profile |
| `saem2-signed` | ZF2 for one positive, C1 from the second point onward, including positive-only sets |
| `saem2-specialist` | ZF2 for native MiRA-ZF outlines |
| `saem2-recommended` | J4 for general EMNeuron sections |

Omit `--model` to start with MicroSAM2 Tiny. Only complete local SAEM² presets
appear in the process selector. They share one HQ-SAM ViT-H encoder and use
PyTorch in float32 even when SAM2 uses ONNX. Weights are checked against the
expected SHA-256 values before loading. No SAEM² weights download automatically.
Use SAM2 or MicroSAM2 for **V** propagation and for the nucleus overview. For
boxes, see the [section prediction commands](../docs/EMNEURON_INFERENCE.md).
For a custom decoder, see the [single-window guide](docs/saem2.md).

## Display and session options

Views use `4panel-alt`, visible axes, and `showSlices=false`. Process meshes use
near-isotropic sampling; the image sections retain their native resolution.
`--no-align-z` disables local realignment in process windows. The overview never applies an additional
local field to the already aligned dataset.

In process windows without a starter session, the initial propagation range extends four sections
to either side of the current section. Set `--propagate-radius` and
`--propagate-max-slices` to change it; the
window browser's maximum defaults to 64. Model settings are described in the
[runtime guide](docs/acceleration.md).

Windows load on demand and retain separate points, sections, ranges, and objects
for the lifetime of the server process. Previous/Next wraps at either end.
`#window=N` selects a zero-based window in a saved URL. Restarting Python starts
new interactive sessions and reloads saved objects and their point layers from
the same output directory. Unfinished active process-window annotations are not
automatically restored. Nuclei mode restores centers, completed previews and
confirmed masks. Interrupted jobs restart automatically unless you launch with
`--no-nuclei-auto-run`. Stopped and failed jobs wait for **V** or **Retry**.

Process predictions and acceptance records in all dataset modes are stored under
`OUTPUT/neuron_30001/interactive/` through `OUTPUT/neuron_30005/interactive/`.
Reusing the output directory preserves saved process objects when changing modes.
Nucleus reviews use `OUTPUT/nuclei/interactive/`. Bundled data are cached under
`OUTPUT/dataset/`. To prepare them
without starting a viewer or loading a model, use `--prepare-only` in place of
`--open`.

Requested overview chunks are cached under
`OUTPUT/overview_cache/`, or `--overview-cache /local/cache`. Use a new cache
when replacing source data. A partial chunk cache is not a complete offline copy.

## Custom manifests

Use `--windows PATH` instead of `--dataset` for a custom manifest. Existing
`demo/windows.json` and `demo/windows.roi-only.json` manifests from the Hugging
Face package remain supported. Custom manifests save reviews under
`OUTPUT/window_NNN/interactive/`; keep their output directory separate from
the supplied dataset options.

`demo_windows.py` accepts a JSON object with `schema_version: 1`, `initial_index`,
and a nonempty `windows` array. All local paths resolve relative to the manifest.

| Entry | Required fields | Optional fields |
| --- | --- | --- |
| Overview | `kind: "overview"`, `name`, `seg_path` | `raw_path`, `segments`, `image_layers`, `label_layers`, `visible_layers`, `test_windows_path` |
| Process ROI | `name`, `local_dir`, positive integer `seed` | `kind: "roi"`, `align_field`, `position_xyz`, `traced_ids`, `starter_session`, auxiliary layers |

An ROI's `local_dir` contains matching `raw/` and `seg/` precomputed volumes.
`position_xyz` uses absolute native voxel coordinates. `image_layers` and
`label_layers` map layer names to precomputed paths; `visible_layers` lists
initially visible auxiliary layers. ROI `colors` maps binary label-layer names
to colors for ID 1. Mito/syn/ves names are restricted to overview entries.

Overview volumes must share a physical extent. ROI auxiliary volumes must share
the raw grid. Bounding boxes are derived from each ROI's `raw/info` and transformed
into the overview's voxel coordinates. A label-only overview uses the segmentation
grid. `test_windows_path` can supply a saved Neuroglancer annotation layer; its
boxes and dimensions must match those derived from the ROI caches. A supplied alignment field is loaded as-is;
without one, the viewer estimates an ECC field from that ROI.
