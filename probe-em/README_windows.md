# Neuroglancer test windows

Use **Previous**, **Next** or the window selector in the top toolbar
to switch views. In an interactive view, choose the [prediction model](#prediction-models)
next to **Next**. **Open in tab** opens the current view separately. Click the
status text on the right to see prediction and local realignment details.

## Inspect the saved overview tracing

**Fish-X LC-NE Test overview** opens with one SAEM² prediction for processes
at least 30 µm from the soma center of each neuron, IDs 30001–30005. Both
`examples` and `full` include this tracing. The process windows keep their
own editable reviews.

| Control | What it shows |
| --- | --- |
| **Prediction** | The saved `saem2_prediction` labels and meshes, colored by neuron |
| **lc_GT** | Ground truth in pink, restricted to the tested processes at least 30 µm from each soma center |
| **Overlay** | The prediction with translucent `lc_GT` labels |
| **Full LC** | The five complete `lc` neurons in the prediction colors, including proximal processes |
| **lcpre** and **lcsyn** | Toggle each label volume and its 3D meshes independently. Both start hidden. |
| **688 boxes** and **2 points** | Independent visibility controls for the saved annotation layers |
| **Locate a prompt** | Center the XY section and 3D view on one saved input. Use the arrows to step through prompts and **Fit** to return to the overview. |
| **Locate window** | Choose **1**, **2** or **3** to center the overview on the saved box that intersects the corresponding green window. |

Choose **Overlay**, then **Locate window** → **1** to compare the
prediction with `lc_GT` at **LC 30003 · box 221 · z 212**. To inspect the
same box with local realignment, select **Test window 1 (LC 30003)** in
the top toolbar. In `examples`, raw EM is available in all three windows.
The `full` option provides raw EM at every saved prompt.
The overview keeps the 688 original boxes in `saem2_boxes` and the two
positive points in `saem2_points`. Each process window opens with one
`saem2_boxes` annotation. New input has its own layer for the active model.
The [interactive guide](README_interactive.md) explains how to add corrections.

## Trace a neuron

The overview and the process windows for **30003, 30004 and 30005** share
these controls. Use the XY panel
and zoom in until the target is distinct.

| Control | Action |
| --- | --- |
| **Points** | On by default. Click once inside a profile to place a positive point. Turn off to inspect without adding targets. |
| **Box** | Off by default. Turn on, drag across a profile and release to add a rectangle. Esc cancels the drag. Turn off to pan. |
| **Auto trace** | On by default. Each point click or completed box creates a separate queued object. Turn off to combine a box and multiple points on the same object. |
| **P / N** | Add positive or negative points to the manual object. |
| **I / V** | Predict the current section or trace the manual object in both Z directions. |
| **Queue** | Locate a trace, change its visibility, stop, retry, remove or confirm it individually. Masks and meshes appear as jobs finish. |
| **C** | Save completed previews and their prompts as separate objects. Jobs in progress continue. |
| **Y** | In a process window, combine the objects after two confirmations. Resolve the queue first. |

With **Points** and **Box** both on, a click places a point and a drag adds
one box. To refine a box with a negative point, turn **Auto trace** off,
draw the box, hover over the unwanted region, press **N** and inspect **I**.
Use **V** to extend the object and **C** to keep it. See
[interactive controls](README_interactive.md) for range selection, coordinates
and saved files. The [nuclei view](README_nuclei.md) uses positive centers
and a separate queue.

## Start the Fish-X LC-NE Test demo

Install [Probe-EM with SAM 2.1](INSTALL.md). Run the commands below from the
repository root. A local [SAEM² model bundle](#local-saem2-section-models)
enables P2 as the default for neuron tracing. Without the bundle, the viewer
starts with MicroSAM2 Tiny.

### 1. Bundled lc overview and three examples (default)

The repository includes the full `lc` segmentation and meshes, the three
`test_windows` bounding boxes, and all three process examples with their labels
and local fields in [examples/fish_x_lc_ne/](examples/fish_x_lc_ne/). The bundle
totals about 156 MiB, including the `lcpre` and `lcsyn` segmentations and
meshes. No dataset download or Hugging Face login is needed.
The launcher extracts and caches the data automatically.

```bash
python probe-em/scripts/demo_windows.py \
  --dataset examples \
  --output-dir .cache/fish-x-review --open
```

Omitting `--dataset` also selects `examples`. It starts at
**Fish-X LC-NE Test overview** with the saved tracing, `lc`, `test_windows`
and three native raw patches. New predictions require a position inside
one of the three green `test_windows` boxes. Each box has the same name as
its page in the selector. The saved SAEM² prompt boxes are pale yellow.

| Process window | Native Z range | Overview box | Opening section |
| --- | ---: | ---: | ---: |
| Test window 1 (LC 30003) | 181–243 | 221 | 212 |
| Test window 2 (LC 30004) | 1032–1094 | 460 | 1041 |
| Test window 3 (LC 30005) | 1045–1107 | 575 | 1094 |

All three [windows](../docs/DEMO_REGIONS.md) lie more than 30 µm from
their respective soma centers. Each follows one process through 63 sections.
A fresh review starts with [one saved object and one box](examples/fish_x_lc_ne/README.md#neuron-traces)
per window. The prediction and reference come directly from the overview.
Try window 2 for a gently sloping process and window 1 for a sharper bend.
In window 3, the local copy of box 575 ends at the left edge of the crop.
Use **R** to toggle local realignment for the raw image, labels and box together.

**Show nuclei** displays a read-only overlay
of 600 centers and 599 labels. You can show or hide the overlay while its
four segmentation scales and multiresolution meshes build locally on first use. Existing reviews take priority.
Use `--no-starter-session` with a new `--output-dir` to open a blank review.

### 2. Full dataset: overview and three examples

[Download and extract the full dataset](../docs/LC_NE_TEST.md#2-full-dataset-from-hugging-face)
from Hugging Face first, then point `--data-root` at the directory containing the
four extracted `zfishlc_*` volumes.

```bash
python probe-em/scripts/demo_windows.py \
  --dataset full --data-root /data/Fish-X-LC-NE-Test \
  --output-dir .cache/fish-x-review --open
```

This opens **Fish-X LC-NE Test overview**. The selector also includes the
three bundled examples and **Fish-X LC-NE Test nuclei**. Switch between
overview and nuclei to visit the same physical point. The viewer converts
XY coordinates between grids and keeps the same section. Each view retains
its zoom, layer visibility and review. The three process windows keep
independent positions.

The full overview adds whole-volume raw images for tracing. Both neuron
overviews support `lcpre` and `lcsyn`. Their 29 and 800 segments have meshes
computed at 32 × 32 × 30 nm. The nucleus view and the local process windows
omit both layers. The overview saves individual
crops on the 8 × 8 × 30 nm grid. Each trace uses a 512 × 512 XY crop around
its prompts. Keep the target and all prompts within that crop. Use separate
objects for distant regions. **Show nuclei** toggles the bundled example.

Each process window loads its supplied local field. **R** toggles local
realignment. **D/F** moves through Z, including while dragging. **P/N** adds
positive/negative points, **I** predicts a section, and **V** propagates through
the range set with **B/E**. See [interactive controls](README_interactive.md).
In a process window, `ground_truth` uses neutral gray (`#b0b0b0`), distinct from the first five object colors.

### 3. Nucleus segmentation on the overview

Select **Fish-X LC-NE Test nuclei** in the full demo. To start directly
in this view with only the raw volume, use `--dataset nuclei`.

```bash
python probe-em/scripts/demo_windows.py \
  --dataset nuclei --data-root /data/Fish-X-LC-NE-Test \
  --output-dir .cache/fish-x-review --open
```

Fresh reviews restore the editable nucleus example. The 600 centers map
to 599 saved labels because ID 388 belongs to 475. The separate
`nucleus_centers` and `nuclei_saved` layers preserve both centers of that
merge. Existing review directories remain intact.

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

Jobs continue while you visit any of the three process windows. See the
[nucleus guide](README_nuclei.md) for worker limits, manual batch submission
with **V**, and saved label editing.

## Prediction models

Use the model selector next to **Next** in any view. Each window keeps
its own selection. Queued neuron traces keep the model selected when
they were submitted. The nucleus view offers the three models below.

| Model | `--model` | Checkpoint file |
| --- | --- | --- |
| **MicroSAM2 Tiny** | `microsam2-tiny` | `hvit_t_cells.pt` |
| MicroSAM2 EM nuclei (Small) | `microsam2-em-nuclei` | `hvit_s_em_nuclei.pt` |
| SAM2 Tiny | `sam2-tiny` | `sam2_hiera_tiny.pt` |

The two [MicroSAM2 checkpoints](https://computational-cell-analytics.github.io/micro-sam/micro_sam.html#finetuned-models)
cover general microscopy (Tiny) and EM nuclei (Small). SAM2 Tiny uses the
original Meta SAM2 weights. MicroSAM2 sets contrast using the 2nd and 98th
percentiles of each channel, computed over one section or a block of sections.
Images keep their aspect ratio. Predictions return to the native grid.

Changing models keeps existing points, masks and meshes. Press **I** or **V**
to run the new model on the current process prompts. In the nuclei view,
choose **Queue → Retry** to recompute an unconfirmed center. Each completed
job shows which model produced it. Finish manual inference or a pending
confirmation before switching. In the nucleus view, finish or stop active
jobs first.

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

For neuron tracing with points and boxes, install the [optional dependencies](INSTALL.md#optional-saem2-section-models).
Install the [five-model package and shared encoder](../models/README.md#installation).
Point `--emneuron-dir` to the extracted folder. Run from the repository root.

```bash
python probe-em/scripts/demo_windows.py --dataset examples \
  --emneuron-dir ../SAvEM3-models --model saem2-profile \
  --output-dir .cache/fish-x-saem2 --open
```

**SAEM² P2** produced the saved Fish-X overview prediction. Each of the
three test windows shows one crop of that prediction. The four SAEM²
presets below use the same tracing controls.

| Starting model | Use |
| --- | --- |
| `saem2-profile` | P2 for Fish-X LC profiles from points or boxes |
| `saem2-signed` | ZF2 for one positive, C1 from the second point onward, including positive-only sets |
| `saem2-specialist` | ZF2 for native MiRA-ZF outlines |
| `saem2-recommended` | J4 for general EMNeuron sections |

With `--emneuron-dir` and the P2 weights present, omitting `--model`
selects `saem2-profile` for neurons. Only complete local SAEM² presets appear.
They share a float32 HQ-SAM ViT-H encoder even when SAM2 uses ONNX.
The loader checks weight hashes before inference. Supply SAEM² weights locally.

### Tracing across EM sections

**I** segments the current XY section from your points or box. **V** and
**Auto trace** extend the result along Z. SAM2 calls its tracking interface
a *video predictor*. Here, each frame is one XY section of the EM stack,
ordered by Z. The viewer reads those sections directly from the volume.

1. SAEM² predicts a mask on each section you mark.
2. SAM2 Tiny tracks those masks through the unmarked sections in the
   selected range. The viewer computes a bounding box for each proposed mask.
3. SAEM² segments each section at native resolution using that box. If
   the outlines disagree, it can also use the proposed mask as a prompt.

Inspect weak overlaps and gaps, especially near branches. The viewer
clips large one-sided expansions to the overlap with the proposed mask.

The default `--saem2-tracker auto` uses SAM2 Tiny when available and
falls back to the selected SAM2 or MicroSAM2 model. Tracker weights
download on first use. Choose `--saem2-tracker microsam2-tiny` for MicroSAM2.
With `--saem2-tracker adjacent`, the viewer estimates motion between adjacent
sections and shifts the preceding mask to place the next box. Tracking
stops in that direction if the profile loses overlap.

`--saem2-feature-cache /local/features` reuses encoder features across
restarts. Allow about 24 MiB per distinct crop, roughly 4.4 GiB for all
three windows. The cache is optional.
New cache writes stop below 1 GiB of free disk space.

For a custom decoder, see the [single-window guide](docs/saem2.md).

## Display and session options

Views start in the `4panel-alt` layout with orthographic projection and
visible axes. `showSlices=false` hides section planes in 3D. The default
Neuroglancer cache limits are **4 G** for GPU memory and **8 G** for system memory.

Process meshes use
near-isotropic sampling. The image sections retain their native resolution.
`--no-align-z` disables local realignment in process windows. The overview never applies an additional
local field to the already aligned dataset.

Automatic traces extend four sections on either side of the prompt by
default. **B/E** sets an inclusive range for subsequent traces. Use
**Queue → Reset B/E** to follow each new prompt again. The flags
`--propagate-radius` and `--propagate-max-slices` configure these limits.
The maximum defaults to 64 sections per trace.

Windows load on demand and retain separate points, sections, ranges, and objects
for the lifetime of the server process. Previous/Next wraps at either end.
`#window=N` selects a zero-based window in a saved URL. Restarting Python starts
new interactive sessions and reloads saved objects and their point layers from
the same output directory. Ready neuron previews resume with their prompts.
Use **Retry** for interrupted traces. Save manual work with **C** before
stopping the server. Nuclei mode restores centers, completed previews and
confirmed masks. Interrupted jobs restart automatically unless you launch with
`--no-nuclei-auto-run`. Stopped and failed jobs wait for **V** or **Retry**.

Process predictions and acceptance records in all dataset modes are stored under
`OUTPUT/neuron_30003/interactive/` through `OUTPUT/neuron_30005/interactive/`.
Reusing the output directory preserves saved objects when changing modes.
If the directory already holds a different crop of the same neuron, the
launcher keeps that review and places the new one under
`OUTPUT/neuron_<ID>/region_<X>_<Y>_<Z>/interactive/`, using the native origin.
Full and patch-only overview traces use separate review folders under
`OUTPUT/overview/`. Nucleus reviews use `OUTPUT/nuclei/interactive/`. Bundled data are cached under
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
to colors for ID 1.

Overview volumes must share a physical extent. ROI auxiliary volumes must share
the raw grid. Bounding boxes are derived from each ROI's `raw/info` and transformed
into the overview's voxel coordinates. A label-only overview uses the segmentation
grid. `test_windows_path` can supply a saved Neuroglancer annotation layer; its
boxes and dimensions must match those derived from the ROI caches. A supplied alignment field is loaded as-is;
without one, the viewer estimates an ECC field from that ROI.
