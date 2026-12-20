# Neuroglancer test windows

Use **Previous**, **Next** or the window selector in the **SAEM² and SAvEM³** toolbar
to switch views. In an interactive view, choose the [prediction model](#prediction-models)
next to **Next**. **Open in tab** opens the current view separately. Click the
status text on the right to see prediction and local realignment details.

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
totals about 115.5 MiB. No dataset download or Hugging Face login is needed.
The launcher extracts and caches the data automatically.

```bash
python probe-em/scripts/demo_windows.py \
  --dataset examples \
  --output-dir .cache/fish-x-review --open
```

Omitting `--dataset` also selects `examples`. It starts at
**Fish-X LC-NE Test overview** with `lc`, `test_windows` and the three
native raw patches. Only prompts inside one yellow box have raw data in
this mode. Select a process window for a closer view with local realignment.

Fresh directories load [six P2 traces](examples/fish_x_lc_ne/README.md)
with 16 points and 7 boxes. **Show nuclei** displays a read-only overlay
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

This starts at **Fish-X LC-NE Test overview**, followed by the same three bundled
examples. Keep the Python server running while using any option.

The full overview shows the whole cropped dataset, neuron meshes, and named boxes
for the three process windows. The `lcpre` and `lcsyn` label layers are
available only in the full overview and start hidden. Click a layer tab to change its visibility.
The whole raw volume is available for tracing. The overview saves individual
crops on the 8 × 8 × 30 nm grid. Each trace uses a 512 × 512 XY crop around
its prompts. Keep the target and all prompts within that crop. Use separate
objects for distant regions. **Show nuclei** toggles the bundled example.

Each process window loads its supplied local field. **R** toggles local
realignment. **D/F** moves through Z, including while dragging. **P/N** adds
positive/negative points, **I** predicts a section, and **V** propagates through
the range set with **B/E**. See [interactive controls](README_interactive.md).
`ground_truth` uses neutral gray (`#b0b0b0`), distinct from the first five object colors.

### 3. Nucleus segmentation on the overview

Use the extracted raw volume with `--dataset nuclei`.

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
they were submitted. The nucleus overview offers the three video models.

| Model | `--model` | Checkpoint file |
| --- | --- | --- |
| **MicroSAM2 Tiny** | `microsam2-tiny` | `hvit_t_cells.pt` |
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

Start with **SAEM² P2** to use the decoder that produced the six saved
traces. **I** uses all manual prompts on the current section.
**V** and **Auto trace** use native section predictions as anchors. SAM2
Tiny propagates these anchors and proposes a box on each additional
section. SAEM² predicts a native mask for each box. If the outlines
disagree, the decoder can also use the tracked shape as a dense prompt.
A large one-sided expansion is clipped to the overlap with the proposal.
Inspect sections with low overlap or a missing proposal.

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

The default `--saem2-tracker auto` uses SAM2 Tiny when available and
otherwise the selected video backend. SAM2 weights download on first use.
Choose `--saem2-tracker microsam2-tiny` to use MicroSAM2 for proposals or
`--saem2-tracker adjacent` to estimate motion and propagate boxes between
neighboring sections without video weights. The latter stops a direction
when the profile loses overlap. `--saem2-feature-cache /local/features`
enables reuse of encoder features across restarts. Allow about 24 MiB per
distinct crop, roughly 4.4 GiB for all three windows. The cache is optional.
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
Reusing the output directory preserves saved process objects when changing modes.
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
