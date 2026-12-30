# Fish-X LC-NE Test window browser

Use the top selector to jump directly to a view. **Previous** and **Next**
cycle through the available views. Each process window keeps its own location,
prompts and review. A URL ending in `#window=N` opens view N, counting from zero.

[Launch modes](#start-the-fish-x-lc-ne-test-demo) · [Overview](#inspect-the-saved-overview-tracing) · [Neuron controls](README_interactive.md) · [Nucleus controls](README_nuclei.md) · [Models](#prediction-models) · [Custom data](#custom-manifests)

## Start the Fish-X LC-NE Test demo

[Install Probe-EM](INSTALL.md) and run one of these commands from the repository
root. Replace `--open` with `--prepare-only` to verify and extract the inputs
without starting a viewer. Reuse an output directory to resume your work.
Choose a new output directory to load the bundled traces in all three windows
while keeping your earlier reviews intact.

### 1. Bundled examples

~~~bash
python probe-em/scripts/demo_windows.py --dataset examples \
  --output-dir .cache/fish-x-review --open
~~~

This is the default. No data download is required. The overview includes the
complete LC labels and three raw patches. Place new prompts inside the green
`test_windows` boxes or open a process window. Each window contains
512 × 512 × 63 native voxels and one saved box.

| View | Process | Native Z range | Overview box | Opening Z |
| --- | --- | ---: | ---: | ---: |
| Test window 1 (LC 30003) | Sharp bend | 181–243 | 63 | 195 |
| Test window 2 (LC 30004) | Gentle slope | 1032–1094 | 80 | 1044 |
| Test window 3 (LC 30005) | Broad profile at the left edge | 1045–1107 | 41 | 1094 |

Start with **window 2** for a simple trace. The [window coordinates](../docs/DEMO_REGIONS.md)
give the distance from each soma and the angle of the process. Box 41 is
clipped in window 3 and remains complete in the overview.

### 2. Full dataset

[Download and extract the four volumes](../docs/LC_NE_TEST.md#2-full-dataset-from-hugging-face)
before opening the full overview.

~~~bash
python probe-em/scripts/demo_windows.py --dataset full \
  --data-root /data/Fish-X-LC-NE-Test --output-dir .cache/fish-x-review --open
~~~

This mode adds raw images throughout the overview and an editable nucleus
view. Switching between **Fish-X LC-NE Test overview** and **Fish-X LC-NE Test
nuclei** preserves the physical location and section. Each view retains its
own zoom, layers and review.

### 3. Nuclei with the raw overview scale

[Prepare the 32 × 32 × 30 nm raw scale and metadata](../docs/LC_NE_TEST.md#3-nucleus-segmentation-on-the-32-nm-overview).
The launcher supplies the LC labels and the three process windows.

~~~bash
python probe-em/scripts/demo_windows.py --dataset nuclei \
  --data-root /data/Fish-X-LC-NE-Test --output-dir .cache/fish-x-review --open
~~~

Click once at the center of each nucleus. The [nucleus queue](README_nuclei.md)
runs in the background. Press **C** to add ready masks to `nuclei_saved`
as separate IDs.

## Inspect the saved overview tracing

In the two neuron overviews, select **Overlay** and **Locate window** → **1**
to compare prediction and reference at box 63 on section 195. Select
**SAEM² · 3D** → **Go to addition** to visit section 197, then reopen the
menu and choose **Go to prompt** to return to the box. Open **Test
window 1 (LC 30003)** to examine the same process with local realignment.

The [saved trace](examples/fish_x_lc_ne/README.md#how-the-saved-trace-was-made)
uses 499 simulated prompts. It starts with 440 boxes and adds 39 boxes and
20 positive clicks for corrections. SAEM² P2 predicts the initial masks and
SAM2 Tiny tracks them across sections. The reference guided prompt placement
and selection of 3D completions offline. New prompts use the selected model
and leave the saved example unchanged.

The `lc - lc_GT` layer stays visible as you switch views. It shows each
soma and the branches outside the tested region in the corresponding
neuron color. Only the distal prediction changes when comparing it with
the pink reference. The other parts come from the original LC labels.

| Control | What to look for |
| --- | --- |
| **Prediction** | `saem2_prediction` labels and meshes for LC neurons 30001–30005 |
| **lc_GT** | Pink reference labels for the tested processes at least 30 µm from each soma center |
| **Overlay** | Prediction with a translucent reference |
| **Full LC** | Complete `lc` neurons, including their somata and proximal processes |
| **lcpre** and **lcsyn** | Independent labels and meshes for 29 and 800 segments, initially hidden |
| **479 boxes** and **20 points** | Saved `saem2_boxes` and `saem2_points` annotations |
| **SAEM² · 3D** | Method and added voxel count for the selected prompt. **Go to addition** appears when a prompt contributed new voxels during completion. |
| **Locate a prompt** | Center on a saved input, step with the arrows and use **Fit** to zoom out |
| **Locate window** | Jump to the overview box associated with a process window |
| **Show nuclei** | Read-only example with 600 centers and 599 labels |

The overview uses the dataset's existing alignment. Local windows apply
their supplied fields by default. **R** toggles the field for images,
labels and prompts together. Use `--no-align-z` to start with it disabled.
See [local realignment](docs/alignment.md) for field and mesh settings.

## Trace a neuron

In the XY panel, click inside a profile with **Points** on or draw a rectangle
with **Box** on. **Auto trace** queues one object per gesture. To combine
a box with corrections, turn it off, press **P** inside the target or **N**
on a neighbor, then press **I** for one section or **V** for the stack.
Use **D/F** to inspect the result and **C** to save completed objects.

[Interactive controls](README_interactive.md) covers the queue, propagation
range, saved coordinates and final acceptance. The overview reads a
512 × 512 field around each trace. Keep the prompts for one object in that
field and use independent traces for distant regions.

## Prediction models

The model selector is next to **Next**. The first prediction downloads and
checks the selected weights. The default cache is `~/.cache/probe-em/models/`.
Use `--model-dir PATH` for a shared or prepopulated cache.

| Model | `--model` | Checkpoint |
| --- | --- | --- |
| MicroSAM2 Tiny | `microsam2-tiny` | `hvit_t_cells.pt` |
| MicroSAM2 EM nuclei (Small) | `microsam2-em-nuclei` | `hvit_s_em_nuclei.pt` |
| SAM2 Tiny | `sam2-tiny` | `sam2_hiera_tiny.pt` |

MicroSAM2 Tiny is the default for nuclei and for neuron tracing without
local SAEM² weights. The [MicroSAM2 models](https://computational-cell-analytics.github.io/micro-sam/micro_sam.html#finetuned-models)
use percentile normalization. SAM2 Tiny uses the original SAM2 weights.
For a local copy of a preset, add `--checkpoint FILE`. For a custom SAM2
checkpoint, use `--checkpoint FILE --model-config CONFIG` without a preset.

Each view remembers its selection. Queued neuron jobs keep their original
model. Finish manual inference and pending confirmations before switching.
For nuclei, finish or stop active jobs first. **Retry** reruns an unconfirmed
center with the new model.

Hover over the model selector to see the device and runtime. Automatic
selection supports CUDA, Apple MPS and CPU. To switch between all three
models with [ONNX Runtime](docs/acceleration.md#export-onnx-encoders),
supply an encoder export for each. A single export limits the session to
the matching model.

### Local SAEM2 section models

[Install the SAEM² dependencies](INSTALL.md#optional-saem2-section-models)
and [place the decoders and HQ-SAM ViT-H encoder together](../models/README.md#installation).
For the saved example's P2 model, run the following command.

~~~bash
python probe-em/scripts/demo_windows.py --dataset examples \
  --emneuron-dir ../SAvEM3-models --model saem2-profile \
  --output-dir .cache/fish-x-saem2 --open
~~~

| Default menu (`--model`) | Section decoder |
| --- | --- |
| `saem2-profile` | P2 for Fish-X profiles, selected by default when available |
| `saem2-signed` | ZF2 for an initial point or box and C1 for multiple points |
| `saem2-recommended` | J4 for general EMNeuron sections |

For Fish-X boxes and general EM, a [partial installation](../models/README.md#combined-kit-or-partial-installation)
with P2 and J4 is sufficient. For repeated corrections on one section,
choose `saem2-signed`. Its second point activates C1, even if both points
are positive. See the [Fish-X comparison](../models/README.md#fish-x-corrections).

For native MiRA-ZF outlines, launch with `--model saem2-specialist` to
show standalone ZF2 in the menu. The correction preset still uses ZF2
for the first point or box.

Only complete presets appear. They share the float32 ViT-H encoder even
when SAM2 uses ONNX. The optional `--saem2-feature-cache PATH` reuses encoder
features across restarts. Allow about 24 MiB per distinct crop. Cache writes
stop when free disk space falls below 1 GiB.

### Tracing across EM sections

1. SAEM² predicts a mask on each section you mark.
2. SAM2 Tiny follows those masks through unmarked sections. The viewer
   computes a box around each proposed mask.
3. SAEM² segments each section at native resolution using that box.
   If outlines disagree, it can also use the proposed mask to refine the
   result. The viewer limits large one-sided expansions.

The default `--saem2-tracker auto` prefers SAM2 Tiny and falls back to the
selected SAM2 or MicroSAM2 model. Choose `--saem2-tracker microsam2-tiny`
to use MicroSAM2 explicitly. The `adjacent` option estimates motion between
neighbors, shifts the previous mask to place the next box and stops when the
profile loses overlap. For custom decoders, see [single-window SAEM²](docs/saem2.md).

## Display and session options

Views open in orthographic `4panel-alt` with visible axes. `showSlices=false`
hides slice planes in the 3D panel. GPU and system cache limits are **4 G**
and **8 G**. The viewer samples meshes near isotropic resolution while
preserving native sections.

- **Resume a review.** Reopen the same `--output-dir`. Saved objects and
  ready previews return. Save manual work with **C** before stopping Python.
- **Start empty.** Use `--no-starter-session` with a **new** output directory.
  Existing reviews take priority over the bundled examples.
- **Find your files.** [Neuron reviews](README_interactive.md#saved-results)
  and [nucleus reviews](README_nuclei.md#saved-results) have separate folders.
  A different crop of the same neuron uses a `region_<X>_<Y>_<Z>` subdirectory.
- **Manage caches.** Bundled data go under `OUTPUT/dataset/`. Requested
  overview chunks go under `OUTPUT/overview_cache/` or `--overview-cache PATH`.
  Use a fresh cache when replacing the source volumes. Only requested chunks
  are available offline.

## Custom manifests

Pass `--windows PATH` in place of `--dataset`. Use a separate output directory
for each custom manifest. The launcher resolves local paths relative to the
JSON file. Supply `schema_version` 1, an `initial_index` and a nonempty
`windows` array. See the [bundled manifest](examples/fish_x_lc_ne/windows.json).

| View | Required fields | Optional fields |
| --- | --- | --- |
| Overview | `kind` set to `overview`, `name`, `seg_path` | `raw_path`, `segments`, `image_layers`, `label_layers`, `visible_layers`, `test_windows_path` |
| Process | `name`, `local_dir`, positive integer `seed` | `kind` set to `roi`, `align_field`, `position_xyz`, `traced_ids`, `starter_session`, auxiliary layers |

A process directory contains matching `raw/` and `seg/` precomputed volumes.
Use absolute native voxels for `position_xyz`. Auxiliary layers must share
the raw grid. Map binary label-layer names to ID 1 colors with `colors`.
An ROI without a supplied field uses an estimated ECC field by default.

Overview layers must cover the same physical extent. The viewer derives
each window box from its `raw/info` and maps it to the overview grid.
A saved `test_windows_path` layer must match these dimensions and bounds.
A label-only overview uses the segmentation grid.
