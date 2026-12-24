# Interactive segmentation

Use the [Fish-X LC-NE Test window browser](README_windows.md) to trace
neurons in the overview or any of the three process windows. The
[nucleus workflow](README_nuclei.md) has its own queue and controls.

## Trace with a point or a box

Zoom in on the XY panel. In the bundled overview, work inside one of the
three green `test_windows` boxes. Pale yellow boxes show saved tracing
prompts. The full overview has raw data throughout the volume.

1. With **Points** on, click inside a profile. With **Box** on, press at
   one corner, drag across the profile and release at the opposite corner.
   The two switches are independent. If both are on, clicks place points
   and drags draw boxes. **Esc** cancels a box. Turn **Box** off to pan.
2. With **Auto trace** on, each gesture queues a separate object. Keep
   placing prompts while earlier objects run. Each mask and its mesh
   appear as a preview. Open **Queue** to locate, show, hide, stop, retry,
   remove or confirm individual traces.
3. Press **C** to save ready previews, including hidden ones. Running jobs
   continue. The next object has its own ID, color and prompt history.

**Points** and **Auto trace** start on. **Box** starts off. Turn **Points**
off to inspect the image without adding an object on each click.

## Refine one object

Turn **Auto trace** off to combine several clicks and a box. Draw a box,
press **P** over the target and **N** over an unwanted neighbor. Press
**I** to inspect this section. Correct the boundary with more points and
rerun **I**, or press **V** to trace the volume. **P/N** always add manual
points, even with automatic tracing enabled. Each prompted section needs
a positive point or a box. Use at most one box per object on a section.

| Action | Key |
| --- | --- |
| Add a positive or negative point at the cursor | **P / N** |
| Predict the current section or trace the prompted sections | **I / V** |
| Previous or next Z section, including while panning | **D / F** |
| Set the first or last section of an inclusive range | **B / E** |
| Request cancellation of active predictions | **X** |
| Undo the last manual prompt, or remove the latest queued object when no manual edits remain | **U** |
| Keep ready objects and a valid manual preview as separate objects | **C** |
| Toggle local realignment in a process window | **R** |
| Combine saved objects in a process window | **Y**, then **Enter** twice |

Hover over the target in the XY panel when pressing **P/N**. Letter keys
use no modifier unless shown. The active object's color identifies its
positive points and boxes. Negative points stay royal blue for every object,
including after saving. Moving between sections keeps manual prompts
together. Press **C** after **I** or **V** to retain
the result and start another manual object.

## Volume propagation

The default range extends up to four sections on either side of the
prompted sections. **B/E** sets fixed bounds for subsequent traces.
Include all prompted sections and stay within the available raw data.
The window browser permits 64 sections per trace by default. Each process
window contains 63. Use **Queue → Reset B/E** to follow the prompts again.

The overview reads an 8 × 8 × 30 nm crop up to 512 × 512 pixels around
the prompts. Keep the prompts for one trace within this field of view.
A process window uses its local realignment when enabled. The frame is
fixed when the job starts. **R** changes the display while the job runs.
Saved coordinates always refer to the native grid.

- With [SAEM²](README_windows.md#tracing-across-em-sections), the
  decoder segments the sections you mark. By default, SAM2 Tiny follows
  those masks through the stack. The viewer converts each proposed mask
  into a box for SAEM² to segment that section. The decoder can also use
  the proposed mask to refine the outline.
- With MicroSAM2 or SAM2, the model propagates the masks from the marked
  sections directly. Use **I** to check manual point corrections and any
  reported conflicts. **V** can start from your prompts without running
  **I** first.

Inspect several unprompted sections with **D/F**, especially where a thin
process branches or touches another profile. A trace can lose the target
or include a neighbor. For corrections, add manual prompts at the problem
section and rerun **V**. Check any early stop reported in **Queue**.
Changing the [prediction model](README_windows.md#prediction-models)
keeps the prompts and existing results. Each queued job uses the model
selected at submission.

## Prompt layers

The overview keeps the saved `saem2_points` and `saem2_boxes` visible by
default. Each process example has one saved box in `saem2_boxes`. **P**
and **N** add manual corrections to the active object. A point or box
layer appears on first use and disappears when you undo its last prompt.

Draft layers use the selected model's name, for example `microsam2_points`.
When a saved SAEM² layer already occupies a name, the editable layer uses
`saem2_draft_points` or `saem2_draft_boxes`. Changing models preserves
the annotations. Graph review layers and their selection tools appear
when reviewing a segment trace.

## Multiple objects and final acceptance

Each object you save has its own mask, for example `sam_object_002`. Its
nonempty annotation layers have suffixes `_positive_points`,
`_negative_points` and `_boxes`. **C** preserves the prompts. A trace
without negative points has no saved negative-point layer.

In a process window, confirm or remove remaining queue entries before
pressing **Y** or clicking **Accept/save (Y)**. Check the object count.
Press **Enter** twice or use both confirmation buttons to include the saved
objects and any valid manual preview. **Esc** cancels. Confirmation expires
after 60 seconds. The combined mask appears in `sam_final`. Individual
masks are hidden, and the original files and annotations remain available.
The union counts overlapping voxels once and leaves gaps intact. Overview
traces stay separate so distant crops can be stored independently.

## Standalone session

Prepare the bundled Fish-X LC-NE Test boxes once, then open an individual box:

```bash
python probe-em/scripts/demo_windows.py --dataset examples --prepare-only --output-dir .cache/fish-x-review
python probe-em/scripts/demo.py \
  --local-dir .cache/fish-x-review/dataset/process_windows/neuron_30003/cache \
  --seed 30003 --interactive --prompt-backend microsam2 \
  --prompt-device auto \
  --align-field .cache/fish-x-review/dataset/process_windows/neuron_30003/alignment/field.npz \
  --output-dir /data/interactive-review
```

The seed controls navigation through reference labels; it is not a model prompt.
The cache must contain matching `raw/` and `seg/` precomputed volumes. Use
`--results-dir` to add a completed trace. See [local realignment](docs/alignment.md)
and [runtime options](docs/acceleration.md) for optional settings.

| Backend | Weights | Actions |
| --- | --- | --- |
| `microsam2` (default) | MicroSAM2 Tiny, or any named MicroSAM2 preset as `--prompt-backend` | I and V |
| `sam2` | SAM2 Tiny or a local `--prompt-checkpoint` with matching `--prompt-config` | I and V |
| `sam` | Original SAM checkpoint | I |
| `hq_sam` | Full HQ-SAM checkpoint | I |
| `saem2` | HQ-SAM checkpoint plus `--prompt-decoder` | I |

For SAM/HQ-SAM/SAEM², `--prompt-model-type` selects `vit_b`, `vit_l`, or `vit_h`.
`--prompt-device` accepts `auto`, `cpu`, `mps`, `cuda`, or `cuda:N`. Models load
on the first inference action. See [INSTALL.md](INSTALL.md) for dependencies.

## Saved results

Each of the three process windows opens with
[one saved trace and its box](examples/fish_x_lc_ne/README.md#neuron-traces)
in a fresh review. Use `--no-starter-session` with a new output directory
to start empty. Existing reviews take priority.

| Session | Review path under `OUTPUT/` |
| --- | --- |
| Process window | `neuron_<ID>/interactive/` |
| Overview with three raw patches | `overview/patches/interactive/` |
| Full overview | `overview/interactive/` |
| Custom process window | `window_NNN/interactive/` |
| Standalone | `interactive/` |

| File | Contents |
| --- | --- |
| `prediction_*/prediction.npz` | Native `mask_yx` or `mask_zyx`, prompts and crop coordinates for bounded traces |
| `propagation_*/prediction.npz` | Manual propagation across sections with `mask_zyx`, `frame_z`, processed flags and points |
| `metadata.json` in each job | Model, geometry and prediction details |
| `accepted.json` in each saved job | Object ID, color and native annotations |
| `review_objects.json` | Saved objects, grid and next ID |
| `pending_neurons.json` | Unconfirmed automatic traces and their prompts |
| `object_*/prediction.npz` and `session.json` | Bundled masks, prompts and initial view |
| `merge_*/prediction.npz` | Combined native `mask_zyx` and absolute `frame_z` |

Load NPZ files with `allow_pickle=False`. Points use absolute XYZ voxel
coordinates. Each `boxes_xyz` row is `[x0, y0, x1, y1, z]` with a one-section
XY rectangle. The upper XY boundaries are exclusive. Overview masks use
the stored `voxel_offset_xyz` to locate the crop. Array order is YX for
images and ZYX for volumes.

Switching windows retains manual edits. Save them with **C** before
stopping Python. Reopening the same source and output restores saved
objects and queued previews. Use **Retry** for interrupted jobs. Source
raw and label volumes are unchanged.
