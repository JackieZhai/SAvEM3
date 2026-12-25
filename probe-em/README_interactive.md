# Interactive neuron tracing

[Open Fish-X LC-NE Test](README_windows.md#start-the-fish-x-lc-ne-test-demo)
and select a process window or the neuron overview. Work in the XY panel.
In the bundled overview, raw EM is available inside the three green
`test_windows` boxes. The [full overview](../docs/LC_NE_TEST.md#2-full-dataset-from-hugging-face)
has raw EM throughout. [Nucleus tracing](README_nuclei.md) uses its own controls.

## Trace with a point or a box

1. **Place a prompt.** Click inside a process with **Points** on, or enable
   **Box** and drag from one corner of its profile to the opposite corner.
   Release to submit the box. **Esc** cancels a drag.
2. **Continue marking objects.** With **Auto trace** on, each gesture queues
   a separate trace. Masks and meshes appear as jobs finish. Open **Queue**
   to locate, show, hide, stop, retry, remove or confirm a result.
3. **Save the ready objects.** Press **C**. Each keeps its own ID, color,
   mask and prompts. Hidden ready previews are included. Running jobs continue.

**Points** and **Auto trace** start on. **Box** starts off. With both prompt
tools enabled, a click places a point and a drag draws a box. Turn off
**Points** to inspect without placing a point and **Box** to pan by dragging.

## Refine one object

Turn **Auto trace** off to combine a box and multiple points. Draw the box,
hover over the target and press **P**. Hover over an unwanted neighbor and
press **N**. Press **I** to inspect the outline, then **V** to propagate.
Each marked section needs at least one positive point or a box. Use one
box per object on a section.

| Key | Action |
| --- | --- |
| **P / N** | Add a manual positive or negative point at the cursor, even when automatic tracing is on |
| **I / V** | Predict one section or propagate across sections |
| **D / F** | Move back or forward along Z, including while panning |
| **B / E** | Mark the first or last section of an inclusive range |
| **R** | Toggle [local realignment](docs/alignment.md) in a process window |
| **U** | Undo the last manual prompt or, if there are no manual edits, remove the latest queued object |
| **X** | Request cancellation of active predictions |
| **C** | Keep ready objects and the valid manual preview as separate objects |

### Avoid a merge or a split

Use **D/F** to inspect unmarked sections near a branch or where two
profiles touch. For a merged neighbor, add a negative point inside the
unwanted region. For a missing branch, add a positive point well inside
the target. Check the corrected section with **I** and rerun **V**.
The model uses all manual prompts for the current object. You can also
run **V** directly after placing prompts.

## Volume propagation

The default range extends up to four sections on either side of the
marked sections. **B/E** sets fixed bounds for subsequent traces.
Include all prompted sections and stay within the raw data. **Queue** →
**Reset B/E** restores the moving range. The browser allows 64 sections
per trace by default. Each process window contains 63. Change the limits
with `--propagate-radius` and `--propagate-max-slices`.

The overview uses an 8 × 8 × 30 nm crop up to 512 × 512 pixels around
the prompts. A process window uses its local alignment at submission.
Switching the display during inference leaves the running job's coordinate
system unchanged. Saved coordinates refer to the native grid.

- [SAEM²](README_windows.md#tracing-across-em-sections) segments marked
  sections and uses boxes derived from tracked masks on other sections.
- MicroSAM2 and SAM2 propagate masks directly from the marked sections.
  Check any early stopping reason in **Queue**.
- Each queued trace uses the [model](README_windows.md#prediction-models)
  selected at submission. Switching models preserves existing prompts and masks.

## Prompt layers

The saved overview uses `saem2_points` and `saem2_boxes`. Each bundled
window starts with one saved box. Editable layers appear on first use and
disappear when their last prompt is undone. Their names reflect the active
model, for example `microsam2_points`. If a saved SAEM² layer already
occupies a name, the draft uses `saem2_draft_points` or `saem2_draft_boxes`.

Positive points and boxes use the object's color. Negative points stay
royal blue. A saved object such as `sam_object_002` has only the annotation
layers it needs, with suffixes `_positive_points`, `_negative_points` and
`_boxes`. The next object receives a new color.

## Multiple objects and final acceptance

Use **C** between objects to keep them separate. In a process window,
you can also combine the objects into a single binary mask.

1. Confirm or remove all remaining queue entries.
2. Press **Y** or choose **Accept/save**. Check the object count. A valid
   manual preview is included.
3. Press **Enter** twice or use both confirmation buttons. **Esc** cancels
   the request. Confirmation expires after 60 seconds.

The union appears as `sam_final`. It counts overlapping voxels once and
leaves gaps intact. Individual masks are hidden, and the original files
and annotations remain available. Overview traces stay separate because
they can cover distant crops.

## Saved results

Reuse the output directory to restore saved objects and ready previews.
Select **Retry** for interrupted jobs. Switching windows keeps manual edits
in memory. Save them with **C** before stopping Python. Use a new directory
and `--no-starter-session` for an empty review.

| Session | Review path below `--output-dir` |
| --- | --- |
| Process window | `neuron_<ID>/interactive/` |
| Overview with three patches | `overview/patches/interactive/` |
| Full overview | `overview/interactive/` |
| Custom process window | `window_NNN/interactive/` |
| Standalone viewer | `interactive/` |

| File | Contents |
| --- | --- |
| `review_objects.json` | Saved objects, grid and next ID |
| `pending_neurons.json` | Unconfirmed automatic traces and prompts |
| `prediction_*/prediction.npz` | Native `mask_yx` or `mask_zyx`, prompts and crop coordinates |
| `propagation_*/prediction.npz` | Manual `mask_zyx`, `frame_z`, processed flags and points |
| `metadata.json` and `accepted.json` | Job settings and confirmation record with object ID, color and annotations |
| `object_*/prediction.npz` and `session.json` | [Bundled masks, prompts and initial view](examples/fish_x_lc_ne/README.md#neuron-traces) |
| `merge_*/prediction.npz` | Combined `mask_zyx` and absolute `frame_z` |

Load NPZ files with `allow_pickle=False`. Points use absolute XYZ voxel
coordinates. A `boxes_xyz` row is `[x0, y0, x1, y1, z]` with exclusive
upper XY bounds. Use `voxel_offset_xyz` to locate an overview mask.
Array order is YX for images and ZYX for volumes.

## Standalone session

To inspect one local cache without the window selector, prepare the bundled
data and open the directory for LC 30003. Run from the repository root.

~~~bash
python probe-em/scripts/demo_windows.py --dataset examples --prepare-only \
  --output-dir .cache/fish-x-review
python probe-em/scripts/demo.py \
  --local-dir .cache/fish-x-review/dataset/process_windows/neuron_30003/cache \
  --seed 30003 --interactive --prompt-backend microsam2 --prompt-device auto \
  --align-field .cache/fish-x-review/dataset/process_windows/neuron_30003/alignment/field.npz \
  --output-dir .cache/interactive-review
~~~

The seed selects a reference segment for navigation. Add `--results-dir` to
review a completed graph trace. The cache must contain matching `raw/` and
`seg/` precomputed volumes.

| `--prompt-backend` | Required weights | Actions |
| --- | --- | --- |
| `microsam2` or a named MicroSAM2 preset | MicroSAM2 Tiny by default | I and V |
| `sam2` | SAM2 Tiny or `--prompt-checkpoint` with matching `--prompt-config` | I and V |
| `sam` | Original SAM checkpoint | I |
| `hq_sam` | Full HQ-SAM checkpoint | I |
| `saem2` | HQ-SAM checkpoint and `--prompt-decoder` | I |

For single-section SAM, HQ-SAM and SAEM², select `vit_b`, `vit_l` or `vit_h`
with `--prompt-model-type`. Use the [window browser](README_windows.md#local-saem2-section-models)
for SAEM² with cross-section tracking. See [installation](INSTALL.md) and
[runtime settings](docs/acceleration.md) for device options.
