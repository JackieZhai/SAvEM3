# Nucleus segmentation on the overview

The nucleus view uses **Fish-X LC-NE Test** raw images at **32 x 32 x 30 nm**. Click
successive nucleus centers while earlier predictions run in the background.
Each completed prediction appears automatically as a colored mask in the
slices and a mesh in the 3D panel. All positive points share one
`nucleus_centers` annotation layer.

## Start

In the [full demo](../docs/LC_NE_TEST.md#2-full-dataset-from-hugging-face),
choose **Fish-X LC-NE Test nuclei** from the top selector. Switching back
to **Fish-X LC-NE Test overview** keeps the same physical location. Both
directions preserve each view's zoom and layers.

To start with only the raw volume, install [Probe-EM with SAM 2.1](INSTALL.md) and follow the
[raw-only download instructions](../docs/LC_NE_TEST.md#3-nucleus-segmentation-on-the-32-nm-overview).
`--data-root` contains `zfishlc_raw/info` and its `32_32_30` chunks. Coarser scales
are used for overview navigation when available. This mode uses the bundled
`lc` labels and needs only the raw volume from Hugging Face.

From the repository root:

```bash
python probe-em/scripts/demo_windows.py \
  --dataset nuclei --data-root /data/Fish-X-LC-NE-Test \
  --output-dir .cache/fish-x-review --open
```

This opens **Fish-X LC-NE Test nuclei**. The selector also includes the three
process windows. The `lc` and `test_windows` layers start hidden.
The raw layer starts at 32 nm in XY. Inference always reads that exact scale,
regardless of the display zoom. It uses the released dataset's alignment without
an additional local realignment. The [viewer defaults](README_windows.md#display-and-session-options)
include orthographic `4panel-alt`, visible axes, hidden 3D slice planes and
cache limits of 4 G on the GPU and 8 G in system memory.

## Saved example

A fresh review opens the [bundled nucleus example](examples/fish_x_lc_ne/README.md)
with **600 positive centers and 599 saved labels**. These masks were traced
with **MicroSAM2 EM nuclei (Small)**. Label 475 includes component 388.
Both original centers and masks are retained. The labels and multiresolution
meshes are generated locally from the compressed crops. You can place new
centers while the initial export runs.

To start empty, add `--no-starter-session` with a new `--output-dir`.
Opening an existing review restores your own edits. In the `examples` and
`full` neuron overviews, **Show nuclei** displays a read-only copy of the
example. Use `--dataset nuclei` to edit your local nucleus review.

## Choose a model

Nucleus segmentation uses a video model. The [local SAEM² decoders](README_windows.md#local-saem2-section-models)
are available for neuron tracing in the overview and process windows.

**MicroSAM2 Tiny** is the default. Select **MicroSAM2 EM nuclei (Small)** for
the model trained on EM nuclei, or add `--model microsam2-em-nuclei` at launch.
**SAM2 Tiny** uses the original SAM2 weights. Each model downloads once on
first use. See the [model list](README_windows.md#prediction-models) for offline setup.

Wait for the queue to finish or press **X** before switching. Existing predictions
keep their masks and meshes. To try the selected model on the same point,
open **Queue** and choose **Retry** on an unconfirmed nucleus. Check the model
name under each result before confirming it.

## Place and review multiple centers

1. **Left-click** near the middle of a nucleus in any slice panel. You can also
   hover and press **P**. Mark the next nucleus immediately. One point starts
   one independent prediction. The viewer ignores repeat placements in the same
   voxel. Negative points are disabled.
2. Keep exploring with **D/F**, pan by dragging, or switch to a process window.
   The queue continues running. Tracking starts at each marked section and proceeds
   toward increasing and decreasing Z. The viewer assigns IDs and colors in
   placement order, so a fast prediction can appear before an earlier one.
   Scroll the layer strip horizontally to see additional masks. New previews
   keep the slice panels in place.
3. Open **Queue** and select a nucleus number to center the view on its point.
   Use **Hide** and **Show** to compare its mask and mesh with nearby nuclei.
   The center stays in place. A **partial** preview includes
   its stopping reason and the Z coordinate of the affected end of the preview.
   Review that section before accepting it.
   If two masks contain both centers, the queue flags a possible duplicate.
   Inspect both locations and use **Remove** on an extra point if needed.
   Confirmation keeps both labels when you leave both points in place.
4. Press **C** or click **Confirm all (C)** to save all ready and partial
   previews, including hidden ones. To save only one result, use **Confirm**
   beside that nucleus in **Queue**. Other jobs keep running.

Toggle **Click centers** off to navigate without adding points by mouse.
**P** remains available. To mark a batch before starting inference, launch with
`--no-nuclei-auto-run`, place the centers, then press **V**.

### Review the saved labels

The confirmed `nucleus_XXX_preview` layers become one segmentation layer
named `nuclei_saved`. Each nucleus keeps its color and queue number as a
separate segment ID. For example, previews 3 and 8 become labels 3 and 8.
Use **Queue** or the layer's **Segments** tab to show or hide individual
nuclei. A hidden preview stays hidden after confirmation. The
`nucleus_centers` layer keeps all the points.

Results that finish later appear as new previews. Press **C** again to add
them to the same layer. Waiting, running, stopped and failed centers keep
their queue states. Inspect partial results before confirming a batch.

Each voxel has one label. If predictions overlap, the closest center voxel
among the covering masks wins, using distances in nanometers. Equal distances
favor the smaller ID. The original prediction files retain the full masks.

### Queue controls

| Action | Effect |
| --- | --- |
| **Hide** or **Show** on a row | Toggle the slice mask and 3D mesh of that preview or saved nucleus. Its queue state and center stay unchanged |
| **Hide flagged** or **Show flagged** | Toggle all results marked **to check** together. This includes partial previews, possible duplicates and the center markers of failed jobs |
| **Confirm** on a row | Save that preview as a separate label in `nuclei_saved` |
| **Merge** on a saved row | Pick that label for **Merge IDs** |
| **Stop** on a row | Cancel that queued or running job and keep its center |
| **Run** or **Retry** | Start that center again, replacing its unconfirmed preview |
| **Remove** | Discard that unconfirmed center and its preview, even if a job is still running |
| **U** | Remove the most recently placed unconfirmed center |
| **X** | Stop all queued and running jobs. Keep the centers and completed predictions |
| **V** | Start all waiting, stopped and failed centers. Existing previews remain available |

A failed job has no mask to display. **Hide** and **Show** toggle just its
center marker. The point stays in `nucleus_centers`. Select its number to
inspect the location and use **Retry** to run the prediction again.

To reposition a point, edit its coordinates in the annotation tab and press
**V**. The old job or preview for that center is discarded. Confirmed centers
stay fixed. You can also remove an unconfirmed center and click a new location.

### Merge two saved IDs

Use this tool if two saved labels represent parts of a single nucleus.
Confirm any previews you want to include first.

1. Select **Merge IDs** in the top bar. While **Picking IDs** is visible,
   clicks in this tab select saved nuclei. They do not place centers or run
   the model. You can still pan and use **D/F** between picks.
2. Click the center point, slice mask or 3D mesh of the nucleus whose ID and
   color you want to keep. Click the second nucleus to fill **Merge in**.
   You can also hover and press **M**, type the two IDs, or use **Merge**
   on saved rows in **Queue**.
3. Use **Locate** to check either center and **Swap** to reverse the
   direction. Select **Review merge**. For example, **Confirm #8 → #3**
   assigns label 8's voxels to label 3 and retains label 3's color.
   Choose **Cancel** or press **Esc** to leave the labels unchanged.
4. Confirm the pair. The viewer restores the previous **Click centers**
   setting and updates `nuclei_saved` at all four scales, including the
   retained ID's multiresolution mesh. The viewer has no undo for a
   confirmed merge.

Both original points remain in `nucleus_centers` and select the retained ID.
The saved row lists the IDs it includes. You can merge that row again.
Original masks and point coordinates remain on disk. Overlap is resolved
using the original centers before their IDs are combined. This keeps other
nuclei's voxels intact and leaves gaps between disconnected parts empty.
Unconfirmed previews and running jobs stay separate.

## Propagation and memory

Two independent workers run by default. Extra centers wait in the queue.
Each worker loads its own model on demand and shuts down after two minutes
without an inference request. In [automatic mode](docs/acceleration.md),
MicroSAM2 workers skip the image feature cache during one-pass tracking.
An explicit `--feature-cache-mb` budget is split across workers. Model
weights and video memory are separate for each worker. On a
memory-constrained machine, set `--nuclei-workers 1` to process the queue
sequentially while keeping the viewer interactive. Increasing the limit uses
more memory and may provide little benefit on an already busy GPU.

Only a bounded XY crop is read around each center. Each direction uses short
video blocks, initialized from the last foreground section of the preceding
block. Video memory resets between blocks. Raw chunks are cached locally by
the viewer server; temporary video frames stay inside the review directory and
are removed after each block.

The center-containing mask component initializes the trace. A mask clipped on
the center section cannot initialize a complete trace. If it reaches the local
crop edge, increase `--nuclei-box-size` or reposition the center. If it reaches
the dataset edge, a larger crop cannot recover the missing tissue.

Later sections keep the component overlapping the previous mask after a
two-pixel dilation. Two consecutive empty sections stop that direction.
Abrupt area growth, crop edges, section limits, and dataset boundaries
produce a **partial preview** message.
Inspect these cases and enlarge the crop or section limit when appropriate.
Unavailable raw chunks fail the run instead of being treated as empty tissue.

| Option | Default | Meaning |
| --- | --- | --- |
| `--nuclei-box-size` | `384` | XY crop width in 32 nm voxels, about 12.3 micrometers |
| `--nuclei-max-radius` | `256` | Maximum distance in sections on each side of the center |
| `--nuclei-block-slices` | `16` | New sections per video block, plus its conditioning section |
| `--nuclei-empty-sections` | `2` | Consecutive empty sections needed to stop |
| `--nuclei-workers` | `2` | Maximum number of concurrent nucleus predictions, from 1 to 8 |
| `--nuclei-auto-run` | on | Queue each click or **P** immediately. Use `--no-nuclei-auto-run` for manual batches |

## Saved results

Results are stored in `OUTPUT/nuclei/interactive/`:

| Path | Contents |
| --- | --- |
| `nuclei.json` | Current IDs, colors, source geometry, queue states, and prediction references. A merged label retains its original records in `merged` |
| `nucleus_centers.json` | One Neuroglancer annotation layer containing all centers |
| `nucleus_*/prediction.npz` | Cropped binary `mask_zyx`, absolute `voxel_offset_xyz`, `frame_z`, center, and resolution |
| `nucleus_*/metadata.json` | Job status, model settings, block hashes, stopping reasons, and mesh statistics |
| `nucleus_*/mesh/` | Cached preview mesh at 32 x 32 x 30 nm, read on demand |
| `nucleus_*/accepted.json` | Confirmation record and nucleus ID |
| `nuclei_saved/` | Four sparse uint32 segmentation scales. Zero is background. The `nucleus_labels` table in `info` maps segment IDs to centers and colors |
| `nuclei_saved/mesh/` | Multiresolution Draco meshes. Each label has an `<ID>.index` manifest and an `<ID>` file containing the compressed levels |

Center points use the 32 x 32 x 30 nm grid. Multiply XYZ voxel coordinates by
`[32, 32, 30]` for absolute nanometers. NPZ files load with `allow_pickle=False`.
Confirmation and merging save the review first. A background writer updates the labeled
volume and meshes while you keep working. Expand the toolbar status to check
progress. Reopening the review resumes an interrupted export and fills in
missing scales and meshes. Later confirmations update the affected chunks
at every scale and reuse unchanged meshes.

### Segmentation scales

| CloudVolume mip | XYZ voxel size (nm) |
| ---: | --- |
| 0 | 32 x 32 x 30 |
| 1 | 64 x 64 x 60 |
| 2 | 128 x 128 x 120 |
| 3 | 256 x 256 x 240 |

Use mip 0 for measurements. Each coarser voxel takes the most frequent label
in a 2 x 2 x 2 block of the preceding scale, including background. Ties
favor a nucleus over background, then the lower ID. At the volume edges
only in-bounds voxels vote. Fine structures may disappear at coarse scales.
The grids align with the raw and lc volumes in physical coordinates.

The viewer switches to the precomputed dataset when the write finishes.
Neuroglancer selects the segmentation scale and requests detail from the
[multiresolution mesh files](https://neuroglancer-docs.web.app/datasource/precomputed/mesh.html).
Mesh level 0 follows the native labels. Up to three coarser levels
approximate the surface. The server keeps masks packed in memory and reads
compressed mesh fragments from disk on demand.

### Read labels and meshes with CloudVolume

Empty chunks are omitted. Use `fill_missing=True` and read bounded regions.
This example checks the first confirmed center, samples the same location
at each segmentation scale and loads the coarsest mesh for that label.

```python
from pathlib import Path

import numpy as np
from cloudvolume import CloudVolume

path = Path(".cache/fish-x-review/nuclei/interactive/nuclei_saved")
labels = CloudVolume(path.resolve().as_uri(), fill_missing=True, progress=False)
key, entry = next(iter(labels.info["nucleus_labels"].items()))
x, y, z = np.floor(entry["point_xyz"]).astype(int)
assert labels[x:x+1, y:y+1, z:z+1].item() == int(key)

point_nm = np.asarray(entry["point_xyz"]) * labels.resolution
for mip in labels.available_mips:
    labels.mip = mip
    x, y, z = np.floor(point_nm / labels.resolution).astype(int)
    print(mip, labels.resolution, labels[x:x+1, y:y+1, z:z+1].item())

labels.mip = 0
segment_id = int(key)
manifest = labels.mesh.get_manifest(segment_id)
mesh = labels.mesh.get(segment_id, lod=manifest.num_lods - 1)[segment_id]
print(segment_id, manifest.num_lods, len(mesh.faces))
```

Reopen the same output directory to restore confirmed nuclei, completed
previews and pending centers. Interrupted jobs restart from their centers
when automatic submission is enabled. Stopped and failed jobs wait for **V**
or **Retry**. In reviews created with the earlier single-center format, the
unconfirmed point is restored as a waiting center. Use **V** to recompute it.
The process-window reviews remain in `neuron_<ID>/interactive/`.
