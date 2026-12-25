# Bidirectional nucleus tracing

Place one positive point at the center of each nucleus. The viewer predicts
toward both lower and higher Z while you mark more centers. Each result
appears as a colored mask and a 3D mesh. All points share the
`nucleus_centers` annotation layer.

## Start

In the [full demo](README_windows.md#2-full-dataset), select **Fish-X LC-NE
Test nuclei** in the top bar. Switch back to **Fish-X LC-NE Test overview**
to inspect the same physical position. The two views keep independent zoom
and layer settings.

For a smaller download, [install the viewer](INSTALL.md) and
[extract the raw overview scale](../docs/LC_NE_TEST.md#3-nucleus-segmentation-on-the-32-nm-overview).
The data root must contain `zfishlc_raw/info` and `zfishlc_raw/32_32_30/`.
Run from the repository root.

~~~bash
python probe-em/scripts/demo_windows.py --dataset nuclei \
  --data-root /data/Fish-X-LC-NE-Test --output-dir .cache/fish-x-review --open
~~~

This mode opens the nucleus view and includes the three process windows.
The `lc` and `test_windows` layers start hidden. Inference uses the released
32 × 32 × 30 nm grid at every zoom level, with no additional realignment.

## Saved example

A fresh review opens with **600 centers and 599 labels** from
[MicroSAM2 EM nuclei (Small)](examples/fish_x_lc_ne/README.md#nuclei).
ID 475 includes component 388. Both centers and original masks remain
available. You can place new centers while the viewer builds segmentation
scales and meshes locally.

- To inspect the example in a neuron overview, select **Show nuclei**.
  This overlay is read-only.
- To edit your own nucleus review, use the nucleus view. Reopen the same
  `--output-dir` to resume your work.
- To start empty, pass `--no-starter-session` with a **new** output directory.

## Choose a model

MicroSAM2 Tiny is the default for new centers. For the model used in the
saved example, select **MicroSAM2 EM nuclei (Small)** or launch with
`--model microsam2-em-nuclei`. SAM2 Tiny is also available.
See [model selection and offline setup](README_windows.md#prediction-models).

Finish active jobs or press **X** before switching. Existing predictions keep
their masks and meshes. Choose **Retry** beside an unconfirmed center to run
the new model at the same point. Check the model name in the queue before
confirming a result.

## Place and review multiple centers

1. **Mark centers.** Click in any slice panel or hover and press **P**.
   Repeat placements in the same voxel are ignored. Turn **Click centers**
   off to navigate without adding points. **P** still works.
2. **Inspect previews.** Move along Z with **D/F**. Each new job receives
   an ID and color in placement order. Jobs can finish in a different order.
   Open **Queue** and choose a number to locate its center.
3. **Check flagged results.** A partial preview lists the stopping reason
   and section. Inspect that end of the mask. If two masks contain both
   centers, the queue flags a possible duplicate. Remove a redundant
   unconfirmed center or keep both for separate labels.
4. **Save masks.** Choose **Confirm** beside one result or press **C** for
   all ready and partial previews, including hidden ones. Running jobs
   continue. Press **C** again as further results arrive.

For manual batches, launch with `--no-nuclei-auto-run`, mark several centers
and press **V**. To move an unconfirmed point, edit its coordinates in the
annotation tab and press **V**. The replacement job discards its old preview.
Confirmed centers stay fixed.

### Queue controls

| Control | Effect |
| --- | --- |
| **Hide** / **Show** | Toggle one mask and mesh. For a failed job, toggle its center marker |
| **Hide flagged** / **Show flagged** | Toggle partial previews, possible duplicates and failed markers together |
| **Stop** / **X** | Stop one job or all queued and running jobs while keeping the centers |
| **Run** / **Retry** | Start a center or replace its unconfirmed preview |
| **V** | Start waiting, stopped and failed jobs |
| **Remove** / **U** | Discard an unconfirmed center and its preview, or remove the most recent unconfirmed center |
| **Merge** | Pick a saved ID for merging |

### Review the saved labels

Confirmation moves `nucleus_XXX_preview` masks into a single layer,
`nuclei_saved`. Each nucleus retains its queue ID and color. A hidden preview
stays hidden. Use **Queue** or the layer's **Segments** tab to toggle
individual labels.

Each voxel has one ID. Where predictions overlap, the closest center among
the covering masks wins, using distances in nanometers. Equal distances favor
the smaller ID. The original prediction files retain the full masks.

### Merge two saved IDs

**A confirmed merge has no undo in the viewer.** Check both centers before
confirming. To keep ID 3 and combine ID 8 with it, follow these steps.

1. Choose **Merge IDs**. While **Picking IDs** is active, clicks select
   saved labels. You can pan and use **D/F** between picks.
2. Click the center, slice mask or mesh for ID 3 first, then ID 8. The first
   pick sets **Keep ID** and the second sets **Merge in**. You can also use
   **M** at the cursor, enter the IDs or select **Merge** in the queue.
3. Use **Locate** to inspect either center and **Swap** to reverse the
   direction. Select **Review merge** and check **Confirm #8 → #3**.
   **Esc** or **Cancel** leaves both labels unchanged.
4. Confirm to update all four segmentation scales and the retained mesh.
   The viewer restores your previous **Click centers** setting.

Both points select the retained label. The saved row lists the IDs it
includes. Overlap is resolved using the original centers, so the merge
preserves other labels and any gaps between disconnected components.

## Propagation and memory

The center-containing component starts the trace. Each direction advances
in blocks, starting the next block with the last nonempty mask. Later
sections retain the component overlapping the previous mask after a
two-pixel dilation. Missing raw chunks cause a failed job.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--nuclei-box-size` | 384 | XY crop width in voxels, about 12.3 µm |
| `--nuclei-max-radius` | 256 | Maximum sections on each side of the center |
| `--nuclei-block-slices` | 16 | New sections per block |
| `--nuclei-empty-sections` | 2 | Consecutive empty sections that stop one direction |
| `--nuclei-workers` | 2 | Concurrent model workers, from 1 to 8 |
| `--nuclei-auto-run` | on | Start a job for each click or **P** |

If the mask touches a crop edge, reposition the point or enlarge the crop.
Increasing the crop cannot recover tissue beyond a dataset boundary.
Check partial results for rapid area growth, clipping or a section limit.

Each worker loads a separate model and exits after two minutes of inactivity.
Use `--nuclei-workers 1` to reduce peak memory. An explicit `--feature-cache-mb`
budget is shared across workers. In [automatic mode](docs/acceleration.md),
MicroSAM2 skips the image feature cache during one-pass tracking.

## Saved results

The viewer stores the following files in `OUTPUT/nuclei/interactive/`.
Reopening a review restores saved labels, completed previews and pending
centers. Interrupted jobs restart when automatic submission is enabled.
Stopped and failed jobs wait for **V** or **Retry**.

| Path | Contents |
| --- | --- |
| `nuclei.json` | IDs, colors, source geometry, queue state and prediction references, including merged records |
| `nucleus_centers.json` | All centers in one Neuroglancer annotation layer |
| `nucleus_*/prediction.npz` | Binary `mask_zyx`, absolute `voxel_offset_xyz`, `frame_z`, center and resolution |
| `nucleus_*/metadata.json` | Model settings, status, block hashes, stopping reasons and mesh statistics |
| `nucleus_*/mesh/` and `accepted.json` | Cached preview mesh and confirmation record |
| `nuclei_saved/` | Sparse uint32 labels with zero as background. The `nucleus_labels` table in `info` maps IDs to centers and colors |
| `nuclei_saved/mesh/` | Multiresolution Draco meshes with an `<ID>.index` manifest and compressed `<ID>` file per label |

Multiply center coordinates in XYZ voxels by `[32, 32, 30]` for absolute
nanometers. Read NPZ files with `allow_pickle=False`. Confirmation and merging
save the review first. A background writer updates affected chunks and meshes.
Expand the toolbar status to check progress. Reopening the review resumes an
interrupted export.

### Segmentation scales

| CloudVolume mip | XYZ voxel size (nm) |
| ---: | --- |
| 0 | 32 × 32 × 30 |
| 1 | 64 × 64 × 60 |
| 2 | 128 × 128 × 120 |
| 3 | 256 × 256 × 240 |

Use mip 0 for measurements. Each coarser voxel takes the most frequent label
in a 2 × 2 × 2 block, including background. Ties favor a nucleus over
background and then the lower ID. At the edges, only in-bounds voxels vote.
Small features can disappear at coarse scales.

Neuroglancer switches to the precomputed dataset when the export finishes.
Mesh level 0 follows the native labels. Up to three coarser levels simplify
the surface. The server loads [compressed fragments](https://neuroglancer-docs.web.app/datasource/precomputed/mesh.html)
on demand.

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
