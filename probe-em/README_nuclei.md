# Bidirectional nucleus tracing

Mark a nucleus center once. The viewer traces it in both directions
through the stack and shows the mask and 3D mesh while you mark others.

## Start

In the [full demo](README_windows.md#2-full-dataset), switch to the nucleus
view to work at the same location. For nuclei alone, [prepare the raw
overview scale](../docs/LC_NE_TEST.md#3-nucleus-segmentation-on-the-32-nm-overview)
and [launch the nucleus view](README_windows.md#3-nuclei-with-the-raw-overview-scale).

**Show nuclei** in the neuron overview is read-only. In the editable view,
reuse your output directory to resume, or pass `--no-starter-session` with a
new directory to start empty.

## Choose a model

MicroSAM2 Tiny is the default. Select **MicroSAM2 EM nuclei (Small)** to
use the [saved example's model](examples/fish_x_lc_ne/README.md#nuclei).
Finish active jobs or press **X** before switching. **Retry** reruns an
unconfirmed center with the selected model.

## Place and review multiple centers

1. Click in a slice or hover and press **P**. Turn **Click centers** off
   to navigate without adding points. **P** still works.
2. Open **Queue** and choose a center to inspect the mask with **D/F**.
   Check the stopping section of partial traces and review possible duplicates.
3. Choose **Confirm** for one result or press **C** to save all ready and
   partial previews, including hidden ones. Running jobs continue.

For manual batches, use `--no-nuclei-auto-run` and press **V** after marking
the centers. To reposition an unconfirmed center, edit its coordinates in
the annotation tab and press **V**. This replaces its previous preview.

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

Confirmed masks share one `nuclei_saved` layer. Each retains its ID,
color and visibility. Use **Queue** or the layer's **Segments** tab to
toggle individual labels.

Where masks overlap, the nearest center in physical space wins. Ties favor
the smaller ID. The original prediction files retain the full masks.

### Merge two saved IDs

**A confirmed merge cannot be undone in the viewer.**

1. Choose **Merge IDs**. Click the center, mask or mesh for the ID to keep,
   then pick the ID to merge into it. You can also use **M** at the cursor
   or enter the IDs directly.
2. Use **Locate** to check either center and **Swap** to reverse the direction.
3. Choose **Review merge** and confirm the direction. **Esc** cancels.

Both centers now select the retained label. The viewer updates its mesh
and all segmentation scales. Disconnected components remain separate in space.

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

Use the native 32 × 32 × 30 nm grid for measurements. Each of the three
coarser scales uses the most frequent label in each 2 × 2 × 2 block. In a tie, a
nucleus takes priority over background, then the smaller ID wins.
Neuroglancer loads the appropriate label and mesh detail as you zoom.

<details>
<summary>Read saved labels and meshes with CloudVolume</summary>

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

</details>
