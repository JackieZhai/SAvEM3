# Fish-X LC-NE Test examples

The full lc segmentation and five neuronal process boxes are bundled here for
the default Neuroglancer demo.
They cover neurons 30001-30005, each with 512 x 512 x 63 voxels at 8 x 8 x 30 nm.
Each archive contains raw images, instance labels, a binary reference mask, and
the supplied local realignment field. These five archives total about 78 MiB.

`lc.zip` contains the complete lc labels at all six resolutions and their
supplied neuron meshes, compressed to about 36 MiB. `test_windows.json` is a
Neuroglancer annotation layer containing the five bounding boxes in native
dataset coordinates. The two review archives add about 32 MiB.
The complete bundle is about 147 MiB.

From the repository root, after [installation](../../INSTALL.md):

```bash
python probe-em/scripts/demo_windows.py --dataset examples --output-dir .cache/fish-x-review --open
```

The launcher verifies the archive hashes and extracts them under
`OUTPUT/dataset/`. Subsequent launches reuse matching files and repair missing
or damaged cached files. No dataset download or Hugging Face login is needed
for this option. The overview includes `lc`, `test_windows` and the five
native raw patches. Try a point or a box inside a patch, or select a
locally realigned process window. **Auto trace** queues one object per
gesture. Turn it off to combine a box and signed points, then press **V**.
The [model selector](../../README_windows.md#prediction-models) uses
SAEM² P2 when the local bundle is supplied and MicroSAM2 Tiny otherwise.

## Neuron traces

`starter_session.zip` contains eight SAEM² P2 objects, 55 signed points and
11 bounding boxes. On prompted sections the boxes enclose the previously
reviewed profiles with three pixels of padding, clipped to the window.
The decoder uses those boxes and the original points. SAM2 Tiny propagates
the anchor masks in the locally realigned volume to propose boxes for other
sections. P2 segments the profiles on the native XY grid. A second pass
can use the tracked shape as a dense prompt. Each result includes its
mask, prompts and per-section tracking details. The `mask_prompt` and
`clipped_expansion` flags record where a dense prompt was used and where
growth beyond the proposal was restricted. The binary
reference labels are stored separately.

| Neuron | Saved objects | Positive points | Negative points | Boxes |
| --- | --- | --- | --- | --- |
| 30001 | 1 | 7 | 7 | 2 |
| 30002 | 1 | 9 | 16 | 2 |
| 30003 | 2 | 2 | 0 | 2 |
| 30004 | 2 | 2 | 0 | 2 |
| 30005 | 2 | 7 | 5 | 3 |

## Nuclei

`nuclei_session.zip` contains 600 MicroSAM2 EM nuclei (Small) mask crops
and their centers at 32 × 32 × 30 nm. The saved review has 599 labels
because ID 475 includes component 388. Both centers remain in
`nucleus_centers`. **Show nuclei** loads the example into the overview.
The viewer builds four segmentation scales and multiresolution meshes
locally. Choose the [nuclei option](../../README_nuclei.md) for an
editable review with raw data.

## Review files and source data

Existing reviews always take priority and are never replaced by the starter session.
Use `--no-starter-session` with a new `--output-dir` to start without saved objects.
The full dataset option uses the same five starter reviews. See the
[interactive controls](../../README_interactive.md) to trace another object or
accept/save a combined result.

Voxel chunks, mesh payloads, and the five process examples are byte-identical
to the corresponding members of the published
[Fish-X LC-NE Test release](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test).
`manifest.json` records the release revision, source archive hash, and bundled
archive hashes. `windows.json` defines the five boxes and their initial views.
To support native Windows filesystems, lc mesh filenames use percent encoding
on disk; `info` records `probe_em_filename_encoding: "percent"`. The local server
maps standard Neuroglancer mesh URLs to these files, including its chunk cache.
The whole-volume raw and context images are downloaded separately; see the
[dataset options](../../../docs/LC_NE_TEST.md).

The examples are distributed under [Apache-2.0](../../../LICENSE). Reference
labels cover selected neurons and are not exhaustive annotations of the tissue.


## Use the raw example

From the repository root, [extract a section and a volume](../../../docs/EMNEURON_INFERENCE.md#example-inputs)
from neuron 30001 with `python -m repro.emneuron.example .cache/fish-x-inputs`.
For attribution and source revisions, see [Fish-X](../../../docs/LC_NE_TEST.md#citation).
