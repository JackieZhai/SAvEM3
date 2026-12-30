# Fish-X LC-NE Test examples

The repository includes a label overview, a saved SAEM² trace for five LC
neurons, three raw process windows and a nucleus review. No Hugging Face
login or dataset download is needed for these examples.

After [installing Probe-EM](../../INSTALL.md), run from the repository root.

~~~bash
python probe-em/scripts/demo_windows.py --dataset examples \
  --output-dir .cache/fish-x-review --open
~~~

Select **Overlay** and **Locate window** to inspect a process.
Open the matching test window to compare the original and locally realigned
sections with **R**. See [overview controls](../../README_windows.md#inspect-the-saved-overview-tracing)
or [trace another object](../../README_interactive.md).

## Bundle contents

The launcher verifies archive hashes, extracts into `OUTPUT/dataset/` and
reuses matching files. The nine ZIPs occupy about 171 MiB in total.

| File | Contents |
| --- | --- |
| `neuron_30003.zip`, `neuron_30004.zip`, `neuron_30005.zip` | Three 512 × 512 × 63 crops with raw images, instance labels, a binary reference and a local realignment field |
| `lc.zip` | Complete neuron labels at six scales and the LC meshes |
| `lcpre.zip`, `lcsyn.zip` | Six sharded scales and multiresolution meshes for 29 and 800 segments, respectively |
| `overview_tracing.zip` | SAEM² prediction, matching reference, remaining LC anatomy, boxes and positive points |
| `starter_session.zip` | One editable neuron object per window |
| `nuclei_session.zip` | Nucleus centers and compressed mask crops |
| [windows.json](windows.json) · [test_windows.json](test_windows.json) | Initial views and green window annotations in native coordinates |

The overview includes raw images only inside the three green windows. For
whole-volume access, follow the [full dataset instructions](../../../docs/LC_NE_TEST.md#2-full-dataset-from-hugging-face).

## Saved overview tracing

The test covers annotated neurites at least 30 µm from their soma centers.
The prediction and reference share an 8 × 8 × 30 nm grid, six resolutions
and multiresolution meshes starting at 32 × 32 × 30 nm.

In `prompts.json`, boxes use `[neuron, x0, y0, z, x1, y1]` with
exclusive upper XY bounds. Positive points use `[neuron, x, y, z]`.
Coordinates are absolute voxel indices. Neuroglancer displays the annotations
in `saem2_boxes` and `saem2_points`.

### How the saved trace was made

The annotations are simulated inputs. The LC reference guided where
to place prompts, how far to track each branch and which candidate masks
to retain. Evaluating P2 alone requires
a [separate single-section comparison](../../../models/README.md#zebrafish).

1. **Start a trace.** Boxes mark individual profiles. SAEM² P2
   (`saem2-profile`) predicts a mask from the raw section and box using the
   frozen HQ-SAM ViT-H encoder. SAM2 Tiny tracks the mask along Z within
   the chosen range. A correction network trained on MiRA-ZF uses the raw
   images and provisional tracks to refine the outlines.
2. **Locate gaps.** Additional boxes and positive points target missing
   or incomplete profiles. A point can also define a small box centered
   on the click. The saved trace uses P2 for these section predictions.
   The [ZF2 + C1 preset](../../../models/README.md#fish-x-corrections) serves
   a different task, refining one outline with several clicks on the same section.
3. **Complete branches in 3D.** Local tracking in both directions, motion
   estimates and nearby contours propose extensions. Two 3D networks learn
   local appearance from the initial predictions. A third learns foreground
   and affinities between neighboring voxels from MiRA-ZF. These estimates
   help identify connected regions that could fill gaps.
4. **Combine masks.** Offline selection uses the reference to compare
   candidate outputs. Extensions fill only unlabeled voxels, preserving
   the initial prediction. The first accepted extension wins each overlap.
   The process never copies reference voxels into the prediction.

New interactive traces use the [selected model and tracker](../../README_windows.md#tracing-across-em-sections).
They skip the offline selection and completion steps.

### Inspect an addition

In the overview, choose a prompt and open **SAEM² · 3D**. **Go to addition**
centers the viewer near the middle of the section with the most added voxels.
**Go to prompt** returns to the original input. The `tracing.completions`
array in `prompts.json` follows the boxes, then the points. Each entry records
the number of newly labeled voxels and a representative voxel for navigation.
A null entry means the prompt has no separate addition.

## Neuron traces

Each saved object is the native crop of the overview prediction. The
reference mask is cropped independently from the original labels. All three
processes span 63 sections and intersect one overview box each.

| Window | Neuron | Overview box | Box Z | Saved mask voxels | Reference voxels |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 30003 | 63 | 195 | 228,407 | 232,139 |
| 2 | 30004 | 80 | 1044 | 170,084 | 128,452 |
| 3 | 30005 | 41 | 1094 | 793,808 | 745,868 |

Box numbers count from one. The local annotation for box 41 is clipped
at the left edge of window 3. The full box remains in the overview and
the object's `source_boxes_xyxyz` metadata. Running from the local box
alone can yield a different mask because the window covers less tissue.
See the [native bounds and process angles](../../../docs/DEMO_REGIONS.md).

## Nuclei

The saved MicroSAM2 EM nuclei (Small) review uses the 32 × 32 × 30 nm grid.
Merged labels retain their original centers. **Show nuclei** displays the
read-only example in a neuron overview. The [editable nucleus view](../../README_nuclei.md)
builds four segmentation scales and multiresolution meshes locally.

## Review files and source data

The launcher preserves existing reviews. Use a fresh `--output-dir` to open
the bundled traces in a separate review. Add `--no-starter-session` to start
with empty process windows. A different crop of the same neuron
uses its own `region_<X>_<Y>_<Z>` subdirectory.

The [manifest](manifest.json) records archive checksums, source volumes
and the revision of [Fish-X LC-NE Test](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test).
Mesh filenames that contain reserved Windows characters use percent encoding.
The local server maps the standard mesh URLs to these files.

To use the raw example outside the viewer, [extract a section and a volume](../../../docs/EMNEURON_INFERENCE.md#example-inputs)
with `python -m repro.emneuron.example .cache/fish-x-inputs`.

## License and citation

The examples use the [Apache-2.0 license](../../../LICENSE). The reference
covers selected neurons only. Credit [Fish-X](../../../docs/LC_NE_TEST.md#citation)
for the data and [SAvEM³](../../../README.md#citation) for SAEM². The
[model guide](../../../models/README.md#data-and-citations) lists the encoder
and MiRA-ZF sources.

For mask propagation, see [Ravi et al., SAM 2, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/45c1f6a8cbf2da59ebf2c802b4f742cd-Abstract-Conference.html).
For background on learning voxel affinities in EM, see
[Turaga et al., Neural Computation 2010](https://doi.org/10.1162/neco.2009.10-08-881).
Both references are in [CITATIONS.bib](../../../CITATIONS.bib).
