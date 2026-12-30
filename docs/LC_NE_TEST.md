# Fish-X LC-NE Test

[Fish-X LC-NE Test](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test) contains cropped,
SOFIMA-aligned zebrafish EM with normalized raw intensities and
selected neuron annotations. The [Neuroglancer demo](../probe-em/README_windows.md)
bundles three [process windows](DEMO_REGIONS.md) from this dataset for
neurons **30003, 30004 and 30005**.

For the bundled data, start with [the viewer](../probe-em/README_windows.md)
or [extract a section and a volume](EMNEURON_INFERENCE.md#example-inputs).
Neither example requires a full dataset download.

## Volumes

| Directory | Contents |
| --- | --- |
| `zfishlc_raw` | CLAHE-normalized grayscale EM |
| `zfishlc_lc` | Complete set of available LC neuron instance labels |
| `zfishlc_lc_GT` | Ground truth for the tested processes of neurons 30001–30005, with meshes |
| `zfishlc_lcpre` | 29 segments with multiresolution meshes |
| `zfishlc_lcsyn` | 800 segments with meshes |

The annotations cover selected structures. An unlabeled voxel may belong to
an unannotated neuron.

## Geometry

All five precomputed volumes share the following XYZ scales.

| Mip | Resolution (nm) |
| --- | --- |
| 0 | 8 x 8 x 30 |
| 1 | 16 x 16 x 30 |
| 2 | 32 x 32 x 30 |
| 3 | 64 x 64 x 60 |
| 4 | 128 x 128 x 120 |
| 5 | 256 x 256 x 240 |

At mip 0, the voxel offset is `[192, 288, 0]` and size is
`[8640, 8160, 1583]`. Half-open physical bounds are `[1536, 2304, 0]` to
`[70656, 67584, 47490]` nm. Read each volume's `info` for coarse-grid bounds.

The whole-volume SOFIMA field is anchored at section 791 and applied to all
corresponding volumes. CLAHE is applied to raw only. The shared crop excludes
no-data margins. Each volume's `info` records its sampling grid.

## Choose a dataset option

| Option | Included views | Data setup |
| --- | --- | --- |
| `examples` (default) | Saved tracing and LC overview, then three process examples | Bundled in this repository, about 171 MiB |
| `full` | Full overview, the same three examples and an editable nucleus view | Download and extract the full Hugging Face release first, about 142.2 GB |
| `nuclei` | 32 x 32 x 30 nm overview for positive-center nucleus segmentation, plus the three process examples | Restore at least the raw volume's 32 nm scale and its metadata |

Both neuron overviews include the [saved SAEM² tracing](../probe-em/README_windows.md#inspect-the-saved-overview-tracing)
of distal processes for LC 30001–30005. Inspect its 479 boxes and 20 positive
points. Select **SAEM² · 3D** to inspect the completion associated with a
prompt. Select **lc_GT** for the reference labels at least 30 µm from each
neuron’s soma center, or **Overlay** to compare them with the prediction.
The `lc - lc_GT` layer shows the rest of each neuron in its own color in
every comparison. These somata and proximal branches come from `lc` and
are excluded from the tracing scores.

The three process windows use the same images, reference labels and local
realignment fields in all three modes. Each contains one box on a process
that crosses all 63 sections. A fresh review loads the matching crop of
the overview prediction as one object. **Show nuclei** in either neuron
overview loads a read-only example with 600 positive centers and 599 saved
labels. Both `full` and `nuclei` offer an editable copy. Existing reviews take
priority. Use `--no-starter-session` with a new output directory to start empty.

Install the [viewer with SAM 2.1](../probe-em/INSTALL.md). The examples need
no Hugging Face account. Supply the [local SAEM² weights](../probe-em/README_windows.md#local-saem2-section-models)
to use P2 for new traces. Otherwise MicroSAM2 Tiny downloads on first use.
The [model selector](../probe-em/README_windows.md#prediction-models) also
offers MicroSAM2 EM nuclei (Small) and SAM2 Tiny. See the [runtime
guide](../probe-em/docs/acceleration.md) for device selection and CPU acceleration.

### 1. Bundled lc overview and three examples

From the repository root:

```bash
python probe-em/scripts/demo_windows.py --dataset examples --output-dir .cache/fish-x-review --open
```

The launcher verifies and extracts the archives in
[`probe-em/examples/fish_x_lc_ne/`](../probe-em/examples/fish_x_lc_ne/README.md)
to `OUTPUT/dataset/`. **Fish-X LC-NE Test overview** opens on the saved
prediction and prompts. **Full LC** shows the original `lc` segmentation and
meshes. The green boxes in `test_windows` use the same names as the three
process windows in the selector.
The overview's raw image layer covers the three boxes. Select a process
window to inspect a locally realigned crop.
Omitting `--dataset` selects this option as well.

The three raw/label/field archives total about 47 MiB. `lc.zip` adds the complete
six-resolution label volume and supplied meshes in about 36 MiB.
`lcpre.zip` and `lcsyn.zip` add about 22.3 MiB. `test_windows.json` stores
the three annotation boxes in under 2 KiB. Option 2 adds whole-volume raw images.

### 2. Full dataset from Hugging Face

The public release is hosted at
[JackieZhai/Fish-X_LC-NE_Test](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test),
with manually approved access requests. Request access on the dataset page, then
authenticate with the approved account. Download the release matching the bundled
boxes using the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-download):

```bash
python -m pip install --upgrade huggingface_hub
hf auth login
hf download JackieZhai/Fish-X_LC-NE_Test --repo-type dataset --revision da7559487a4161f1e6acdda8998dff56fe280849 --local-dir /data/fish-x-package
```

Allow approximately 142.2 GB for the download and another 142.2 GB for extracted
volumes, plus review outputs and caches. Use paths appropriate to your machine.
On Windows, restore the full volumes into a WSL Linux filesystem and run the
full viewer there. The original `lc` mesh filenames contain colons. The bundled
option, including the lc overview, works on native Windows, macOS, and Linux.

Restore the four volumes required by the viewer. The release utility checks
each archive and its contents, then reuses any matching files.

```bash
python /data/fish-x-package/restore.py restore --package /data/fish-x-package/zfishlc_raw --destination /data/Fish-X-LC-NE-Test
python /data/fish-x-package/restore.py restore --package /data/fish-x-package/zfishlc_lc --destination /data/Fish-X-LC-NE-Test
python /data/fish-x-package/restore.py restore --package /data/fish-x-package/zfishlc_lcpre --destination /data/Fish-X-LC-NE-Test
python /data/fish-x-package/restore.py restore --package /data/fish-x-package/zfishlc_lcsyn --destination /data/Fish-X-LC-NE-Test
```

Each ZIP64 part is an independent archive. Keep the parts separate.
The viewer uses the bundled process windows and `lc_GT` reference. To use
the same ground truth independently in CloudVolume or Neuroglancer, you
can also restore the optional fifth volume.

```bash
python /data/fish-x-package/restore.py restore --package /data/fish-x-package/zfishlc_lc_GT --destination /data/Fish-X-LC-NE-Test
```

Launch the full viewer from the repository root.

```bash
python probe-em/scripts/demo_windows.py --dataset full --data-root /data/Fish-X-LC-NE-Test --output-dir .cache/fish-x-review --open
```

The initial view is **Fish-X LC-NE Test overview**, with all three named boxes.
Choose **Fish-X LC-NE Test nuclei** in the selector to inspect or segment
nuclei at the same physical location. When switching between these views,
the viewer converts XY coordinates using the voxel sizes and preserves Z.
Each locally realigned example keeps its own location.

The launcher checks the four extracted volumes and their geometry before
starting the viewer. To check setup without loading a model, replace
`--open` with `--prepare-only`.

Saved process objects use `OUTPUT/neuron_<ID>/interactive/` in all options, so they stay
with their neuron when switching modes. The example archives and full dataset
are licensed under Apache-2.0.

### 3. Nucleus segmentation on the 32 nm overview

If the full dataset is already extracted, skip to the viewer command below.
Otherwise, [request access and sign in](#2-full-dataset-from-hugging-face),
then download and restore just the raw volume.

```bash
hf download JackieZhai/Fish-X_LC-NE_Test --repo-type dataset --revision da7559487a4161f1e6acdda8998dff56fe280849 --local-dir /data/fish-x-package --include "zfishlc_raw/*" --include "restore.py" --include "manifest.json" --include "LICENSE" --include "NOTICE"
python /data/fish-x-package/restore.py restore --package /data/fish-x-package/zfishlc_raw --destination /data/Fish-X-LC-NE-Test
```

Launch the nucleus overview and the three bundled process windows.

```bash
python probe-em/scripts/demo_windows.py --dataset nuclei --data-root /data/Fish-X-LC-NE-Test --output-dir .cache/fish-x-review --open
```

Click each nucleus center or hover and press **P**. You can keep placing points
while two workers process bounded blocks at 32 x 32 x 30 nm.
Completed masks and 3D meshes appear automatically in distinct colors. All
centers share one `nucleus_centers` layer. In **Queue**, **Show** and **Hide**
toggle the mask and mesh for a single nucleus. **C** saves all ready and
partial previews, including hidden ones, as separate labels in `nuclei_saved`.
Each label keeps its queue ID. The saved segmentation uses the same four
grids as the overview from 32 x 32 x 30 through 256 x 256 x 240 nm.
Neuroglancer selects label and mesh detail as you zoom. This mode uses the
released alignment. Restore the 32 nm raw scale first. Other full volumes
are optional.

To correct a split, open **Merge IDs** and click two saved centers, masks or
meshes. The first click selects the ID to keep. Choose **Review merge** and
confirm the direction. The two original points stay in `nucleus_centers`.
See [nucleus controls, limits, and saved files](../probe-em/README_nuclei.md).

## Demo views

Views start in the `4panel-alt` layout with orthographic projection and
visible axes. `showSlices=false` hides section planes in 3D. The default
Neuroglancer cache limits are **4 G** for GPU memory and **8 G** for system memory.

**Fish-X LC-NE Test overview** opens with the saved tracing of five neurons
and three green `test_windows` boxes. Use **Locate window** to center the
overview on a box or choose **Full LC** for the complete `lc` segmentation.
Select **lcpre** or **lcsyn** to show the corresponding labels and 3D meshes
in either neuron overview. Both start hidden. The meshes use the
32 × 32 × 30 nm label grid. The full option adds whole-volume raw images.
Local realignment starts enabled in each process window. Press **R** to
toggle it.

Enable **Points** to click a positive point in XY or **Box** to drag a
rectangle and release it. Each gesture starts a background trace with
**Auto trace** on. Turn it off to combine a box with positive and negative
points. Use **I** to inspect one section or **V** to propagate. Review the
masks and meshes in **Queue** and use **C** to keep ready objects.

See [test regions](DEMO_REGIONS.md), [interactive controls](../probe-em/README_interactive.md),
and [window setup](../probe-em/README_windows.md).

## Citation

Li et al., [Multi-level broad-yet-sparse input organization of LC-NE neurons revealed by multiplexed whole-brain EM reconstruction](https://doi.org/10.1101/2025.06.12.659365),
bioRxiv v4, 2026. This is the [Fish-X authors' recommended citation](https://github.com/MiRA-Han-Lab/Fish-X#citation).

The bundled windows and the full LC evaluation originate from the same
zebrafish acquisition as vEM2 MiRA-ZF. See [dataset revisions](../models/README.md#data-and-citations)
and the [overlap exclusion](../models/README.md#zebrafish) before interpreting scores.

<details>
<summary>BibTeX</summary>

```bibtex
@article{Li-Fish-X,
  author = {Li, Fu-Ning and Liu, Jia-Zheng and Shi, Can and Yuan, Jing-Bin and Lv, Ya-Nan and
            Liu, Jing and Zhang, Li-Na and Li, Lin-Lin and Shen, Li-Jun and Chen, Xi and
            Zhai, Hao and Zhang, Yan-Chao and Tao, Rong-Kun and Hu, Han-Yang and Zhou, Fang-Xu and
            Xin, Tong and Chen, Bo-Hao and Chen, Hao-Ran and Chang, Sheng and Ma, Hong-Tu and
            Yan, Hai-Yang and Zu, Jia-Liang and Guo, Jin-Yue and Fang, Zheng-Huan and
            Dong, Xiao-Hui and Lin, Li-Mei and Zhao, Xing-Hui and Qian, Chen-Ying and
            Wang, Yan-Song and Jin, Shi-Rong and Zhang, Chang-Mei and Xiang, Pei-Shan and
            Yang, Yong-Xin and Qian, Yu and Gong, Yu-Chen and Du, Xu-Fei and Xie, Qi-Wei and
            Han, Hua and Du, Jiu-Lin},
  title = {{Multi-level broad-yet-sparse input organization of LC-NE neurons revealed by multiplexed whole-brain EM reconstruction}},
  journal = {bioRxiv},
  year = {2026},
  doi = {10.1101/2025.06.12.659365},
  url = {https://www.biorxiv.org/content/10.1101/2025.06.12.659365v4}
}
```

</details>
