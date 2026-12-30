# Fish-X LC-NE Test

[Fish-X LC-NE Test](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test)
provides aligned zebrafish brain EM and selected locus coeruleus (LC) neuron
annotations. The bundled demo tests neurites at least 30 µm from each soma
center. Unlabeled regions can contain other neurons.

## Choose a dataset option

| Goal | Data needed |
| --- | --- |
| [Explore the overview and three cropped windows](#1-bundled-examples) | Included in the repository |
| [Trace anywhere in the volume](#2-full-dataset-from-hugging-face) | Full download and extraction |
| [Trace nuclei from center points](#3-nucleus-segmentation-on-the-32-nm-overview) | Raw overview scale and metadata |

### 1. Bundled examples

[Open the demo](../probe-em/README_windows.md#1-bundled-examples) without a
Hugging Face account. Raw images cover the three cropped regions. You can also
[extract a section and a volume](EMNEURON_INFERENCE.md#example-inputs)
for command-line prediction.

### 2. Full dataset from Hugging Face

Allow about 142 GB for the archives and another 142 GB for extracted data.
On Windows, use a WSL Linux filesystem for the full dataset because some
mesh filenames contain colons. The bundled demo works on native Windows.

Sign in to [Hugging Face](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test)
and request access if prompted. Replace `/data` with your storage location.
The revision below matches the bundled examples.

~~~bash
python -m pip install --upgrade huggingface_hub
hf auth login
hf download JackieZhai/Fish-X_LC-NE_Test --repo-type dataset --revision da7559487a4161f1e6acdda8998dff56fe280849 --local-dir /data/fish-x-package
~~~

Restore the four volumes used by the viewer. Keep the ZIP parts separate.
The restore tool verifies each archive and reuses matching files.

~~~bash
python /data/fish-x-package/restore.py restore --package /data/fish-x-package/zfishlc_raw --destination /data/Fish-X-LC-NE-Test
python /data/fish-x-package/restore.py restore --package /data/fish-x-package/zfishlc_lc --destination /data/Fish-X-LC-NE-Test
python /data/fish-x-package/restore.py restore --package /data/fish-x-package/zfishlc_lcpre --destination /data/Fish-X-LC-NE-Test
python /data/fish-x-package/restore.py restore --package /data/fish-x-package/zfishlc_lcsyn --destination /data/Fish-X-LC-NE-Test
~~~

[Launch the full viewer](../probe-em/README_windows.md#2-full-dataset)
with `--data-root /data/Fish-X-LC-NE-Test`.

<details>
<summary>Optional reference volume for independent analysis</summary>

The viewer already includes the reference. To use it separately in
CloudVolume or Neuroglancer, restore the additional volume.

~~~bash
python /data/fish-x-package/restore.py restore --package /data/fish-x-package/zfishlc_lc_GT --destination /data/Fish-X-LC-NE-Test
~~~

</details>

### 3. Nucleus segmentation on the 32 nm overview

If you already restored the full dataset, [open the nucleus view](../probe-em/README_windows.md#3-nuclei-with-the-raw-overview-scale).
Otherwise, [sign in](#2-full-dataset-from-hugging-face) and download just
the raw volume. The following commands restore all raw scales. The nucleus
view needs only `zfishlc_raw/info` and `zfishlc_raw/32_32_30/`.

~~~bash
hf download JackieZhai/Fish-X_LC-NE_Test --repo-type dataset --revision da7559487a4161f1e6acdda8998dff56fe280849 --local-dir /data/fish-x-package --include "zfishlc_raw/*" --include "restore.py" --include "manifest.json" --include "LICENSE" --include "NOTICE"
python /data/fish-x-package/restore.py restore --package /data/fish-x-package/zfishlc_raw --destination /data/Fish-X-LC-NE-Test
~~~

Follow the [nucleus tracing guide](../probe-em/README_nuclei.md) to add
centers, review masks and merge labels.

## Geometry

The precomputed volumes share the same physical extent. At native resolution,
the XYZ offset is `[192, 288, 0]` and the size is `[8640, 8160, 1583]`.
Check the `info` file of each volume for the bounds at a given scale.

| Mip | XYZ voxel size (nm) |
| --- | --- |
| 0 | 8 × 8 × 30 |
| 1 | 16 × 16 × 30 |
| 2 | 32 × 32 × 30 |
| 3 | 64 × 64 × 60 |
| 4 | 128 × 128 × 120 |
| 5 | 256 × 256 × 240 |

## Citation

Li et al., [Multi-level broad-yet-sparse input organization of LC-NE neurons revealed by multiplexed whole-brain EM reconstruction](https://doi.org/10.1101/2025.06.12.659365),
bioRxiv v4, 2026. [BibTeX](../CITATIONS.bib) · [Apache-2.0](../LICENSE)

Fish-X and vEM2 MiRA-ZF share tissue from the same acquisition. See the
[overlap exclusion](../models/README.md#zebrafish) before interpreting scores.
