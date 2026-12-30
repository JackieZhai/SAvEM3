# <img src="docs/saem.svg" width="38" height="38" align="top" alt="">&nbsp;&thinsp;SAEM²-SAvEM³

Trace individual neurons and nuclei across electron microscopy (EM) sections in
[Probe-EM](probe-em/README.md), or segment a whole EM volume with
[SAvEM³](savem3/README.md). [SAEM²](saem2/README.md) predicts the outline of a
structure on a section from a point or a box.

[Fish-X LC-NE Test](docs/LC_NE_TEST.md) · [Models](models/README.md) · [Prediction examples](docs/EMNEURON_INFERENCE.md) · [Training](docs/WORKFLOW.md) · [All guides](docs/README.md) · [Citations](#citation)

## Choose a workflow

| Workflow | Start with | Result |
| --- | --- | --- |
| [Neuron tracing](#neuron-tracing) | A box around a process or a point inside it | An editable mask across adjacent sections |
| [Bidirectional nucleus tracing](#bidirectional-nucleus-tracing) | One click at each nucleus center | A 3D label for every confirmed nucleus |
| [3D neuron segmentation](#3d-neuron-segmentation) | A grayscale EM volume | A volume of neuron instance IDs, without prompts |

## Try Fish-X LC-NE Test

The bundled Neuroglancer demo includes one overview and three cropped test
windows. It covers zebrafish neurites at least 30 µm from their soma centers.
You can inspect the saved predictions and reference labels without downloading
model weights or the full dataset.

<p align="center">
  <a href="docs/screenshots/fish-x-tracing-comparison.webp"><picture><source
    media="(prefers-reduced-motion: reduce)" srcset="docs/screenshots/fish-x-tracing.png"><img
    src="docs/screenshots/fish-x-tracing-comparison.webp" width="49%" align="middle"
    alt="SAEM² traces in distinct colors and the same neurites in pink for ground truth"></picture></a>
  <a href="docs/screenshots/fish-x-nuclei-views.webp"><picture><source
    media="(prefers-reduced-motion: reduce)" srcset="docs/screenshots/fish-x-nuclei.png"><img
    src="docs/screenshots/fish-x-nuclei-views.webp" width="49%" align="middle"
    alt="Two views of segmented nuclei on three EM planes and as 3D meshes"></picture></a>
  <br>
  <sub>Stills &nbsp; <a href="docs/screenshots/fish-x-tracing.png">Tracing</a> ·
  <a href="docs/screenshots/fish-x-reference.png">Ground truth</a> ·
  <a href="docs/screenshots/fish-x-nuclei.png">Nuclei 1</a> ·
  <a href="docs/screenshots/fish-x-nuclei-2.png">Nuclei 2</a></sub>
</p>

<details>
<summary>First run — install the viewer</summary>

On macOS or Linux, start with Python 3.12 and Git. For Windows or Conda,
see the [installation guide](probe-em/INSTALL.md).

~~~bash
git clone https://github.com/JackieZhai/SAvEM3.git
cd SAvEM3
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.14.1 torchvision==0.29.1
python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
python -m pip install -r probe-em/requirements.txt
~~~

</details>

Start the viewer from the repository root with the environment active.

~~~bash
python probe-em/scripts/demo_windows.py --dataset examples \
  --output-dir .cache/fish-x-review --open
~~~

Select **Overlay** to compare the [saved SAEM² trace](probe-em/examples/fish_x_lc_ne/README.md#how-the-saved-trace-was-made)
with the reference. Use **Locate window** to center on a green box with raw EM.
To inspect an extension of the trace, select a saved prompt and choose
**SAEM² · 3D** → **Go to addition** when available.

### Neuron tracing

1. Open a cropped window from the top bar. Follow the neurite across
   sections with **D/F**. Press **R** to toggle local realignment.
2. Select **Points** and click inside a profile, or select **Box** and drag
   around it in the XY panel. Each gesture starts a trace in the background.
3. Review the preview and press **C** to keep it as a new object with its
   prompts. To refine a prompt before running, turn off **Auto trace** and
   follow the [interactive controls](probe-em/README_interactive.md).

Without local SAEM² weights, new traces use MicroSAM2 Tiny. To trace with the
same SAEM² P2 decoder as the saved example, [install the decoder and encoder](probe-em/README_windows.md#local-saem2-section-models).
SAM2 Tiny tracks the mask along Z and supplies a box to P2 on each new section.
The [saved overview](probe-em/README_windows.md#inspect-the-saved-overview-tracing)
also includes 3D completions selected offline with the reference labels.

The [three crops](docs/DEMO_REGIONS.md) show a bend, a gentle slope and a
neurite crossing the edge of the image.
For raw images at every overview position, download [Fish-X LC-NE Test on Hugging Face](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test).
Follow the [restoration instructions](docs/LC_NE_TEST.md#2-full-dataset-from-hugging-face),
then launch the viewer with `--dataset full --data-root /data/Fish-X-LC-NE-Test`.

### Bidirectional nucleus tracing

Choose **Show nuclei** to inspect the saved segmentation in the overview.
To trace new nuclei, prepare the [raw overview scale](docs/LC_NE_TEST.md#3-nucleus-segmentation-on-the-32-nm-overview)
and open the editable view.

~~~bash
python probe-em/scripts/demo_windows.py --dataset nuclei \
  --data-root /data/Fish-X-LC-NE-Test --output-dir .cache/fish-x-review --open
~~~

Click once at the center of each nucleus. The viewer predicts toward lower
and higher Z while you place more centers. Inspect the meshes and press
**C** to save ready masks as separate IDs in `nuclei_saved`.
See [nucleus review and merging](probe-em/README_nuclei.md).

## 3D neuron segmentation

SAvEM³ predicts membrane probabilities. Watershed and a 2D multicut create
fragments within each section. WaterZ or a 3D multicut then connects the
fragments across sections.

### Predict membranes

Use a separate Python 3.12 environment. The example uses a bundled Fish-X
crop and the [SAvEM³ checkpoint](models/README.md#installation) in
`../SAvEM3-models/`. Choose the [PyTorch build](https://pytorch.org/get-started/locally/)
for your device.

~~~bash
python3.12 -m venv .venvs/inference
source .venvs/inference/bin/activate
python -m pip install torch==2.14.1 torchvision==0.29.1
python -m pip install -r models/requirements.txt
python -m repro.emneuron.example .cache/fish-x-inputs
python repro/savem3/distill.py infer --models ../SAvEM3-models \
  --raw .cache/fish-x-inputs/volume.npy --output .cache/membranes.h5 \
  --patch 18 144 144 --overlap 6 48 48 --channels-last-3d
~~~

### Generate neuron labels

[Install native postprocessing](repro/env/README.md#native-postprocessing)
once, then run both methods on the same membrane map.

~~~bash
./repro/env/run_postprocess.sh repro/savem3/distill_postprocess.py \
  --affs .cache/membranes.h5 --input-kind boundary \
  --out-dir .cache/neuron-instances --method both
~~~

Read `main` in `.cache/neuron-instances/seg_lmc.hdf` for the 3D multicut
labels or `seg_waterz_t0.4.hdf` for WaterZ at threshold 0.4. Both arrays
use ZYX order. See [volume inputs](docs/EMNEURON_INFERENCE.md#volume) and
[segmentation outputs](repro/savem3/README.md#segmentation-outputs).

## Repository layout

| Directory | Contents |
| --- | --- |
| [probe-em](probe-em/README.md) | Neuroglancer viewer, tracing and Fish-X examples |
| [models](models/README.md) | Weight manifest, model selection and evaluation |
| [saem2](saem2/README.md) · [sam-hq](sam-hq/README.md) | Section decoders, refinement and the shared image encoder |
| [savem3](savem3/README.md) | 3D network, losses and AC4 configurations |
| [repro](repro/README.md) | Data preparation, training, prediction and evaluation |
| [docs](docs/README.md) · [tests](docs/TESTING.md) | Guides and regression checks |

## Acknowledgements and license

This project builds on [SAM](https://github.com/facebookresearch/segment-anything),
[HQ-SAM](https://github.com/SysCV/sam-hq), [SAM 2](https://github.com/facebookresearch/sam2),
[μSAM](https://github.com/computational-cell-analytics/micro-sam),
[SuperHuman](https://github.com/weih527/SuperHuman) and
[AxonEM](https://github.com/PytorchConnectomics/AxonEM-challenge).

See [Apache-2.0](LICENSE) and [NOTICE](NOTICE) for this repository.
The [bundled Fish-X examples](probe-em/examples/fish_x_lc_ne/README.md) include their source
revision and checksums. Third-party components retain their own notices, including
the [AxonEM MIT license](repro/evaluate/AxonEM-challenge/LICENSE).

## Citation

Cite SAvEM³ for this implementation and the relevant papers for the models and
data you use. For experiments on [EMNeuron](https://huggingface.co/datasets/yanchaoz/EMNeuron)
credit SegNeuron and the [original tissue sources](https://github.com/yanchaoz/SegNeuron#datasets-and-models).
For MiRA-ZF or [Fish-X LC-NE Test](docs/LC_NE_TEST.md), credit the Fish-X acquisition.

[Download BibTeX](CITATIONS.bib) · [Citation file](CITATION.cff)

### SAvEM³

[SAvEM³: Pretrained and Distilled Models for General-purpose 3D Neuron Reconstruction](https://doi.org/10.1109/BIBM62325.2024.10822494) · Zhai et al. · BIBM 2024

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{Zhai-SAvEM3,
  author = {Zhai, Hao and Guo, Jinyue and Zhang, Yanchao and Liu, Jing and Han, Hua},
  title = {{SAvEM3: Pretrained and Distilled Models for General-purpose 3D Neuron Reconstruction}},
  booktitle = {2024 IEEE International Conference on Bioinformatics and Biomedicine (BIBM)},
  year = {2024},
  pages = {3972--3977},
  doi = {10.1109/BIBM62325.2024.10822494}
}
```

</details>

### SegNeuron and EMNeuron

[SegNeuron: 3D Neuron Instance Segmentation in Any EM Volume with a Generalist Model](https://doi.org/10.1007/978-3-031-72111-3_55) · Zhang et al. · MICCAI 2024

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{Zhang-SegNeuron,
  author = {Zhang, Yanchao and Guo, Jinyue and Zhai, Hao and Liu, Jing and Han, Hua},
  title = {{SegNeuron: 3D Neuron Instance Segmentation in Any EM Volume with a Generalist Model}},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2024},
  year = {2024},
  pages = {589--600},
  doi = {10.1007/978-3-031-72111-3_55}
}
```

</details>

### Fish-X and MiRA-ZF

[Multi-level broad-yet-sparse input organization of LC-NE neurons revealed by multiplexed whole-brain EM reconstruction](https://doi.org/10.1101/2025.06.12.659365) · Li et al. · bioRxiv v4, 2026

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

### Probe-EM

[Probe-EM: Targeted Neuron Tracing via Training-Free Semantic Verification](https://doi.org/10.1007/978-3-032-38224-5_59) · Jiang et al. · MICCAI 2026

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{Jiang-Probe-EM,
  author = {Jiang, Liuyun and Zhang, Yanchao and Guo, Jinyue and Chen, Chuanyue and
            Yan, Haiyang and Yuan, Ye and Liu, Jing and Han, Hua},
  title = {{Probe-EM: Targeted Neuron Tracing via Training-Free Semantic Verification}},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026},
  year = {2027},
  pages = {624--633},
  doi = {10.1007/978-3-032-38224-5_59}
}
```

</details>
