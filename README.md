# <img src="docs/saem.svg" width="38" height="38" align="top" alt="">&nbsp;&thinsp;SAEM²-SAvEM³

Trace neurons and nuclei across electron microscopy (EM) sections in
[Probe-EM](probe-em/README.md) or segment neurons throughout a 3D EM volume
with [SAvEM³](https://doi.org/10.1109/BIBM62325.2024.10822494).

[Model guide](models/README.md) · [Prediction examples](docs/EMNEURON_INFERENCE.md) · [Fish-X demo](probe-em/README_windows.md) · [Training](docs/WORKFLOW.md) · [All guides](docs/README.md) · [Citations](#citation)

## Choose a workflow

| Workflow | Input | Result |
| --- | --- | --- |
| [Neuron tracing](#neuron-tracing) | A box around a neuron profile or a point inside it | A mask of the selected process across neighboring sections |
| [Bidirectional nucleus tracing](#bidirectional-nucleus-tracing) | One positive point at the center of each nucleus | One 3D mask per nucleus, traced in both directions along Z |
| [3D neuron segmentation](#3d-neuron-segmentation) | A raw EM volume (no prompts required) | A 3D label volume with a distinct ID for each predicted neuron instance |

## Explore Fish-X in Neuroglancer

Follow the [Probe-EM installation guide](probe-em/INSTALL.md) in a separate
environment. Run this command from the repository root to inspect the saved
[Fish-X LC-NE Test](docs/LC_NE_TEST.md) examples without downloading model weights.

~~~bash
python probe-em/scripts/demo_windows.py --dataset examples \
  --output-dir .cache/fish-x-review --open
~~~

The [viewer](probe-em/README_windows.md#display-and-session-options) opens in
the orthographic `4panel-alt` layout with visible axes. `showSlices=false`
hides section planes in 3D. The GPU and system cache limits are **4 G** and
**8 G**, respectively.

### Neuron tracing

The [overview](probe-em/README_windows.md#inspect-the-saved-overview-tracing)
shows the saved SAEM² traces of five neurons and the prompts used to
produce them (688 boxes and two positive points). Select **lc_GT** for the
reference labels or **Overlay** to compare them with the prediction.
**lcpre** and **lcsyn** show the corresponding labels and 3D meshes.

Start with [Test window 2](docs/DEMO_REGIONS.md) for a gently sloping process.
Window 1 follows a sharp bend and window 3 shows a broad process at the
crop boundary. Each window opens on one box and shows both the prediction
and the reference across 63 sections. Use **Locate window** to find that
box in the overview.

In the XY panel, click inside the process or turn on **Box** and drag a
rectangle around it. Each gesture starts a separate trace. To combine a
box with positive (**P**) and negative (**N**) points, turn **Auto trace**
off. Press **I** to predict one section or **V** to trace across sections.
Press **C** to save completed previews.

The [example command](#explore-fish-x-in-neuroglancer) uses MicroSAM2 Tiny
for new traces. To use SAEM² P2 as in the saved example, [install the
SAEM² weights and shared HQ-SAM encoder](probe-em/README_windows.md#local-saem2-section-models)
and add `--emneuron-dir ../SAvEM3-models` to the command.

[SAEM²](probe-em/README_windows.md#tracing-across-em-sections) segments the
section you mark. SAM2 Tiny tracks that mask along Z. For each neighboring
section, the viewer computes a bounding box from the proposed mask and
uses it to prompt SAEM² automatically.

### Bidirectional nucleus tracing

**Show nuclei** displays the saved example with 600 centers and 599 labels.
Two centers share a label after a merge. To trace new nuclei, follow the
[raw data setup](docs/LC_NE_TEST.md#3-nucleus-segmentation-on-the-32-nm-overview)
and launch the [nucleus view](probe-em/README_nuclei.md).

~~~bash
python probe-em/scripts/demo_windows.py --dataset nuclei \
  --data-root /data/Fish-X-LC-NE-Test --output-dir .cache/fish-x-review --open
~~~

Click once at the center of each nucleus. The viewer traces from the
marked section toward both lower and higher Z while you place more points.
Review the masks and meshes, then press **C** to save ready previews as
separate labels in `nuclei_saved`.

With the [full dataset](docs/LC_NE_TEST.md#2-full-dataset-from-hugging-face),
switch between **Fish-X LC-NE Test overview** and **Fish-X LC-NE Test nuclei**
to inspect the same location in either view.

## 3D neuron segmentation

SAvEM³ predicts a membrane probability for each voxel. Watershed splits
each XY section into fragments, and a 2D multicut merges fragments within
each section. WaterZ or a 3D multicut then groups the fragments across
sections into neuron instances.

### Predict membranes

Use Python 3.12 from the repository root. Choose the [PyTorch build](https://pytorch.org/get-started/locally/)
for your device. Extract the [model ZIP](models/README.md#installation)
beside the checkout. The weight loader also accepts the combined
`EMNeuron-Recommended` kit. The example uses a small volume from
Fish-X window 1.

~~~bash
python3.12 -m venv .venvs/inference
source .venvs/inference/bin/activate
python -m pip install torch==2.14.1 torchvision==0.29.1
python -m pip install -r models/requirements.txt
python -m repro.emneuron.weights ../SAvEM3-models
python -m repro.emneuron.example .cache/fish-x-inputs
python repro/savem3/distill.py infer --models ../SAvEM3-models \
  --raw .cache/fish-x-inputs/volume.npy --output .cache/membranes.h5 \
  --patch 18 144 144 --overlap 6 48 48 --channels-last-3d
~~~

### Generate neuron labels

Set up the [postprocessing environment](repro/env/README.md#native-postprocessing)
once, then run both methods on the same membrane map.

~~~bash
./repro/env/run_postprocess.sh repro/savem3/distill_postprocess.py \
  --affs .cache/membranes.h5 --input-kind boundary \
  --out-dir .cache/neuron-instances --method both
~~~

Open `.cache/neuron-instances/seg_lmc.hdf` for the 3D multicut result.
WaterZ writes a separate segmentation for each threshold, for example
`seg_waterz_t0.4.hdf`. Each file stores the instance IDs in the HDF5 dataset
`main` in ZYX order. See [supported input formats](docs/EMNEURON_INFERENCE.md#volume)
and the [full list of output files](repro/savem3/README.md#segmentation-outputs).

## Repository layout

| Directory | Contents |
| --- | --- |
| [models](models/README.md) | Five model descriptions, checksums and inference dependencies |
| [saem2](saem2/README.md) · [sam-hq](sam-hq/README.md) | Section decoder, native refinement and the shared image encoder |
| [savem3](savem3/README.md) | 3D network, losses and training configurations |
| [repro](repro/README.md) | Prediction, data preparation, training, postprocessing and evaluation |
| [probe-em](probe-em/README.md) | Neuroglancer viewer, tracing and Fish-X examples |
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
