# <img src="probe-em/probe_em/saem.svg" width="38" height="38" align="top" alt="">&nbsp;&thinsp;SAEM² and SAvEM³

Segment neurons in electron microscopy images, predict membranes in 3D volumes
and review tracing results in Neuroglancer. This repository implements
[SAvEM³](https://doi.org/10.1109/BIBM62325.2024.10822494) and includes
[Probe-EM](probe-em/README.md) for interactive tracing.

[Model guide](models/README.md) · [Prediction examples](docs/EMNEURON_INFERENCE.md) · [Fish-X demo](probe-em/README_windows.md) · [Training](docs/WORKFLOW.md) · [All guides](docs/README.md) · [Citations](#citation)

## Choose a workflow

| Goal | Model | Start here |
| --- | --- | --- |
| Segment one EM section | SAEM² J4 | [Point or box prediction](docs/EMNEURON_INFERENCE.md#single-section) |
| Trace a Fish-X LC profile with one point or a box | SAEM² P2 | [Fish-X example](docs/EMNEURON_INFERENCE.md#single-section) |
| Match native MiRA-ZF outlines | SAEM² ZF2 | [Zebrafish annotations](models/README.md#zebrafish) |
| Refine a zebrafish mask with positive and negative points | SAEM² ZF2 + C1 | [Corrections](docs/EMNEURON_INFERENCE.md#corrections) |
| Predict membranes throughout a volume | SAvEM³ | [3D prediction](docs/EMNEURON_INFERENCE.md#volume) |
| Trace across sections or review nuclei | SAEM² with video box prompts, SAM2 or MicroSAM2 | [Window browser](probe-em/README_windows.md) |

The [weight loader](models/README.md#installation) accepts the five
checkpoints in an extracted `SAvEM3-models` folder or a combined
`EMNeuron-Recommended` kit. You can [view the saved examples](#explore-fish-x-in-neuroglancer)
without model files.
The four SAEM² decoders share a separate HQ-SAM ViT-H encoder.
The 3D student runs on its own.

## Run a prediction

Use Python 3.12 from the repository root. Choose the [PyTorch build](https://pytorch.org/get-started/locally/)
for your device. Extract the [model ZIP](models/README.md#installation) beside the checkout.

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

This writes membrane probabilities to `main` in ZYX order. The
[example guide](docs/EMNEURON_INFERENCE.md) uses the same Fish-X window
for 2D prediction. Use [postprocessing](repro/savem3/README.md#inference-and-postprocessing)
to turn membrane probabilities into neuron instances.

## Explore Fish-X in Neuroglancer

Follow [Probe-EM installation](probe-em/INSTALL.md) in a separate environment.
The [Fish-X LC-NE Test overview](probe-em/README_windows.md#inspect-the-saved-overview-tracing)
shows the saved SAEM² tracing of five neurons, its 688 box prompts and two
positive points. Select **lc_GT** to see ground truth for the tested
processes, or **Overlay** to compare it with the prediction.
Use **lcpre** and **lcsyn** to show the matching labels and 3D meshes.

The three [process windows](docs/DEMO_REGIONS.md) cover neurons **30003, 30004 and 30005**.
Window 1 follows a sharp bend. Window 2 has a gentler slope. Window 3
shows a broad process at the crop boundary. Each opens on one box, with
the overview prediction and reference across all 63 sections.
Use **Locate window** to inspect the original box in the overview.
**Show nuclei** displays 600 centers and 599 saved labels in the overview.
Two centers share one label after a merge. With the [full dataset](docs/LC_NE_TEST.md#2-full-dataset-from-hugging-face),
switch between **Fish-X LC-NE Test overview** and **Fish-X LC-NE Test nuclei**
to inspect the same location in either view.

~~~bash
python probe-em/scripts/demo_windows.py --dataset examples \
  --output-dir .cache/fish-x-review --open
~~~

Views start in the `4panel-alt` layout with orthographic projection and
visible axes. `showSlices=false` hides section planes in 3D. The default
Neuroglancer cache limits are **4 G** for GPU memory and **8 G** for system memory.

In an XY panel, click to trace from a point or enable **Box** and drag a
rectangle. Each gesture queues a separate object. Turn **Auto trace** off
to combine a box with positive (**P**) and negative (**N**) points. Press
**I** for a section or **V** for a volume. **C** saves completed previews.

To trace new objects with P2, [install the local SAEM²
weights](probe-em/README_windows.md#local-saem2-section-models) and add
`--emneuron-dir ../SAvEM3-models`. P2 predicts the profiles and SAM2 Tiny
proposes boxes across sections. Without the local weights, new predictions
use MicroSAM2 Tiny by default. The [full overview and editable nuclei
view](docs/LC_NE_TEST.md) use additional raw data.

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

### HQ-SAM

[Segment Anything in High Quality](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5f828e38160f31935cfe9f67503ad17c-Abstract-Conference.html) · Ke et al. · NeurIPS 2023

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{sam_hq,
  author = {Ke, Lei and Ye, Mingqiao and Danelljan, Martin and Liu, Yifan and Tai, Yu-Wing and
            Tang, Chi-Keung and Yu, Fisher},
  title = {{Segment Anything in High Quality}},
  booktitle = {Advances in Neural Information Processing Systems},
  volume = {36},
  year = {2023},
  pages = {29914--29934},
  doi = {10.52202/075280-1303}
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
