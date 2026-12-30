# <img src="docs/saem.svg" width="38" height="38" align="top" alt="">&nbsp;&thinsp;SAEM²-SAvEM³

[SAEM²](saem2/README.md) outlines a neurite from a point or box on an
electron microscopy (EM) section. [SAvEM³](savem3/README.md) predicts
membranes across a volume for automatic 3D neuron segmentation.

## Try Fish-X LC-NE Test

Explore zebrafish brain EM in [Neuroglancer](probe-em/README.md) with one
overview and three cropped windows. The test covers neurites at least 30 µm
from their soma centers. You can inspect the saved traces without downloading
model weights or the full dataset.

<p align="center">
  <a href="docs/screenshots/fish-x-tracing-comparison.webp"><picture><source
    media="(prefers-reduced-motion: reduce)" srcset="docs/screenshots/fish-x-tracing.png"><img
    src="docs/screenshots/fish-x-tracing-comparison.webp" width="36%" align="middle"
    alt="SAEM² traces in distinct colors and the same neurites in pink for ground truth"></picture></a>
  &nbsp;
  <a href="docs/screenshots/fish-x-nuclei-views.webp"><picture><source
    media="(prefers-reduced-motion: reduce)" srcset="docs/screenshots/fish-x-nuclei.png"><img
    src="docs/screenshots/fish-x-nuclei-views.webp" width="36%" align="middle"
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
python probe-em/scripts/demo_windows.py --output-dir .cache/fish-x-review --open
~~~

Choose **Overlay** to compare the saved trace with the reference. Open any
crop from the top bar and use **D/F** to step through sections.

## Choose a workflow

| Task | How to start |
| --- | --- |
| [Neuron tracing](probe-em/README_interactive.md) | Click inside a neurite or draw a box around it. Press **C** to save the trace. |
| [Bidirectional nucleus tracing](probe-em/README_nuclei.md) | Click each nucleus center to trace it in both directions. |
| [3D neuron segmentation](docs/EMNEURON_INFERENCE.md#volume) | Turn membrane predictions into neuron labels with watershed and fragment merging. |

For whole-volume tracing or editable nuclei, [prepare the data](docs/LC_NE_TEST.md)
from [Hugging Face](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test).

[Models](models/README.md) · [Training](docs/WORKFLOW.md) · [All guides](docs/README.md) · [Apache-2.0](LICENSE) · [Notices](NOTICE)

## Citation

Zhai et al., [SAvEM3: Pretrained and Distilled Models for General-purpose 3D Neuron Reconstruction](https://doi.org/10.1109/BIBM62325.2024.10822494),
BIBM 2024.

[BibTeX](CITATIONS.bib) · [Citation file](CITATION.cff) · [Probe-EM](probe-em/README.md#citation) · [Models and datasets](models/README.md#data-and-citations)
