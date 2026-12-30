# SAEM² and SAvEM³ checkpoints

[Command-line examples](../docs/EMNEURON_INFERENCE.md) · [Neuroglancer setup](../probe-em/README_windows.md#local-saem2-section-models) · [File manifest](manifest.json) · [Evaluation](#evaluation)

## Choose a model

For a new Fish-X trace, start with P2. For [multiple corrections](#fish-x-corrections)
to one outline, choose the signed preset. SAEM² requires the HQ-SAM ViT-H
encoder. SAvEM³ runs directly on raw volumes.

| Task | Required model files | CLI selection |
| --- | --- | --- |
| General EMNeuron profile | `saem2-j4.pth` | `--preset recommended` |
| Fish-X LC profile from a point or box | `saem2-p2.pth` | `--preset profile` |
| Native MiRA-ZF outline | `saem2-zf2.pth` | `--preset specialist` |
| Zebrafish profile with corrections | `saem2-zf2.pth` and `saem2-c1.pth` | `--preset signed` |
| Membrane probabilities across a volume | `savem3-emneuron.pt` | `distill.py infer --models DIR` |

For [3D neuron segmentation](../docs/EMNEURON_INFERENCE.md#volume), follow
membrane prediction with watershed and fragment merging.

## Installation

The checkout contains the [expected filenames and SHA-256 digests](manifest.json).
Keep weights outside the repository. The command-line examples use
`--models ../SAvEM3-models` and the viewer uses `--emneuron-dir ../SAvEM3-models`.

### Standalone model directory

If you have `SAvEM3-models.zip`, extract it beside the checkout. The five
files listed above belong directly in `SAvEM3-models/`. Run from the repository root.

~~~bash
python -m zipfile -e ../SAvEM3-models.zip ..
python -m repro.emneuron.weights ../SAvEM3-models
~~~

For SAEM², place the [full ViT-H checkpoint](https://huggingface.co/lkeab/hq-sam/blob/09b02a333b37772133eff3997bdba997867374b7/sam_hq_vit_h.pth)
beside the decoders. Skip the 2.57 GB download if you already have this file.

~~~bash
curl -fL --retry 3 -o ../SAvEM3-models/sam_hq_vit_h.pth \
  https://huggingface.co/lkeab/hq-sam/resolve/09b02a333b37772133eff3997bdba997867374b7/sam_hq_vit_h.pth
python -m repro.emneuron.weights ../SAvEM3-models --encoder
~~~

### Combined kit or partial installation

For `EMNeuron-Recommended`, supply the directory containing `emneuron_runs/`
to either interface. Keep the kit's internal layout intact.

~~~bash
python -m repro.emneuron.weights ../EMNeuron-Recommended --encoder
~~~

The verifier checks the complete kit. For a partial installation, load only
the files for your task. For example, `sam_hq_vit_h.pth`, `saem2-p2.pth`
and `saem2-j4.pth` enable P2 and J4 in the [viewer](../probe-em/README_windows.md#local-saem2-section-models).
Add both ZF2 and C1 for the correction preset.

## Evaluation

Scores below are mask IoU for prompts and membrane Dice for unprompted 3D
prediction. Point scores average three independent interior placements on each
target. Box scores use tight boxes. MicroSAM2 Tiny is the interactive reference.

### EMNeuron

| Task | Model | Score | Reference | Score |
| --- | --- | ---: | --- | ---: |
| Single interior point | J4 | 0.6981 | MicroSAM2 Tiny | 0.6692 |
| Tight box | J4 | 0.7954 | MicroSAM2 Tiny | 0.7658 |
| 3D membrane prediction | SAvEM³ | 0.6981 | SAEM² teacher | 0.6649 |

The eight validation volumes contribute equally. The prompt benchmark covers
6,976 objects on 872 sections. Development used separate sections from the same
volumes. Rank depends on tissue and annotation width. With wider alternative
masks where available, Tiny led J4 by 2.24 points for clicks and 3.57 points
for boxes. The student improved Dice on seven of eight volumes.

### Zebrafish

| Panel | Task | Model | IoU | Reference | IoU |
| --- | --- | --- | ---: | --- | ---: |
| Fish-X | Single interior point | P2 | 0.5118 | MicroSAM2 Tiny | 0.4451 |
| Fish-X | Tight box | P2 | 0.8060 | MicroSAM2 Tiny | 0.7128 |
| Fish-X | Five simulated clicks | ZF2 + C1 | 0.7833 | MicroSAM2 Tiny | 0.7347 |
| MiRA-ZF | Single interior point | ZF2 | 0.6946 | MicroSAM2 Tiny | 0.6460 |
| MiRA-ZF | Tight box | ZF2 | 0.8173 | MicroSAM2 Tiny | 0.7810 |
| MiRA-ZF | Five simulated clicks | ZF2 + C1 | 0.8209 | ZF2 alone | 0.6720 |

The Fish-X point and box trials use 30,316 profiles from five neurons,
with equal weight per depth. The [correction trials](#fish-x-corrections)
use a subset. MiRA-ZF is a development comparison with one of four
stacks held out in turn. The final decoders used all four stacks.

**Shared tissue.** MiRA-ZF and Fish-X come from one acquisition. The primary
Fish-X evaluation excludes sections 497–724, including a 64-section margin
on either side of the overlap. Earlier Fish-X results informed later
experiments. These scores measure transfer within the same animal.

### Fish-X corrections

On 27,947 profiles outside the initial sample, each decoder received a
tight box in one trial and a sequence of clicks in another. The first
positive click was identical across decoders. A simulator then added
positive or negative points based on each decoder's errors against the
reference. Scores weight each of the 1,355 depths equally.

| SAEM² decoder | Tight box | First click | Two clicks | Five clicks |
| --- | ---: | ---: | ---: | ---: |
| P2 | **0.8061** | **0.5110** | 0.4967 | 0.4488 |
| J4 | 0.6627 | 0.4271 | 0.5287 | 0.5743 |
| ZF2 | 0.6575 | 0.4558 | 0.5307 | 0.5259 |
| ZF2 + C1 | 0.6575 | 0.4558 | **0.6505** | **0.7833** |

The signed preset uses ZF2 for a box or one point and switches to C1 on
the second point. These single-section scores do not estimate manual effort
or accuracy after propagation.

## Data and citations

| Resource | Role | Revision or source |
| --- | --- | --- |
| [HQ-SAM](https://github.com/SysCV/sam-hq) | Frozen ViT-H encoder for SAEM² | [Ke et al., NeurIPS 2023](../sam-hq/README.md#citation) |
| [EMNeuron](https://huggingface.co/datasets/yanchaoz/EMNeuron/tree/62df92b933550cc2a5d3849fe8543191c356f2d4) | Labeled and validation volumes, including vEM2 MiRA-ZF | [Zhang et al., MICCAI 2024](https://doi.org/10.1007/978-3-031-72111-3_55) |
| [Fish-X LC-NE Test](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test/tree/dc865fafecbe83e28b52932459cc9d3a20c6ddfc) | Evaluation volumes and LC labels | [Li et al., bioRxiv v4](../docs/LC_NE_TEST.md#citation) |
| [Fish-X demo windows](../probe-em/examples/fish_x_lc_ne/manifest.json) | Bundled inference examples | [Dataset revision](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test/tree/da7559487a4161f1e6acdda8998dff56fe280849) |

Cite [SAvEM³](../README.md#citation) for the architecture. For EMNeuron,
credit SegNeuron and the [original tissue sources](https://github.com/yanchaoz/SegNeuron#datasets-and-models).
[Download BibTeX](../CITATIONS.bib).
