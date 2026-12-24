# EMNeuron and zebrafish models

[Run the examples](../docs/EMNEURON_INFERENCE.md) · [File manifest](manifest.json) · [Citations](../CITATIONS.bib)

## Choose a model

| Input and task | Filename | CLI selection | Output |
| --- | --- | --- | --- |
| General EMNeuron section | `saem2-j4.pth` | `--preset recommended` | Prompted mask |
| Fish-X LC profile, one click or a box | `saem2-p2.pth` | `--preset profile` | Wider neuron outline |
| Native MiRA-ZF outline | `saem2-zf2.pth` | `--preset specialist` | Prompted mask |
| Zebrafish correction session | `saem2-c1.pth` with ZF2 | `--preset signed` | Mask from all current points |
| Grayscale EM volume | `savem3-emneuron.pt` | `distill.py infer --models` | 3D membrane probabilities |

For [3D neuron segmentation](../docs/EMNEURON_INFERENCE.md#volume), run
watershed and fragment merging on the SAvEM³ membrane probabilities.
The 3D Dice scores below evaluate the membrane map before this step.

Start with **signed** if you expect to correct a mask. ZF2 handles one positive
point or a box. The second point activates C1 even when both points are positive.
Give C1 all the points on the section. P2 targets wider profiles and works best
with a single prompt.

## Installation

Use either of the following local layouts. Run commands from the
**SAvEM3 repository root**. The verifier checks each file against the
SHA-256 digests in this checkout's [manifest](manifest.json).

If you already have the combined `EMNeuron-Recommended` kit, point the
loader to the extracted folder containing `emneuron_runs/`. The same
folder works with `--models` and the viewer's `--emneuron-dir`.

~~~bash
python -m repro.emneuron.weights ../EMNeuron-Recommended --encoder
~~~

For a standalone `SAvEM3-models.zip` archive, extract it beside the
checkout. The five files sit directly inside `SAvEM3-models/`.
Check [Releases](https://github.com/JackieZhai/SAvEM3/releases) for
published archives.

~~~bash
python -m zipfile -e ../SAvEM3-models.zip ..
python -m repro.emneuron.weights ../SAvEM3-models
~~~

For 2D prediction, place the [full ViT-H HQ-SAM file](https://huggingface.co/lkeab/hq-sam/blob/09b02a333b37772133eff3997bdba997867374b7/sam_hq_vit_h.pth)
beside the five files. It is a separate 2.57 GB download. If you already have
`sam_hq_vit_h.pth`, use that copy and run the second command to verify it.

~~~bash
curl -fL --retry 3 -o ../SAvEM3-models/sam_hq_vit_h.pth \
  https://huggingface.co/lkeab/hq-sam/resolve/09b02a333b37772133eff3997bdba997867374b7/sam_hq_vit_h.pth
python -m repro.emneuron.weights ../SAvEM3-models --encoder
~~~

SAvEM³ requires only `savem3-emneuron.pt`. For a partial installation, prediction
verifies the files it uses. The viewer offers only presets whose required files
are present. Keep the directory outside Git and install the
[inference dependencies](../docs/EMNEURON_INFERENCE.md#environment) or
[viewer dependencies](../probe-em/INSTALL.md#optional-saem2-section-models).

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

**Fish-X is the primary zebrafish evaluation.** Five LC neurons contributed
30,316 profiles at 1,355 equally weighted depths. On the much smaller set of
17 saved positives covering eight targets, P2 averaged 0.5860 per click and
Tiny averaged 0.6069. Saved points may include corrections. The larger simulated
benchmark cannot establish how users will place points.

The correction panel covers 27,947 Fish-X targets outside the initial depth
sample. A simulator chose four corrections using ground-truth errors after
the first positive. MicroSAM2 EM nuclei reached 0.7836 and SAM 2.1 Large
reached 0.7846 under that protocol. Real correction behavior may differ.

**MiRA-ZF is a development comparison.** Scores average four held-out stacks
in turn, using 1,240 native targets. The final zebrafish decoders were fitted
on all four stacks. On the same native outlines, MicroSAM2 Large reached
0.7093 for points and 0.8213 for boxes. P2 reached 0.5171 and 0.7000.
Choose ZF2 for this annotation convention.

**Shared acquisition.** The specialists used MiRA-ZF for fitting and selection.
Fish-X labels were used for evaluation. Earlier Fish-X results informed later
experiments. The primary panels exclude Fish-X depths 497–724 inclusive,
covering the registered overlap and a 64-section margin on each side.
These results measure transfer within one acquisition. They do not measure
generalization to another animal.

## Data and citations

| Resource | Role | Revision or source |
| --- | --- | --- |
| [HQ-SAM](https://github.com/SysCV/sam-hq) | Frozen ViT-H encoder for SAEM² | [Ke et al., NeurIPS 2023](../sam-hq/README.md#citation) |
| [EMNeuron](https://huggingface.co/datasets/yanchaoz/EMNeuron/tree/62df92b933550cc2a5d3849fe8543191c356f2d4) | Labeled and validation volumes, including vEM2 MiRA-ZF | [Zhang et al., MICCAI 2024](../README.md#segneuron-and-emneuron) |
| [Fish-X LC-NE Test](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test/tree/dc865fafecbe83e28b52932459cc9d3a20c6ddfc) | Evaluation volumes and LC labels | [Li et al., bioRxiv v4](../README.md#fish-x-and-mira-zf) |
| [Fish-X demo windows](../probe-em/examples/fish_x_lc_ne/manifest.json) | Bundled inference examples | [Dataset revision](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test/tree/da7559487a4161f1e6acdda8998dff56fe280849) |

For the model architecture, cite the [SAvEM³ paper](../README.md#citation).
The EMNeuron and zebrafish scores on this page describe these trained weights
and evaluation protocols. The [BibTeX file](../CITATIONS.bib) includes all five papers.
