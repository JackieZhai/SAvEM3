# SAEM² and SAvEM³ checkpoints

[Command-line examples](../docs/EMNEURON_INFERENCE.md) · [Neuroglancer setup](../probe-em/README_windows.md#local-saem2-section-models) · [File manifest](manifest.json) · [Evaluation](#evaluation)

## Choose a model

For a single section, choose a decoder that matches the outline you want.
All four SAEM² decoders share the HQ-SAM ViT-H encoder. The SAvEM³ student
takes a raw volume directly.

| Task | Required model files | CLI selection |
| --- | --- | --- |
| General EMNeuron profile | `saem2-j4.pth` | `--preset recommended` |
| Fish-X LC profile from a point or box | `saem2-p2.pth` | `--preset profile` |
| Native MiRA-ZF outline | `saem2-zf2.pth` | `--preset specialist` |
| Zebrafish profile with corrections | `saem2-zf2.pth` and `saem2-c1.pth` | `--preset signed` |
| Membrane probabilities across a volume | `savem3-emneuron.pt` | `distill.py infer --models DIR` |

Use **profile** for the wider LC outlines in the Fish-X demo. Use **signed**
to refine an outline with multiple clicks. ZF2 handles the first positive
point or a box. A second point activates C1 even if both points are positive.
Pass the complete set of points each time you [update the mask](../docs/EMNEURON_INFERENCE.md#corrections).

For [3D neuron segmentation](../docs/EMNEURON_INFERENCE.md#volume), follow
membrane prediction with watershed and fragment merging. The 3D Dice scores
below measure membrane quality before instance segmentation.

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

The verifier checks **all five** model files and optionally the encoder.
For a partial installation, go directly to [inference](../docs/EMNEURON_INFERENCE.md#environment).
Each predictor checks the files it uses. The [viewer](../probe-em/INSTALL.md#optional-saem2-section-models)
offers only presets with all required files. Inspecting the bundled Fish-X
traces requires no model files.

For a viewer with just the Fish-X and general EM section decoders, point
`--emneuron-dir` at a directory containing `sam_hq_vit_h.pth`,
`saem2-p2.pth` and `saem2-j4.pth`. The two SAEM² choices are then P2 and J4.
The [saved overview](../probe-em/examples/fish_x_lc_ne/README.md#how-the-saved-trace-was-made)
uses P2 for section masks. SAM2 Tiny provides cross-section tracking separately.
Add ZF2 and C1 for [multi-click corrections](#fish-x-corrections). The
viewer lists the pair as one choice. To show standalone ZF2 as well,
start the viewer with `--model saem2-specialist`.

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

### Fish-X corrections

Which decoder to use depends on the prompt. The table compares mask IoU on
the same 27,947 Fish-X targets in 16,450 fields outside the initial sample.
Each target has a tight-box trial and a separate sequence of clicks.
The first positive click is the same for every decoder. The simulator then
places a positive click in a missed region or a negative click in an extra
region, using each model's own errors against the reference. Each prediction
uses all clicks so far on that section. The scores give equal weight to
each of the 1,355 depths.

| SAEM² decoder | Tight box | First click | Two clicks | Five clicks |
| --- | ---: | ---: | ---: | ---: |
| P2 | **0.8061** | **0.5110** | 0.4967 | 0.4488 |
| J4 | 0.6627 | 0.4271 | 0.5287 | 0.5743 |
| ZF2 | 0.6575 | 0.4558 | 0.5307 | 0.5259 |
| ZF2 + C1 | 0.6575 | 0.4558 | **0.6505** | **0.7833** |

Use P2 for a box or a single point on Fish-X. For repeated corrections,
the signed preset starts with ZF2 and switches to C1 at the second point.
MicroSAM2 EM nuclei and SAM 2.1 Large reached 0.7836 and 0.7846, respectively,
after five simulated clicks. These scores describe single sections. They
cannot predict manual effort or the quality of a propagated 3D trace.

## Data and citations

| Resource | Role | Revision or source |
| --- | --- | --- |
| [HQ-SAM](https://github.com/SysCV/sam-hq) | Frozen ViT-H encoder for SAEM² | [Ke et al., NeurIPS 2023](../sam-hq/README.md#citation) |
| [EMNeuron](https://huggingface.co/datasets/yanchaoz/EMNeuron/tree/62df92b933550cc2a5d3849fe8543191c356f2d4) | Labeled and validation volumes, including vEM2 MiRA-ZF | [Zhang et al., MICCAI 2024](../README.md#segneuron-and-emneuron) |
| [Fish-X LC-NE Test](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test/tree/dc865fafecbe83e28b52932459cc9d3a20c6ddfc) | Evaluation volumes and LC labels | [Li et al., bioRxiv v4](../README.md#fish-x-and-mira-zf) |
| [Fish-X demo windows](../probe-em/examples/fish_x_lc_ne/manifest.json) | Bundled inference examples | [Dataset revision](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test/tree/da7559487a4161f1e6acdda8998dff56fe280849) |

For the model architecture, cite the [SAvEM³ paper](../README.md#citation).
The EMNeuron and zebrafish scores on this page describe these trained weights
and evaluation protocols. The [BibTeX file](../CITATIONS.bib) also includes
references for SAM 2 propagation and learned voxel affinities.
