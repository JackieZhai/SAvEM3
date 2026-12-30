# SAEM²-SAvEM³ guides

Start with the [project overview](../README.md) for a runnable example.
Commands use the repository root unless a guide changes directories.

## Trace in Neuroglancer

| Goal | Start here | Details |
| --- | --- | --- |
| Inspect the bundled Fish-X examples | [Install Probe-EM](../probe-em/INSTALL.md) | [Launch the viewer](../probe-em/README_windows.md) · [Find the three processes](DEMO_REGIONS.md) |
| Trace a neuron with points or a box | [Interactive controls](../probe-em/README_interactive.md) | [Choose a model](../probe-em/README_windows.md#prediction-models) · [Local realignment](../probe-em/docs/alignment.md) |
| Trace nuclei in both directions | [Prepare the raw overview](LC_NE_TEST.md#3-nucleus-segmentation-on-the-32-nm-overview) | [Queue centers, inspect meshes and merge IDs](../probe-em/README_nuclei.md) |
| Work on the full volume | [Download Fish-X LC-NE Test](LC_NE_TEST.md#2-full-dataset-from-hugging-face) | [Overview layers and prompts](../probe-em/README_windows.md#inspect-the-saved-overview-tracing) |
| Trace from an existing segmentation | [Configure the tracer](../probe-em/configs/README.md) | [Verify connections](../probe-em/docs/trace-quality.md) · [Script reference](../probe-em/scripts/README.md) |

## Predict from the command line

- [Choose and verify weights](../models/README.md) for the annotation style and task.
- [Extract inputs](EMNEURON_INFERENCE.md#example-inputs) from a bundled window.
- [Predict a single section](EMNEURON_INFERENCE.md#single-section) or [refine a mask with several points](EMNEURON_INFERENCE.md#corrections).
- [Segment neurons in 3D](EMNEURON_INFERENCE.md#volume) and [interpret the label files](../repro/savem3/README.md#segmentation-outputs).

## Train and evaluate

Follow the [training workflow](WORKFLOW.md) for data formats and command order.
Use the [script index](../repro/README.md) for individual stages.

| Stage | Reference |
| --- | --- |
| Prepare volumes and sections | [Volume preparation](../repro/data_engine/README.md) · [Training records](../repro/saem2/README.md) |
| Train a section model | [HQ-SAM encoder](../sam-hq/README.md) · [SAEM² decoder](../saem2/README.md) · [Light microscopy](../saem2/light_microscopy/README.md) |
| Train a 3D model | [SAvEM³ architecture](../savem3/README.md) · [Teacher targets and distillation](../repro/savem3/README.md) |
| Merge fragments and score results | [Graph cut](../repro/graph_cut/README.md) · [Dense labels and skeletons](../repro/evaluate/README.md) · [Prompted masks](../probe-em/docs/local-ground-truth.md) |

## Development and attribution

[Environments](DEPENDENCIES.md) · [Regression tests](TESTING.md) · [Citations](../README.md#citation) · [BibTeX](../CITATIONS.bib) · [Notices](../NOTICE)
