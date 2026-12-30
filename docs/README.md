# SAEM²-SAvEM³ guides

[Install the viewer](../probe-em/INSTALL.md) and [open the bundled Fish-X demo](../probe-em/README_windows.md).
Run commands from the repository root unless a guide specifies a different directory.

## Trace in Neuroglancer

- [Trace a neuron](../probe-em/README_interactive.md) or [mark nucleus centers](../probe-em/README_nuclei.md).
- [Download Fish-X LC-NE Test](LC_NE_TEST.md) or [open your own volumes](../probe-em/README_windows.md#custom-manifests).
- [Choose a model](../probe-em/README_windows.md#prediction-models), [adjust local realignment](../probe-em/docs/alignment.md) or [configure acceleration](../probe-em/docs/acceleration.md).
- [Trace from an existing segmentation](../probe-em/README.md#tracing) and [verify connections](../probe-em/docs/trace-quality.md).

## Predict from the command line

[Set up the weights](../models/README.md#installation) and [extract example inputs](EMNEURON_INFERENCE.md#example-inputs).
Then [predict a section mask](EMNEURON_INFERENCE.md#single-section) or [segment a volume](EMNEURON_INFERENCE.md#volume).

## Train and evaluate

Follow the [training workflow](WORKFLOW.md) in order, or go straight to a stage.

| Stage | Guide |
| --- | --- |
| Prepare training data | [Volumes](../repro/data_engine/README.md) · [Matched sections](../repro/saem2/README.md) |
| Train a section model | [HQ-SAM](../sam-hq/README.md) · [SAEM²](../saem2/README.md) · [Light microscopy](../saem2/light_microscopy/README.md) |
| Train a volume model | [SAvEM³](../savem3/README.md) · [Distillation](../repro/savem3/README.md) |
| Reconstruct and score neurons | [Graph cut](../repro/graph_cut/README.md) · [Instance and skeleton metrics](../repro/evaluate/README.md) · [Prompted masks](../probe-em/docs/local-ground-truth.md) |

[Environments](DEPENDENCIES.md) · [Tests](TESTING.md) · [Scripts](../repro/README.md) · [Citations](../README.md#citation)
