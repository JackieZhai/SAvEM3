# Guides

Start at the [project overview](../README.md) or go directly to a task.
All commands use the repository root unless a guide changes directories.

## Predict with the five checkpoints

| Task | Guide |
| --- | --- |
| Pick a model or compare results | [Model guide and evidence](../models/README.md) |
| Install weights and verify checksums | [Model installation](../models/README.md#installation) |
| Make a mask from a point or a box | [Section examples](EMNEURON_INFERENCE.md#single-section) |
| Refine a mask with several points | [Corrections](EMNEURON_INFERENCE.md#corrections) |
| Segment neurons in 3D | [Membrane prediction and instance segmentation](EMNEURON_INFERENCE.md#volume) |

## Review Fish-X in Neuroglancer

| Task | Guide |
| --- | --- |
| Set up the viewer | [Installation](../probe-em/INSTALL.md) and [launcher](../probe-em/README_windows.md) |
| Find the process windows or restore the full volume | [Window geometry](DEMO_REGIONS.md) and [LC-NE Test data](LC_NE_TEST.md) |
| Trace processes or label nuclei | [Interactive controls](../probe-em/README_interactive.md) and [nucleus review](../probe-em/README_nuclei.md) |
| Tune performance, alignment or verification | [Probe-EM guide index](../probe-em/README.md#guides) |

## Train and evaluate

| Task | Guide |
| --- | --- |
| Follow the full workflow | [Training and inference](WORKFLOW.md) and [script index](../repro/README.md) |
| Prepare volumes and train a decoder | [Data engine](../repro/data_engine/README.md), [HQ-SAM](../sam-hq/README.md) and [SAEM²](../saem2/README.md) |
| Distill and segment a volume | [SAvEM³ architecture](../savem3/README.md), [teacher export and student training](../repro/savem3/README.md) and [graph cut](../repro/graph_cut/README.md) |
| Measure instance quality | [Dense and sparse evaluation](../repro/evaluate/README.md) |

## Develop and cite

[Dependencies](DEPENDENCIES.md) · [Tests](TESTING.md) · [Citations](../README.md#citation) · [BibTeX](../CITATIONS.bib) · [Notices](../NOTICE)
