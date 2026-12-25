# Prediction, training and evaluation

For pretrained inference, start with the [command-line examples](../docs/EMNEURON_INFERENCE.md).
For a new model, follow the [training workflow](../docs/WORKFLOW.md).
Run commands from the repository root unless a guide changes directories.

## Choose a starting point

| What you have | Guide | What you get |
| --- | --- | --- |
| A section, a prompt and a trained decoder | [Section prediction](../docs/EMNEURON_INFERENCE.md#single-section) | A profile mask on the input grid |
| A raw EM volume and a trained 3D student | [3D segmentation](savem3/README.md#inference-and-postprocessing) | Membrane probabilities, fragments and instance labels |
| CloudVolume images and labels | [Data preparation](data_engine/README.md) | Matched sections and optional cleaned labels |
| Membrane targets and SAM weights | [SAEM² records](saem2/README.md) · [Decoder training](../saem2/README.md#training) | Cached encoder features and a trained section decoder |
| A trained SAEM² teacher | [Export and distillation](savem3/README.md) | An aligned teacher bundle and a 3D student checkpoint |
| Fragments and matching teacher features | [Prompt-guided graph cut](graph_cut/README.md) | Instances merged with appearance or prompt evidence |
| Predicted instances and references | [Evaluation](evaluate/README.md) | Dense instance errors or expected run length |

## Keep the grids aligned

- `repro/volume.py` reads ZYX volumes and CZYX features. The default HDF5
  dataset is `main`. Label 0 is background. Higher boundary probabilities
  indicate a stronger membrane.
- CloudVolume stores XYZ voxels. Record the physical resolution and absolute
  origin before cropping. Use identical XY spacing and crop centers for the
  membrane targets and cached embeddings.
- The teacher renders several grids over the same physical field. Run student
  inference at the student resolution. Use a held-out volume for evaluation.
- [Export predicted instances](../probe-em/scripts/README.md#export-a-segmented-volume)
  for inspection or fragment tracing in Neuroglancer.

## Environments

Use the [inference environment](../docs/EMNEURON_INFERENCE.md#environment)
for pretrained weights, [training dependencies](../docs/DEPENDENCIES.md#training-environment)
for fitting, and the [native launcher](env/README.md#native-postprocessing)
for WaterZ and ELF. The [Apple Silicon adapter](mps_adapt/README.md)
supports AC4 scripts that call CUDA methods directly.

[Checkpoint sources](../models/README.md#data-and-citations) · [Regression tests](../docs/TESTING.md) · [Citations](../README.md#citation)
