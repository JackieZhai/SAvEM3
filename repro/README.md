# Prediction, training and evaluation scripts

Run the commands in these guides from the repository root.
For the pretrained models, start with the [examples](../docs/EMNEURON_INFERENCE.md).
For training, follow the [workflow](../docs/WORKFLOW.md).

| Module | Purpose |
| --- | --- |
| [emneuron](../docs/EMNEURON_INFERENCE.md) | Verify checkpoints, extract a bundled example and predict a section |
| [data_engine](data_engine/README.md) | Read CloudVolume layers, align volumes and prepare training labels |
| [saem2](saem2/README.md) | Link SAM weights, create membrane targets and launch decoder training |
| [savem3](savem3/README.md) | Export teacher targets, train a 3D student and infer or postprocess membranes |
| [graph_cut](graph_cut/README.md) | Derive edge features from prompted masks and aggregate fragments |
| [evaluate](evaluate/README.md) | Compute dense instance metrics, evaluate sparse regions and measure ERL |
| [env](env/README.md) | Set up training and compiled postprocessing tools |
| [mps_adapt](mps_adapt/README.md) | Run CUDA-specific AC4 scripts on Apple Silicon |

## Data flow

1. Set `SAVEM3_DATA_ROOT` to the data bank. Choose disjoint training and validation
   regions before extracting sections. Keep [Fish-X LC-NE Test](../docs/LC_NE_TEST.md)
   for evaluation.
2. Use the same physical field of view and XY resolution for the membrane
   targets, instance labels and cached SAM embeddings.
3. Train the SAEM² decoder, then export its membrane probabilities together
   with the frozen HQ features and SAM embeddings.
4. Distill the teacher outputs into a 3D student. Run it at the student resolution.
5. Convert membrane probabilities into instances before measuring segmentation
   quality or [tracing a neuron](../probe-em/README.md#tracing).

For the data sources and references used by the released checkpoints, see
[model provenance](../models/README.md#data-and-citations).
