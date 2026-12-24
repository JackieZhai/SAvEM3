# SAEM² section model

For prediction with J4, P2, ZF2 or C1, use the
[section examples](../docs/EMNEURON_INFERENCE.md) or
[Fish-X viewer](../probe-em/README_windows.md#local-saem2-section-models).
This page describes the decoder and the training workflow for a new dataset.

## Architecture

SAEM² extends the [HQ-SAM decoder](../sam-hq/README.md) with a membrane token.
The image encoder stays frozen. Training optimizes the decoder and membrane
head with binary cross-entropy and Dice losses. The native refiner is an
additional module in the four packaged decoders.

| Module | Purpose |
| --- | --- |
| [modeling.py](modeling.py) | Decoder and membrane head with stable checkpoint parameter names |
| [refiner.py](refiner.py) | Mask refinement at the original section resolution |
| [predictor.py](predictor.py) | Strict loading, image embedding, prompted masks and membrane probabilities |
| [membrane.py](membrane.py) | Diagnostic connected component around a point |
| [json2d_create.py](json2d_create.py) | Connected instances and training records from membrane TIFFs |
| [trainMemProISBI_2d_v4.py](trainMemProISBI_2d_v4.py) | SAEM² training on cached embeddings |

## Training

Install [training dependencies](../docs/DEPENDENCIES.md) and follow
[data preparation](../repro/saem2/README.md) to link the SAM weights and build
matched targets, embeddings and split records. Set `SAVEM3_DATA_ROOT` to an
absolute directory shared by all preparation steps. Run from the repository root.

~~~bash
export SAVEM3_DATA_ROOT=/data/em-bank
DEVICE=cuda ./repro/saem2/run_train.sh \
  --record-train /data/splits/train.json \
  --record-valid /data/splits/validation.json
~~~

The launcher selects ViT-H, 12 epochs, batch size 8 and learning rate 0.001.
It writes checkpoints under `saem2/work_dirs/hq_sam_h_memproisbi_2d_v4/`.
Direct execution of the Python trainer uses different defaults. Supply a
held-out record explicitly to avoid evaluating the training set.

| Variable | Purpose |
| --- | --- |
| `SAVEM3_EMBED_ROOT` | Embedding TIFFs, normally `prepared_embedding/` under the data root |
| `SAVEM3_LABEL_ROOT` | Instance labels in `prepared_segments_mul_2d/` |
| `SAVEM3_MEM_ROOT` | Membrane targets in `prepared_segments_mul_mem/` |
| `SAVEM3_NUM_WORKERS` | DataLoader workers. Use 0 for single-process loading. |

The dataloader reads CHW and HWC embeddings. Keep section indices, XY scale
and crop coordinates identical across cached features and annotations.
The [teacher exporter](../repro/savem3/README.md) needs both the complete
HQ-SAM checkpoint and a trained SAEM² membrane head.

## Evaluation

Use [test_SAEM_2d_v4.py](test_SAEM_2d_v4.py) for the corresponding 2D
evaluation setup. For the packaged models, see [evaluation and limitations](../models/README.md#evaluation).
The EMNeuron benchmarks use held-out sections and separate prompt protocols.

## Other experiments

The [light-microscopy modules](light_microscopy/README.md) group the optional
BBBC, elongated and weak-cell experiments by task. These use separate records
and checkpoints.

## Citation

Credit [SAvEM³](../README.md#citation), [HQ-SAM](../sam-hq/README.md#citation)
and the [source datasets](../models/README.md#data-and-citations).
