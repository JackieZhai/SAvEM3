# SAEM² section model

SAEM² predicts a prompted object mask and a membrane map from an EM
section. For the packaged J4, P2, ZF2 and C1 decoders, start with the
[section examples](../docs/EMNEURON_INFERENCE.md#single-section) or
[Neuroglancer setup](../probe-em/README_windows.md#local-saem2-section-models).

## Architecture

The [HQ-SAM encoder](../sam-hq/README.md) supplies frozen image features.
SAEM² adds a membrane token to the decoder. During training, box, point
and noisy-mask prompts target an object, while the membrane head predicts
the section boundaries. The loss combines binary cross-entropy and Dice
terms for both outputs. The packaged decoders also include a native-resolution
refinement module.

| Module | Role |
| --- | --- |
| [modeling.py](modeling.py) | Mask decoder and membrane head |
| [refiner.py](refiner.py) | Mask refinement at the original section resolution |
| [predictor.py](predictor.py) | Load matching weights, embed images and predict masks and boundaries |
| [membrane.py](membrane.py) | Inspect a connected component around a point |
| [json2d_create.py](json2d_create.py) | Convert membrane TIFFs into connected instances and split records |
| [utils/dataloader_isbi_2d_v4.py](utils/dataloader_isbi_2d_v4.py) | Match labels and cached features by dataset and section |
| [trainMemProISBI_2d_v4.py](trainMemProISBI_2d_v4.py) | Train or evaluate the section decoder |

## Training

[Prepare the weights, images and split records](../repro/saem2/README.md)
before launching from the repository root. Use absolute paths because the
launcher changes into `saem2/`.

~~~bash
export SAVEM3_DATA_ROOT=/data/em-bank
DEVICE=cuda ./repro/saem2/run_train.sh \
  --record-train "$SAVEM3_DATA_ROOT/splits/record2d_train.json" \
  --record-valid "$SAVEM3_DATA_ROOT/splits/record2d_test.json"
~~~

The default ViT-H run starts at epoch 0, trains for 12 epochs with batches
of 8 and uses a learning rate of 0.001. Override these with `--start-epoch`,
`--max-epoch-num`, `--batch-size-train` and `--learning-rate`.
Choose a batch size no larger than the available training set.
`--start-epoch` controls the epoch counter. Model restoration for evaluation
uses `--restore-model`.

Distinct record files define the two splits. If they share a file, the
last tenth of sections by index is held out. The sampler caps the number
of instances drawn per epoch for the configured training bank. For other
datasets it uses the available instances. Check the split and physical
field of view before training.

| Variable | Default or use |
| --- | --- |
| `DEVICE`, `GPU` | Requested device and visible CUDA device, default `cuda` and `0` |
| `OUT` | Output under `saem2/work_dirs/hq_sam_h_memproisbi_2d_v4/` by default |
| `SAVEM3_EMBED_ROOT` | `prepared_embedding/` under the data root |
| `SAVEM3_LABEL_ROOT` | `prepared_segments_mul_2d/` under the data root |
| `SAVEM3_MEM_ROOT` | `prepared_segments_mul_mem/` under the data root |
| `SAVEM3_NUM_WORKERS` | Training loader workers. Set to 0 for single-process reads |

## Evaluation

The trainer saves `epoch_N.pth` decoder checkpoints. Set `--save-every N` to
change the interval. The last epoch always produces a decoder and a combined
SAM checkpoint. To evaluate the decoder with box prompts after the default
12 epochs, run the following command.

~~~bash
./repro/saem2/run_train.sh --eval \
  --restore-model work_dirs/hq_sam_h_memproisbi_2d_v4/epoch_11.pth \
  --record-valid "$SAVEM3_DATA_ROOT/splits/record2d_test.json"
~~~

Use the decoder checkpoint and full HQ-SAM model together for
[teacher export](../repro/savem3/README.md#teacher-contract).
See [model evaluation](../models/README.md#evaluation) for the packaged
checkpoints and [light microscopy](light_microscopy/README.md) for
BBBC, elongated and weak-cell experiments.

## Citation

Credit [SAvEM³](../README.md#citation), [HQ-SAM](../sam-hq/README.md#citation)
and the [source datasets](../models/README.md#data-and-citations).
