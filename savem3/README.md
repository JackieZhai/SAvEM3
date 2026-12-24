# SAvEM³ volume model

Follow the [3D neuron segmentation example](../docs/EMNEURON_INFERENCE.md#volume)
to generate instance labels from a grayscale EM volume. The pretrained
[EMNeuron student](../models/README.md) predicts membrane probabilities.
The [postprocessing pipeline](../repro/savem3/README.md#inference-and-postprocessing)
uses watershed, a 2D multicut and either WaterZ or a 3D multicut to turn
those probabilities into neuron instances.

## Architecture

[UNetST_PNI](model/model_superhuman.py) is a residual 3D U-Net with
32, 64, 128 and 256 channels. It downsamples along X and Y and preserves Z.
Training matches the predicted boundary map, 32 shallow channels aligned with
HQ features and 256 deep channels aligned with SAM embeddings. Prediction
uses the boundary output. The teacher runs only during target preparation.

| Directory | Contents |
| --- | --- |
| `model/` | Student architecture, residual blocks and upsampling |
| `loss/` | Boundary, embedding, feature and optional flow regularization losses |
| `data/` · `augmentation/` | AC4 loaders, sliding windows and anisotropic transformations |
| `config/` | YAML configurations for the AC4 training path |
| `utils/` | Affinities, region graphs and segmentation operations |

## AC4 experiments

Use this path when working with separate `AC4_inputs.h5`, `AC4_labels.h5`,
`AC4_features.h5` and `AC4_embeddings.h5` files. Place them in
`data/AC3-AC4_new/` and check whether labels come from a teacher or manual
annotation before interpreting a run as label-free.

~~~bash
./repro/savem3/link_teacher_data.sh
cd savem3
python main_devoem_sparse_membrane_triplet_2.py \
  -c mem3c2c_3ds_t3t --fresh --no-valid --num-workers 0 -m train
~~~

`--fresh` starts a new fit. `--no-valid` defers WaterZ and ELF evaluation to
the [postprocessing environment](../repro/env/README.md).
The example trains the three primary targets. Use the
[configuration generator](../repro/savem3/gen_ablation_cfg.py) for boundary-only,
embedding, feature and optional flow experiments. The flow configuration
requires `AC4_flows.h5`.

See the [SAvEM³ citation](../README.md#citation).
