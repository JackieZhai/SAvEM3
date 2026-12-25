# SAvEM³ volume model

SAvEM³ predicts a membrane probability at each voxel. To turn these probabilities into
neuron instances, follow the [pretrained 3D neuron segmentation example](../docs/EMNEURON_INFERENCE.md#volume).
To train a student, choose the guide that matches your inputs.

| Inputs | Training path |
| --- | --- |
| Raw EM sections and an SAEM² teacher | [Export an aligned teacher bundle and distil the student](../repro/savem3/README.md#teacher-contract) |
| Separate AC4 volumes for images, labels and teacher targets | [AC4 experiments](#ac4-experiments) |

## Architecture

[UNetST_PNI](model/model_superhuman.py) is a residual 3D U-Net with 32, 64, 128 and
256 channels. The network downsamples XY while maintaining the section spacing along Z.
The full training objective combines a boundary loss with two feature losses. These match
32 shallow channels to HQ features and 256 deep channels to SAM embeddings.
At inference time the student can run on raw volumes alone.

| Directory | Contents |
| --- | --- |
| [model](model/) | Student, residual blocks and upsampling |
| [loss](loss/) | Boundary, feature, embedding and motion losses |
| [data](data/) and [augmentation](augmentation/) | Volume readers, patch samplers and anisotropic transformations |
| [config](config/) | YAML settings for training and evaluation |
| [utils](utils/) | Affinities, region graphs and segmentation operations |

## AC4 experiments

Use the [training environment](../repro/env/README.md). Place these files under
`data/AC3-AC4/` at the repository root. The AC4 reader opens the `main` dataset in
each file and loads the training volumes into memory.

| File | Array |
| --- | --- |
| `AC4_inputs.h5` | Grayscale image stack in ZYX order |
| `AC4_labels.h5` | Aligned instance IDs on the same ZYX grid |
| `AC4_features.h5` | 32 HQ channels in CZYX order at one quarter of the input width and height |
| `AC4_embeddings.h5` | 256 SAM channels in CZYX order at one sixteenth of the input width and height |
| `AC4_flows.h5` | Motion field for the flow experiment only |

The default reader takes a 20 × 400 × 400 block from the input, crops it to
20 × 240 × 240 after augmentation and halves both XY dimensions for the student.
The labels supply the local connectivity targets. Keep the four volumes aligned
at their respective scales.

If the feature and embedding files are in `data/AC3-AC4_new/`, the launcher links
them into the input directory. Record the source of `AC4_labels.h5` when reporting
results, since the labels can come from a teacher or a manual annotation.

Run from the repository root. The launcher selects
[the three-target configuration](config/mem3c2c_3ds_t3t.yaml), starts a fresh fit
and selects CUDA device 0 or the [MPS adapter](../repro/mps_adapt/README.md)
on Apple Silicon. `--no-valid` skips validation and its native segmentation
dependencies. Checkpoints are still saved.

~~~bash
./repro/savem3/train_ablation.sh --no-valid --num-workers 0
~~~

For a controlled comparison, generate the variants from the same base configuration.
The generator writes to `savem3/config/ablation/`. Pass the configuration name
relative to `savem3/config/` without its `.yaml` extension.

~~~bash
python repro/savem3/gen_ablation_cfg.py
./repro/savem3/train_ablation.sh ablation/ab3_bdy_embed --no-valid --num-workers 0
~~~

| Configuration | Active targets |
| --- | --- |
| `ab1_bdy_only` | Boundary |
| `ab3_bdy_embed` | Boundary and embeddings |
| `ab4_bdy_embed_feat` | Boundary, embeddings and HQ features |
| `ab5_bdy_embed_feat_2nd` | All three targets with motion and smoothness losses |

The triplet reader opens both teacher files even when their loss weights are zero.
The flow configuration enables motion and smoothness at iteration 20,000.
Its smoothness loss computes a norm over the full patch in each direction and
sums the weighted penalties. Monitor the individual loss terms when changing
the patch size or loss weights. The default configuration leaves these terms off.

Checkpoints appear under `models/<timestamp>_<name>/model/model-NNNNNN.ckpt`.
To continue from saved weights, set `TRAIN.resume` to `true`, `TRAIN.load_path`
to the run directory and `TRAIN.model_id` to the iteration in a copy of the YAML.
Launch that configuration with `FRESH=0`. Training resumes with the saved
weights at the next iteration and a new optimizer. `TRAIN.total_iters` is the
final iteration. The last update always produces a checkpoint. Use `GPU` to
select a CUDA device.

See the [SAvEM³ citation](../README.md#citation).
