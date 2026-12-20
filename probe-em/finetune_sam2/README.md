# SAM 2 fine-tuning for NeuroSAM 2

This optional training path adapts the SAM 2 prompt encoder and mask decoder
while keeping the image encoder frozen. The [SAEM² section weights](../../models/README.md)
use a different architecture. For interactive tracing only, start with the
[viewer](../README_windows.md).

## Data

Install [SAM 2 with Probe-EM](../INSTALL.md#sam-21-and-microsam2). Extract
[EMNeuron](https://huggingface.co/datasets/yanchaoz/EMNeuron) and prepare paired
sections and integer instance labels. Reserve ID 0 for background. Keep
validation regions separate when preparing the examples.

~~~text
data_root/
  imgs/
    sample_001_raw.tif
  masks/
    sample_001_label.tif
~~~

OpenCV must be able to read each image. Set `--image-dir`, `--mask-dir`,
`--raw-suffix` and `--label-suffix` if you use another naming convention.

## Training

Run from the SAvEM3 root with prepared data and a matching SAM 2 checkpoint.

~~~bash
python probe-em/finetune_sam2/train_sam2_neuron.py \
  --sam2-checkpoint /models/sam2.1_hiera_large.pt \
  --model-cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --data-root /data/sections --output-dir checkpoints_finetuned \
  --max-iterations 25000 --batch-size 16 --lr 1e-5 --weight-decay 4e-5
~~~

`--area-num` limits instances per image. `--min-pixel-area` filters small
components. `--safety-margin` sets the erosion radius used to place positive
prompts inside an object. `--save-every` controls the checkpoint interval.

The output directory contains `sam2_iter_<iteration>.pt` and `training_log.txt`.
Weights & Biases logging is opt-in with `--use-wandb`. Tracing uses fixed weights.

## Citation

Credit [SegNeuron](../../README.md#segneuron-and-emneuron) for EMNeuron,
the original tissue sources and [Probe-EM](../README.md#citation) for tracing.
