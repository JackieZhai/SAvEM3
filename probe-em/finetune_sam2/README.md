# Fine-tune SAM2 on neuron sections

[train_sam2_neuron.py](train_sam2_neuron.py) fits the prompt encoder and mask
decoder on annotated sections. The image encoder stays frozen by default.
This optional training path produces SAM2 weights. For the SAEM² section
decoder, see [SAEM² training](../../saem2/README.md#training).

## Prepare paired images and masks

[Install SAM 2.1 and Probe-EM](../INSTALL.md#sam-21-and-microsam2). Export
paired sections and integer instance labels from your training regions.
For example, arrange [EMNeuron](https://huggingface.co/datasets/yanchaoz/EMNeuron)
sections with matching basenames as follows.

~~~text
sections/
  imgs/
    sample_001_raw.tif
  masks/
    sample_001_label.tif
~~~

Reserve label 0 for background and keep validation tissue separate.
Check that OpenCV can read each pair. Override the defaults with
`--image-dir`, `--mask-dir`, `--raw-suffix` and `--label-suffix`.

## Training

Match the checkpoint to its Hydra configuration. Run from the repository root.

~~~bash
python probe-em/finetune_sam2/train_sam2_neuron.py \
  --sam2-checkpoint /models/sam2.1_hiera_large.pt \
  --model-cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --data-root /data/sections --output-dir checkpoints_finetuned \
  --max-iterations 25000 --batch-size 16 --lr 1e-5 --weight-decay 4e-5
~~~

| Option | Default | Effect |
| --- | ---: | --- |
| `--area-num` | 1 | Maximum sampled instances per image |
| `--min-pixel-area` | 100 | Minimum component area in pixels |
| `--safety-margin` | 3 | Erosion radius for placing interior positive prompts |
| `--batch-size` | 16 | Effective batch size through gradient accumulation |
| `--save-every` | 1000 | Iterations between checkpoints |

The trainer combines focal, Dice and mask-score losses. Use `--train-adapters`
to include adapter parameters when the model exposes them. Weights & Biases
logging is opt-in with `--use-wandb`.

## Outputs

Check `training_log.txt` for the loss terms. The trainer writes model state
dictionaries to `sam2_iter_<iteration>.pt` at each save interval and the
last iteration. Keep the matching model configuration with the weights.
Evaluate on held-out sections before using a checkpoint for tracing.

## Citation

Credit [SegNeuron and the original tissue sources](../../models/README.md#data-and-citations)
for EMNeuron data and [Probe-EM](../README.md#citation) for tracing.
