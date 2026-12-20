# HQ-SAM

This directory contains the [SysCV sam-hq](https://github.com/SysCV/sam-hq)
image and prompt encoders, mask decoder, predictors and data-bank configuration.
[SAEM²](../saem2/README.md) uses the frozen encoder and adds a trained membrane
head. SAM 2 supplies a separate video model in the [viewer](../probe-em/README.md).

## Checkpoints

| File | When to use it |
| --- | --- |
| `sam_hq_vit_h.pth` | Full ViT-H HQ-SAM model for the four released section decoders, cached features and teacher export |
| `sam_vit_h_4b8939.pth` | Base SAM for initializing the ViT-H training path |
| `sam_vit_h_maskdecoder.pth` | Matching base mask decoder for training |
| Trained SAEM² decoder | Membrane head and prompted masks, loaded alongside the matching encoder |

For prediction, follow [model installation](../models/README.md#installation).
For training, put the base SAM files in `sam-hq/pretrained_checkpoint/` and
use the [link script](../repro/saem2/README.md#weights). Match the model type
to the checkpoint when using a custom ViT-B, ViT-L or ViT-H model.

## Features and prompts

HQ features combine the transformed SAM embedding with early ViT features.
The resulting array has shape 32 × 256 × 256. The SAM embedding has shape
256 × 64 × 64. SAEM² uses a full-image box for the membrane prediction.

The predictor returns masks, scores and low-resolution logits. A mask prompt
uses 1 × 256 × 256 logits aligned with image resizing and padding.
[repro/sam.py](../repro/sam.py) handles those transforms and loads the local code.

## Citation

Ke et al., [Segment Anything in High Quality](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5f828e38160f31935cfe9f67503ad17c-Abstract-Conference.html),
NeurIPS 2023. [All references](../CITATIONS.bib)

```bibtex
@inproceedings{sam_hq,
  author = {Ke, Lei and Ye, Mingqiao and Danelljan, Martin and Liu, Yifan and Tai, Yu-Wing and
            Tang, Chi-Keung and Yu, Fisher},
  title = {{Segment Anything in High Quality}},
  booktitle = {Advances in Neural Information Processing Systems},
  volume = {36},
  year = {2023},
  pages = {29914--29934},
  doi = {10.52202/075280-1303}
}
```
