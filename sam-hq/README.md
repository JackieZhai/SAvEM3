# HQ-SAM encoder and decoder

This directory contains the [HQ-SAM implementation](https://github.com/SysCV/sam-hq)
used to extract image features for [SAEM²](../saem2/README.md) and
[SAvEM³](../savem3/README.md). [segment_anything/](segment_anything/)
provides the encoders, mask decoder and predictor. [train/](train/) contains
the training code and [volume locations](train/utils/location.py).

## Checkpoints

Match the ViT backbone to the checkpoint. The table uses ViT-H, the backbone
for the packaged SAEM² section decoders.

| File | Role |
| --- | --- |
| `sam_hq_vit_h.pth` | Full HQ-SAM model for section prediction, cached features and teacher export |
| `sam_vit_h_4b8939.pth` | Base SAM for training |
| `sam_vit_h_maskdecoder.pth` | Matching base mask decoder for initialization |
| `epoch_N.pth` from SAEM² | Trained decoder with a membrane head for teacher export |

For prediction, [install the full encoder and chosen decoder](../models/README.md#installation).
For training, put the base SAM files in `sam-hq/pretrained_checkpoint/` and
[link them into the training directory](../repro/saem2/README.md#weights).
Use the matching ViT-B or ViT-L files when training with those backbones.

## Features and prompts

The image encoder produces a 256 × 64 × 64 embedding. The decoder combines
the transformed embedding with early ViT features to produce a 32 × 256 × 256
HQ feature map. [Teacher export](../repro/savem3/README.md#teacher-contract)
uses a full-section box with the trained SAEM² decoder for the membrane map.

The predictor returns masks, scores and low-resolution logits.
[repro/sam.py](../repro/sam.py) loads this checkout's implementation and
converts binary masks into 1 × 256 × 256 prompt logits using the encoder's
resize and padding geometry. The [graph-cut tools](../repro/graph_cut/README.md)
use these transforms to compare neighboring fragments.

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
