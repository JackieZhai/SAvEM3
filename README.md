# SAEM²-SAEvM³

Tools for 3D neuron reconstruction from electron microscopy, with SAEM² image
pretraining, SAvEM³ distillation, and interactive Neuroglancer review.

[Training and inference](docs/WORKFLOW.md) ·
[Fish-X LC-NE Test on Hugging Face](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test) ·
[Dataset setup](docs/LC_NE_TEST.md) ·
[Neuroglancer demo](probe-em/README_windows.md)

## Repository layout

| Path | Description |
| --- | --- |
| `sam-hq/` | SAM / HQ-SAM model code (upstream fork) |
| `saem2/` | SAEM² auxiliary pretraining code (HQ-SAM + membrane token) |
| `savem3/` | SAvEM³ full-stage distillation code (3D residual U-Net) |
| `probe-em/` | Probe-EM targeted neuron tracing and SAM 2 semantic verification |
| `probe-em/examples/fish_x_lc_ne/` | Bundled Fish-X LC-NE Test lc overview, window boxes, and five local examples |
| `repro/` | Data engine, MPS/CUDA environment scripts, graph-cut, postprocessing, evaluation |
| `requirements-train.txt` | Python dependencies for SAEM²/SAvEM³ training |
| `requirements-post.txt` | Python dependencies for waterz / elf / ERL postprocessing |
| `data/` | Optional local data directory (not committed) |
| `docs/` | Workflow, dataset, and development guides |
| `tests/` | Scientific invariant, training, graph-cut and Probe-EM regression tests |

## Installation

### Training environment

```bash
python3.12 -m venv .venvs/savem3
source .venvs/savem3/bin/activate
pip install torch==2.14.1 torchvision==0.29.1  # select an official CUDA index on GPU servers
pip install -r requirements-train.txt
pip check
```

On Apple Silicon, use the MPS wrapper:

```bash
cd savem3
../repro/mps_adapt/run_mps.sh main_devoem_sparse_membrane_triplet_2.py -c mem3c2c_3ds_t3t --fresh -m train
```

### Postprocessing environment

```bash
./repro/env/setup_postprocess.sh
./repro/env/run_postprocess.sh repro/savem3/distill_postprocess.py --help
```

### Probe-EM environment

Probe-EM uses Python 3.10+ (3.12 recommended) + SAM 2 and is installed separately:

```bash
cd probe-em
# see probe-em/INSTALL.md
pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1
python scripts/run_probe_em.py --config configs/config.json
```

The postprocessing environment installs:

- [funkey/waterz](https://github.com/funkey/waterz)
- [constantinpape/elf](https://github.com/constantinpape/elf) 0.5.0
- conda-forge `nifty`, `vigra`, `affogato`, `libboost-headers`, `libboost-devel`
- `kimimaro` for AxonEM-challenge ERL skeletons

## Data and pretrained weights

**[Fish-X LC-NE Test](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test)**
is the supplied test dataset: cropped, SOFIMA-aligned, normalized
zebrafish EM with corresponding labels and context volumes. Choose one of three
[Neuroglancer launch options](probe-em/README_windows.md):

| Option | Data | Opening view |
| --- | --- | --- |
| **1. `examples`** (default) | Full lc labels/meshes, five bounding boxes, and five process examples bundled in this repository, about 114 MiB | lc overview with five boxes, followed by five examples |
| **2. `full`** | Full dataset downloaded and extracted from Hugging Face, about 201 GB | Raw and label overview with optional context layers, followed by the same five examples |
| **3. `nuclei`** | Extracted overview raw at 32 x 32 x 30 nm | Nucleus segmentation from center points and the same five process examples |

The five process examples load eight saved tracing objects and 55 annotation points into
fresh review directories. Existing reviews are preserved; use
`--no-starter-session` with a new output directory to start blank.
The bundled examples need no Hugging Face download or login. For the full
dataset, request access on the dataset page and authenticate with the approved
account. See [dataset setup](docs/LC_NE_TEST.md) for download and extraction.
Model checkpoints and training data are obtained separately. Fish-X LC-NE Test
is reserved for testing.

### Neuroglancer quickstart

Install [Probe-EM with SAM 2.1](probe-em/INSTALL.md) and run these commands
from the repository root. Keep the Python server running while using the viewer.

**MicroSAM2 Tiny** is the default in all three options. The
[model selector](probe-em/README_windows.md#prediction-models) also offers
**MicroSAM2 EM nuclei (Small)** and **SAM2 Tiny**. The first prediction downloads
and verifies the selected weights. The viewer automatically uses CUDA, Apple
Metal (MPS) or CPU. Hover over the selector to see the active runtime. See
[inference options](probe-em/README_acceleration.md) for ONNX Runtime and CPU INT8.

**Option 1: bundled overview and five process windows.** No dataset download is
needed. The overview shows `lc` and `test_windows`; raw images are included in
each process window.

```bash
python probe-em/scripts/demo_windows.py \
  --dataset examples \
  --output-dir .cache/fish-x-review --open
```

**Option 2: full overview and the same five windows.** First
[download and extract the seven volumes](docs/LC_NE_TEST.md#2-full-dataset-from-hugging-face).
Whole-volume raw and optional mito, syn, ves, lcpre, and lcsyn layers are available
in the overview.

```bash
python probe-em/scripts/demo_windows.py \
  --dataset full --data-root /data/Fish-X-LC-NE-Test \
  --output-dir .cache/fish-x-review --open
```

**Option 3: nucleus segmentation on the 32 nm overview.** This requires
`zfishlc_raw/info` and all `32_32_30` raw chunks under `--data-root`; coarser scales
are used when available. Other full-volume datasets are optional.

```bash
python probe-em/scripts/demo_windows.py \
  --dataset nuclei --data-root /data/Fish-X-LC-NE-Test \
  --output-dir .cache/fish-x-review --open
```

**Click the center of each nucleus** in a slice panel, or hover and press **P**.
Keep placing centers while the model propagates in both directions. Two
workers run in parallel by default. Each completed prediction appears
automatically as a colored mask and 3D mesh. The points share a single
`nucleus_centers` layer.

Open **Queue** to locate a center, **Show** or **Hide** a mask and its mesh,
or retry a job. **Confirm all (C)** saves every ready and partial preview,
including hidden ones, in one `nuclei_saved` layer. Each nucleus keeps its
ID, color and center. Neuroglancer loads the appropriate segmentation scale
and mesh detail as you zoom. The precomputed dataset includes four label
grids from 32 x 32 x 30 to 256 x 256 x 240 nm. Other jobs keep running.
Press **C** again to add the next batch or **Confirm** on a queue row to save
one nucleus.

If a nucleus was split into two saved labels, choose **Merge IDs**. Click
the center or mask of the ID to keep, then the second nucleus. Check the
colors, choose **Review merge**, and confirm. Both points stay in
`nucleus_centers`. The two masks share the first ID and color in `nuclei_saved`.

Use `--nuclei-workers 1` to reduce memory use or
`--no-nuclei-auto-run` to place a batch and start it with **V**.
See the [nucleus guide](probe-em/README_nuclei.md) for controls and recovery.

In process windows, **P/N** adds positive/negative points, **I** predicts a
section, and **V** propagates through the range set with **B/E**. **C** saves
the object and its nonempty point layers, then starts another object in a new
color. **Y** combines the process masks after two separate **Enter**
confirmations. Individual masks and points remain available.
**D/F** moves through sections, including while dragging. Use the top-bar
selector to switch views and **R** to toggle local realignment in process windows.
See [interactive controls](probe-em/README_interactive.md).

Reusing `--output-dir` restores accepted objects. Process reviews are stored in
`neuron_<ID>/interactive/`; nucleus reviews use `nuclei/interactive/`.

### SAM / HQ-SAM weights

Put the following files under `sam-hq/pretrained_checkpoint/`:
`sam_vit_h_4b8939.pth`, `sam_vit_h_maskdecoder.pth` (and optional `vit_l`, `vit_b` variants),
then create links for SAEM²:

```bash
./repro/saem2/link_pretrained.sh
```

### SAvEM³ teacher features

Put `AC4_inputs.h5`, `AC4_labels.h5`, `AC4_features.h5`, `AC4_embeddings.h5`
under `data/AC3-AC4_new/`, then create the expected data links:

```bash
./repro/savem3/link_teacher_data.sh
```

### Data bank

The data-engine scripts read CloudVolume layers according to
`sam-hq/train/utils/location.py`. Set `SAVEM3_DATA_ROOT` if the data bank is outside
this repository:

```bash
export SAVEM3_DATA_ROOT=/path/to/data-bank-root
```

## Training

### SAEM² (Phase I)

```bash
cd saem2
python trainMemProISBI_2d_v4.py \
    --model-type vit_h \
    --checkpoint pretrained_checkpoint/sam_vit_h_4b8939.pth \
    --output work_dirs/hq_sam_h_memproisbi_2d_v4 \
    --device mps
```

See [`saem2/README.md`](saem2/README.md).

### SAvEM³ (Phase II)

```bash
cd savem3
python main_devoem_sparse_membrane_triplet_2.py \
    -c mem3c2c_3ds_t3t --fresh -m train
```

On a machine without waterz/elf, disable in-training validation:

```bash
python main_devoem_sparse_membrane_triplet_2.py \
    -c mem3c2c_3ds_t3t --fresh --no-valid --num-workers 0 -m train
```

### Probe-EM targeted tracing

```bash
cd probe-em
python scripts/run_probe_em.py --config configs/config.json
```

### Postprocessing and evaluation

```bash
./repro/env/run_postprocess.sh repro/savem3/distill_postprocess.py --affs out_affs.h5 --out-dir post/
./repro/env/run_postprocess.sh repro/evaluate/dense_eval.py --gt gt.h5 --preds seg.hdf --names SAvEM3
./repro/env/run_postprocess.sh repro/evaluate/erl.py --seg pred.h5 --gt-stats gt_skel_stats.p
```

## Acknowledgements

- [segment-anything](https://github.com/facebookresearch/segment-anything)
- [sam-hq](https://github.com/SysCV/sam-hq)
- [micro-sam](https://github.com/computational-cell-analytics/micro-sam)
- [SuperHuman](https://github.com/weih527/SuperHuman)
- [AxonEM-challenge](https://github.com/PytorchConnectomics/AxonEM-challenge)

## License

This project is licensed under the [Apache License 2.0](LICENSE), matching the
Fish-X LC-NE Test dataset. See [NOTICE](NOTICE) for copyright and attribution information.

Third-party components retain their own copyright and license notices, including
the [AxonEM-challenge MIT license](repro/evaluate/AxonEM-challenge/LICENSE).

## Citation

**SAEM²-SAEvM³: Pretrained and Distilled Models for General-purpose 3D Neuron
Reconstruction**

*Hao Zhai, Jinyue Guo, Yanchao Zhang, Jing Liu, Hua Han* <br>
*Key Laboratory of Brain Cognition and Brain-inspired Intelligence Technology,
Institute of Automation, Chinese Academy of Sciences*

Official code repository for the BIBM 2024 paper:

```bibtex
@inproceedings{Zhai-SAvEM3,
    author={Zhai, Hao and Guo, Jinyue and Zhang, Yanchao and Liu, Jing and Han, Hua},
    booktitle={2024 IEEE International Conference on Bioinformatics and Biomedicine (BIBM)},
    title={SAvEM3: Pretrained and Distilled Models for General-purpose 3D Neuron Reconstruction},
    year={2024},
    pages={3972-3977},
    doi={10.1109/BIBM62325.2024.10822494}
}
```
