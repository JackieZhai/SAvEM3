# Probe-EM

Probe-EM provides targeted neuron tracing and interactive review in Neuroglancer.
It supports point-guided image segmentation, propagation across sections,
and saved review masks.

## Fish-X LC-NE Test demo

Install the dependencies in [INSTALL.md](INSTALL.md), then choose one of three
launch options in the [window browser guide](README_windows.md):

| Option | Views and data |
| --- | --- |
| **1. `--dataset examples`** (default) | Bundled lc overview, five window boxes, and five process examples; about 114 MiB, with no dataset download or login |
| **2. `--dataset full --data-root PATH`** | Full raw/label/context overview and the same five examples; download and extract the Hugging Face volumes first |
| **3. `--dataset nuclei --data-root PATH`** | Nucleus segmentation on the 32 x 32 x 30 nm raw overview, plus the same five examples; requires the extracted raw volume's 32 nm scale and metadata |

The official dataset is
[Fish-X LC-NE Test on Hugging Face](https://huggingface.co/datasets/JackieZhai/Fish-X_LC-NE_Test).
See the [dataset guide](../docs/LC_NE_TEST.md) for access and extraction.
Fresh process reviews load eight saved objects and 55 annotation points from
the bundled starter session. Existing reviews are preserved; use
`--no-starter-session` with a new output directory to start blank.

**MicroSAM2 Tiny** is the default for process tracing and nucleus segmentation.
Use the [model selector](README_windows.md#prediction-models) to switch to
**MicroSAM2 EM nuclei (Small)** or **SAM2 Tiny**. Weights are cached on first
use. Hover over the selector to check the device and inference settings.

For nuclei, click each center in a slice panel or press **P** over it. Two
workers propagate in both section directions while you keep marking nuclei.
Colored masks and 3D meshes appear as each prediction finishes. All points
share one positive-only `nucleus_centers` layer. In **Queue**, use **Show**
or **Hide** to inspect individual predictions. **Confirm all (C)** saves all
ready and partial previews, including hidden ones, as separate labels in one
`nuclei_saved` layer. Neuroglancer loads the appropriate label grid and
mesh detail at each zoom. Use **Confirm** on a queue row to save a single
nucleus. To [merge two saved IDs](README_nuclei.md#merge-two-saved-ids),
open **Merge IDs** and click their center points, masks or meshes. The first
ID and its color are retained. Both points remain available.
See the [saved results](README_nuclei.md#saved-results) for the
four segmentation scales and a CloudVolume example.

In process windows, **C** saves the current object and starts another in a new
color. **Y** saves a binary union of the process masks after two confirmations
and retains the individual masks and annotations.

| Guide | Contents |
| --- | --- |
| [Interactive review](README_interactive.md) | Positive/negative points, I/V prediction, acceptance |
| [Nucleus segmentation](README_nuclei.md) | Parallel predictions, automatic meshes, queue controls, and recovery |
| [Test windows](README_windows.md) | Window selector, manifests, overview layers |
| [Local realignment](README_alignment.md) | Saved fields and method selection |
| [SOFIMA](README_sofima.md) | Optional local elastic registration |
| [Inference settings](README_acceleration.md) | CPU, CUDA, Apple MPS, ONNX Runtime, INT8 and benchmarking |
| [SAEM² backend](README_saem2.md) | Image prediction with the membrane decoder |
| [Evaluation](README_local_gt.md) | Bounded mask evaluation against neuron labels |

## Tracing

Copy `configs/config.example.json` to `configs/config.json` and configure raw,
segmentation, model weights, seed IDs, and output paths:

```bash
python probe-em/scripts/run_probe_em.py --config probe-em/configs/config.json
```

The tracer searches neighboring segments around skeleton endpoints and verifies
candidate connections using image and video predictions. Results are written to
`<output_root>/<seed_id>_results_<suffix>/`. See the
[configuration guide](configs/README.md), [verification guide](README_trace_quality.md),
and [script reference](scripts/README.md).

## Modules

`probe_em/` contains the viewer, model adapters, registration, and tracing code.
See its [module guide](probe_em/README.md). `finetune_sam2/` contains
[training tools](finetune_sam2/README.md) for an EM-adapted SAM2 checkpoint.

## Citation

**Probe-EM: Targeted Neuron Tracing via Training-Free Semantic Verification**

*Liuyun Jiang, Yanchao Zhang, Jinyue Guo, Chuanyue Chen, Haiyang Yan, Ye Yuan,
Jing Liu, Hua Han* <br>
*State Key Laboratory of Brain Cognition and Brain-inspired Intelligence Technology,
Institute of Automation, Chinese Academy of Sciences*

MICCAI 2026 paper: [published proceedings](https://doi.org/10.1007/978-3-032-38224-5_59).

```bibtex
@inproceedings{Jiang-Probe-EM,
    author={Jiang, Liuyun and Zhang, Yanchao and Guo, Jinyue and Chen, Chuanyue and Yan, Haiyang and Yuan, Ye and Liu, Jing and Han, Hua},
    booktitle={Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026},
    title={Probe-EM: Targeted Neuron Tracing via Training-Free Semantic Verification},
    year={2027},
    pages={624--633},
    doi={10.1007/978-3-032-38224-5_59}
}
```
