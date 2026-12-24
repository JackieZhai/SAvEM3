# Probe-EM

Review electron microscopy sections, propagate masks through a stack or
trace a neuron across fragments in Neuroglancer. Start with
[installation](INSTALL.md) and run the commands below from the repository root.

## Fish-X LC-NE Test

~~~bash
python probe-em/scripts/demo_windows.py --dataset examples \
  --output-dir .cache/fish-x-review --open
~~~

The [overview](README_windows.md#inspect-the-saved-overview-tracing) opens with the
saved SAEM² prediction for neurons 30001–30005. Select **lc_GT** to see
ground truth for the tested processes, or **Overlay** to compare it with
the prediction. **Locate a prompt** centers the view on any of the 688 boxes
and two positive points. **lcpre** and **lcsyn** independently toggle the
labels and meshes of 29 and 800 segments, respectively. Both start hidden.

Trace in the XY panel of the overview or a process window. **Points**
enables click prompts. Enable **Box**, drag over a profile and release.
Each gesture queues a separate trace. Turn **Auto trace** off to combine
a box with **P/N** points, then press **I** for this section or **V** for
the volume. **C** saves ready objects and their prompts. The viewer adds
a draft layer when you use that prompt type. Saved SAEM² prompts remain
separate from new input.

The three [test windows](../docs/DEMO_REGIONS.md) each open on one
overview box. Each fresh review contains one saved SAEM² object and
its matching `lc_GT` reference across all 63 sections. Use **Locate window**
in the overview to compare the same process before local realignment.
Window 1 follows a bend, window 2 follows a gently sloping process and
window 3 shows a box clipped to the edge of the image.
**Show nuclei** displays the optional example with 600 centers and
599 labels. To start blank, use `--no-starter-session` with a new output
directory. Existing reviews take priority.

With `--dataset full`, the selector includes **Fish-X LC-NE Test overview**
and **Fish-X LC-NE Test nuclei**. Switching between them keeps the same
physical location. Each view retains its own zoom, layers and review.

| Option | What to provide |
| --- | --- |
| `--dataset examples` | The supplied LC overview and [three windows](examples/fish_x_lc_ne/README.md) work without a dataset download |
| `--dataset full` | Set `--data-root` to the [four extracted volumes](../docs/LC_NE_TEST.md#2-full-dataset-from-hugging-face) |
| `--dataset nuclei` | Set `--data-root` to the raw overview with its 32 × 32 × 30 nm scale and metadata |

The [model selector](README_windows.md#prediction-models) offers MicroSAM2
Tiny, MicroSAM2 EM nuclei (Small) and SAM2 Tiny. [Add the four SAEM²
decoders](README_windows.md#local-saem2-section-models) to use P2 by default
for neuron tracing. SAM2 Tiny tracks the process along Z, and the viewer
[turns each proposed mask into a box for P2](README_windows.md#tracing-across-em-sections).
Without local SAEM² weights, neuron tracing defaults to MicroSAM2 Tiny.

For [bidirectional nucleus tracing](README_nuclei.md), place one positive
point at the center of each nucleus. MicroSAM2 or SAM2 follows the nucleus
from that section toward both lower and higher Z.

## Guides

| Task | Guide |
| --- | --- |
| Switch windows and models | [Window browser](README_windows.md) |
| Refine a mask, propagate or combine saved objects | [Interactive controls](README_interactive.md) |
| Review centers, meshes and merged nuclei | [Nucleus segmentation](README_nuclei.md) |
| Load your own SAEM² decoder | [Custom checkpoint](docs/saem2.md) |
| Evaluate against local labels | [Mask evaluation](docs/local-ground-truth.md) |
| Set device, cache size or ONNX options | [Inference performance](docs/acceleration.md) |
| Align a window | [Local realignment](docs/alignment.md) and [SOFIMA](docs/sofima.md) |
| Check a proposed connection | [Tracing verification](docs/trace-quality.md) |

## Tracing

Copy `probe-em/configs/config.example.json` to `probe-em/configs/config.json`.
Set the raw volume, segmentation, model weights, seed IDs and output paths
using the [configuration guide](configs/README.md).

~~~bash
python probe-em/scripts/run_probe_em.py --config probe-em/configs/config.json
~~~

The tracer searches for neighboring segments at skeleton endpoints. It uses
predictions on individual and neighboring sections to verify candidate
connections. Results go to
`<output_root>/<seed_id>_results_<suffix>/`.

[Script reference](scripts/README.md) · [Modules](probe_em/README.md) · [SAM 2 fine-tuning](finetune_sam2/README.md)

## Citation

Jiang et al., [Probe-EM: Targeted Neuron Tracing via Training-Free Semantic Verification](https://doi.org/10.1007/978-3-032-38224-5_59),
MICCAI 2026. The proceedings volume has a 2027 print year.

```bibtex
@inproceedings{Jiang-Probe-EM,
  author = {Jiang, Liuyun and Zhang, Yanchao and Guo, Jinyue and Chen, Chuanyue and
            Yan, Haiyang and Yuan, Ye and Liu, Jing and Han, Hua},
  title = {{Probe-EM: Targeted Neuron Tracing via Training-Free Semantic Verification}},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026},
  year = {2027},
  pages = {624--633},
  doi = {10.1007/978-3-032-38224-5_59}
}
```

Credit [Fish-X](../README.md#fish-x-and-mira-zf) for the LC-NE data. For SAEM²,
see the [model and dataset references](../models/README.md#data-and-citations).
