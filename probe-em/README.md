# Probe-EM

Use Neuroglancer to trace a neuron from a box or a point, label nuclei from
their centers, or [verify connections between existing segments](#tracing).
The [Fish-X LC-NE Test](../docs/LC_NE_TEST.md) demo opens with saved masks,
prompts and reference labels.

## Fish-X LC-NE Test

[Install Probe-EM](INSTALL.md) and run this command from the repository root.

~~~bash
python probe-em/scripts/demo_windows.py --dataset examples \
  --output-dir .cache/fish-x-review --open
~~~

1. In **Fish-X LC-NE Test overview**, choose **Overlay**. Use **Locate window**
   → **2** to compare the saved prediction for LC 30004 with its reference.
2. Select **Test window 2 (LC 30004)** from the top bar. Move through the
   stack with **D/F**. Press **R** to inspect the effect of local realignment.
3. In the XY panel, click inside a process or enable **Box** and drag around
   it. Inspect the mask and mesh in **Queue**. Press **C** to keep ready
   results and their prompts.

The [saved overview](examples/fish_x_lc_ne/README.md#how-the-saved-trace-was-made)
combines SAEM² P2, SAM2 Tiny and offline 3D completion. Inspect the 499
simulated prompts with **SAEM² · 3D**. The `lc - lc_GT` layer keeps the
rest of each neuron visible when you switch between prediction and reference.

The bundled windows and saved predictions require no dataset download or weights.
New traces use MicroSAM2 Tiny unless you supply
[local SAEM² weights](README_windows.md#local-saem2-section-models) or choose
another model.

| Launch mode | Available data and actions |
| --- | --- |
| `--dataset examples` | Inspect the LC overview, trace in the three raw patches and open the saved nuclei overlay |
| `--dataset full` | Trace anywhere in the raw overview, open the three windows and switch to editable nuclei at the same physical position |
| `--dataset nuclei` | Trace nuclei from centers using the raw 32 × 32 × 30 nm scale and open the three process windows |

For the last two modes, [prepare the required volumes](../docs/LC_NE_TEST.md)
and pass `--data-root`. The [launcher guide](README_windows.md#start-the-fish-x-lc-ne-test-demo)
gives the complete commands.

## Guides

| Task | Guide |
| --- | --- |
| Switch windows, models or datasets | [Window browser](README_windows.md) |
| Refine a mask, propagate it and save multiple objects | [Interactive neuron tracing](README_interactive.md) |
| Queue centers, inspect meshes and merge IDs | [Bidirectional nucleus tracing](README_nuclei.md) |
| Use your own weights | [SAEM² decoder](docs/saem2.md) · [SAM2 fine-tuning](finetune_sam2/README.md) |
| Choose a device, feature cache or ONNX encoder | [Inference performance](docs/acceleration.md) |
| Align a region | [Local realignment](docs/alignment.md) · [SOFIMA](docs/sofima.md) |
| Evaluate masks or check a proposed connection | [Local labels](docs/local-ground-truth.md) · [Tracing verification](docs/trace-quality.md) |
| Integrate your own data | [Scripts](scripts/README.md) · [Python modules](probe_em/README.md) |

## Tracing

If you already have instance labels and skeletons, start from a segment ID.
Probe-EM searches near skeleton endpoints and checks each proposed connection
on individual sections and across neighboring sections.

Copy [config.example.json](configs/config.example.json) to
`probe-em/configs/config.json`. Set the volumes, skeletons, checkpoint,
seed IDs and output directory using the [configuration guide](configs/README.md).

~~~bash
python probe-em/scripts/run_probe_em.py --config probe-em/configs/config.json
~~~

Inspect `status.json`, the selected IDs and the merge tree in
`<output_root>/<seed_id>_results_<suffix>/`. The [verification guide](docs/trace-quality.md)
explains how to resume an interrupted run and review uncertain connections.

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
