# Probe-EM

Trace neurons and nuclei in Neuroglancer, or [check connections between
existing segments](#tracing) using raw EM images and skeletons.

## Fish-X LC-NE Test

[Install the viewer](INSTALL.md) and run this command from the repository root.

~~~bash
python probe-em/scripts/demo_windows.py --output-dir .cache/fish-x-review --open
~~~

Compare the saved prediction with the reference in the overview. To try
tracing, open any of the three cropped windows, click inside a neurite or
draw a box around it, then press **C** to keep the result. The first new
trace downloads MicroSAM2 Tiny unless you choose another model.

| Task | Guide |
| --- | --- |
| Correct a trace or combine objects | [Neuron controls](README_interactive.md) |
| Mark nucleus centers and merge labels | [Nucleus tracing](README_nuclei.md) |
| Trace anywhere in the volume | [Download Fish-X](../docs/LC_NE_TEST.md#2-full-dataset-from-hugging-face) |
| Choose a model or use local data | [Window browser](README_windows.md) |
| Adjust alignment or performance | [Local realignment](docs/alignment.md) · [Inference settings](docs/acceleration.md) |

## Tracing

If you have instance labels and skeletons, Probe-EM can start at a segment
ID and check connections near its endpoints across adjacent sections.

Copy [config.example.json](configs/config.example.json) to
`probe-em/configs/config.json`. [Configure the inputs](configs/README.md),
seed IDs and output directory. Start tracing from the repository root.

~~~bash
python probe-em/scripts/run_probe_em.py --config probe-em/configs/config.json
~~~

[Review the merge tree](docs/trace-quality.md) under
`<output_root>/<seed_id>_results_<suffix>/`.

[Command-line tools](scripts/README.md) · [Python modules](probe_em/README.md) · [Fine-tuning](finetune_sam2/README.md)

## Citation

Jiang et al., [Probe-EM: Targeted Neuron Tracing via Training-Free Semantic Verification](https://doi.org/10.1007/978-3-032-38224-5_59),
MICCAI 2026. [BibTeX](../CITATIONS.bib) · [Fish-X attribution](../docs/LC_NE_TEST.md#citation)
