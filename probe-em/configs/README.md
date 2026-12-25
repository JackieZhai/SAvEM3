# Fragment tracing and review configurations

These JSON files are for tracing from **existing segment IDs** and reviewing
the selected fragments. To trace from a click or a box, use the
[Fish-X window browser](../README_windows.md) directly.

## Configure a trace

Copy [config.example.json](config.example.json) to `probe-em/configs/config.json`.
Replace the placeholder paths and seed list. Relative paths resolve from your
working directory. The examples below run from the repository root.

| Field | What to set |
| --- | --- |
| `raw_path`, `seg_path` | Matching precomputed image and instance volumes. The segmentation needs skeletons with vertices in physical nanometers |
| `checkpoint_sam`, `model_cfg_sam` | Local SAM2 checkpoint and matching Hydra resource, such as `configs/sam2.1/sam2.1_hiera_l.yaml` |
| `seed_ids` | Positive segment IDs present in the segmentation. Duplicate IDs run once |
| `seed_list_file` | Optional text file with one ID per line. Takes precedence over `seed_ids` |
| `target_mip` | Existing scale for skeleton coordinate conversion. Use 0 for single-scale exports |
| `output_root`, `suffix` | Each seed writes to `<output_root>/<seed>_results_<suffix>/` |

If you already have ZYX arrays, [export a local cache](../scripts/README.md#export-a-segmented-volume)
with skeletons, a seed and a checkpoint. The resulting `trace_config.json`
uses absolute paths and a two-node limit.

## Run and resume

~~~bash
python probe-em/scripts/run_probe_em.py --config probe-em/configs/config.json
python probe-em/scripts/run_probe_em.py --config probe-em/configs/config.json --resume
~~~

Use the second command to resume an interrupted or limited run. Check
`status.json` and `run_manifest.json` before restarting. Choose a new output
directory or suffix if you change the data, model, field or verification policy.

| Setting | Effect |
| --- | --- |
| `device` | `auto`, `cpu`, `mps` or a CUDA device such as `cuda:0` |
| `max_workers`, `slice_workers` | Concurrent seed processes and slice I/O threads. Start with one seed worker on a single accelerator |
| `debug_limit` | Nodes per invocation. Use 0 or `null` to remove the limit |
| `random_seed` | Reproducible per-segment prompt sampling, default 42 |
| `verification_policy` | `guarded` checks identity, coverage, agreement across sections and topology. `paper` uses the original connection thresholds |
| `sam2_num_frames` | Section count for connection checks. Guarded tracing can extend a five-section sequence to cover a gap |
| `keep_inputs` | Retain model input crops for inspection |
| `align_z`, `align_z_field` | Optional tracer alignment or a cached field. The tracer defaults to off. Automatic estimation assumes 8 × 8 × 30 nm |

The window browser controls [local realignment](../docs/alignment.md)
independently. See [verification](../docs/trace-quality.md) for how candidates
are accepted or sent for review.

## Configure segment review

Copy [verification_config.example.json](verification_config.example.json)
to `probe-em/configs/verification_config.json`. Set `raw_path`, `seg_path`,
`results_folder` and `gt_folder`. For local use, set `bind_address`,
`data_bind_address` and `host_ip` to `127.0.0.1`.

~~~bash
python probe-em/scripts/verify_traces_neuroglancer.py \
  --config probe-em/configs/verification_config.json
~~~

The reviewer saves `<seed>_gt_segments.txt` in `gt_folder`.
[Evaluate the selected IDs](../scripts/README.md#review-a-fragment-trace)
against these annotations.
