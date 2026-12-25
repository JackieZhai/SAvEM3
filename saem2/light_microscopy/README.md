# Light-microscopy section experiments

Use these modules for BBBC039v1, elongated cells or weakly labeled cells.
For EM sections, see [SAEM² training](../README.md#training).
Install the [training environment](../../docs/DEPENDENCIES.md#training-environment)
and set `SAVEM3_DATA_ROOT` to an absolute data directory.

## Prepare a dataset

| `--dataset` | Label directory below `prepared_segments/` | Training / validation split |
| --- | --- | --- |
| `bbbc` | `BBBC039v1_labels` | First 100 and last 100 sorted filenames |
| `elong` | `cell_part_elong_labels` | Four fixed training and three fixed validation images |
| `weak` | `cell_part_weak_labels` | First 141 and remaining 141 entries in directory order |

~~~bash
cd saem2
export SAVEM3_DATA_ROOT=/data/light-microscopy
python -m light_microscopy.prepare --dataset bbbc
~~~

[prepare.py](prepare.py) resizes labels to 1024 × 1024 with nearest-neighbor
sampling, marks both sides of each 8-connected boundary and writes label
and membrane TIFFs. The data root receives `<prefix>_train.json` and
`<prefix>_val.json`, where the prefix is the directory name without
`_labels`. Keep both records, especially for `weak` where listing order
can vary. Reuse them with `--record-train` and `--record-valid`.

## Train or evaluate

From `saem2/`, supply matching image embeddings, base SAM weights and a
mask decoder. Select the device in the shell.

~~~bash
python -m light_microscopy.train_saem2 --dataset bbbc --output work_dirs/bbbc-saem2
~~~

| Module | Purpose |
| --- | --- |
| [train_saem2](train_saem2.py) | Train the membrane decoder |
| [train_hq](train_hq.py) · [train_sam](train_sam.py) | Fit HQ-SAM and SAM baselines |
| [evaluate_hq](evaluate_hq.py) · [evaluate_sam](evaluate_sam.py) · [evaluate_microsam](evaluate_microsam.py) | Evaluate a matching checkpoint |
| [settings](settings.py) · [data](data.py) | Inspect record paths, epoch defaults and sample preparation |

The `elong` SAEM² run continues at epoch 12 by default and looks for
`epoch_11.pth` in the output directory. Set `--restore-model` for another
checkpoint or `--start_epoch 0` for a fresh fit. Its IoU combines HQ and
SAM logits. The `bbbc` and `weak` settings score the HQ output alone.
