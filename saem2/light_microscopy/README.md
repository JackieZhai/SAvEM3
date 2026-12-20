# Optional light-microscopy experiments

These are separate from the [EMNeuron models](../../models/README.md).
Use the [training environment](../../docs/DEPENDENCIES.md#training-environment).
Start in `saem2/` and run the modules with `python -m light_microscopy.<module>`.
Choose the visible GPU in the shell.

| Dataset option | Record prefix | Label directory under `prepared_segments/` |
| --- | --- | --- |
| `bbbc` | `BBBC039v1` | `BBBC039v1_labels` |
| `elong` | `cell_part_elong` | `cell_part_elong_labels` |
| `weak` | `cell_part_weak` | `cell_part_weak_labels` |

Set `SAVEM3_DATA_ROOT` to an absolute data directory. Preparation writes
`<prefix>_train.json` and `<prefix>_val.json` there, alongside the prepared
label and membrane folders. Use matching image embeddings, SAM checkpoints
and base mask decoders.

BBBC039v1 uses a sorted 100/100 split. The elongated cells use four fixed
training and three validation images. The weak-cell split takes the first
141 directory entries for training and the remaining 141 for validation.
Directory order can vary between machines. Save the two JSON files and use
`--record-train` and `--record-valid` to reproduce an existing split.

~~~bash
cd saem2
export SAVEM3_DATA_ROOT=/data/light-microscopy
python -m light_microscopy.prepare --dataset bbbc
python -m light_microscopy.train_saem2 --dataset bbbc --output work_dirs/bbbc-saem2
~~~

| Module | Purpose |
| --- | --- |
| `train_saem2` | Train the membrane decoder |
| `train_hq` · `train_sam` | Train HQ-SAM or SAM baselines |
| `evaluate_hq` · `evaluate_sam` · `evaluate_microsam` | Evaluate a matching model |

The `elong` SAEM² configuration starts at epoch 12 by default and expects
`epoch_11.pth` in the output directory. Set `--restore-model` to select another
checkpoint or `--start_epoch 0` for a fresh fit. Its IoU combines HQ and SAM
logits. The `bbbc` and `weak` SAEM² configurations score the HQ output alone.
Use [the configuration module](settings.py) to inspect record and epoch defaults.
