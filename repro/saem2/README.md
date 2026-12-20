# Prepare SAEM² training data

These tools read the [configured data bank](../data_engine/README.md).
For pretrained prediction, use the [model guide](../../models/README.md).
Run the following commands from the repository root.

## Weights

Place `sam_vit_h_4b8939.pth` and `sam_vit_h_maskdecoder.pth` under
`sam-hq/pretrained_checkpoint/`. The [checkpoint guide](../../sam-hq/README.md)
explains the separate full HQ-SAM checkpoint for feature generation.

~~~bash
./repro/saem2/link_pretrained.sh
~~~

## Matched sections and features

Choose a configured dataset, set the absolute bank path and use the same
`--xy-nm` and centered 1024 × 1024 field of view for both exports.
For `snemi` the cache directory is `SNEMI`.

~~~bash
export SAVEM3_DATA_ROOT=/data/em-bank
python repro/saem2/make_record2d.py --datasets snemi --xy-nm 4
python repro/savem3/precompute_teacher.py --datasets snemi --xy-nm 4 \
  --write-tif --checkpoint /models/sam_hq_vit_h.pth --device auto
(cd saem2 && python json2d_create.py)
~~~

`make_record2d.py` writes membrane TIFFs. `json2d_create.py` derives
connected instances and record JSON from those TIFFs. Verify the input
directories and chosen datasets before generating records. Split the
records by specimen or region and pass distinct files to
[the training launcher](../../saem2/README.md#training).

## Inspect membrane predictions

[postprocess_trial.py](postprocess_trial.py) applies section watershed and local
3D multicut to saved membrane predictions. Use its `--help` for the input layout.
For the 3D student, follow [distillation and postprocessing](../savem3/README.md).
