# AC4 training on Apple Silicon

On Apple Silicon, the [AC4 launcher](../savem3/train_ablation.sh) selects
[run_mps.sh](run_mps.sh) automatically. Prepare the [AC4 data](../../savem3/README.md#ac4-experiments),
activate the [training environment](../../docs/DEPENDENCIES.md#training-environment)
and run from the repository root.

~~~bash
./repro/savem3/train_ablation.sh --no-valid --num-workers 0
~~~

To invoke the adapter directly, use the same trainer and configuration.

~~~bash
cd savem3
../repro/mps_adapt/run_mps.sh main_devoem_sparse_membrane_triplet_2.py \
  -c mem3c2c_3ds_t3t --fresh --no-valid --num-workers 0 -m train
~~~

The wrapper adds [sitecustomize.py](sitecustomize.py) to the child process's
`PYTHONPATH`. It redirects tensor and module `.cuda()` calls to the selected
device and enables CPU fallback for unsupported MPS operators. The startup
message identifies the selected device. The wrapper uses
`.venvs/savem3/bin/python` when available and otherwise runs `python3`.

`--no-valid` separates training from compiled WaterZ and ELF operations.
Run those with the [native launcher](../env/README.md#native-postprocessing).
Keep this adapter scoped to the AC4 process.

[Standalone distillation](../savem3/README.md) and
[pretrained prediction](../../docs/EMNEURON_INFERENCE.md)
accept `--device mps` directly. The [viewer](../../probe-em/INSTALL.md#apple-silicon--mps)
sets up its own backend.
