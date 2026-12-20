# AC4 training on Apple Silicon

Use the wrapper below for the CUDA-specific AC4 trainer. It adapts calls to
`.cuda()` and enables CPU fallback for unsupported operators. Prepare the
[AC4 inputs](../../savem3/README.md#ac4-experiments) first.

~~~bash
cd savem3
../repro/mps_adapt/run_mps.sh main_devoem_sparse_membrane_triplet_2.py \
  -c mem3c2c_3ds_t3t --fresh --no-valid --num-workers 0 -m train
~~~

For [standalone student training](../savem3/README.md) and
[pretrained prediction](../../docs/EMNEURON_INFERENCE.md), use `--device mps`
directly. The [viewer](../../probe-em/INSTALL.md#apple-silicon--mps) manages
its own MPS configuration. Run these commands outside the wrapper.
