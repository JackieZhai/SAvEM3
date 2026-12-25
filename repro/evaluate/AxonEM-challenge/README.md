# AxonEM expected run length

This directory contains the evaluation code from
[PytorchConnectomics/AxonEM-challenge](https://github.com/PytorchConnectomics/AxonEM-challenge)
used by SAvEM³. The upstream [MIT license](LICENSE) applies to these components.

## Evaluate a segmentation

Use the [native postprocessing environment](../../env/README.md#native-postprocessing).
From the repository root, pass the predicted instance labels and trusted
skeleton statistics to [erl.py](../erl.py).

~~~bash
./repro/env/run_postprocess.sh repro/evaluate/erl.py \
  --seg outputs/post/seg_lmc.hdf --gt-stats gt_skel_stats.p
~~~

The evaluator samples the predicted instance at each skeleton node and
computes length-weighted runs after accounting for splits and merges.
The output includes the measured ERL and the length-weighted mean skeleton
length. Both use the coordinate units of the reference graph.

See [ERL inputs and units](../README.md#erl) for command options and the
[wrapper guide](erl_wrapper/README.md) for graph and label conventions.
