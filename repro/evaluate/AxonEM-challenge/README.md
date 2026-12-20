# AxonEM evaluation components

SAvEM³ includes code from [PytorchConnectomics/AxonEM-challenge](https://github.com/PytorchConnectomics/AxonEM-challenge)
for expected run length (ERL). The [upstream MIT license](LICENSE) applies to these components.
See [local changes](LOCAL_PATCHES.md) for compatibility details.

## Evaluate a segmentation

Use the [postprocessing environment](../../env/README.md#native-postprocessing).
From the SAvEM3 root, supply an instance volume and trusted skeleton statistics.

~~~bash
./repro/env/run_postprocess.sh repro/evaluate/erl.py \
  --seg instances.h5 --gt-stats gt_skel_stats.p
~~~

[ERL inputs and units](../README.md#erl) · [Wrapper modules](erl_wrapper/README.md) · [Challenge container](grand_challenge/README.md)
