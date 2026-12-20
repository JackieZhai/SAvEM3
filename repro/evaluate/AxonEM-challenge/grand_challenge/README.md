# AxonEM challenge container

The upstream [container evaluator](evaluation.py) reads two instance predictions
and the matching 32 nm skeleton statistics and masks. The paths below are
relative to the input and ground-truth roots configured by the challenge runtime.

~~~text
input/
  0_human_instance_seg_pred.h5
  1_mouse_instance_seg_pred.h5
ground-truth/
  gt_human_32nm_skel_stats.p
  gt_human_32nm_mask.h5
  gt_mouse_32nm_skel_stats.p
  gt_mouse_32nm_mask.h5
~~~

For a single local SAvEM³ volume use [the ERL command](../../README.md#erl).
The local command runs independently of the challenge container.

[Upstream project](https://github.com/PytorchConnectomics/AxonEM-challenge) ·
[License](../LICENSE) · [Integration notes](../LOCAL_PATCHES.md)
