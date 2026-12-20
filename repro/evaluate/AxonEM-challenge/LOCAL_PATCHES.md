# AxonEM integration notes

[Upstream source](https://github.com/PytorchConnectomics/AxonEM-challenge) ·
[License](LICENSE) · [Run the evaluator](../README.md#erl)

The [SAvEM³ entry point](../erl.py) calls
[the AxonEM evaluator](erl_wrapper/test_axonEM.py). This copy includes the
following compatibility changes and limits.

- [eval_erl.py](erl_wrapper/eval_erl.py) fixes the function declaration for
  `compute_segment_lut_tile_combine`.
- [data_io.py](erl_wrapper/data_io.py) implements `write_vol` for HDF5 and TIFF.
- [test_j1026.py](erl_wrapper/test_j1026.py) contains syntax fixes. The FFN example
  was checked for compilation only.
- [test_volume.py](erl_wrapper/test_volume.py) refers to a missing
  `compute_node_segment_lut` helper. Use the wrapper command above for ERL.

The local guides describe the bundled paths and the 32 nm challenge inputs
read by [evaluation.py](grand_challenge/evaluation.py).
