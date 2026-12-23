# Fish-X LC-NE Test windows

Each [bundled window](../probe-em/examples/fish_x_lc_ne/README.md) follows one
distal LC process through 63 sections. The entire window lies at least 30 µm
from the corresponding soma center. Start with **window 2** for a gently
sloping process. **Window 1** is harder because the process bends and
travels 3.2 µm across the XY plane. **Window 3** shows a broad process
that crosses the left edge of the crop.

| Window | LC neuron | Native XYZ origin | Z range (inclusive) | Overview box | Box Z | Nearest edge to soma (µm) | Angle to Z |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | 30003 | 6124, 400, 181 | 181–243 | 221 | 212 | 39.68 | 66.2° |
| 2 | 30004 | 1008, 4380, 1032 | 1032–1094 | 460 | 1041 | 34.79 | 18.6° |
| 3 | 30005 | 4242, 1919, 1045 | 1045–1107 | 575 | 1094 | 35.01 | 42.3° |

Coordinates refer to the [Fish-X LC-NE Test](LC_NE_TEST.md) grid at
8 × 8 × 30 nm. Each window spans 512 × 512 × 63 voxels. Distance is the
shortest straight-line distance from the soma center to the window. The
angle uses a linear fit to the XY centroids of the reference mask across
sections, with all coordinates expressed in nanometres.

Each window intersects exactly one saved box and no point prompts. The
overview retains box 575 in full. Its local copy in window 3 starts at
X = 4242, the left edge of the crop, instead of X = 4097.

## Compare a process with its reference

1. [Open the demo](../probe-em/README_windows.md#start-the-fish-x-lc-ne-test-demo).
   In the overview, choose **1**, **2** or **3** next to **Locate window**.
2. Select **Overlay** to compare the prediction with the pink `lc_GT` mask.
   Use **D/F** to step through adjacent sections and **Fit** to zoom out.
3. Choose the corresponding **Test window** in the top selector. The saved
   `sam_object_001` is the native crop of `saem2_prediction`. Its box is
   in `saem2_boxes`. The binary `ground_truth` layer is the
   corresponding crop of `lc_GT`.
4. Press **R** to switch between local realignment and the original overview
   coordinates. All three windows use the same [local realignment](../probe-em/docs/alignment.md)
   settings. Each field fixes the middle section and preserves the global trend.

The [prediction example](EMNEURON_INFERENCE.md#example-inputs) extracts
the section containing box 221 and a 30-section crop. For model comparisons,
see the [separate evaluation sample](../models/README.md#zebrafish).
