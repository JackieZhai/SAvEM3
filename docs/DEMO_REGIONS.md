# Compare a neurite across sections

[Open Fish-X LC-NE Test](../probe-em/README_windows.md#1-bundled-examples)
and choose **Overlay**. The saved trace covers neurites at least 30 µm
from the soma center. The three crops show a bend, a gently sloping process
and a process that crosses the crop edge.

1. Choose **Locate window** in the overview to center on a crop.
2. Open the corresponding window from the top bar. Follow the neurite
   with **D/F** and look for gaps or a neighboring process joining the mask.
3. Press **R** to compare the original sections with
   [local realignment](../probe-em/docs/alignment.md). The middle section stays fixed.
4. To try your own trace, [place a point or draw a box](../probe-em/README_interactive.md).
   The [saved prediction](../probe-em/examples/fish_x_lc_ne/README.md#how-the-saved-trace-was-made)
   uses context beyond the crop, so a new local trace can differ at the edges.

Each crop spans 512 × 512 × 63 voxels at 8 × 8 × 30 nm. For exact locations,
see the [window manifest](../probe-em/examples/fish_x_lc_ne/windows.json).
