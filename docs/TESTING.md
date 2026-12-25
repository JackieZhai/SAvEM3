# Tests

Run from the source root with the dependencies for the components being tested.
Install Git for the source text check. It uses Git's ignore rules in both a
checkout and an extracted source ZIP. Prediction alone does not require Git.

~~~bash
python -m pip install pytest
python -m pytest tests/ -q -rs
python repro/check_english.py
~~~

In a Git checkout, also run `git diff --check` before committing edits.

The suite checks training records, checkpoint resume, label rotation, probability conventions,
graph cut, volume coordinates, dense and skeleton metrics, 64-bit labels,
tracing, interactive correction, local realignment, nucleus queues, merges
and viewer navigation. It uses bundled
Fish-X windows and metadata fixtures for full-volume setup. Missing optional
dependencies or weights appear as skipped tests.

## Check the five models

In the [inference environment](EMNEURON_INFERENCE.md#environment), verify
the [model files](../models/README.md#installation) before running inference.

~~~bash
python -m repro.emneuron.weights ../SAvEM3-models --encoder
python -m pytest tests/test_emneuron_release.py -q
~~~

The section and volume examples use window 30003. The [example commands](EMNEURON_INFERENCE.md)
cover single points, boxes, signed corrections and 3D prediction. Use fresh output
paths. Compare predictions from different devices with a tolerance near the mask
threshold. Example agreement measures reproducibility. Use the
[separate evaluation protocols](../models/README.md#evaluation) for accuracy.

## Optional model tests

Install [Probe-EM with SAEM²](../probe-em/INSTALL.md#optional-saem2-section-models)
and pytest. Supply the model folder and a matching SAM2 Tiny checkpoint to
exercise single-section prediction and propagation across sections.

~~~bash
PROBE_EM_EMNEURON_DIR=../SAvEM3-models \
PROBE_EM_SAM2_CHECKPOINT=/models/sam2_hiera_tiny.pt \
SAVEM3_TEST_DEVICE=cpu \
python -m pytest tests/test_emneuron_viewer.py tests/test_interactive_propagation.py -q -rs
~~~

The SAM2 checkpoint must match `sam2_hiera_t.yaml`. Use `cpu`, `mps` or
`cuda` for `SAVEM3_TEST_DEVICE`. These tests read local weights.

| Variable | Check enabled |
| --- | --- |
| `SAVEM3_SOFIMA_PYTHON` | Run the isolated SOFIMA integration test with this Python executable |
| `SAVEM3_SECURITY_VALIDATE_RUNTIME=1` | Compare Torch and torchvision with the pinned versions |
| `PROBE_EM_EMNEURON_REFERENCE` | Compare predicted masks against optional `metadata/<preset>/neuron_30003_z212.npz` files containing `point`, `positives`, `corrected` and `box` masks |

ELF and WaterZ checks require the [postprocessing environment](../repro/env/README.md).
See [dependencies](DEPENDENCIES.md) for the optional ONNX and alignment packages.

## Manual viewer checks

Use the supplied [Fish-X LC-NE Test windows](DEMO_REGIONS.md) to check rendering and
interaction. Switch windows, move through Z with D/F during dragging, toggle R,
add positive and negative points, run I, set B/E, run V, and save an object with C.
Create another object and check its new color and retained per-object point layers.
Use Y and both confirmations to save the final process mask. Verify cancellation as well.
Verify annotation persistence and overlays on prompted and unprompted sections.

In the [nucleus overview](../probe-em/README_nuclei.md), place three centers
without waiting. With two workers, check that the third center queues. Switch
windows and return. Hide one preview in **Queue** and check that its center
remains visible. Press **C** while another job runs. Check that completed
previews become distinct labels in `nuclei_saved` and that the hidden label
stays hidden until you click **Show**. Confirm a later result from its queue
row and verify that it joins the same layer. After the write finishes, check
the four segmentation scales in `nuclei_saved/info`. Zoom out to check
coarser label requests, then zoom in and check for byte-range requests to
`mesh/<ID>`. Verify that each mesh matches its colored slice overlay and that
stopping or removing one job leaves the others intact.

On a copy of the review, open **Merge IDs** and click a saved center and a
second saved mask. Check that dragging and clicking background add no points.
Use **Swap**, review the direction and cancel. Check that the labels are
unchanged. Repeat and confirm the merge. Verify that both points select the
retained ID, its mesh covers both regions and the other labels keep their
colors. Reopen the output directory and check the queue, the four label
levels and any remaining previews.

Keep new review outputs, browser captures, and performance measurements outside
source control. The bundled starter reviews are versioned demo examples.
