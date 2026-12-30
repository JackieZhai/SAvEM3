# Fish-X LC-NE Test examples

[Open the demo](../../README_windows.md#1-bundled-examples) to inspect the
overview and three cropped windows. The launcher verifies and extracts
the archives into `<output-dir>/dataset/`.

## Neuron traces

Each crop contains raw EM, reference labels, a local realignment field
and an editable crop of the saved prediction. [Compare the crops](../../../docs/DEMO_REGIONS.md)
or [extract inputs for command-line inference](../../../docs/EMNEURON_INFERENCE.md#example-inputs).

### How the saved trace was made

SAEM² P2 predicted masks from boxes and points on individual sections.
SAM2 Tiny tracked the masks along Z. A correction network trained on MiRA-ZF
refined the outlines using the images and provisional tracks.

Offline 3D completion used local motion, contours and learned estimates of
foreground and connectivity between adjacent voxels to fill gaps. Extensions
preserved existing labels. The reference guided simulated prompt placement,
tracking ranges and selection of candidate masks.

New traces use the [selected model and tracker](../../README_windows.md#prediction-models)
without offline completion. For model accuracy, see the
[separate evaluation](../../../models/README.md#evaluation).

## Nuclei

**Show nuclei** displays the saved MicroSAM2 EM nuclei (Small) predictions.
To add centers or merge labels, open the [editable nucleus view](../../README_nuclei.md).

## Data and citation

The [manifest](manifest.json) records the source revision and archive checksums.
[Window geometry](windows.json) and [overview annotations](test_windows.json)
use the native dataset grid. The examples share the [Apache-2.0 license](../../../LICENSE)
of [Fish-X LC-NE Test](../../../docs/LC_NE_TEST.md#citation).

See [SAvEM³](../../../README.md#citation) for SAEM² and the [model guide](../../../models/README.md#data-and-citations)
for the encoder and MiRA-ZF data. For propagation and learned voxel affinities,
see [Ravi et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/45c1f6a8cbf2da59ebf2c802b4f742cd-Abstract-Conference.html)
and [Turaga et al., Neural Computation 2010](https://doi.org/10.1162/neco.2009.10-08-881).
