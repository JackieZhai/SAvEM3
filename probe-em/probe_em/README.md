# Probe-EM modules

For the user-facing workflow see [Probe-EM](../README.md). The [model guide](../../models/README.md)
describes the four SAEM² section decoders and the separate 3D student.

| Module | Responsibility |
| --- | --- |
| `emneuron_models.py` | Verify local weights, share one encoder and record the decoder used for each mask |
| `interactive.py` | Manual signed points, boxes, asynchronous predictions and confirmation |
| `neuron_queue.py` | Independent neuron jobs, stable IDs and colors, recovery and selective confirmation |
| `neuron_tracing.py` | Native overview crops, box transforms, video proposals and section decoding |
| `nucleus_example.py` | Portable review import and a read-only nucleus overlay in neuron overviews |
| `review_objects.py` | Saved object colors and point layers, native-mask unions, and review manifests |
| `starter_session.py` | Validated installation of bundled reviews into fresh output directories and native/aligned view restoration |
| `nuclei.py` | Bounded 32 nm raw reads and center-outward SAM2 nucleus propagation |
| `nucleus_session.py` | Background queue, one positive center layer, and per-nucleus review controls |
| `nucleus_labels.py` | Resolve overlaps, write sparse precomputed labels and update meshes for changed masks |
| `nucleus_pyramid.py` | Downsample instance IDs on the overview grids and update affected segmentation chunks |
| `nucleus_mesh.py` | Read preview surfaces on demand and encode multiresolution Draco meshes for confirmed nuclei |
| `nucleus_workers.py` | Independent SAM2 processes, cancellation, idle shutdown, and cached 3D meshes |
| `nucleus_review.py` | Stable nucleus IDs, saved previews, queue recovery, and original centers and masks for merged labels |
| `point_refinement.py` | SAM2 candidate selection and mask refinement using positive/negative points |
| `model_catalog.py` | Three model presets, checkpoint verification, shared predictors and per-model ONNX directories |
| `microsam2.py` | Per-channel microscopy contrast, aspect-preserving image and video geometry, and lazy frame transforms |
| `prompt_models.py` | SAM, HQ-SAM, SAEM², SAM2 and MicroSAM2 adapters and corrected-mask video initialization |
| `propagation.py` | Video input grids, frame encoding, and native-coordinate output mapping |
| `window_browser.py`, `window_browser.html` | Persistent sessions, window selector, review queue, and confirmation of pairwise merges |
| `fish_x_lc_ne.py` | Bundled lc/box extraction, full-dataset validation, and stable per-neuron review folders |
| `overview.py` | Multiscale image/label layers and process-window boxes |
| `precomputed_files.py` | Scoped volume serving, portable mesh filenames, and disk chunk cache |
| `viewer_navigation.py`, `viewer_navigation.js` | D/F navigation during dragging and tab-specific selection of saved centers, masks and meshes |
| `viewer_status.py` | Live toolbar messages |
| `sam2_acceleration.py` | Reuse of position grids, MPS mixed precision, feature storage and ONNX Runtime I/O binding |
| `mps_patch.py` | Real-valued rotary encoding with broadcast memory grids on Apple MPS |

## Tracing and geometry

| Module | Inputs, outputs, and responsibilities |
| --- | --- |
| `get_endpoints_vectors.py` | Physical-nm skeletons to endpoint coordinates/directions at the selected mip |
| `get_neighbors.py` | Candidates within a 500 nm endpoint sphere, including non-touching fragments; coordinates returned at mip 0 |
| `get_slices.py` | Same-section image pairs and cross-section pseudo-videos; read failures propagate to tracing status |
| `find_merge_candidates.py` | PEC: bidirectional prompts, five randomized trials by default, at least four passes |
| `find_merge_candidates_3d_region.py` | ASP: SAM 2 video propagation and candidate-coverage checks |
| `trace_inputs.py` | Anchored components, multislice gaps, dense frames and unsupported-case reporting |
| `trace_verification.py` | Auditable ASP coverage/precision/temporal gates and reverse-cycle overlap |
| `topology.py` | Pre-acceptance candidate skeleton QC; complex labels become review proposals before a budget stop |
| `runtime.py` | Lazy image/video predictor construction once per tracing task, reused across nodes |
| `device.py` | CUDA/MPS/CPU selection, two generations of SAM 2 Hydra resources, CUDA AMP |
| `z_align.py` | Affine fields and aligned cutouts; exact uint64 label warping |
| `demo_alignment.py` | Demo alignment, coordinate/cache validation, expanded grids, synchronized skeleton transforms |
| `registration.py` | Physical-nm limits, coarse-to-fine ECC, NCC/overlap gates, adjacent/skip-section displacement graph, unobserved-section flags |
| `sofima_registration.py` | Optional isolated SOFIMA flow/elastic-mesh refinement, physical limits and adjacent-pair quality guards |
| `alignment_field.py` | Portable affine/elastic field loading, invertible dense coordinates, raw/uint64 resampling and interactive transform artifacts |
| `viewer_defaults.py` | Orthographic `4panel-alt`, axes, 3D slice visibility and Neuroglancer chunk cache limits |
| `meshes.py` | Default near-isotropic mesh sampling from actual resolution; unchanged native slices/origin, uint64 IDs, per-ID fallback, content-addressed geometry cache |

## Coordinates

CloudVolume arrays use XYZ order, skeleton vertices use absolute nanometers,
and model masks use YX/ZYX order. Preserve resolution and nonzero offsets when
converting between them. Raw and labels must share a physical grid.

Saved alignment fields map native voxel coordinates into the registered display.
Images, labels, points, and meshes use the same field. Interactive outputs are
saved in native coordinates. See [local realignment](../docs/alignment.md).

## State and runtime

Each neuron window queues independent jobs and records the model selected
at submission. An inference lock protects shared model state across windows.
Each propagation starts with fresh temporal memory. The optional SAEM² disk
cache stores features keyed by encoder and image content. Nucleus prediction
uses separate worker processes.

Tracing records running, complete, limited, and failed states. Resume requires
matching data and configuration. See [verification](../docs/trace-quality.md)
and [configuration](../configs/README.md).
