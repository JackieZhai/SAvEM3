# Probe-EM Python modules

The [window launcher](../scripts/demo_windows.py) builds the Fish-X browser.
The [standalone viewer](../scripts/demo.py) opens one cache. The
[fragment tracer](../scripts/run_probe_em.py) works from a skeleton and seed
ID. See the [script guide](../scripts/README.md) for commands.

## Window and layer state

| Module | Responsibility |
| --- | --- |
| [fish_x_lc_ne.py](fish_x_lc_ne.py) | Verify archives, check volume geometry, assemble datasets and select per-neuron review paths |
| [window_browser.py](window_browser.py) · [window_browser.html](window_browser.html) | Load views on demand, switch sessions, synchronize overview positions and present queue controls |
| [overview.py](overview.py) · [overview_example.py](overview_example.py) | Build multiscale overview layers and locate saved boxes, points, predictions and reference masks |
| [starter_session.py](starter_session.py) · [nucleus_example.py](nucleus_example.py) | Seed fresh reviews and load the read-only nucleus overlay |
| [precomputed_files.py](precomputed_files.py) | Serve registered volumes, map portable mesh filenames and cache requested chunks |
| [viewer_defaults.py](viewer_defaults.py) · [viewer_status.py](viewer_status.py) | Set the layout, cache limits and toolbar messages |
| [viewer_navigation.py](viewer_navigation.py) · [viewer_navigation.js](viewer_navigation.js) | Route D/F navigation, pointer gestures and saved-ID selection to the active view |

## Prompted neuron tracing

1. [interactive.py](interactive.py) collects manual prompts and dispatches
   prediction and acceptance actions. [neuron_queue.py](neuron_queue.py)
   assigns IDs, colors and the model selected when each job was submitted.
2. [neuron_tracing.py](neuron_tracing.py) prepares overview crops and tracks
   a profile across sections. [propagation.py](propagation.py) maps the
   model's input grid and outputs to native voxels.
3. [prompt_models.py](prompt_models.py) adapts the section and tracking
   backends. [point_refinement.py](point_refinement.py) uses signed points
   to select and refine a mask. [emneuron_models.py](emneuron_models.py)
   shares the ViT-H encoder across SAEM² decoders.
4. [review_objects.py](review_objects.py) preserves masks, nonempty prompt
   layers and object colors. It computes a union in native coordinates
   after [final acceptance](../README_interactive.md#multiple-objects-and-final-acceptance).

Each job starts with fresh tracking memory. An inference lock protects
models shared by different windows. [model_catalog.py](model_catalog.py)
resolves checkpoints and runtime options. [microsam2.py](microsam2.py)
handles microscopy normalization and aspect-preserving transforms.
[device.py](device.py), [sam2_acceleration.py](sam2_acceleration.py) and
[mps_patch.py](mps_patch.py) implement device selection, feature caching,
ONNX execution and Apple MPS support.

## Nucleus tracing and storage

| Module | Responsibility |
| --- | --- |
| [nucleus_session.py](nucleus_session.py) | Maintain the shared center layer, preview visibility, confirmation and ID picking |
| [nucleus_workers.py](nucleus_workers.py) · [nuclei.py](nuclei.py) | Run independent predictors on bounded raw crops, propagate from each center and cancel work |
| [nucleus_review.py](nucleus_review.py) | Recover queue state, preserve stable IDs and retain original records after a merge |
| [nucleus_labels.py](nucleus_labels.py) | Resolve overlapping masks by physical center distance and write changed precomputed chunks |
| [nucleus_pyramid.py](nucleus_pyramid.py) · [nucleus_mesh.py](nucleus_mesh.py) | Update coarser segmentation scales and encode multiresolution Draco meshes |

See the [saved review format](../README_nuclei.md#saved-results) for label
ownership, scale selection and CloudVolume access.

## Fragment tracing

The tracer converts skeletons to endpoint directions in
[get_endpoints_vectors.py](get_endpoints_vectors.py), searches nearby labels in
[get_neighbors.py](get_neighbors.py) and prepares image pairs and section stacks
with [get_slices.py](get_slices.py) and [trace_inputs.py](trace_inputs.py).

[find_merge_candidates.py](find_merge_candidates.py) checks same-section
connections in both directions. [find_merge_candidates_3d_region.py](find_merge_candidates_3d_region.py)
tracks candidates across sections. [trace_verification.py](trace_verification.py)
scores coverage, precision and reverse overlap. [topology.py](topology.py)
checks candidate skeletons before acceptance. [runtime.py](runtime.py)
reuses predictors across nodes of the same trace.
See [verification and recovery](../docs/trace-quality.md).

## Coordinates and geometry

CloudVolume arrays use XYZ order. Skeleton vertices are absolute nanometers.
Model masks use YX or ZYX order. Preserve the voxel offset and resolution
when converting among them. An overview can mix scales if they cover the
same physical extent. A local raw and label pair must share a grid.

- [demo_alignment.py](demo_alignment.py) validates cached fields and builds
  the registered display grid. [registration.py](registration.py) estimates
  ECC displacements, and [sofima_registration.py](sofima_registration.py)
  manages the optional elastic worker.
- [z_align.py](z_align.py) and [alignment_field.py](alignment_field.py)
  map images, labels and points between native and registered coordinates.
  Reviews persist in native coordinates.
- [meshes.py](meshes.py) chooses a sampling grid from the physical resolution
  and caches surfaces by content. See [local realignment](../docs/alignment.md).
