"""Point and box prompts, queued tracing and reviewed masks.

The source labels and Probe-EM graph are never changed by this controller.
All prompts and saved masks use absolute original voxel coordinates. The viewer
may display the original or registered frame, including during inference.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
import time
import uuid

import neuroglancer
import numpy as np

from probe_em.demo_alignment import map_points
from probe_em.alignment_field import field_slice_payload, warp_field_slice
from probe_em.meshes import MeshVolume
from probe_em.model_catalog import SAM2_BACKENDS
from probe_em.neuron_queue import NeuronQueue, predict_trace, validate_range
from probe_em.neuron_tracing import OverviewRaw, map_box, prompt_sections, prompts_at
from probe_em.prompt_models import PointModel
from probe_em.viewer_status import set_status
from probe_em.propagation import PropagationCancelled, PropagationGrid, check_cancelled
from probe_em.review_objects import ReviewObjects, layer_name, object_color


POINT_LAYERS = {1: 'positive_points', 0: 'negative_points'}
NEGATIVE_POINT_COLOR = '#406aff'
PROMPT_MODELS = ('saem2', 'sam', 'hq_sam', *SAM2_BACKENDS)
SECTION_HELP = 'P/N: points; I: current slice; D/F: previous/next slice; '
SAVE_HELP = 'U: undo; C: save object and start next; Y: accept/save all objects (two confirmations). '
HELP = SECTION_HELP + 'B/E: range start/end; V: propagate; X: stop; ' + SAVE_HELP


class InteractiveSession:
    def __init__(self, viewer, raw, offset, resolution, field, aligned_shape, aligned_offset,
                 mode, output_dir, model_options, *, mesh_isotropic=True, mesh_target_nm=None,
                 source=None, propagation_radius=4, propagation_max_slices=32):
        if raw.dtype != np.uint8 or raw.ndim != 3:
            raise ValueError('Interactive prediction requires a uint8 XYZ raw volume')
        self.model = model_options.get('model') or PointModel(**model_options)
        self.viewer, self.raw, self.field, self.mode = viewer, raw, field, mode
        self.overview = isinstance(raw, OverviewRaw)
        self.nuclei_example = None
        self.draft_id = None
        self.native_boxes = {}
        self.offset, self.resolution = np.asarray(offset), np.asarray(resolution)
        self.aligned_shape, self.aligned_offset = aligned_shape, aligned_offset
        self.output = Path(output_dir)
        self.source = str(Path(source).resolve()) if source else None
        self.mesh_options = dict(mesh_isotropic=mesh_isotropic, mesh_target_nm=mesh_target_nm)
        self.review_objects = ReviewObjects(self.output, raw.shape, self.offset, self.resolution, self.source)
        self.point_layers, self.box_layer = self._prompt_names(self.model)
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='probe-em-prompt')
        self.future = None
        self.preview = None
        self.accepted = next(reversed(self.review_objects.objects.values()), None)
        self.merge_pending = None
        self.confirmation_bindings = {}
        self.image_history = {}
        self.edit_history = []
        self.generation = 0
        self.closed = False
        if propagation_radius < 1 or propagation_max_slices < 2:
            raise ValueError('Propagation radius must be >=1 and maximum slices >=2')
        self.propagation_max_slices = int(propagation_max_slices)
        self.radius = min(int(propagation_radius), (self.propagation_max_slices-1)//2)
        self.explicit_range = False
        initial_z = int(np.floor(viewer.state.position[2]))
        self.propagation_range = list(self.trace_range([initial_z]))
        self.cancel_event = threading.Event()
        with viewer.txn() as state:
            if 'probe_trace' in state.layers:
                state.layers['probe_trace'].visible = False
            state.selected_layer.layer = 'raw'
            self._center_section(state, int(np.floor(state.position[2])))
            for object_id, result in self.review_objects.objects.items():
                self._render_mask(state, layer_name(object_id), result, self.mode['aligned'])
                self._render_object_points(state, result, self.mode['aligned'])
            if self.review_objects.final is not None:
                self._render_mask(state, 'sam_final', self.review_objects.final, self.mode['aligned'])
                state.layers['sam_final'].visible = self.review_objects.final['parents'] == list(self.review_objects.objects)
        self.traces = NeuronQueue(self)
        callbacks = {'prompt-positive': lambda action: self.add_point(action, 1),
                     'prompt-negative': lambda action: self.add_point(action, 0),
                     'prompt-run': self.run, 'prompt-clear': self.new_object,
                     'prompt-undo': self.undo, 'prompt-accept': self.request_merge,
                     'prompt-merge-confirm': self.confirm_merge,
                     'prompt-merge-cancel': self.cancel_merge,
                     'prompt-propagate': self.propagate, 'prompt-stop': self.stop,
                     'prompt-range-start': lambda action: self.set_range(action, 0),
                     'prompt-range-end': lambda action: self.set_range(action, 1),
                     'prompt-previous-section': lambda action: self.navigate(action, -1),
                     'prompt-next-section': lambda action: self.navigate(action, 1)}
        for name, callback in callbacks.items():
            needs_frame = name in ('prompt-positive', 'prompt-negative', 'prompt-run',
                                   'prompt-propagate', 'prompt-accept', 'prompt-clear', 'prompt-merge-confirm')
            viewer.actions.add(name, self._guard(callback, needs_frame))
        with viewer.config_state.txn() as state:
            for key, action in (('p', 'positive'), ('n', 'negative')):
                state.input_event_bindings.slice_view[f'key{key}'] = f'prompt-{action}'
            for key, action in (('i', 'run'), ('c', 'clear'), ('u', 'undo'), ('y', 'accept'),
                                ('v', 'propagate'), ('x', 'stop'), ('b', 'range-start'), ('e', 'range-end'),
                                ('d', 'previous-section'), ('f', 'next-section')):
                state.input_event_bindings.viewer[f'key{key}'] = f'prompt-{action}'
                # Slice-panel defaults take priority over viewer bindings.
                state.input_event_bindings.slice_view[f'key{key}'] = f'prompt-{action}'
        from probe_em.viewer_navigation import install_section_navigation
        install_section_navigation(viewer, int(self.offset[2]), int(self.offset[2])+raw.shape[2]-1)
        self.status('Click a target or draw a box in XY. P/N add manual points.')

    def _guard(self, callback, needs_frame=True):
        def invoke(action):
            try:
                with self.lock:
                    if not self.closed:
                        if self.merge_pending and callback not in (self.request_merge, self.confirm_merge, self.cancel_merge):
                            self._cancel_merge()
                        client = action.viewer_state
                        if (needs_frame and 'raw' in client.layers and 'raw' in self.viewer.state.layers
                                and client.layers['raw'].source[0].url
                                != self.viewer.state.layers['raw'].source[0].url):
                            raise ValueError('Display coordinates changed; wait for the viewer to refresh and retry')
                        return callback(action)
            except Exception as error:
                self._cancel_merge()
                self.status(f'{type(error).__name__}: {error}.')
        return invoke

    @property
    def current_id(self):
        return self.draft_id or self.review_objects.next_id

    @property
    def current_color(self):
        return object_color(self.current_id)

    def _prompt_names(self, model):
        """Keep editable input separate from the saved SAEM² overview annotations."""
        backend = model.backend
        if backend not in PROMPT_MODELS:
            return POINT_LAYERS.copy(), 'boxes'
        prefix = backend + '_draft' if backend == 'saem2' and self.overview else backend
        box_prefix = prefix
        if backend == 'saem2' and self.review_objects.objects.get(1, {}).get('overview_example'):
            box_prefix = 'saem2_draft'
        return {1: prefix+'_points', 0: prefix+'_negative_points'}, box_prefix+'_boxes'

    @property
    def prompt_layers(self):
        return (*self.point_layers.values(), self.box_layer)

    def prompt_layer(self, state, name):
        """Create a draft layer only on the first input of that type."""
        if name not in state.layers:
            state.layers[name] = neuroglancer.LocalAnnotationLayer(
                dimensions=state.dimensions,
                annotation_color=NEGATIVE_POINT_COLOR if name == self.point_layers[0] else self.current_color)
        return state.layers[name]

    @staticmethod
    def _drop_layer(state, name):
        if name in state.layers:
            if state.selected_layer.layer == name:
                state.selected_layer.layer = 'raw'
            del state.layers[name]

    @property
    def has_draft(self):
        layers = self.viewer.state.layers
        return self.preview is not None or any(
            name in layers and len(layers[name].annotations) for name in self.prompt_layers)

    @property
    def supports_boxes(self):
        return self.model.backend in SAM2_BACKENDS or hasattr(self.model, 'predict_section')

    @property
    def supports_tracing(self):
        return self.model.backend in SAM2_BACKENDS or bool(getattr(self.model, 'supports_box_tracking', False))

    def review_status(self):
        return dict(busy=self.future is not None and not self.future.done(), aligned=bool(self.mode['aligned']),
                    nuclei_example=self.nuclei_example.status() if self.nuclei_example else None,
                    supports_boxes=self.supports_boxes, supports_tracing=self.supports_tracing,
                    overview=self.overview, box_tracking=bool(getattr(self.model, 'supports_box_tracking', False)),
                    trace_busy=self.traces.busy, traces=[job.status() for job in self.traces.jobs.values()],
                    saved_count=len(self.review_objects.objects), draft=self.has_draft,
                    trace_radius=self.radius, fixed_range=self.explicit_range)

    def status(self, message, *, controls=True):
        context = f'Object {self.current_id}; {len(self.review_objects.objects)} saved. '
        if not self.supports_tracing:
            keys = SECTION_HELP + SAVE_HELP
        else:
            keys = HELP
            if self.explicit_range:
                context += f'Propagation range: z={self.propagation_range[0]}..{self.propagation_range[1]} (inclusive). '
            else:
                context += f'Auto range: ±{self.radius} sections around prompts. '
        if self.overview:
            keys = keys.split('Y:')[0]
        set_status(self.viewer, 'probe-em-interactive',
                   context + message + (' ' + keys if controls else ''))

    def set_model(self, model):
        with self.lock:
            if self.closed or self.merge_pending or (self.future is not None and not self.future.done()):
                raise ValueError('Finish the current prediction or confirmation before switching models')
            if self.model is model:
                return
            points, boxes = self._prompt_names(model)
            rename = {old: new for old, new in zip(self.prompt_layers, (*points.values(), boxes)) if old != new}
            if rename:
                with self.viewer.txn() as state:
                    for old, new in rename.items():
                        if old not in state.layers:
                            continue
                        if new in state.layers:
                            raise ValueError(f'Another layer already uses the name {new}')
                        state.layers[old].name = new
                        if state.selected_layer.layer == old:
                            state.selected_layer.layer = new
                self.edit_history = [(rename.get(name, name), key) for name, key in self.edit_history]
                self.point_layers, self.box_layer = points, boxes
            self.model = model
            # Keep the displayed result available to save. Never pass another
            # checkpoint's logits or conditioning masks to the next prediction.
            self.image_history.clear()
            keys = 'I or V' if self.supports_tracing else 'I'
            self.status(f'{model.label} selected. Existing results are unchanged. Press {keys} to rerun.')

    def _current_z(self, action=None):
        state = self.viewer.state
        if action is not None and 'position' in action.viewer_state.to_json():
            state = action.viewer_state
        z = int(np.floor(state.position[2]))
        if not int(self.offset[2]) <= z < int(self.offset[2])+self.raw.shape[2]:
            raise ValueError('Navigate to an XY section inside the cached ROI')
        return z

    def navigate(self, action, step):
        # Relative navigation applies to the latest server position so rapid
        # key presses cannot all step from the same unacknowledged client frame.
        z = int(np.clip(self._current_z()+step, self.offset[2], self.offset[2]+self.raw.shape[2]-1))
        with self.viewer.txn() as state:
            position = np.asarray(state.position).copy()
            position[2] = z+.5
            state.position = position
        self.status(f'Current z={z}. Points on other slices are retained; add points here or propagate.')

    def set_range(self, action, endpoint):
        if not self.explicit_range:
            self.propagation_range = list(self.trace_range([self._current_z(action)]))
        self.explicit_range = True
        self.propagation_range[endpoint] = self._current_z(action)
        self._invalidate()
        self.status('Propagation range updated.')

    def stop(self, _=None):
        self.traces.stop()
        self._invalidate()
        self.status('Stop requested; the current model step may finish before stopping. Saved results retained.')

    def _native(self, points, aligned=None):
        points = np.asarray(points, dtype=float).reshape(-1, 3).copy()
        if not np.isfinite(points).all():
            raise ValueError('Prompt coordinates must be finite')
        # Mouse positions select voxel cells; fields are defined at integer z.
        points[:, 2] = np.floor(points[:, 2])
        if len(points) and (self.mode['aligned'] if aligned is None else aligned):
            points = map_points(self.field, points, inverse=True)
        local = points - self.offset
        if np.any(local < 0) or np.any(local >= self.raw.shape):
            raise ValueError('Prompt is outside valid raw data (possibly registration padding)')
        return points

    def trace_range(self, sections):
        if self.explicit_range:
            return tuple(self.propagation_range)
        first = int(self.offset[2])
        return max(first, min(sections)-self.radius), min(first+self.raw.shape[2]-1, max(sections)+self.radius)

    def _native_box(self, box):
        box = np.asarray(box, float).copy()
        if box.shape != (5,) or not np.isfinite(box).all():
            raise ValueError('A box needs finite XYXY bounds and a section')
        box[4] = np.floor(box[4])
        if not self.offset[2] <= box[4] < self.offset[2]+self.raw.shape[2]:
            raise ValueError('Box outside the raw Z range')
        if np.any(box[2:4] <= box[:2]):
            raise ValueError('Draw a rectangle with positive width and height')
        if self.mode['aligned']:
            box = map_box(box, self.field, inverse=True)
        box[:2] = np.maximum(box[:2], self.offset[:2])
        box[2:4] = np.minimum(box[2:4], self.offset[:2]+self.raw.shape[:2])
        if np.any(box[2:4]-box[:2] < 1):
            raise ValueError('Draw a box inside valid raw data')
        return box

    def _box_records(self, state):
        if self.box_layer not in state.layers:
            return
        for item in state.layers[self.box_layer].annotations:
            if item.type != 'axis_aligned_bounding_box':
                raise ValueError('Only one-section XY boxes are supported')
            a, b = np.minimum(item.point_a, item.point_b), np.maximum(item.point_a, item.point_b)
            if b[2]-a[2] > 1:
                raise ValueError('Boxes must lie on a single section')
            displayed = np.r_[a[:2], b[:2], a[2]]
            native = self.native_boxes.get(item.id)
            if native is None or not np.allclose(displayed, map_box(native, self.field if self.mode['aligned'] else None),
                                                  atol=.02, rtol=0):
                native = self._native_box(displayed)
            yield dict(id=item.id, box=native.tolist(), description=item.description or 'box')

    def _box_annotation(self, record, aligned):
        x0, y0, x1, y1, z = map_box(record['box'], self.field if aligned else None)
        return neuroglancer.AxisAlignedBoundingBoxAnnotation(
            id=record['id'], point_a=[x0, y0, z], point_b=[x1, y1, z+1],
            description=record.get('description') or 'box')

    def submit_gesture(self, payload):
        """Validate native bounds and the client frame before accepting a gesture."""
        if (not isinstance(payload, dict) or type(payload.get('auto')) is not bool
                or type(payload.get('aligned')) is not bool or payload['aligned'] != self.mode['aligned']):
            raise ValueError('Wait for the local realignment display to refresh and retry')
        kind = payload.get('kind')
        coords = payload.get('coordinates')
        if (kind not in ('point', 'box') or not isinstance(coords, list)
                or len(coords) != (3 if kind == 'point' else 5)
                or not all(type(v) in (float, int) and np.isfinite(v) for v in coords)):
            raise ValueError('Invalid XY prompt coordinates')
        record = dict(id=uuid.uuid4().hex)
        if kind == 'box':
            if not self.supports_boxes:
                raise ValueError('This model accepts points only')
            native = self._native_box(coords)
            record.update(box=native.tolist(), description='box')
        else:
            native = self._native([coords])[0]
            label = payload.get('label', 1)
            if type(label) is not int or label not in (0, 1) or (not label and payload['auto']):
                raise ValueError('Use negative points to refine a manual object')
            record.update(point=native.tolist(), label=label, description='positive' if label else 'negative')
        if payload['auto']:
            self.traces.submit(record)
            return
        z = int(native[-1])
        if kind == 'box' and any(r['box'][4] == z for r in self._box_records(self.viewer.state)):
            raise ValueError('One box per object per section. Use U to undo the previous prompt.')
        with self.viewer.txn() as state:
            if 'sam_final' in state.layers:
                state.layers['sam_final'].visible = False
            if kind == 'point':
                name = self.point_layers[label]
                annotation = neuroglancer.PointAnnotation(id=record['id'], point=[*coords[:2], z],
                                                           description=record['description'])
            else:
                name = self.box_layer
                self.native_boxes[record['id']] = native
                annotation = self._box_annotation(record, self.mode['aligned'])
            self.prompt_layer(state, name).annotations.append(annotation)
            self._center_section(state, z)
        self.edit_history.append((name, record['id']))
        self._invalidate()
        self.status(f'Added {kind} at z={z}. Add more prompts, press I for this section or V to trace.')

    def _snapshot(self, state=None, *, z=None, all_sections=False):
        state = self.viewer.state if state is None else state
        z = self._current_z() if z is None and not all_sections else z
        records = []
        for label, name in self.point_layers.items():
            if name not in state.layers:
                continue
            for annotation in state.layers[name].annotations:
                if annotation.type != 'point':
                    raise ValueError('Only point annotations are supported')
                if all_sections or int(np.floor(annotation.point[2])) == z:
                    records.append((annotation.id, label, annotation.point))
        boxes = sorted((r for r in self._box_records(state) if all_sections or r['box'][4] == z),
                       key=lambda r: r['box'][4])
        if len(set(r['box'][4] for r in boxes)) != len(boxes):
            raise ValueError('Use one box per object per section')
        if not boxes and not any(label == 1 for _, label, _ in records):
            location = 'the propagation range' if all_sections else f'current section z={z}'
            raise ValueError(f'Add at least one positive point on {location} or draw a box; other-section points are retained')
        if len(records) > 256:
            raise ValueError('Use at most 256 points per prediction')
        records.sort(key=lambda item: (item[1], item[0]))
        points = self._native([item[2] for item in records])
        labels = np.asarray([item[1] for item in records], dtype=np.int32)
        pixels = np.floor(points - self.offset).astype(int)
        positive = {tuple(pixel) for pixel in pixels[labels == 1]}
        if positive.intersection(tuple(pixel) for pixel in pixels[labels == 0]):
            raise ValueError('A pixel cannot have both positive and negative prompts')
        return {'ids': [item[0] for item in records], 'points': points, 'labels': labels,
                'box_ids': [r['id'] for r in boxes], 'boxes': np.asarray([r['box'] for r in boxes], float).reshape(-1, 5),
                'z': z, 'scope': 'volume' if all_sections else 'image', 'generation': self.generation,
                'object_id': self.current_id, 'color': self.current_color}

    @staticmethod
    def _same_boxes(current, snapshot):
        return (current.get('box_ids', []) == snapshot.get('box_ids', [])
                and np.allclose(np.asarray(current.get('boxes', [])).reshape(-1, 5),
                                np.asarray(snapshot.get('boxes', [])).reshape(-1, 5), atol=.02, rtol=0))

    @staticmethod
    def _same_prompts(current, snapshot):
        # Annotation positions are float32 in Neuroglancer. Allow a small
        # round-trip error when toggling at large absolute voxel offsets.
        return (current['generation'] == snapshot['generation'] and current['ids'] == snapshot['ids']
                and InteractiveSession._same_boxes(current, snapshot)
                and np.array_equal(current['labels'], snapshot['labels'])
                and np.allclose(current['points'], snapshot['points'], atol=.02, rtol=0))

    def _matches(self, snapshot):
        try:
            return self._same_prompts(self._snapshot(z=snapshot['z'],
                                                     all_sections=snapshot['scope'] == 'volume'), snapshot)
        except (ValueError, KeyError):
            return False

    def _check_client_prompts(self, action, snapshot):
        if action is not None and len(action.viewer_state.layers):
            if not self._same_prompts(self._snapshot(action.viewer_state, z=snapshot['z'],
                                                     all_sections=snapshot['scope'] == 'volume'), snapshot):
                raise ValueError('Annotation edits are still synchronizing; wait and retry')

    def _invalidate(self):
        self._cancel_merge()
        self.cancel_event.set()
        self.generation += 1
        self.preview = None
        with self.viewer.txn() as state:
            if 'sam_preview' in state.layers:
                del state.layers['sam_preview']

    def add_point(self, action, label):
        point = action.mouse_voxel_coordinates
        if point is None or len(point) != 3:
            raise ValueError('Hover over the target in an XY slice before adding a point')
        point = np.asarray(point, dtype=float).copy()
        # Neuroglancer picking may snap the mouse to a visible annotation from
        # another z. P/N target the currently viewed XY section, not that picked z.
        point[2] = self._current_z(action)
        native = self._native([point])[0]
        annotation_id = uuid.uuid4().hex
        with self.viewer.txn() as state:
            if 'sam_final' in state.layers:
                state.layers['sam_final'].visible = False
            self.prompt_layer(state, self.point_layers[label]).annotations.append(
                neuroglancer.PointAnnotation(id=annotation_id, point=point,
                                            description='positive' if label else 'negative'))
            self._center_section(state, int(native[2]))
        self.edit_history.append((self.point_layers[label], annotation_id))
        self._invalidate()
        self.status(f'Added {"positive" if label else "negative"} point at z={int(native[2])}; other slices retained.')

    def new_object(self, action=None):
        count = self.traces.confirm()
        if self.preview is not None or not count and not self.traces.jobs:
            self._save_current_object(action)
            count += 1
        if count:
            self.status(f'Saved {count} object(s) and their prompts. New objects use the next color.')
        else:
            self.status('No completed trace yet. Running jobs and manual prompts are retained.')

    def undo(self, _=None):
        if self.edit_history:
            name, annotation_id = self.edit_history.pop()
            with self.viewer.txn() as state:
                if name in state.layers:
                    state.layers[name].annotations = [a for a in state.layers[name].annotations if a.id != annotation_id]
                    if not state.layers[name].annotations:
                        self._drop_layer(state, name)
            self.native_boxes.pop(annotation_id, None)
            self._invalidate()
        elif self.traces.jobs:
            self.traces.remove(next(reversed(self.traces.jobs.values())))
        self.status('Undid last pending prompt. Saved objects are unchanged.')

    def run(self, action=None):
        if self.future is not None and not self.future.done():
            self.status('Prediction is running; edit points if needed, then rerun when it finishes.')
            return
        snapshot = self._snapshot(z=self._current_z(action))
        self._check_client_prompts(action, snapshot)
        if len(snapshot['boxes']) and not self.supports_boxes:
            raise ValueError('Choose a model that supports boxes or undo the box')
        if self.overview:
            self._start_trace(snapshot, (snapshot['z'], snapshot['z']))
            return
        self.cancel_event = threading.Event()
        self.preview = None
        with self.viewer.txn() as state:
            if 'sam_preview' in state.layers:
                del state.layers['sam_preview']
        label = getattr(self.model, 'label', self.model.backend)
        self.status(f'Running {label} on z={snapshot["z"]}. Weights load on first use.')
        self.future = self.executor.submit(self._predict, snapshot)

    def _infer_image(self, snapshot):
        z = snapshot['z']
        image = np.repeat(self.raw[:, :, z-int(self.offset[2])].T[..., None], 3, axis=2)
        points, labels, box = prompts_at(snapshot, z, self.offset)
        extra = {} if box is None else {'box': box}
        with self.lock:
            previous = self._refinement_parent(snapshot)
        refinement = None
        section_metadata = None
        if self.model.backend in SAM2_BACKENDS:
            refinement = self.model.predict_refined(image, points, labels,
                mask_input=previous['low_res_logits'] if previous is not None else None, **extra)
            mask, score = refinement['mask'], refinement['score']
        elif hasattr(self.model, 'predict_section'):
            mask, section_metadata = self.model.predict_section(image, points, labels, **extra)
            score = None
        else:
            mask, score = self.model.predict(image, points, snapshot['labels'])
        mask = np.asarray(mask)
        if mask.shape != image.shape[:2] or not np.isin(mask, [0, 1]).all():
            raise ValueError('Predictor must return a binary mask in native YX coordinates')
        return dict(mask=mask.astype(bool), score=score, image=image, snapshot=snapshot,
                    refinement=refinement, previous=previous, section_metadata=section_metadata)

    def _save_image(self, prediction):
        """Persist a completed image prediction with the controller lock held."""
        snapshot = prediction['snapshot']
        z, mask, image = snapshot['z'], prediction['mask'], prediction['image']
        refinement, previous = prediction['refinement'], prediction['previous']
        folder = self.output / ('prediction_' + uuid.uuid4().hex)
        folder.mkdir(parents=True, exist_ok=False)
        metadata = dict(prediction.get('section_metadata') or self.model.metadata,
                        schema_version=1, scope='single_section_review',
                        object_id=snapshot['object_id'], object_color=snapshot['color'],
                        created_at=datetime.now(timezone.utc).isoformat(), source=self.source,
                        resolution_xyz_nm=self.resolution.tolist(), absolute_z=z,
                        voxel_offset_xyz=[*map(int, self.offset[:2]), z], mask_axes='YX',
                        points_xyz_original=snapshot['points'].tolist(), point_labels=snapshot['labels'].tolist(),
                        raw_rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                        predicted_score=prediction['score'], mask_pixels=int(mask.sum()),
                        display_alignment=self.field.stats() if self.field else None)
        extra = {}
        if len(snapshot.get('boxes', ())):
            extra['boxes_xyz'] = snapshot['boxes']
            metadata['boxes_xyxyz_original'] = snapshot['boxes'].tolist()
        if refinement is not None:
            metadata['point_refinement'] = refinement['diagnostics']
            metadata['multimask_output'] = refinement['diagnostics']['candidates_checked'] > 1
            metadata['refinement_parent'] = (previous['folder'].name if previous is not None
                and refinement['diagnostics']['previous_mask_used'] else None)
            extra['low_res_logits'] = refinement['low_res_logits']
        np.savez_compressed(folder / 'prediction.npz', mask_yx=mask, raw_rgb_yxc=image,
                            points_xyz=snapshot['points'], point_labels=snapshot['labels'],
                            **extra, **field_slice_payload(self.field, z))
        (folder / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        result = {'mask': mask, 'snapshot': snapshot, 'folder': folder}
        if refinement is not None:
            result.update(low_res_logits=refinement['low_res_logits'], point_refinement=refinement['diagnostics'])
            self.image_history[z] = result
        return result

    @staticmethod
    def _point_check_message(counts):
        return (f'Point check: {counts["negative_included"]}/{counts["negative_points"]} negative included; '
                f'{counts["positive_missed"]}/{counts["positive_points"]} positive missed. ')

    def _predict(self, snapshot):
        try:
            prediction = self._infer_image(snapshot)
            z, mask = snapshot['z'], prediction['mask']
            with self.lock:
                if self.closed:
                    return
                if not self._matches(snapshot):
                    self.status('Points changed during inference; discarded stale result. Press I to rerun.')
                    return
                self.preview = self._save_image(prediction)
                with self.viewer.txn() as state:
                    self._render_mask(state, 'sam_preview', self.preview, self.mode['aligned'])
                    self._center_section(state, z)
                agreement = ''
                if prediction['refinement'] is not None:
                    agreement = self._point_check_message(prediction['refinement']['diagnostics'])
                elif prediction.get('section_metadata'):
                    agreement = f"SAEM² decoder {prediction['section_metadata']['active_decoder']}. "
                self.status(f'Preview z={z}, {int(mask.sum())} pixels. ' + agreement +
                            'Edit points and rerun to refine.')
        except Exception as error:
            with self.lock:
                if not self.closed:
                    self.preview = None
                    self.status(f'Prediction failed: {type(error).__name__}: {error}. Press I to retry.')

    def _refinement_parent(self, snapshot):
        """Reuse one section's mask only when its existing point prompts remain."""
        previous = self.image_history.get(snapshot['z'])
        if previous is None:
            return None
        old = previous['snapshot']
        if len(snapshot['ids']) <= len(old['ids']) or not self._same_boxes(snapshot, old):
            return None
        indices = {key: i for i, key in enumerate(snapshot['ids'])}
        for i, key in enumerate(old['ids']):
            j = indices.get(key)
            if (j is None or old['labels'][i] != snapshot['labels'][j]
                    or not np.allclose(old['points'][i], snapshot['points'][j], atol=.02, rtol=0)):
                return None
        return previous

    def _start_trace(self, snapshot, bounds):
        bounds = validate_range(self, snapshot, bounds, clip=not self.explicit_range)
        self._invalidate()
        snapshot['generation'] = self.generation
        self.cancel_event = threading.Event()
        self.status(f'Predicting z={bounds[0]}..{bounds[1]}. X stops after the current step.')
        self.future = self.executor.submit(self._manual_trace, snapshot, bounds, self.mode['aligned'], self.cancel_event)

    def _manual_trace(self, snapshot, bounds, aligned, cancel):
        def progress(z, done, total, _masks):
            with self.lock:
                check_cancelled(cancel)
                self.status(f'Predicting z={z} ({done}/{total}).')

        try:
            result = predict_trace(self, self.model, snapshot, bounds, aligned, cancel, progress)
            with self.lock:
                check_cancelled(cancel)
                if self.closed or not self._matches(snapshot):
                    return
                self.preview = result
                with self.viewer.txn() as state:
                    self._render_mask(state, 'sam_preview', result, self.mode['aligned'])
                lost = ', '.join(str(item['z']) for item in result['stops'])
                self.status(('Lost overlap at z='+lost+'. ' if lost else '')+'Review the preview. C saves the object.')
        except PropagationCancelled:
            pass
        except Exception as error:
            with self.lock:
                if not self.closed and not cancel.is_set():
                    self.status(f'Prediction failed: {error}')

    def propagate(self, action=None):
        tracking = getattr(self.model, 'supports_box_tracking', False)
        if self.model.backend not in SAM2_BACKENDS and not tracking:
            raise ValueError('V propagation requires SAM2 or MicroSAM2. I remains available for image models.')
        if self.future is not None and not self.future.done():
            self.status('Prediction is running. X stops it; wait for the current step before rerunning.')
            return
        snapshot = self._snapshot(all_sections=True)
        self._check_client_prompts(action, snapshot)
        start, end = self.trace_range(prompt_sections(snapshot))
        if tracking or self.overview or len(snapshot['boxes']):
            self._start_trace(snapshot, (start, end))
            return
        if end-start+1 > self.propagation_max_slices:
            raise ValueError(f'Range exceeds {self.propagation_max_slices} slices; narrow B/E or set --propagate-max-slices')
        grid = PropagationGrid(self.raw, self.offset, start, end,
                               field=self.field if self.mode['aligned'] else None,
                               shape=self.aligned_shape, origin=self.aligned_offset)
        grid.prompts(snapshot['points'], snapshot['labels'])  # Validate before creating a job or loading SAM2.
        self._invalidate()
        snapshot['generation'] = self.generation
        self.cancel_event = threading.Event()
        self.status(f'Preparing propagation on z={start}..{end}. X stops after the current step.')
        self.future = self.executor.submit(self._propagate, snapshot, grid, self.cancel_event)

    def _conditioning_images(self, snapshot, grid, cancel):
        """Use the same native image correction for I and every V anchor."""
        results = {}
        for z in np.unique(snapshot['points'][:, 2]).astype(int):
            check_cancelled(cancel)
            selected = snapshot['points'][:, 2] == z
            section = dict(snapshot, z=int(z), scope='image', points=snapshot['points'][selected],
                           labels=snapshot['labels'][selected],
                           ids=[key for key, keep in zip(snapshot['ids'], selected) if keep])
            with self.lock:
                if self.closed or not self._matches(snapshot):
                    raise PropagationCancelled('Points changed while preparing conditioning masks')
                previous = self.image_history.get(int(z))
                if previous is not None and self._same_prompts(section,
                        dict(previous['snapshot'], generation=section['generation'])):
                    results[int(z)-grid.z_start] = dict(previous, reused=True)
                    continue
                self.status(f'Preparing corrected mask for z={z}. X stops.')
            prediction = self._infer_image(section)
            check_cancelled(cancel)
            with self.lock:
                if self.closed or not self._matches(snapshot):
                    raise PropagationCancelled('Points changed while preparing conditioning masks')
                results[int(z)-grid.z_start] = dict(self._save_image(prediction), reused=False)
        return results

    def _propagate(self, snapshot, grid, cancel):
        folder = self.output / ('propagation_' + uuid.uuid4().hex)
        lossless = self.model.backend == 'microsam2'
        metadata = dict(schema_version=2, scope='bounded_section_propagation', status='running',
                        created_at=datetime.now(timezone.utc).isoformat(), source=self.source,
                        resolution_xyz_nm=self.resolution.tolist(), z_range_inclusive=[grid.z_start, grid.z_end],
                        voxel_offset_xyz=[*map(int, self.offset[:2]), grid.z_start], mask_axes='ZYX',
                        inference_space='registered_xy' if grid.field is not None else 'original_native_xy',
                        inference_origin_xy=grid.origin.tolist(), inference_shape_xy=list(grid.shape),
                        frame_encoding='lossless PNG' if lossless else 'JPEG quality=100, subsampling=0; encoded frames retained',
                        points_xyz_original=snapshot['points'].tolist(), point_labels=snapshot['labels'].tolist(),
                        object_id=snapshot['object_id'], object_color=snapshot['color'], sam2_tracking_id=1,
                        identity_scope='one object until acceptance or clearing',
                        display_alignment=self.field.stats() if self.field else None)

        def write_metadata():
            (folder / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

        def progress(index, done, total):
            with self.lock:
                if not self.closed and not cancel.is_set():
                    self.status(f'Propagation {done}/{total}: z={grid.z_start+index}. X stops. '
                                'Display alignment may be toggled; inference space stays fixed for this run.')

        try:
            check_cancelled(cancel)
            folder.mkdir(parents=True, exist_ok=False)
            write_metadata()
            metadata['frames'] = grid.encode(folder/'frames', cancel, lossless=lossless)
            if self.field is not None:
                self.field.save(folder/'alignment.npz')
                metadata['alignment_field'] = 'alignment.npz'
            prompts = grid.prompts(snapshot['points'], snapshot['labels'])
            conditioning = self._conditioning_images(snapshot, grid, cancel)
            mask_inputs = {index: grid.video_mask(result['mask'], grid.z_start+index)
                           for index, result in conditioning.items()}
            metadata['conditioning_masks'] = [dict(frame=index, absolute_z=grid.z_start+index,
                prediction_dir=str(result['folder']), reused_image_prediction=result['reused'],
                native_mask_sha256=hashlib.sha256(result['mask'].tobytes()).hexdigest(),
                video_mask_sha256=hashlib.sha256(mask_inputs[index].tobytes()).hexdigest())
                for index, result in sorted(conditioning.items())]
            write_metadata()
            count = grid.z_end-grid.z_start+1
            masks = np.zeros((count, self.raw.shape[1], self.raw.shape[0]), bool)
            processed = np.zeros(count, bool)
            for index, mask in self.model.propagate(folder/'frames', prompts, mask_inputs=mask_inputs,
                                                     cancel=cancel, progress=progress):
                check_cancelled(cancel)
                with self.lock:
                    if self.closed or not self._matches(snapshot):
                        raise PropagationCancelled('Points changed during propagation; discarded stale result')
                if not 0 <= index < count or processed[index]:
                    raise ValueError('Video predictor returned a duplicate or out-of-range frame')
                # Keep a conditioning section exactly equal to its I result;
                # video-grid round trips must not erode a reviewed native mask.
                masks[index] = (conditioning[index]['mask'] if index in conditioning
                                else grid.native_mask(mask, grid.z_start+index))
                processed[index] = True
            check_cancelled(cancel)
            if not processed.all():
                raise ValueError('Video predictor did not return every requested section')
            with self.lock:
                if self.closed or not self._matches(snapshot):
                    raise PropagationCancelled('Points changed during propagation; discarded stale result')
                metadata.update(self.model.metadata)
                # Model-level metadata describes image prediction; override the video-specific entries.
                metadata.update(status='complete', inference_space='registered_xy' if grid.field else 'original_native_xy',
                                mask_pixels_per_z=[int(mask.sum()) for mask in masks],
                                empty_sections=[grid.z_start+i for i, mask in enumerate(masks) if not mask.any()],
                                directions=['increasing_z', 'decreasing_z'], memory_reset_per_run=True,
                                initialization='corrected_native_image_masks', conditioning_sections_preserved=True)
                from probe_em.point_refinement import point_agreement
                checks = []
                for index in sorted(conditioning):
                    z = grid.z_start+index
                    selected = snapshot['points'][:,2] == z
                    checks.append(dict(absolute_z=z, **point_agreement(masks[index],
                        snapshot['points'][selected,:2]-self.offset[:2], snapshot['labels'][selected])))
                metadata['point_checks_per_section'] = checks
                counts = {key: sum(check[key] for check in checks) for key in
                          ('negative_included','negative_points','positive_missed','positive_points')}
                metadata['point_check'] = counts
                np.savez_compressed(folder/'prediction.npz', mask_zyx=masks,
                                    frame_z=np.arange(grid.z_start, grid.z_end+1), processed=processed,
                                    points_xyz=snapshot['points'], point_labels=snapshot['labels'])
                write_metadata()
                self.preview = {'mask': masks, 'snapshot': snapshot, 'folder': folder, 'z_start': grid.z_start}
                with self.viewer.txn() as state:
                    self._render_mask(state, 'sam_preview', self.preview, self.mode['aligned'])
                empty = len(metadata['empty_sections'])
                self.status(f'Propagation preview: {count} slices, {empty} empty. ' + self._point_check_message(counts) +
                            'Inspect the full range; add correction points and rerun to refine.')
        except Exception as error:
            if folder.is_dir():
                metadata.update(status='cancelled' if isinstance(error, PropagationCancelled) else 'failed',
                                error=f'{type(error).__name__}: {error}')
                write_metadata()
            with self.lock:
                if not self.closed:
                    self.preview = None
                    self.status(f'Propagation {"stopped" if isinstance(error, PropagationCancelled) else "failed"}: '
                                f'{error}. Retry with the current points/range.')

    @staticmethod
    def _center_section(state, z):
        # A one-voxel-thick source may not intersect an integer boundary plane.
        # Keep navigation on the current section, but sample its voxel center.
        position = np.asarray(state.position, dtype=float).copy()
        if int(np.floor(position[2])) == z:
            position[2] = z + .5
            state.position = position

    def _render_mask(self, state, name, result, aligned):
        is_volume = result['snapshot']['scope'] == 'volume'
        z0 = result['z_start'] if is_volume else result['snapshot']['z']
        masks = result['mask'] if is_volume else result['mask'][None]
        output = []
        for index, mask in enumerate(masks):
            mask = mask.T.astype(np.uint8)
            if aligned:
                mask = warp_field_slice(self.field, mask, z0+index, self.offset[:2], self.aligned_offset[:2],
                                         self.aligned_shape[:2], seg=True)
            output.append(mask)
        offset = np.array([*result.get('xy_offset', self.offset[:2]), z0])
        if aligned:
            offset[:2] = self.aligned_offset[:2]
        source = MeshVolume(np.stack(output, axis=2), dimensions=state.dimensions,
                            voxel_offset=offset, **self.mesh_options)
        visible = state.layers[name].visible if name in state.layers else True
        color = result.get('color', result['snapshot'].get('color', self.review_objects.color))
        state.layers[name] = neuroglancer.SegmentationLayer(
            source=source, segments=[1], segment_colors={'1': color},
            selected_alpha=.45, hover_highlight=False, pick=False)
        state.layers[name].visible = visible

    def transform_layers(self, state, aligned):
        """Called in the viewer's alignment transaction, with self.lock held."""
        if self.box_layer in state.layers:
            records = list(self._box_records(state))
            self.native_boxes = {r['id']: np.asarray(r['box']) for r in records}
            state.layers[self.box_layer].annotations = [self._box_annotation(r, aligned) for r in records]
        names = list(self.point_layers.values())
        for object_id, result in self.review_objects.objects.items():
            names.extend(f'{layer_name(object_id)}_{name}' for name in POINT_LAYERS.values())
            box_layer = self._saved_box_layer(result, layer_name(object_id))
            if box_layer in state.layers:
                state.layers[box_layer].annotations = [self._box_annotation(r, aligned)
                                                       for r in result['annotations'] if 'box' in r]
        for name in names:
            if name not in state.layers:
                continue
            for annotation in state.layers[name].annotations:
                point = np.asarray(annotation.point).copy()
                point[2] = np.floor(point[2])
                annotation.point = map_points(self.field, [point], inverse=not aligned)[0]
        results = [(layer_name(key), value) for key, value in self.review_objects.objects.items()]
        for name, result in [('sam_preview', self.preview), ('sam_final', self.review_objects.final), *results]:
            if result is not None:
                self._render_mask(state, name, result, aligned)
        self.traces.render(state, aligned)

    def _object_annotations(self):
        records = []
        state = self.viewer.state
        for label, name in self.point_layers.items():
            if name not in state.layers:
                continue
            for annotation in state.layers[name].annotations:
                if annotation.type != 'point':
                    raise ValueError('Only point annotations are supported')
                records.append(dict(id=annotation.id, label=label,
                                    point=self._native([annotation.point])[0].tolist(),
                                    description=annotation.description))
        records.extend(self._box_records(state))
        return records

    @staticmethod
    def _saved_box_layer(result, prefix):
        return 'saem2_boxes' if result.get('overview_example') else prefix+'_boxes'

    def _render_object_points(self, state, result, aligned, *, prefix=None):
        prefix = prefix or layer_name(result['object_id'])
        boxes = [r for r in result.get('annotations', []) if 'box' in r]
        if boxes:
            state.layers[self._saved_box_layer(result, prefix)] = neuroglancer.LocalAnnotationLayer(
                dimensions=state.dimensions, annotation_color=result['color'],
                annotations=[self._box_annotation(r, aligned) for r in boxes])
        for label, name in POINT_LAYERS.items():
            records = [record for record in result.get('annotations', []) if record.get('label') == label]
            saved_name = f'{prefix}_{name}'
            if not records:
                if saved_name in state.layers and not state.layers[saved_name].annotations:
                    del state.layers[saved_name]
                continue
            points = np.asarray([record['point'] for record in records]).reshape(-1, 3)
            if aligned and len(points):
                points = map_points(self.field, points)
            annotations = [neuroglancer.PointAnnotation(id=record['id'], point=point,
                            description=record.get('description') or ('positive' if label else 'negative'))
                           for record, point in zip(records, points)]
            state.layers[saved_name] = neuroglancer.LocalAnnotationLayer(
                dimensions=state.dimensions, annotation_color=result['color'] if label else NEGATIVE_POINT_COLOR,
                annotations=annotations)

    def _check_preview(self, action=None):
        if self.future is not None and not self.future.done():
            raise ValueError('Wait for the current prediction before saving the object')
        if self.preview is None:
            raise ValueError('Run I or V before saving this object; its points are retained')
        if not self._matches(self.preview['snapshot']):
            self._invalidate()
            raise ValueError('Points changed after prediction; press I or V to rerun before saving')
        self._check_client_prompts(action, self.preview['snapshot'])
        if not self.preview['mask'].any():
            raise ValueError('Empty masks cannot be accepted; adjust the prompts')

    def _save_current_object(self, action=None):
        self._check_preview(action)
        annotations = self._object_annotations()
        self.accepted = self.review_objects.accept(self.preview, annotations, object_id=self.draft_id)
        self.draft_id = None
        self.native_boxes.clear()
        with self.viewer.txn() as state:
            self._render_mask(state, layer_name(self.accepted['object_id']), self.accepted, self.mode['aligned'])
            self._render_object_points(state, self.accepted, self.mode['aligned'])
            del state.layers['sam_preview']
            for name in self.prompt_layers:
                self._drop_layer(state, name)
            if 'sam_final' in state.layers:
                state.layers['sam_final'].visible = False
        self.preview = None
        self.image_history.clear()
        self.edit_history.clear()
        self.cancel_event.set()
        self.generation += 1
        self._cancel_merge()

    def _merge_ready(self, action=None):
        if self.overview:
            raise ValueError('Use C to save independent overview traces')
        if self.traces.jobs:
            raise ValueError('Confirm or remove queued traces before merging objects')
        if self.future is not None and not self.future.done():
            raise ValueError('Wait for the current prediction before merging')
        states = [self.viewer.state]
        if action is not None and len(action.viewer_state.layers):
            states.append(action.viewer_state)
        has_points = any(name in state.layers and len(state.layers[name].annotations)
                         for state in states for name in self.prompt_layers)
        if self.preview is not None or has_points:
            self._check_preview(action)
        if not self.review_objects.objects and self.preview is None:
            raise ValueError('Predict at least one object before accepting the final result')
        return (tuple((key, str(result['folder'])) for key, result in self.review_objects.objects.items()),
                str(self.preview['folder']) if self.preview is not None else None,
                json.dumps(self._object_annotations(), sort_keys=True))

    def request_merge(self, action=None):
        objects = self._merge_ready(action)
        self._cancel_merge()
        self.merge_pending = dict(objects=objects, stage=1, expires=time.monotonic()+60)
        with self.viewer.config_state.txn() as state:
            for scope in ('viewer', 'slice_view'):
                bindings = getattr(state.input_event_bindings, scope)
                for key, value in (('enter', 'prompt-merge-confirm'), ('escape', 'prompt-merge-cancel')):
                    self.confirmation_bindings[scope, key] = bindings.get(key)
                    bindings[key] = value
        count = len(self.review_objects.objects) + int(self.preview is not None)
        self.status(f'Accept/save all {count} objects in this window as one combined mask? '
                    'Confirmation 1/2: press Enter to continue, or Esc to cancel.', controls=False)

    def _cancel_merge(self):
        self.merge_pending = None
        if self.confirmation_bindings:
            with self.viewer.config_state.txn() as state:
                for (scope, key), previous in self.confirmation_bindings.items():
                    bindings = getattr(state.input_event_bindings, scope)
                    if previous is None:
                        if key in bindings:
                            del bindings[key]
                    else:
                        bindings[key] = previous
            self.confirmation_bindings.clear()

    def cancel_merge(self, _=None):
        self._cancel_merge()
        self.status('Final acceptance cancelled; objects, previews and point layers are retained.')

    def confirm_merge(self, action=None):
        pending = self.merge_pending
        if pending is None:
            raise ValueError('Request final acceptance before confirming')
        if time.monotonic() > pending['expires']:
            raise ValueError('Acceptance confirmation expired; start a new request')
        if self._merge_ready(action) != pending['objects']:
            raise ValueError('Accepted objects changed; request the merge again')
        if pending['stage'] == 1:
            pending['stage'] = 2
            self.status('Confirmation 2/2: press Enter again to save the combined mask. '
                        'All individual object and point layers are retained. Esc cancels.', controls=False)
            return
        if self.preview is not None:
            self._save_current_object(action)
        old_ids = tuple(self.review_objects.objects)
        final = self.review_objects.merge()
        with self.viewer.txn() as state:
            for object_id in old_ids:
                name = layer_name(object_id)
                if name in state.layers:
                    state.layers[name].visible = False
            self._render_mask(state, 'sam_final', final, self.mode['aligned'])
            state.layers['sam_final'].visible = True
        self._cancel_merge()
        self.status(f'Accepted/saved {len(old_ids)} objects as sam_final. '
                    'Individual mask layers are hidden; all object and point layers are retained.')

    def close(self):
        with self.lock:
            self.closed = True
            self.cancel_event.set()
            self.traces.close()
            if self.nuclei_example:
                self.nuclei_example.close()
        self.executor.shutdown(wait=False, cancel_futures=True)
