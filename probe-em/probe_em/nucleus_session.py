"""Asynchronous, positive-only nucleus review with one shared annotation layer."""
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import re
import threading
import time
import uuid

import neuroglancer
import numpy as np

from probe_em.nuclei import NucleusOptions
from probe_em.nucleus_labels import SAVED, NucleusLabels, NucleusLabelVolume, write_label_volume
from probe_em.nucleus_mesh import NucleusPreview
from probe_em.nucleus_review import NucleusReview, export_union
from probe_em.nucleus_workers import NucleusWorkers
from probe_em.propagation import PropagationCancelled, check_cancelled
from probe_em.review_objects import write_json
from probe_em.viewer_navigation import install_section_navigation
from probe_em.viewer_status import set_status


CENTERS = 'nucleus_centers'
# Keep failed centers editable in the shared layer, even when their markers
# are hidden. Removing an annotation would discard its job on the next edit.
_CENTER_SHADER = """void main() {
  setColor(defaultColor());
  if (prop_hidden() > 0.5) {
    setPointMarkerSize(0.0);
    setPointMarkerBorderWidth(0.0);
    setPointMarkerColor(vec4(0.0));
    setPointMarkerBorderColor(vec4(0.0));
  }
}"""
HELP = ('C saves all completed previews as separate labels in nuclei_saved. '
        'V starts waiting or stopped centers and retries failures. '
        'U removes the last unconfirmed center. X stops pending work. D/F moves through sections. '
        'Y saves the union after two confirmations.')


@dataclass
class _Run:
    cancel: threading.Event = field(default_factory=threading.Event)
    future: Future | None = None
    progress: str = ''


def _mask_name(key):
    return f'nucleus_{key:03d}_preview'


def _hidden_centers(layer):
    return {a.id for a in layer.annotations if a.props and a.props[0]} if layer is not None else set()


def _completion(result):
    trace = result['metadata']
    detail = f'{len(result["mask"])} sections.'
    if trace['partial']:
        first = int(result['offset'][2])
        last = first + len(result['mask']) - 1
        reasons = {'area_jump': 'abrupt area increase', 'xy_boundary': 'crop edge',
                   'radius_limit': 'section limit', 'volume_boundary': 'dataset edge'}
        ends = []
        for direction, stop in trace['stops'].items():
            reason = stop['reason']
            if reason != 'empty':
                z = first if int(direction) < 0 else last
                ends.append(f'z={z} ({reasons.get(reason, reason)})')
        return 'partial', f'{detail} Inspect the preview at {" and ".join(ends)}.'
    return 'ready', detail


class NucleusSession:
    object_label = 'nucleus'

    def __init__(self, viewer, raw, model, output, source, *, options=None, auto_run=True, workers=2,
                 publish_labels=None):
        if type(workers) is not int or not 1 <= workers <= 8:
            raise ValueError('Nucleus workers must be an integer from 1 to 8')
        self.viewer, self.raw, self.model = viewer, raw, model
        self.options = options or NucleusOptions()
        self.auto_run, self.click_centers = auto_run, True
        self.review_objects = NucleusReview(output, raw, source)
        self.output = self.review_objects.output
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='nucleus-review')
        self.workers = NucleusWorkers(raw, model, self.review_objects, self.options, viewer.state.dimensions, workers)
        self.runs = {}
        self.export = None
        self.closed = False
        self.annotation_error = ''
        self.merge_pending = None
        self.confirmation_bindings = {}
        self.volumes = {key: NucleusPreview(item.result, viewer.state.dimensions)
                        for key, item in self.items.items() if item.ready}
        self.publish_labels = publish_labels
        self.label_server = None
        self.saved_source = None
        self.saved_volume = self._label_volume(self.review_objects.objects)
        self.label_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='nucleus-labels')
        self.label_future = None
        self.label_error = ''
        if not auto_run and any(item.state == 'queued' for item in self.items.values()):
            self.review_objects.save(items={k: replace(v, state='waiting') if v.state == 'queued' else v
                                            for k, v in self.items.items()})
        viewer.probe_em_interactive = self
        self._refresh(initial=True)
        self._bind()
        with self.lock:
            if self.saved_volume is not None:
                self._save_labels()
            for item in self.items.values():
                if item.state == 'queued':
                    self._submit(item)
            self.status('Completed meshes appear automatically.')

    @property
    def items(self):
        return self.review_objects.items

    def set_model(self, model):
        """Retire the previous predictors without changing centers, previews or saved masks."""
        with self.lock:
            if self.closed or self.runs or self.export is not None or self.merge_pending:
                raise ValueError('Finish or stop the nucleus queue and any confirmation before switching models')
            if self.model is model:
                return
            previous = self.workers
            self.workers = NucleusWorkers(self.raw, model, self.review_objects, self.options,
                                          self.viewer.state.dimensions, previous.max_workers)
            self.model = model
            self.status(f'{model.label} selected for new predictions. Existing results are unchanged.')
        previous.close()

    def _bind(self):
        callbacks = {'prompt-positive': self.add_center, 'nucleus-click': self.click,
                     'prompt-negative': self.reject_negative, 'prompt-propagate': self.propagate,
                     'prompt-clear': self.new_object, 'prompt-undo': self.undo, 'prompt-stop': self.stop,
                     'prompt-accept': self.request_merge, 'prompt-merge-confirm': self.confirm_merge,
                     'prompt-merge-cancel': self.cancel_merge,
                     'prompt-previous-section': lambda a: self.navigate(-1),
                     'prompt-next-section': lambda a: self.navigate(1)}
        for name, callback in callbacks.items():
            self.viewer.actions.add(name, self._guard(callback))
        with self.viewer.config_state.txn() as state:
            if 'overview-navigation' in state.status_messages:
                del state.status_messages['overview-navigation']
            for scope in (state.input_event_bindings.viewer, state.input_event_bindings.slice_view):
                for key, action in [('p', 'positive'), ('n', 'negative'), ('v', 'propagate'), ('c', 'clear'),
                                    ('u', 'undo'), ('x', 'stop'), ('y', 'accept'),
                                    ('d', 'previous-section'), ('f', 'next-section')]:
                    scope[f'key{key}'] = 'prompt-'+action
            state.input_event_bindings.slice_view['at:click0'] = 'nucleus-click'
        install_section_navigation(self.viewer, int(self.raw.offset[2]), int(self.raw.offset[2]+self.raw.shape[2]-1))

    def status(self, message, controls=True):
        counts = Counter(self._state(item) for item in self.items.values())
        summary = (f'{counts["running"]} running · {counts["queued"]} queued · '
                   f'{counts["ready"]} ready · {counts["partial"]} partial · {counts["saved"]} saved')
        for state in ('failed', 'stopped', 'waiting'):
            if counts[state]:
                summary += f' · {counts[state]} {state}'
        placement = 'Click or press P' if self.click_centers else 'Press P'
        action = 'queue a center' if self.auto_run else 'mark centers'
        help_text = f' {placement} to {action}. {HELP}' if controls else ''
        if self.annotation_error:
            message = f'{self.annotation_error} {message}'
        if self.label_error:
            message = f'{self.label_error} {message}'
        set_status(self.viewer, 'probe-em-interactive', f'{summary}. {message}{help_text}')

    def _state(self, item):
        run = self.runs.get(item.object_id)
        return 'running' if run is not None and run.progress else item.state

    def review_status(self):
        """Return a consistent, JSON-safe snapshot for the toolbar."""
        with self.lock:
            jobs = []
            layers = {layer.name: layer for layer in self.viewer.state.layers}
            centers = layers.get(CENTERS)
            hidden = _hidden_centers(centers)
            for key, item in self.items.items():
                run = self.runs.get(key)
                layer = layers.get(SAVED if item.state == 'saved' else _mask_name(key))
                segment = key if item.state == 'saved' else 1
                if item.state == 'failed':
                    visible = centers and centers.visible and item.center_id not in hidden
                else:
                    visible = layer and layer.visible and segment in layer.segments
                jobs.append(dict(id=key, color=item.color, point=list(item.point), state=self._state(item),
                                 model=(item.result or {}).get('model_label', ''),
                                 visible=bool(visible),
                                 shared_centers=self.shared_centers.get(key, []),
                                 detail=run.progress if run else item.detail))
            writing = self.label_future is not None and not self.label_future.done()
            return dict(busy=bool(self.runs) or self.export is not None, exporting=self.export is not None,
                        workers=self.workers.max_workers, click_centers=self.click_centers, auto_run=self.auto_run,
                        jobs=jobs, confirm_count=sum(item.ready for item in self.items.values()),
                        saving_labels=writing, mesh_progress=self.saved_volume.labels.mesh_progress if writing else None,
                        scale_progress=self.saved_volume.labels.scale_progress if writing else None,
                        label_error=self.label_error,
                        can_merge=self.export is None and bool(self.items)
                        and all(item.result is not None for item in self.items.values()))

    def _guard(self, callback):
        def invoke(action):
            with self.lock:
                if self.closed:
                    return
                try:
                    if self.merge_pending and callback not in (self.request_merge, self.confirm_merge, self.cancel_merge):
                        self._cancel_merge()
                    self._sync_edits()
                    return callback(action)
                except Exception as error:
                    self._cancel_merge()
                    self.status(f'{type(error).__name__}: {error}')
        return invoke

    def _refresh(self, *, initial=False, show_union=False, confirmed=()):
        """Publish masks and centers together, preserving the current view and layer settings."""
        self.shared_centers = self.review_objects.shared_centers()
        final = self.review_objects.final
        with self.viewer.txn() as state:
            hidden = set()
            for key in confirmed:
                name = _mask_name(key)
                if name in state.layers:
                    preview = state.layers[name]
                    if not preview.visible or 1 not in preview.segments:
                        hidden.add(key)
            if CENTERS not in state.layers:
                state.layers[CENTERS] = neuroglancer.LocalAnnotationLayer(
                    dimensions=state.dimensions, annotation_color='#00ff80', shader=_CENTER_SHADER,
                    annotation_properties=[neuroglancer.AnnotationPropertySpec(id='hidden', type='float32', default=0)])
            centers = state.layers[CENTERS]
            hidden_centers = _hidden_centers(centers)
            centers.annotations = [neuroglancer.PointAnnotation(id=item.center_id, point=item.point,
                props=[int(item.state == 'failed' and item.center_id in hidden_centers)],
                description=f'Nucleus {key:03d} ({self._state(item)})') for key, item in self.items.items()]
            if initial:
                state.selected_layer.layer = CENTERS
            for key in list(self.volumes):
                name = _mask_name(key)
                item = self.items.get(key)
                if item is None or not item.ready:
                    self.volumes.pop(key)
                    if name in state.layers:
                        if state.selected_layer.layer == name:
                            state.selected_layer.layer = SAVED if item and item.state == 'saved' else CENTERS
                        del state.layers[name]
                elif name not in state.layers:
                    state.layers[name] = neuroglancer.SegmentationLayer(source=self.volumes[key], segments=[1],
                        segment_colors={'1': item.color}, selected_alpha=.45, hover_highlight=False, pick=False)
            if self.saved_volume is not None:
                source = self.saved_source or self.saved_volume
                if SAVED not in state.layers:
                    ids = self.saved_volume.labels.ids
                    state.layers[SAVED] = neuroglancer.SegmentationLayer(
                        source=source, segments=list(ids), selected_alpha=.45, hover_highlight=False, mesh_render_scale=2,
                        segment_colors={str(key): self.items[key].color for key in ids})
                elif confirmed:
                    # Preserve the user's opacity, colors and hidden segments across batches.
                    layer = state.layers[SAVED]
                    layer.source = source
                    layer.visible = True
                    for key in confirmed:
                        layer.segments.add(key)
                        layer.segment_colors[str(key)] = self.items[key].color
                for key in hidden:
                    state.layers[SAVED].starred_segments[key] = False
            if final and (show_union or initial and set(final['parents']) == self.items.keys()):
                # The separate binary export stays available on disk. Reuse the
                # streaming mesh source to render its parent labels as one group.
                parents = final['parents']
                state.layers['nuclei_final'] = neuroglancer.SegmentationLayer(
                    source=source, segments=[min(parents)], equivalences=[parents], mesh_render_scale=2,
                    segment_colors={str(min(parents)): '#ffffff'}, selected_alpha=.45, hover_highlight=False, pick=False)
                state.layers[SAVED].visible = False
            elif final and 'nuclei_final' in state.layers and state.layers['nuclei_final'].visible:
                state.layers['nuclei_final'].visible = False
                state.layers[SAVED].visible = True
        # The manifest is authoritative. A failed copy of the annotation layer
        # must not leave a persisted center queued without a worker.
        try:
            write_json(self.output/'nucleus_centers.json', self.viewer.state.layers[CENTERS].layer.to_json())
            self.annotation_error = ''
        except OSError as error:
            self.annotation_error = f'Could not update nucleus_centers.json ({error}).'

    def _sync_edits(self):
        """Invalidate only the jobs whose annotations moved or disappeared."""
        state = self.viewer.state
        if CENTERS not in state.layers:
            self._refresh()
            return
        annotations = {a.id: a for a in state.layers[CENTERS].annotations}
        items = self.items.copy()
        changed, restore = [], False
        for key, item in self.items.items():
            annotation = annotations.pop(item.center_id, None)
            point = None
            if annotation is not None and annotation.type == 'point':
                point = np.asarray(annotation.point, float).copy()
                point[2] = np.floor(point[2])
                if np.allclose(point, item.point, atol=.01, rtol=0):
                    continue
            if item.state == 'saved':
                restore = True
                continue
            if point is None:
                del items[key]
            else:
                try:
                    self.review_objects.validate_center(point)
                except ValueError:
                    restore = True
                    continue
                items[key] = replace(item, point=tuple(point.tolist()), state='waiting',
                                     result=None, detail='Moved. Press V to predict again.')
            changed.append(key)
        if changed:
            self.review_objects.save(items=items)
            for key in changed:
                self._cancel_run(key)
            self._cancel_merge()
        if changed or restore or annotations:
            self._refresh()
            if restore or annotations:
                self.status('Saved centers are fixed. Use a slice click or P to add centers inside the raw volume.')
            else:
                self.status('Center edits applied. Press V to predict moved centers.')

    def click(self, action):
        if self.click_centers:
            self.add_center(action)

    def add_center(self, action):
        if action.mouse_voxel_coordinates is None:
            raise ValueError('Hover over a slice before placing the nucleus center')
        # The click carries its own XYZ. Earlier clicks may not yet be present
        # in the client's annotation snapshot, especially during fast scrolling.
        point = np.asarray(action.mouse_voxel_coordinates, float).copy()
        self.review_objects.validate_center(point)
        point[2] = np.floor(point[2])
        for item in self.items.values():
            if np.array_equal(np.floor(item.point), np.floor(point)):
                self.status(f'Nucleus {item.object_id} already has a center here.')
                return
        item = self.review_objects.add(point, 'queued' if self.auto_run else 'waiting')
        self._refresh()
        if self.auto_run:
            self._submit(item)
        self.status(f'Center {item.object_id} added.')

    def reject_negative(self, _=None):
        raise ValueError('Nuclei mode uses positive center points only')

    def navigate(self, step):
        with self.viewer.txn() as state:
            position = np.asarray(state.position).copy()
            position[2] = np.clip(np.floor(position[2])+step, self.raw.offset[2],
                                  self.raw.offset[2]+self.raw.shape[2]-1)+.5
            state.position = position

    def _submit(self, item):
        run = self.runs[item.object_id] = _Run()
        run.future = self.executor.submit(self._predict, item, run)
        return run.future

    def _cancel_run(self, key):
        run = self.runs.pop(key, None)
        if run is not None:
            run.cancel.set()
            run.future.cancel()

    def _predict(self, item, run):
        key = item.object_id

        def progress(message):
            with self.lock:
                if self.runs.get(key) is run and not self.closed:
                    run.progress = message

        with self.lock:
            if self.closed or self.runs.get(key) is not run:
                return
            workers = self.workers
            run.progress = f"Starting {getattr(self.model, 'label', 'prediction')}."
            self.status(f'Predicting nucleus {key}.')
        try:
            result, volume = workers.predict(item, run.cancel, progress)
            phase, detail = _completion(result)
        except Exception as error:
            result = volume = None
            phase = 'stopped' if isinstance(error, PropagationCancelled) else 'failed'
            detail = f'{type(error).__name__}: {error}'
        with self.lock:
            if self.closed or self.runs.get(key) is not run:
                return
            self._sync_edits()
            if self.items.get(key) is not item or self.runs.get(key) is not run:
                return
            self.runs.pop(key)
            try:
                self.review_objects.update(item, state=phase, result=result, detail=detail)
            except OSError as error:
                # The last durable manifest still has this center queued. Keep
                # retry available in the live session if storage is unavailable.
                phase, detail = 'failed', f'Could not save prediction status ({error}). Retry this center.'
                self.review_objects.items = {**self.items, key: replace(item, state=phase, detail=detail)}
                volume = None
            if volume is not None:
                self.volumes[key] = volume
            self._refresh()
            self.status(f'Nucleus {key} {phase}. {detail}')

    def _start(self, keys):
        items = self.items.copy()
        for key in keys:
            item = items[key]
            if item.state not in ('waiting', 'stopped', 'failed', 'partial', 'ready'):
                raise ValueError(f'Nucleus {key} cannot be restarted')
            items[key] = replace(item, state='queued', result=None, detail='')
        self.review_objects.save(items=items)
        self._refresh()
        for key in keys:
            self._submit(items[key])
        self.status(f'Queued {len(keys)} center(s).')

    def propagate(self, _=None):
        keys = [k for k, item in self.items.items() if item.state in ('waiting', 'stopped', 'failed')]
        if not keys:
            self.status('No centers to start. Add another point or use the queue to retry a preview.')
            return
        self._start(keys)

    def _stop(self, keys):
        items = self.items.copy()
        for key in keys:
            if key not in self.runs:
                raise ValueError(f'Nucleus {key} is no longer running')
            items[key] = replace(items[key], state='stopped', detail='Press V or Retry to resume.')
        self.review_objects.save(items=items)
        for key in keys:
            self._cancel_run(key)
        self._refresh()
        self.status('Stop requested. Centers and completed masks are retained.')

    def stop(self, _=None):
        if self.export is not None:
            self.export.cancel.set()
        if self.runs:
            self._stop(list(self.runs))
        elif self.export is not None:
            self.status('Stopping the union export.')
        else:
            self.status('No pending work to stop.')

    def _remove(self, key):
        if self.items[key].state == 'saved':
            raise ValueError('Confirmed nuclei cannot be removed from the queue')
        self.review_objects.save(items={k: item for k, item in self.items.items() if k != key})
        self._cancel_run(key)
        self._refresh()
        self.status(f'Removed unconfirmed center {key}.')

    def undo(self, _=None):
        key = next((k for k in reversed(self.items) if self.items[k].state != 'saved'), None)
        if key is None:
            raise ValueError('There are no unconfirmed centers to remove')
        self._remove(key)

    def _label_volume(self, objects):
        if not objects:
            return None
        labels = NucleusLabels(objects, self.raw.shape, self.raw.offset)
        return NucleusLabelVolume(labels, self.viewer.state.dimensions)

    def _save_labels(self):
        # A single writer publishes snapshots in order. Never queue a file write
        # behind a long-running prediction or lose newly confirmed labels.
        if self.label_future is not None:
            self.label_future.cancel()
        self.label_error = ''
        self.label_future = self.label_writer.submit(self._write_labels, self.saved_volume.labels)

    def _write_labels(self, labels):
        try:
            directory = self.output/SAVED
            write_label_volume(labels, directory)
            with self.lock:
                if self.closed or self.saved_volume.labels is not labels:
                    return
                if self.publish_labels is not None:
                    source = self.publish_labels(directory)
                else:
                    # Standalone viewers do not have a window browser's HTTP server.
                    from neuroglancer.static_file_server import StaticFileServer
                    if self.label_server is not None:
                        self.label_server.stop()
                    self.label_server = StaticFileServer(str(directory), bind_address='127.0.0.1', daemon=True)
                    source = 'precomputed://' + self.label_server.url
                self.saved_source = source
                with self.viewer.txn() as state:
                    if SAVED in state.layers:
                        state.layers[SAVED].source = source
                    final = self.review_objects.final
                    if final and 'nuclei_final' in state.layers and set(final['parents']) == set(labels.ids):
                        state.layers['nuclei_final'].source = source
        except Exception as error:
            with self.lock:
                if not self.closed and self.saved_volume.labels is labels:
                    self.label_error = f'Label export failed ({error}). Confirmed masks are safe. Press C to retry.'
                    self.status('Review data retained.')

    def _accept(self, keys):
        objects = self.review_objects.objects
        for key in keys:
            if not self.items[key].ready:
                raise ValueError('Only a completed preview can be confirmed')
            objects[key] = self.items[key].result
        volume = self._label_volume(objects)
        self.review_objects.accept(keys)
        self.saved_volume = volume
        self.saved_source = None
        self._refresh(confirmed=keys)
        self._save_labels()

    def new_object(self, action=None):
        """Confirm the current batch under the session lock. Later jobs stay previews."""
        keys = [k for k, item in self.items.items() if item.ready]
        if not keys:
            if self.label_error:
                self._save_labels()
                self.status('Retrying label export.')
                return
            raise ValueError('There are no completed previews to confirm')
        self._accept(keys)
        count = len(self.saved_volume.labels.ids)
        self.status(f'Confirmed {len(keys)} {"preview" if len(keys) == 1 else "previews"}. '
                    f'{count} {"label" if count == 1 else "labels"} in {SAVED}.')

    def _toggle_clicks(self):
        self.click_centers = not self.click_centers
        with self.viewer.config_state.txn() as state:
            bindings = state.input_event_bindings.slice_view
            if self.click_centers:
                bindings['at:click0'] = 'nucleus-click'
            elif 'at:click0' in bindings:
                del bindings['at:click0']
        self.status('Click placement enabled.' if self.click_centers else 'Click placement paused. P still adds centers.')

    def _set_visible(self, target, visible):
        if target == 'flagged':
            keys = [k for k, item in self.items.items()
                    if item.state in ('failed', 'partial') or self.shared_centers.get(k)]
        else:
            keys = [int(target)]
        if not keys or any(k not in self.items or self.items[k].state not in ('ready', 'partial', 'saved', 'failed')
                           for k in keys):
            raise ValueError('No mask is available for this selection')
        with self.viewer.txn() as state:
            failed = {self.items[k].center_id for k in keys if self.items[k].state == 'failed'}
            if failed:
                centers = state.layers[CENTERS]
                for point in centers.annotations:
                    if point.id in failed:
                        point.props = [int(not visible)]
                if visible:
                    centers.visible = True
            for key in keys:
                if self.items[key].state == 'failed':
                    continue
                saved = self.items[key].state == 'saved'
                name = SAVED if saved else _mask_name(key)
                if name not in state.layers:
                    raise ValueError('The selected mask layer is no longer available')
                layer = state.layers[name]
                if saved:
                    layer.starred_segments[key] = visible
                    if visible:
                        layer.visible = True
                        if 'nuclei_final' in state.layers:
                            state.layers['nuclei_final'].visible = False
                else:
                    layer.visible = visible
                    if visible:
                        layer.segments.add(1)

    def queue_action(self, operation):
        """Route toolbar actions by stable ID, never by a changing list position."""
        with self.lock:
            if self.closed:
                raise ValueError('Nucleus session closed')
            visibility = re.fullmatch(r'nucleus-(show|hide)-(flagged|[1-9][0-9]*)', operation)
            if visibility:
                return self._set_visible(visibility[2], visibility[1] == 'show')
            self._cancel_merge()
            self._sync_edits()
            if operation == 'nucleus-clicks':
                return self._toggle_clicks()
            if operation == 'nucleus-confirm-all':
                return self.new_object()
            match = re.fullmatch(r'nucleus-(focus|confirm|stop|retry|remove)-([1-9][0-9]*)', operation)
            if not match or int(match[2]) not in self.items:
                raise ValueError('Unknown nucleus or queue action')
            action, key = match[1], int(match[2])
            if action == 'focus':
                point = list(self.items[key].point)
                point[2] += .5
                with self.viewer.txn() as state:
                    state.position = point
                self.status(f'Centered on nucleus {key}.')
            elif action == 'confirm':
                self._accept([key])
                self.status(f'Confirmed nucleus {key} as label {key} in {SAVED}.')
            elif action == 'stop':
                self._stop([key])
            elif action == 'retry':
                self._start([key])
            else:
                self._remove(key)

    def _merge_signature(self):
        if self.export is not None:
            raise ValueError('The combined mask is already being saved')
        if not self.items:
            raise ValueError('Trace at least one nucleus before accepting all')
        if any(item.result is None for item in self.items.values()):
            raise ValueError('Finish, retry or remove unresolved centers in the queue before saving all nuclei')
        return tuple(self.items.values())

    def request_merge(self, _=None):
        signature = self._merge_signature()
        self._cancel_merge()
        self.merge_pending = dict(stage=1, signature=signature, expires=time.monotonic()+60)
        with self.viewer.config_state.txn() as state:
            for scope in ('viewer', 'slice_view'):
                bindings = getattr(state.input_event_bindings, scope)
                for key, value in [('enter', 'prompt-merge-confirm'), ('escape', 'prompt-merge-cancel')]:
                    self.confirmation_bindings[scope, key] = bindings.get(key)
                    bindings[key] = value
        partial = sum(item.state == 'partial' for item in signature)
        self.status(f'Save the binary union of {len(signature)} nuclei, including {partial} partial previews? '
                    'Confirmation 1/2. Enter continues. Esc cancels.', False)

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
        self.status('Acceptance cancelled. Nuclei and centers are retained.')

    def confirm_merge(self, _=None):
        pending = self.merge_pending
        if pending is None or time.monotonic() > pending['expires']:
            raise ValueError('Request acceptance again. No active confirmation remains.')
        if pending['signature'] != self._merge_signature():
            raise ValueError('Nuclei or centers changed. Request acceptance again.')
        if pending['stage'] == 1:
            pending['stage'] = 2
            self.status('Confirmation 2/2. Enter saves the union. Labeled nuclei and centers are retained. Esc cancels.', False)
            return
        self._cancel_merge()
        keys = [k for k, item in self.items.items() if item.ready]
        if keys:
            self._accept(keys)
        self.export = _Run()
        # A later click may start another job while this exact snapshot exports.
        self.export.future = self.executor.submit(self._export, self.review_objects.objects, self.export)

    def _export(self, objects, run):
        def progress(message):
            with self.lock:
                if not self.closed:
                    self.status(message)

        folder = self.output/('union_'+uuid.uuid4().hex)
        try:
            final = export_union(objects, folder, run.cancel, progress)
            with self.lock:
                check_cancelled(run.cancel)
                if self.closed:
                    return
                self.review_objects.save(final=final)
                if self.items.keys() == objects.keys():
                    self._refresh(show_union=True)
                self.status(f'Saved the combined mask for {len(objects)} nuclei. Individual objects are retained.')
        except Exception as error:
            with self.lock:
                if not self.closed:
                    self.status(f'Union export stopped. {error}. Saved nuclei are retained.')
        finally:
            with self.lock:
                self.export = None

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            for key in list(self.runs):
                self._cancel_run(key)
            if self.export is not None:
                self.export.cancel.set()
            self._cancel_merge()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.workers.close()
        self.label_writer.shutdown(wait=True)
        if self.label_server is not None:
            self.label_server.stop()
