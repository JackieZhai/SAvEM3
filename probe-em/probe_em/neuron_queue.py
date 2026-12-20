"""Independent, bounded neuron predictions for the interactive viewer."""
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import threading
import uuid

import numpy as np

from probe_em.demo_alignment import map_points
from probe_em.model_catalog import SAM2_BACKENDS
from probe_em.neuron_tracing import SectionGrid, prompt_sections, prompts_at, trace_sections
from probe_em.propagation import PropagationCancelled, check_cancelled
from probe_em.review_objects import layer_name, object_color, write_json


def validate_range(session, snapshot, bounds, *, clip=False):
    first, last = map(int, bounds)
    if first > last or last-first+1 > session.propagation_max_slices:
        raise ValueError(f'Choose an ordered B/E range of at most {session.propagation_max_slices} sections')
    for z in prompt_sections(snapshot):
        if not first <= z <= last:
            raise ValueError(f'Prompt at z={z} is outside the propagation range. Adjust B/E.')
        prompts_at(snapshot, z, session.offset)
    if session.overview:
        low, high, _ = session.raw.bounds(snapshot, (first, last), clip_depth=clip)
        return int(low[2]), int(high[2])-1
    if first < session.offset[2] or last >= session.offset[2]+session.raw.shape[2]:
        raise ValueError('Section range outside the raw volume')
    return first, last


def predict_trace(session, model, snapshot, bounds, aligned, cancel, progress):
    """Run outside the controller lock. All stored coordinates use native voxels."""
    first, last = bounds
    check_cancelled(cancel)
    if session.overview:
        grid = session.raw.grid(snapshot, bounds, cancel)
    else:
        grid = SectionGrid(session.raw, session.offset, first, last,
                           field=session.field if aligned else None,
                           origin=session.aligned_offset, shape=session.aligned_shape)
    session.output.mkdir(exist_ok=True, parents=True)
    masks, details = trace_sections(model, grid, snapshot, cancel, progress, session.output)
    check_cancelled(cancel)
    folder = session.output/('prediction_'+uuid.uuid4().hex)
    folder.mkdir()
    volume = snapshot['scope'] == 'volume'
    mask = masks if volume else masks[0]
    arrays = dict(mask_zyx=mask, frame_z=np.arange(first, last+1)) if volume else dict(mask_yx=mask)
    origin = [*map(int, grid.offset[:2]), first]
    np.savez_compressed(folder/'prediction.npz', **arrays, voxel_offset_xyz=origin,
                        points_xyz=snapshot['points'], point_labels=snapshot['labels'], boxes_xyz=snapshot['boxes'])
    write_json(folder/'metadata.json', dict(
        schema_version=1, scope='bounded_section_propagation' if volume else 'single_section_review',
        object_id=snapshot['object_id'], object_color=snapshot['color'],
        created_at=datetime.now(timezone.utc).isoformat(), source=session.source,
        backend=model.backend, preset=getattr(model, 'preset', None), **details,
        resolution_xyz_nm=session.resolution.tolist(), voxel_offset_xyz=origin, absolute_z=snapshot['z'],
        z_range_inclusive=[first, last], mask_axes='ZYX' if volume else 'YX', mask_pixels=int(mask.sum()),
        points_xyz_original=snapshot['points'].tolist(), point_labels=snapshot['labels'].tolist(),
        boxes_xyxyz_original=snapshot['boxes'].tolist(), local_realignment=bool(aligned)))
    result = dict(mask=mask, folder=folder, z_start=first, snapshot=snapshot, stops=details['stops'])
    if session.overview:
        result['xy_offset'] = origin[:2]
    return result


@dataclass
class Trace:
    key: int
    annotations: list
    bounds: tuple
    preset: str
    aligned: bool
    state: str = 'queued'
    done: int = 0
    visible: bool = True
    message: str = ''
    result: dict | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    future: Future | None = None

    @property
    def prefix(self):
        return f'sam_trace_{self.key:03d}'

    @property
    def running(self):
        return self.state in ('queued', 'running', 'stopping')

    def snapshot(self):
        points = [a for a in self.annotations if 'point' in a]
        boxes = [a for a in self.annotations if 'box' in a]
        return dict(scope='volume', z=None, object_id=self.key, color=object_color(self.key),
                    points=np.asarray([a['point'] for a in points], float).reshape(-1, 3),
                    labels=np.asarray([a['label'] for a in points], np.int32),
                    boxes=np.asarray([a['box'] for a in boxes], float).reshape(-1, 5))

    def status(self):
        item = self.annotations[0]
        return dict(id=self.key, color=object_color(self.key), state=self.state,
                    kind='box' if 'box' in item else 'point', z=int(item.get('box', item.get('point'))[-1]),
                    range=self.bounds, done=self.done, total=self.bounds[1]-self.bounds[0]+1,
                    model=self.preset, visible=self.visible, message=self.message)


class NeuronQueue:
    """A click or box owns one immutable prompt and its own cancellation token."""

    def __init__(self, session):
        self.session = session
        self.jobs = {}
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='probe-em-neuron')
        self.path = session.output/'pending_neurons.json'
        if self.path.is_file():
            self._restore()

    @property
    def busy(self):
        return any(job.running for job in self.jobs.values())

    def _save(self):
        records = []
        for job in self.jobs.values():
            record = dict(id=job.key, annotations=job.annotations, state=job.state, bounds=job.bounds,
                          preset=job.preset, aligned=job.aligned, visible=job.visible, done=job.done, message=job.message)
            if job.result is not None:
                record['folder'] = job.result['folder'].name
                record['mask_sha256'] = job.result['mask_sha256']
            records.append(record)
        write_json(self.path, dict(schema_version=1, traces=records, context=self.session.review_objects.context))

    def _restore(self):
        review = self.session.review_objects
        data = json.loads(self.path.read_text())
        if data.get('schema_version') != 1 or data.get('context') != review.context:
            raise ValueError('Pending traces belong to a different source or grid')
        for record in data['traces']:
            key = record['id']
            if key in review.objects:
                continue  # The accepted manifest takes precedence after an interrupted save.
            if type(key) is not int or not 1 <= key < review.next_id or key in self.jobs:
                raise ValueError('Invalid pending trace ID')
            job = Trace(key, record['annotations'], tuple(record['bounds']), record['preset'], record['aligned'],
                        state=record['state'], done=record['done'], visible=record['visible'], message=record['message'])
            if (not job.running and job.state not in ('ready', 'stopped', 'failed')
                    or len(job.annotations) != 1 or len(job.bounds) != 2):
                raise ValueError('Invalid pending trace')
            snapshot = job.snapshot()
            validate_range(self.session, snapshot, job.bounds)
            if job.state == 'ready':
                folder = (review.output/record['folder']).resolve()
                if folder.parent != review.output or not folder.name.startswith('prediction_'):
                    raise ValueError('Invalid pending prediction folder')
                with np.load(folder/'prediction.npz', allow_pickle=False) as saved:
                    if not np.array_equal(saved['frame_z'], np.arange(job.bounds[0], job.bounds[1]+1)):
                        raise ValueError('Invalid pending prediction section range')
                    for field_name, key_name in (('points_xyz', 'points'), ('point_labels', 'labels'),
                                                 ('boxes_xyz', 'boxes')):
                        if not np.array_equal(saved[field_name], snapshot[key_name]):
                            raise ValueError('Pending trace prompts differ from the prediction')
                    result = dict(mask=saved['mask_zyx'], folder=folder, z_start=job.bounds[0], snapshot=snapshot)
                    if self.session.overview:
                        low, high, _ = self.session.raw.bounds(snapshot, job.bounds)
                        if (not np.array_equal(saved['voxel_offset_xyz'], low)
                                or result['mask'].shape != tuple((high-low)[::-1])):
                            raise ValueError('Invalid pending overview crop')
                        result['xy_offset'] = saved['voxel_offset_xyz'][:2].tolist()
                review._validate(result)
                result['mask_sha256'] = hashlib.sha256(result['mask'].tobytes()).hexdigest()
                if result['mask_sha256'] != record.get('mask_sha256', result['mask_sha256']):
                    raise ValueError('Pending trace mask checksum differs')
                job.result = result
            elif job.running:
                job.state, job.message = 'stopped', 'Interrupted. Retry to restart.'
            self.jobs[key] = job
        with self.session.viewer.txn() as state:
            self.render(state, self.session.mode['aligned'])

    def _draw(self, state, job, aligned):
        self.session._render_object_points(state, dict(object_id=job.key, color=object_color(job.key),
                                           annotations=job.annotations), aligned, prefix=job.prefix)
        if job.result is not None:
            self.session._render_mask(state, job.prefix+'_preview', job.result, aligned)
        self._visibility(state, job)

    def render(self, state, aligned):
        for job in self.jobs.values():
            self._draw(state, job, aligned)

    @staticmethod
    def _visibility(state, job, *, remove=False):
        for name in ('_preview', '_positive_points', '_negative_points', '_boxes'):
            name = job.prefix+name
            if name in state.layers:
                if remove:
                    del state.layers[name]
                else:
                    state.layers[name].visible = job.visible

    def submit(self, annotation):
        session = self.session
        model = session.model
        if model.backend not in SAM2_BACKENDS and not getattr(model, 'supports_box_tracking', False):
            raise ValueError('Choose an SAEM² or SAM2 model for automatic tracing')
        if len(self.jobs) >= 32:
            raise ValueError('Confirm or remove pending traces before adding more')
        z = int(annotation.get('box', annotation.get('point'))[-1])
        bounds = session.trace_range([z])
        job = Trace(0, [annotation], bounds, getattr(model, 'preset', None) or model.backend, session.mode['aligned'])
        job.bounds = validate_range(session, job.snapshot(), bounds, clip=not session.explicit_range)
        if session.has_draft and session.draft_id is None:
            session.draft_id = session.review_objects.reserve()
        job.key = session.review_objects.reserve()
        self.jobs[job.key] = job
        with session.viewer.txn() as state:
            if 'sam_final' in state.layers:
                state.layers['sam_final'].visible = False
            self._draw(state, job, job.aligned)
            state.layers['positive_points'].annotation_color = session.current_color
        self._save()
        job.future = self.pool.submit(self._run, job, model)
        session.status(f'Queued trace {job.key} at z={z}. Click or draw another target.')

    def _run(self, job, model):
        session = self.session

        def progress(z, done, total, _masks):
            with session.lock:
                check_cancelled(job.cancel)
                job.done = done
                job.message = f'z={z}'

        try:
            with session.lock:
                check_cancelled(job.cancel)
                job.state = 'running'
            result = predict_trace(session, model, job.snapshot(), job.bounds, job.aligned, job.cancel, progress)
            result['mask_sha256'] = hashlib.sha256(result['mask'].tobytes()).hexdigest()
            with session.lock:
                check_cancelled(job.cancel)
                if session.closed or self.jobs.get(job.key) is not job:
                    return
                job.result = result
                stops = result['stops']
                job.message = ('Lost overlap at z='+', '.join(str(item['z']) for item in stops)) if stops else ''
                with session.viewer.txn() as state:
                    self._draw(state, job, session.mode['aligned'])
                job.state = 'ready'
                self._save()
                session.status(f'Trace {job.key} ready. C saves completed previews. {job.message}')
        except Exception as error:
            with session.lock:
                if session.closed or self.jobs.get(job.key) is not job:
                    return
                job.state = 'stopped' if isinstance(error, PropagationCancelled) else 'failed'
                job.message = str(error) or type(error).__name__
                job.result = None
                self._save()
                session.status(f'Trace {job.key} {job.state}. {job.message}')

    def confirm(self, key=None):
        session = self.session
        ready = [job for job in self.jobs.values() if job.state == 'ready' and key in (None, job.key)]
        for job in ready:
            result = session.review_objects.accept(job.result, job.annotations, object_id=job.key)
            with session.viewer.txn() as state:
                self._visibility(state, job, remove=True)
                name = layer_name(job.key)
                session._render_mask(state, name, result, session.mode['aligned'])
                state.layers[name].visible = job.visible
                session._render_object_points(state, result, session.mode['aligned'])
            session.accepted = result
            del self.jobs[job.key]
            self._save()
        return len(ready)

    def stop(self):
        for job in self.jobs.values():
            if job.running:
                job.cancel.set()
                job.state = 'stopping'

    def remove(self, job):
        job.cancel.set()
        with self.session.viewer.txn() as state:
            self._visibility(state, job, remove=True)
        del self.jobs[job.key]
        self._save()

    def action(self, operation, payload=None):
        session = self.session
        with session.lock:
            if session.closed:
                raise ValueError('The viewer is closed')
            session._cancel_merge()
            if operation == 'trace-prompt':
                session.submit_gesture(payload)
                return
            if operation == 'trace-reset-range':
                session.explicit_range = False
                session.propagation_range = list(session.trace_range([session._current_z()]))
                session.status('The next trace follows the prompted section range.')
                return
            action, _, key = operation.removeprefix('trace-').partition('-')
            job = self.jobs.get(int(key)) if key.isdecimal() else None
            if job is None:
                raise ValueError('Unknown trace')
            if action == 'confirm' and job.state == 'ready':
                self.confirm(job.key)
                session.status(f'Saved trace {job.key} and its prompts.')
            elif action == 'remove':
                self.remove(job)
                session.status(f'Removed pending trace {job.key}.')
            elif action == 'toggle':
                job.visible = not job.visible
                with session.viewer.txn() as state:
                    self._visibility(state, job)
                self._save()
            elif action == 'stop' and job.running:
                job.cancel.set()
                job.state = 'stopping'
            elif action == 'retry' and job.state in ('stopped', 'failed'):
                job.cancel, job.state, job.message, job.done = threading.Event(), 'queued', '', 0
                job.preset = getattr(session.model, 'preset', None) or session.model.backend
                job.aligned = session.mode['aligned']
                self._save()
                job.future = self.pool.submit(self._run, job, session.model)
            elif action == 'locate':
                record = job.annotations[0]
                if 'box' in record:
                    x0, y0, x1, y1, z = record['box']
                    point = [(x0+x1)/2, (y0+y1)/2, z]
                else:
                    point = record['point']
                if session.mode['aligned']:
                    point = map_points(session.field, [point])[0]
                with session.viewer.txn() as state:
                    state.position = [*point[:2], point[2]+.5]
            else:
                raise ValueError('This trace is no longer available for that operation')

    def close(self):
        self.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)
