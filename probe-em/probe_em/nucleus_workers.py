"""Isolated SAM2 inference and background mesh preparation for nucleus centers."""
import multiprocessing
from pathlib import Path
import signal
import tempfile
import threading
import uuid

import numpy as np

from probe_em.meshes import MeshVolume
from probe_em.model_catalog import prediction_label
from probe_em.nuclei import NucleusRaw, trace_nucleus
from probe_em.nucleus_review import timestamp
from probe_em.propagation import PropagationCancelled, check_cancelled
from probe_em.review_objects import write_json


def nucleus_volume(result, dimensions):
    """Add a one-voxel background halo so even a tight, solid crop has a closed mesh."""
    padded = np.pad(result['mask'], 1, constant_values=False)
    padded.setflags(write=False)
    # Share the padded buffer with the native cropped mask used for exports.
    result['mask'] = padded[1:-1, 1:-1, 1:-1]
    return MeshVolume(padded.view(np.uint8).transpose(2, 1, 0), dimensions=dimensions,
                      voxel_offset=result['offset']-1, mesh_cache=result['folder']/'mesh')


def _trace(raw, model, point, folder, options, cancel, progress):
    result = trace_nucleus(raw, model, point, folder, options, cancel, progress)
    check_cancelled(cancel)
    np.savez_compressed(folder/'prediction.npz', mask_zyx=result['mask'],
        voxel_offset_xyz=result['offset'], resolution_xyz_nm=raw.resolution,
        frame_z=np.arange(result['offset'][2], result['offset'][2]+len(result['mask'])),
        points_xyz=result['center'][None], point_labels=np.array([1]))
    return result['metadata'], model.metadata


def _serve(connection, cancel, raw_options, model_options, workers):
    """Keep weights in one spawned process. Only small messages cross the pipe."""
    # The viewer coordinates shutdown and cancellation for the entire pool.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from probe_em.prompt_models import PointModel
    import torch

    threads = max(1, torch.get_num_threads()//workers)
    if model_options['device'] == 'cpu':
        torch.set_num_threads(threads)
    if workers > 1 and model_options['sam2_runtime'] == 'onnx' and not model_options['onnx_threads']:
        model_options['onnx_threads'] = threads
    with connection:
        raw = NucleusRaw(**raw_options)
        model = PointModel(**model_options)
        while True:
            try:
                request = connection.recv()
            except (EOFError, OSError):
                return
            if request is None:
                return
            try:
                point, folder, options = request
                result = _trace(raw, model, point, folder, options, cancel,
                                lambda message: connection.send(('progress', message)))
                connection.send(('complete', result))
            except (BrokenPipeError, ConnectionResetError):
                return
            except PropagationCancelled:
                connection.send(('cancelled', None))
            except Exception as error:
                connection.send(('failed', f'{type(error).__name__}: {error}'))


class _PredictorProcess:
    """One reusable child per executor thread, with independent cancellation.

    Concurrent MPS execution from threads can crash inside the native Metal
    shader cache even with separate predictors. Spawn also avoids inheriting a
    live CUDA context or any of the Neuroglancer server's threads.
    """

    def __init__(self, raw, model, workers):
        context = multiprocessing.get_context('spawn')
        self.connection, child = context.Pipe()
        self.cancel = context.Event()
        self.process = context.Process(target=_serve, name='nucleus-sam2', daemon=True, args=(
            child, self.cancel, dict(url=raw.url, info=raw.info), model.worker_options(workers), workers))
        self.process.start()
        child.close()

    def predict(self, point, folder, options, cancel, progress):
        self.cancel.clear()
        check_cancelled(cancel)
        try:
            self.connection.send((point, folder, options))
            while True:
                if cancel.is_set():
                    self.cancel.set()
                if not self.connection.poll(.1):
                    if not self.process.is_alive():
                        raise EOFError
                    continue
                kind, value = self.connection.recv()
                if kind == 'progress':
                    if not cancel.is_set():
                        progress(value)
                    continue
                check_cancelled(cancel)
                if kind == 'complete':
                    return value
                if kind == 'cancelled':
                    raise PropagationCancelled('Nucleus propagation cancelled')
                raise RuntimeError(value)
        except (EOFError, OSError) as error:
            self.process.join(timeout=.5)
            raise RuntimeError(f'SAM2 worker exited (code {self.process.exitcode}). Retry this center.') from error

    def close(self):
        if self.process.is_alive():
            self.cancel.set()
            try:
                self.connection.send(None)
            except (EOFError, OSError):
                pass
            self.process.join(timeout=3)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=3)
        self.connection.close()


class NucleusWorkers:
    """Run SAM2 in separate processes and prepare display meshes off the UI thread."""

    idle_seconds = 120

    def __init__(self, raw, model, review, options, dimensions, workers):
        self.raw, self.model, self.review = raw, model, review
        self.options, self.dimensions, self.max_workers = options, dimensions, workers
        self.processes = {}
        self.idle = {}
        self.lock = threading.Lock()
        self.closed = False

    def _infer(self, item, folder, cancel, progress):
        # Custom stateless engines may run directly on the executor threads.
        if not hasattr(self.model, 'worker_options'):
            return _trace(self.raw, self.model, item.point, folder, self.options, cancel, progress)
        # A first-use download must not hold the pool lock or race between children.
        if hasattr(self.model, 'prepare_weights'):
            self.model.prepare_weights()
            check_cancelled(cancel)
        thread = threading.get_ident()
        with self.lock:
            if self.closed:
                raise PropagationCancelled('Nucleus session closed')
            timer = self.idle.pop(thread, None)
            if timer is not None:
                timer.cancel()
            worker = self.processes.get(thread)
            if worker is None or not worker.process.is_alive():
                if worker is not None:
                    worker.close()
                worker = self.processes[thread] = _PredictorProcess(self.raw, self.model, self.max_workers)
        try:
            return worker.predict(item.point, folder, self.options, cancel, progress)
        finally:
            with self.lock:
                if not self.closed:
                    timer = self.idle[thread] = threading.Timer(self.idle_seconds, self._release, args=(thread,))
                    timer.daemon = True
                    timer.start()

    def _release(self, thread):
        # A previous timer may have fired just as another center was submitted.
        with self.lock:
            if self.idle.get(thread) is not threading.current_thread():
                return
            self.idle.pop(thread)
            worker = self.processes.pop(thread)
        worker.close()

    def predict(self, item, cancel, progress):
        check_cancelled(cancel)
        folder = self.review.output/('nucleus_'+uuid.uuid4().hex)
        folder.mkdir()
        metadata = dict(schema_version=2, status='running', object_id=item.object_id,
                        center=item.center, created_at=timestamp(), context=self.review.context)
        try:
            write_json(folder/'metadata.json', metadata)
            # The parent owns the temporary frames even if the child exits
            # during video inference. Only publish a complete prediction file.
            with tempfile.TemporaryDirectory(prefix='work-', dir=folder) as temporary:
                work = Path(temporary)
                trace, model = self._infer(item, work, cancel, progress)
                check_cancelled(cancel)
                (work/'prediction.npz').replace(folder/'prediction.npz')
            progress('Preparing the 3D mesh.')
            result = self.review.load_prediction(item, folder)
            result['metadata'] = trace
            result['model_label'] = prediction_label(model)
            volume = nucleus_volume(result, self.dimensions)
            report = volume.precompute_meshes([1])['objects']['1']
            if not report['triangles']:
                raise ValueError('Nucleus mesh has no triangles')
            check_cancelled(cancel)
            metadata.update(trace, model=model, status='complete', completed_at=timestamp(),
                            mesh=dict(vertices=report['vertices'], triangles=report['triangles'],
                                      sha256=report['sha256']))
            write_json(folder/'metadata.json', metadata)
            return result, volume
        except Exception as error:
            metadata.update(status='cancelled' if isinstance(error, PropagationCancelled) else 'failed',
                            error=f'{type(error).__name__}: {error}', completed_at=timestamp())
            write_json(folder/'metadata.json', metadata)
            raise

    def close(self):
        with self.lock:
            self.closed = True
            for timer in self.idle.values():
                timer.cancel()
            self.idle.clear()
            processes, self.processes = self.processes, {}
        for worker in processes.values():
            worker.close()
