"""Lazy, persistent Neuroglancer windows behind a small local browser toolbar."""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
import threading
from urllib.parse import urlsplit


def read_windows(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get('schema_version') != 1 or not manifest.get('windows'):
        raise ValueError('Window manifest requires schema_version=1 and a nonempty windows list')
    windows = []
    for item in manifest['windows']:
        entry = dict(item)
        if not isinstance(entry.get('name'), str) or not entry['name'].strip():
            raise ValueError('Each window needs a nonempty name')

        def local(value):
            source = Path(value)
            return str((path.parent/source).resolve() if not source.is_absolute() else source.resolve())

        kind = entry.setdefault('kind', 'roi')
        if kind == 'overview':
            if 'position_group' in entry and not isinstance(entry['position_group'], str):
                raise ValueError('An overview position group must be a string')
            if not entry.get('seg_path'):
                raise ValueError('An overview needs a seg_path precomputed directory')
            for key in ('raw_path', 'seg_path', 'test_windows_path', 'nuclei_starter', 'overview_tracing'):
                if entry.get(key):
                    entry[key] = local(entry[key])
        elif kind == 'roi':
            if type(entry.get('seed')) is not int or not 0 < entry['seed'] < 2**64:
                raise ValueError('Each ROI needs a positive uint64 seed')
            if not entry.get('local_dir'):
                raise ValueError('Each ROI needs a local_dir containing raw and seg')
            entry['local_dir'] = local(entry['local_dir'])
        else:
            raise ValueError('Window kind must be roi or overview')
        if entry.get('align_field'):
            entry['align_field'] = local(entry['align_field'])
        if entry.get('starter_session'):
            entry['starter_session'] = local(entry['starter_session'])
        for kind in ('image_layers', 'label_layers'):
            entry[kind] = {name: local(value) for name, value in entry.get(kind, {}).items()}
        windows.append(entry)
    initial = manifest.get('initial_index', 0)
    if not isinstance(initial, int) or not 0 <= initial < len(windows):
        raise ValueError('initial_index must identify a window in the manifest')
    return windows, initial


class WindowCollection:
    """Each window is built once and keeps its own controller and review state."""

    def __init__(self, windows, builder, initial=0, *, dataset_name=None, models=None):
        self.windows, self.builder, self.initial = windows, builder, initial
        self.dataset_name = dataset_name
        self.models = models
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='probe-em-window')
        self.lock = threading.RLock()
        self.futures = {}
        self.viewers = {}
        self.closed = False

    def _build(self, index):
        viewer = self.builder(index, self.windows[index])
        with self.lock:
            if self.closed:
                session = getattr(viewer, 'probe_em_interactive', None)
                if session is not None:
                    session.close()
                raise RuntimeError('Window browser closed while loading')
            self.viewers[index] = viewer
        return viewer

    def request(self, index, retry=False):
        with self.lock:
            if self.closed:
                raise RuntimeError('Window browser is closed')
            if not 0 <= index < len(self.windows):
                raise IndexError('Unknown test window')
            future = self.futures.get(index)
            if future is None or (retry and future.done() and future.exception() is not None):
                future = self.executor.submit(self._build, index)
                self.futures[index] = future
            if not future.done():
                return {'state': 'loading', 'index': index, 'name': self.windows[index]['name']}
            error = future.exception()
            if error is not None:
                return {'state': 'failed', 'index': index, 'error': f'{type(error).__name__}: {error}'}
            viewer = future.result()
            ready = {'state': 'ready', 'index': index, 'url': viewer.get_viewer_url()}
            item = self.windows[index]
            if item.get('kind') == 'overview' and item.get('position_group'):
                ready['position_group'] = item['position_group']
            example = getattr(viewer, 'probe_em_overview_example', None)
            if example is not None:
                # Send the prompt menu once when opening a view, outside the status poll.
                ready['overview_prompts'] = example.menu
                ready['window_prompts'] = example.window_prompts
            return ready

    def close(self):
        with self.lock:
            self.closed = True
            for viewer in self.viewers.values():
                session = getattr(viewer, 'probe_em_interactive', None)
                if session is not None:
                    session.close()
            self.viewers.clear()
        self.executor.shutdown(wait=False, cancel_futures=True)

    def status(self, index):
        with self.lock:
            if not 0 <= index < len(self.windows):
                raise IndexError('Unknown test window')
            viewer = self.viewers.get(index)
            feed = getattr(viewer, 'probe_em_toolbar_status', None)
            session = getattr(viewer, 'probe_em_interactive', None)
        review = {'enabled': session is not None}
        example = getattr(viewer, 'probe_em_overview_example', None)
        if example is not None:
            review['overview_example'] = example.status()
        if session is not None:
            with session.lock:
                pending = getattr(session, 'merge_pending', None)
                review['confirmation_stage'] = pending['stage'] if pending else None
                if hasattr(session, 'review_status'):
                    review.update(session.review_status())
                else:
                    review['busy'] = session.future is not None and not session.future.done()
                if getattr(session, 'object_label', None) is not None:
                    review['object_label'] = session.object_label
                if self.models is not None:
                    review['models'] = (self.models.video_labels if review.get('object_label') == 'nucleus'
                                        else self.models.labels)
                    review['model'] = session.model.preset or 'sam2'
                    review['runtime'] = session.model.runtime_label
                    if session.model.backend == 'saem2' and not review.get('box_tracking'):
                        review['image_only'] = True
        return {'index': index, 'messages': feed.snapshot() if feed is not None else [], 'review': review}

    def _sync_position(self, index, payload):
        """Transfer only the center between overviews of the same physical volume."""
        import numpy as np

        source = payload.get('source') if isinstance(payload, dict) else None
        with self.lock:
            if (self.closed or type(source) is not int or source == index
                    or source not in self.viewers or index not in self.viewers):
                raise ValueError('Both linked views must be loaded')
            start, end = self.windows[source], self.windows[index]
            if (start.get('kind') != 'overview' or end.get('kind') != 'overview'
                    or not start.get('position_group') or start['position_group'] != end.get('position_group')):
                raise ValueError('These views do not share a position')
            previous, viewer = self.viewers[source].state, self.viewers[index]

        # A just-completed pan may still be waiting for Neuroglancer's state upload.
        xyz = payload.get('position')
        if xyz is None and previous.position is not None:
            xyz = previous.position.tolist()
        limit = float(np.finfo(np.float32).max)
        if (not isinstance(xyz, list) or len(xyz) != 3
                or any(type(v) not in (int, float) or not -limit <= v <= limit for v in xyz)):
            raise ValueError('The position must contain three finite coordinates')

        def move(state):
            origin, target = previous.dimensions, state.dimensions
            if (origin.names != target.names or origin.units != target.units or len(origin.names) != 3
                    or any(not math.isfinite(s) or s <= 0 for d in (origin, target) for s in d.scales)):
                raise ValueError('Linked views need compatible physical dimensions')
            # Positions are absolute voxel coordinates, including the precomputed offset.
            center = np.asarray(xyz, dtype=float) * (origin.scales / target.scales)
            if not np.all(np.abs(center) <= limit):
                raise ValueError('The position exceeds the target coordinate range')
            state.position = center

        viewer.retry_txn(move)

    def review_action(self, index, operation, payload=None):
        if operation == 'sync-position':
            self._sync_position(index, payload)
            return {'index': index}
        actions = {'new-object': 'prompt-clear', 'accept': 'prompt-accept',
                   'confirm': 'prompt-merge-confirm', 'cancel': 'prompt-merge-cancel'}
        with self.lock:
            viewer = self.viewers.get(index)
            session = getattr(viewer, 'probe_em_interactive', None)
            if self.closed or session is None:
                raise ValueError('Load an interactive window before reviewing objects')
        if operation in actions:
            if getattr(session, 'object_label', None) == 'nucleus' and operation != 'new-object':
                raise ValueError('Use Confirm to save previews or Merge IDs to merge two saved nuclei')
            viewer.actions.invoke(actions[operation], {})
        elif operation.startswith('model-') and self.models is not None:
            key = operation.removeprefix('model-')
            if getattr(session, 'object_label', None) == 'nucleus' and key not in self.models.video_labels:
                raise ValueError('Nucleus tracing requires SAM2 or MicroSAM2')
            session.set_model(self.models.get(key))
        elif operation.startswith('nucleus-') and hasattr(session, 'queue_action'):
            session.queue_action(operation)
        elif operation.startswith('trace-') and hasattr(session, 'traces'):
            session.traces.action(operation, payload)
        elif operation == 'overview-example' and getattr(viewer, 'probe_em_overview_example', None):
            with session.lock:
                viewer.probe_em_overview_example.update(payload)
        elif operation == 'example-nuclei' and getattr(session, 'nuclei_example', None):
            session.nuclei_example.toggle()
        else:
            raise ValueError('Unknown review action')
        return self.status(index)


def serve_windows(collection, bind='127.0.0.1', port=0, volumes=None):
    token = secrets.token_urlsafe(18)
    prefix = '/'+token
    html = Path(__file__).with_name('window_browser.html').read_bytes()
    icon = (Path(__file__).resolve().parents[2]/'docs'/'saem.svg').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, status, value, mime='application/json'):
            payload = value if isinstance(value, bytes) else json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            path = urlsplit(self.path).path.rstrip('/')
            if path == prefix:
                self.respond(200, html, 'text/html; charset=utf-8')
            elif path in (prefix+'/saem.svg', '/saem.svg'):
                self.respond(200, icon, 'image/svg+xml')
            elif path == prefix+'/api/windows':
                self.respond(200, {'initial_index': collection.initial, 'dataset_name': collection.dataset_name, 'windows': [
                    {'index': i, 'name': item['name'], 'kind': item.get('kind', 'roi')}
                    for i, item in enumerate(collection.windows)]})
            elif path.startswith(prefix+'/data/') and volumes is not None:
                volumes.serve(self, path[len(prefix+'/data/'):])
            elif path.startswith(prefix+'/api/windows/') and path.endswith('/status'):
                try:
                    self.respond(200, collection.status(int(path.split('/')[-2])))
                except (ValueError, IndexError):
                    self.respond(404, {'error': 'Unknown test window'})
            elif path.startswith(prefix+'/api/windows/'):
                try:
                    self.respond(200, collection.request(int(path.rsplit('/', 1)[-1])))
                except (ValueError, IndexError):
                    self.respond(404, {'error': 'Unknown test window'})
                except RuntimeError as error:
                    self.respond(503, {'error': str(error)})
            else:
                self.respond(404, {'error': 'Not found'})

        def do_OPTIONS(self):
            if urlsplit(self.path).path.startswith(prefix+'/data/') and volumes is not None:
                self.send_response(204)
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Access-Control-Allow-Methods', 'GET, OPTIONS')
                self.send_header('Access-Control-Allow-Headers', 'range')
                self.end_headers()
            else:
                self.respond(404, {'error': 'Not found'})

        def do_POST(self):
            path = urlsplit(self.path).path.rstrip('/')
            if path.startswith(prefix+'/api/windows/') and '/review/' in path:
                if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                    self.respond(415, {'error': 'Review actions require application/json'})
                    return
                try:
                    parts = path.split('/')
                    if parts[-2] != 'review':
                        raise ValueError('Unknown review action')
                    size = int(self.headers.get('Content-Length', 0))
                    if not 0 <= size <= 4096:
                        raise ValueError('Invalid review request size')
                    payload = json.loads(self.rfile.read(size)) if size else None
                    self.respond(200, collection.review_action(int(parts[-3]), parts[-1], payload))
                except (ValueError, IndexError) as error:
                    self.respond(400, {'error': str(error)})
            elif path.startswith(prefix+'/api/windows/') and path.endswith('/retry'):
                try:
                    self.respond(200, collection.request(int(path.split('/')[-2]), retry=True))
                except (ValueError, IndexError):
                    self.respond(404, {'error': 'Unknown test window'})
                except RuntimeError as error:
                    self.respond(503, {'error': str(error)})
            else:
                self.respond(404, {'error': 'Not found'})

    server = ThreadingHTTPServer((bind, port), Handler)
    thread = threading.Thread(target=server.serve_forever, name='probe-em-browser', daemon=True)
    thread.start()
    return server, f'http://{bind}:{server.server_port}{prefix}/'
