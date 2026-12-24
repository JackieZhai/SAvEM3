"""Window loading is deduplicated and switching never replaces review state."""
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import urllib.request

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'probe-em'))
from probe_em.window_browser import WindowCollection, read_windows, serve_windows


def test_manifest_paths_are_relative_to_manifest_and_seed_ids_are_exact(tmp_path):
    path = tmp_path/'windows.json'
    path.write_text(json.dumps({'schema_version': 1, 'windows': [dict(
        name='Neuron A', seed=2**63+9, local_dir='cache', label_layers={'gt': 'truth'})]}))
    windows, initial = read_windows(path)
    assert initial == 0 and windows[0]['seed'] == 2**63+9
    assert windows[0]['local_dir'] == str(tmp_path/'cache')
    assert windows[0]['label_layers']['gt'] == str(tmp_path/'truth')


def test_switching_preserves_state_and_deduplicates_loading_requests():
    started, release = threading.Event(), threading.Event()
    calls = []

    def build(index, item):
        calls.append(index)
        if index == 0:
            started.set(); assert release.wait(5)
        return SimpleNamespace(points=[], get_viewer_url=lambda: f'http://localhost/window/{index}')

    collection = WindowCollection([{'name': 'a'}, {'name': 'b'}], build)
    try:
        assert collection.request(0)['state'] == 'loading'
        assert started.wait(5)
        collection.request(0); collection.request(1); collection.request(0)
        release.set()
        first = collection.futures[0].result(timeout=5)
        collection.futures[1].result(timeout=5)
        first.points.append([1, 2, 3])
        assert collection.request(0)['state'] == 'ready'
        assert collection.futures[0].result().points == [[1, 2, 3]]
        assert calls == [0, 1]
        with pytest.raises(IndexError):
            collection.request(-1)
    finally:
        release.set(); collection.close()


def test_linked_overviews_exchange_only_the_physical_center():
    ng = pytest.importorskip('neuroglancer')
    windows = [dict(kind='overview', position_group='lc', name='overview'),
               dict(kind='roi', name='process'),
               dict(kind='overview', position_group='lc', name='nuclei', review_mode='nuclei'),
               dict(kind='overview', position_group='other', name='other')]

    def build(index, item):
        viewer = ng.Viewer()
        with viewer.txn() as state:
            state.dimensions = ng.CoordinateSpace(names=['x', 'y', 'z'], units='nm',
                                                  scales=[32, 32, 30] if index == 2 else [8, 8, 30])
            state.position = [6446.5, 622.5, 212.5] if index == 0 else [99, 150, 7]
            state.cross_section_scale = 1 + index
            state.projection_scale = 100 + index
            state.layers['raw'] = ng.ImageLayer(source='precomputed://file:///raw')
            state.layers['raw'].visible = index != 2
        return viewer

    collection = WindowCollection(windows, build)
    try:
        for index in range(len(windows)):
            collection.request(index)
            collection.futures[index].result(timeout=5)
        assert collection.request(0)['position_group'] == collection.request(2)['position_group'] == 'lc'
        assert 'position_group' not in collection.request(1)
        overview, local, nuclei, other = (collection.viewers[i] for i in range(4))
        before = nuclei.state.to_json()
        collection.review_action(2, 'sync-position', {'source': 0})
        assert nuclei.state.to_json() == {**before, 'position': [1611.625, 155.625, 212.5]}

        # A browser can report a newer position than the last uploaded state.
        before = overview.state.to_json()
        collection.review_action(0, 'sync-position', {'source': 2, 'position': [750.375, 1366.125, 874.5]})
        assert overview.state.to_json() == {**before, 'position': [3001.5, 5464.5, 874.5]}
        for index in (1, 3):
            with pytest.raises(ValueError, match='share a position'):
                collection.review_action(index, 'sync-position', {'source': 0})
        for payload in (None, {'source': False}, {'source': 0}, {'source': 2, 'position': [1, 2]},
                        {'source': 2, 'position': [1, 2, float('nan')]},
                        {'source': 2, 'position': [1e38, 2, 3]}):
            with pytest.raises(ValueError):
                collection.review_action(0, 'sync-position', payload)
        assert list(local.state.position) == list(other.state.position) == [99, 150, 7]
    finally:
        collection.close()


def test_review_buttons_route_to_the_loaded_window_and_require_json():
    invoked = []
    session = SimpleNamespace(lock=threading.RLock(), future=None, merge_pending=None, close=lambda: None)
    viewer = SimpleNamespace(probe_em_interactive=session,
                             actions=SimpleNamespace(invoke=lambda name, payload: invoked.append(name)),
                             get_viewer_url=lambda: 'http://localhost/viewer')
    collection = WindowCollection([{'name': 'one'}], lambda *args: viewer)
    server, url = serve_windows(collection)
    try:
        collection.request(0); collection.futures[0].result(timeout=5)
        assert collection.status(0)['review'] == {'enabled': True, 'busy': False, 'confirmation_stage': None}
        for operation, expected in [('new-object', 'prompt-clear'), ('accept', 'prompt-accept'),
                                    ('confirm', 'prompt-merge-confirm'), ('cancel', 'prompt-merge-cancel')]:
            request = urllib.request.Request(url+'api/windows/0/review/'+operation, data=b'{}',
                                             headers={'Content-Type': 'application/json'}, method='POST')
            with urllib.request.urlopen(request) as response:
                assert json.load(response)['review']['enabled']
            assert invoked[-1] == expected
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(urllib.request.Request(url+'api/windows/0/review/confirm', data=b'{}', method='POST'))
        assert error.value.code == 415 and len(invoked) == 4
    finally:
        server.shutdown(); server.server_close(); collection.close()


def test_model_menu_applies_only_to_the_selected_interactive_window():
    pytest.importorskip('torch')
    from probe_em.model_catalog import DEFAULT_MODEL, WindowModels
    models = WindowModels(device='cpu')

    def build(index, _):
        viewer = SimpleNamespace(get_viewer_url=lambda: 'http://localhost/viewer')
        if index:
            session = SimpleNamespace(lock=threading.RLock(), future=None, merge_pending=None,
                                      model=models.get(DEFAULT_MODEL), close=lambda: None)
            session.set_model = lambda model: setattr(session, 'model', model)
            viewer.probe_em_interactive = session
        return viewer

    collection = WindowCollection([{'name': str(i)} for i in range(3)], build, models=models)
    try:
        for index in range(3):
            collection.request(index)
            collection.futures[index].result(timeout=5)
        assert 'models' not in collection.status(0)['review']
        assert collection.status(1)['review']['model'] == DEFAULT_MODEL
        updated = collection.review_action(1, 'model-microsam2-em-nuclei')['review']
        assert updated['model'] == 'microsam2-em-nuclei'
        assert collection.status(2)['review']['model'] == DEFAULT_MODEL
        with pytest.raises(ValueError, match='Unknown prediction model'):
            collection.review_action(1, 'model-unknown')
        assert collection.status(1)['review'] == updated
    finally:
        collection.close()


def test_failure_requires_explicit_retry_and_http_routes_are_scoped():
    calls = []

    def build(index, item):
        calls.append(index)
        if len(calls) == 1:
            raise ValueError('Missing local chunk')
        return SimpleNamespace(get_viewer_url=lambda: 'http://localhost/recovered')

    collection = WindowCollection([{'name': 'a'}], build)
    server, url = serve_windows(collection)
    try:
        collection.request(0)
        with pytest.raises(ValueError):
            collection.futures[0].result(timeout=5)
        assert collection.request(0)['state'] == 'failed' and len(calls) == 1
        response = urllib.request.urlopen(url+'api/windows')
        assert json.load(response)['windows'][0]['name'] == 'a'
        with urllib.request.urlopen(url+'saem.svg') as icon:
            assert icon.headers.get_content_type() == 'image/svg+xml'
            assert icon.read() == (Path(__file__).resolve().parents[1]/'docs'/'saem.svg').read_bytes()
        request = urllib.request.Request(url+'api/windows/0/retry', method='POST', data=b'')
        urllib.request.urlopen(request).close()
        collection.futures[0].result(timeout=5)
        assert collection.request(0)['url'].endswith('/recovered')
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(url+'api/windows/../anything')
    finally:
        server.shutdown(); server.server_close(); collection.close()


def test_closing_during_load_closes_the_eventual_session():
    started, release, closed = threading.Event(), threading.Event(), threading.Event()

    def build(index, item):
        started.set()
        assert release.wait(5)
        return SimpleNamespace(probe_em_interactive=SimpleNamespace(close=closed.set))

    collection = WindowCollection([{'name': 'a'}], build)
    try:
        collection.request(0)
        assert started.wait(5)
        collection.close()
        release.set()
        with pytest.raises(RuntimeError, match='closed while loading'):
            collection.futures[0].result(timeout=5)
        assert closed.is_set()
    finally:
        release.set()
        collection.close()
