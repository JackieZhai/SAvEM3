"""Center-outward tracking, bounded reads, labeled nucleus review and pairwise merges."""
import json
from pathlib import Path
import sys
import threading

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'probe-em'))
from probe_em.nuclei import NucleusOptions, center_component, trace_nucleus
from probe_em.nucleus_review import NucleusReview
from probe_em.propagation import PropagationCancelled


class Raw:
    offset = np.array([48, 72, 10])
    shape = np.array([96, 80, 45])
    resolution = np.array([32, 32, 30])

    def __init__(self):
        self.calls = []
        self.data = np.broadcast_to(np.arange(10, 55, dtype=np.uint8), self.shape).copy()

    def read(self, low, high):
        low, high = np.array(low), np.array(high)
        assert np.all(low >= self.offset) and np.all(high <= self.offset+self.shape)
        self.calls.append((low.copy(), high.copy()))
        return self.data[tuple(slice(a, b) for a, b in zip(low-self.offset, high-self.offset))].copy()


class Model:
    backend = 'sam2'
    metadata = {'backend': 'test-sam2'}

    def __init__(self):
        self.calls, self.closed = [], 0
        self.started, self.release = threading.Event(), None
        self.seed_extent = 3

    def predict_refined(self, image, points, labels):
        assert list(labels) == [1] and points.shape == (1, 2)
        x, y = np.floor(points[0]).astype(int)
        mask = np.zeros(image.shape[:2], bool)
        r = self.seed_extent
        mask[max(0, y-r):y+r+1, max(0, x-r):x+r+1] = True
        self.started.set()
        if self.release is not None:
            assert self.release.wait(15)
        return dict(mask=mask, score=.9)

    def propagate(self, folder, prompts, *, cancel, mask_inputs):
        assert prompts == {} and len(mask_inputs) == 1
        frames = sorted(Path(folder).glob('*.jpg'))
        sections = [int(np.asarray(Image.open(path))[0, 0, 0]) for path in frames]
        anchor, previous = next(iter(mask_inputs.items()))
        y, x = np.argwhere(previous).mean(axis=0).astype(int)
        self.calls.append(dict(sections=sections, anchor_z=sections[anchor]))
        try:
            for index in [anchor, *range(anchor+1, len(frames)), *range(anchor-1, -1, -1)]:
                mask = np.zeros(previous.shape, bool)
                if 17 <= sections[index] <= 27:
                    mask[y-3:y+4, x-3:x+4] = True
                    mask[1:3, 1:3] = True  # Unrelated component must not become another nucleus.
                yield index, mask
        finally:
            self.closed += 1


def test_center_outward_blocks_stop_at_both_ends_and_keep_native_32nm_geometry(tmp_path):
    raw, model = Raw(), Model()
    result = trace_nucleus(raw, model, [90, 114, 22], tmp_path,
        NucleusOptions(box_size=48, max_radius=20, block_slices=4), threading.Event(), lambda _: None)
    np.testing.assert_array_equal(result['offset'], [87, 111, 17])
    assert result['mask'].shape == (11, 7, 7) and result['mask'].all()
    assert {stop['reason'] for stop in result['metadata']['stops'].values()} == {'empty'}
    assert not result['metadata']['partial']
    assert any(call['anchor_z'] < 22 for call in model.calls)
    assert any(call['anchor_z'] > 22 for call in model.calls)
    assert max(high[2]-low[2] for low, high in raw.calls) <= 5
    assert max((high-low).prod() for low, high in raw.calls) <= 48*48*5
    assert model.closed == len(model.calls)
    assert not list(tmp_path.glob('video-*'))


def test_radius_limits_are_reported_and_empty_block_boundary_terminates(tmp_path):
    from probe_em.nucleus_session import _completion
    # z=28 is the first empty section: reaching it must not restart forever from z=27.
    result = trace_nucleus(Raw(), Model(), [90, 114, 22], tmp_path,
        NucleusOptions(box_size=48, max_radius=6, block_slices=3), threading.Event(), lambda _: None)
    assert result['metadata']['partial']
    assert all(stop['reason'] == 'radius_limit' for stop in result['metadata']['stops'].values())
    assert result['mask'].shape[0] == 11
    phase, detail = _completion(result)
    assert phase == 'partial'
    assert 'z=17 (section limit)' in detail and 'z=27 (section limit)' in detail


@pytest.mark.parametrize('point', [[49, 114, 22], [142, 114, 22], [90, 73, 22], [90, 150, 22]])
def test_center_at_dataset_edge_does_not_suggest_a_larger_crop(tmp_path, point):
    with pytest.raises(ValueError, match='dataset edge'):
        trace_nucleus(Raw(), Model(), point, tmp_path, NucleusOptions(box_size=48),
                      threading.Event(), lambda _: None)


def test_crop_edge_depends_on_which_side_the_mask_touches():
    from probe_em.nuclei import _boundary_reason
    raw = Raw()
    mask = np.zeros((48, 48), dtype=bool)
    low, high = raw.offset[:2], raw.offset[:2] + 48
    mask[10, -1] = True
    assert _boundary_reason(mask, low, high, raw) == 'xy_boundary'
    mask[10, 0] = True
    assert _boundary_reason(mask, low, high, raw) == 'volume_boundary'


def test_center_component_excludes_other_objects_and_rejects_missing_center():
    mask = np.zeros((20, 20), bool)
    mask[3:6, 3:6] = True
    mask[10:15, 10:15] = True
    selected = center_component(mask, point=[4, 4])
    assert selected.sum() == 9
    assert center_component(mask, previous=selected).sum() == 9
    assert not center_component(mask, point=[0, 0]).any()


@pytest.mark.parametrize('bad', ['center', 'crop', 'missing-data', 'cancel'])
def test_invalid_or_cancelled_nuclei_never_publish_a_result(tmp_path, bad):
    raw, model, cancel = Raw(), Model(), threading.Event()
    center = [90, 114, 22]
    if bad == 'center':
        center[0] = 0
    elif bad == 'crop':
        model.seed_extent = 30
    elif bad == 'missing-data':
        raw.read = lambda *args: (_ for _ in ()).throw(FileNotFoundError('missing raw chunk'))
    else:
        cancel.set()
    expected = {'center': ValueError, 'crop': ValueError, 'missing-data': FileNotFoundError, 'cancel': PropagationCancelled}[bad]
    with pytest.raises(expected):
        trace_nucleus(raw, model, center, tmp_path, NucleusOptions(box_size=48), cancel, lambda _: None)
    assert not model.calls


def make_session(raw, model, output, **kwargs):
    import neuroglancer
    from probe_em.nucleus_session import NucleusSession
    viewer = neuroglancer.Viewer()
    with viewer.txn() as state:
        state.dimensions = neuroglancer.CoordinateSpace(names=['x', 'y', 'z'], units='nm', scales=raw.resolution)
        state.position = [90, 114, 22.5]
        state.layers['raw'] = neuroglancer.ImageLayer(source=neuroglancer.LocalVolume(
            raw.data, dimensions=state.dimensions, voxel_offset=raw.offset))
    return NucleusSession(viewer, raw, model, output, 'fixture-32nm',
        options=NucleusOptions(box_size=48, max_radius=20, block_slices=4), **kwargs)


@pytest.fixture
def session(tmp_path):
    value = make_session(Raw(), Model(), tmp_path/'review', auto_run=False)
    yield value
    if value.model.release is not None:
        value.model.release.set()
    value.close()
    value.executor.shutdown(wait=True)


def action(session, name, **data):
    session.viewer.actions.invoke('prompt-'+name, data)


def finish(session):
    with session.lock:
        runs = list(session.runs.values())
    for run in runs:
        run.future.result(timeout=15)


def add_and_predict(session, point):
    action(session, 'positive', mousePosition=point)
    action(session, 'propagate')
    finish(session)
    assert session.items[max(session.items)].ready


def saved_labels(session):
    from cloudvolume import CloudVolume
    session.label_future.result(timeout=15)
    assert not session.label_error
    return CloudVolume((session.output/'nuclei_saved').as_uri(), fill_missing=True, progress=False)


def test_three_overlapping_masks_use_physical_distance_and_keep_original_predictions():
    from probe_em.nucleus_labels import NucleusLabels
    centers = {7: [6, 4, 4], 17: [4, 4, 6], 119: [1, 1, 1]}
    objects = {k: dict(center=Raw.offset + center, offset=Raw.offset, mask=np.ones((9, 9, 9), bool))
               for k, center in reversed(centers.items())}
    labels = NucleusLabels(objects, Raw.shape, Raw.offset)
    xyz = np.moveaxis(np.indices((9, 9, 9)), 0, -1)
    distances = [np.sum(((xyz-point)*Raw.resolution)**2, axis=-1) for point in centers.values()]
    expected = np.array(list(centers))[np.argmin(distances, axis=0)]
    assert labels[4:5, 4:5, 4:5].item() == 17  # Two Z steps are shorter than two X steps.
    np.testing.assert_array_equal(labels[:9, :9, :9], expected)
    assert all(obj['mask'].all() for obj in objects.values())
    with pytest.raises(ValueError, match='share a center'):
        NucleusLabels({**objects, 120: objects[7]}, Raw.shape, Raw.offset)


def test_confirm_all_combines_previews_with_distinct_labels_in_viewer_and_on_disk(session):
    from probe_em.meshes import mesh_geometry
    from neuroglancer.local_volume import InvalidObjectIdForMesh
    for point in ([90, 114, 22], [94, 114, 22]):
        add_and_predict(session, point)
    original = {k: item.result['mask'].copy() for k, item in session.items.items()}
    assert not any(job['shared_centers'] for job in session.review_status()['jobs'])
    action(session, 'positive', mousePosition=[110, 114, 22])
    with session.viewer.txn() as state:
        state.selected_layer.layer = 'nucleus_002_preview'
    action(session, 'clear', viewerState=session.viewer.state.to_json())
    state = session.viewer.state
    assert [l.name for l in state.layers] == ['raw', 'nucleus_centers', 'nuclei_saved']
    assert state.selected_layer.layer == 'nuclei_saved'
    assert [v.state for v in session.items.values()] == ['saved', 'saved', 'waiting']
    assert len(state.layers['nucleus_centers'].annotations) == 3
    layer = state.layers['nuclei_saved']
    assert len(layer.source) == 1 and set(layer.segments) == {1, 2}
    assert all(layer.segment_colors[str(k)] == session.items[k].color for k in (1, 2))
    volume = session.saved_volume
    assert volume.info()['dataType'] == 'uint32'
    np.testing.assert_array_equal(volume.voxel_offset, session.raw.offset)
    # x=92 is equidistant from both center voxels. Its label is the lower ID.
    expected = np.zeros(session.raw.shape, np.uint32)
    expected[39:45, 39:46, 7:18] = 1
    expected[45:50, 39:46, 7:18] = 2
    np.testing.assert_array_equal(volume.data[:, :, :], expected)
    encoded, _ = volume.get_encoded_subvolume('raw', np.zeros(3, int), np.ceil(session.raw.shape/2).astype(int), '2,2,2')
    np.testing.assert_array_equal(np.frombuffer(encoded, '<u4'), expected[::2, ::2, ::2].ravel(order='C'))
    disk = saved_labels(session)
    np.testing.assert_array_equal(np.asarray(disk[disk.bounds])[..., 0], expected)
    assert set(disk.info['nucleus_labels']) == {'1', '2'}
    for key in (1, 2):
        np.testing.assert_array_equal(session.items[key].result['mask'], original[key])
        bounds = np.array(mesh_geometry(volume.get_object_mesh(key))['local_bounds_nm'])
        assert bounds[0, 0] < (session.items[key].point[0]-session.raw.offset[0])*32 < bounds[1, 0]
    with pytest.raises(InvalidObjectIdForMesh):
        volume.get_object_mesh(3)
    restored = make_session(session.raw, Model(), session.output, auto_run=False)
    try:
        assert restored.items[3].state == 'waiting'
        np.testing.assert_array_equal(restored.saved_volume.data[:, :, :], expected)
        assert not restored.model.calls
    finally:
        restored.close()


def test_queue_flags_shared_centers_before_batch_confirmation_and_keeps_both_labels(session):
    for point in ([90, 114, 22], [91, 114, 22], [128, 114, 22]):
        add_and_predict(session, point)
    assert [job['shared_centers'] for job in session.review_status()['jobs']] == [[2], [1], []]
    session.queue_action('nucleus-confirm-2')
    assert [job['shared_centers'] for job in session.review_status()['jobs']] == [[2], [], []]
    action(session, 'clear')
    assert not any(job['shared_centers'] for job in session.review_status()['jobs'])
    disk = saved_labels(session)
    assert disk[90:91, 114:115, 22:23].item() == 1
    assert disk[91:92, 114:115, 22:23].item() == 2
    assert set(session.viewer.state.layers['nuclei_saved'].segments) == {1, 2, 3}


def test_queue_toggles_preview_and_saved_masks_without_changing_review_or_centers(session):
    for point in ([90, 114, 22], [91, 114, 22], [128, 114, 22]):
        add_and_predict(session, point)
    action(session, 'positive', mousePosition=[108, 114, 22])
    manifest = session.output/'nuclei.json'
    original = manifest.read_bytes()
    before = session.viewer.state.layers['nucleus_centers'].annotations.to_json()

    def visible():
        return [job['id'] for job in session.review_status()['jobs'] if job['visible']]

    session.queue_action('nucleus-hide-1')
    assert visible() == [2, 3] and not session.viewer.state.layers['nucleus_001_preview'].visible
    session.queue_action('nucleus-show-1')
    assert visible() == [1, 2, 3]
    with pytest.raises(ValueError, match='No mask'):
        session.queue_action('nucleus-show-4')
    session.queue_action('nucleus-hide-flagged')
    assert visible() == [3]
    session.queue_action('nucleus-show-flagged')
    assert visible() == [1, 2, 3]
    assert manifest.read_bytes() == original
    assert session.viewer.state.layers['nucleus_centers'].annotations.to_json() == before
    session.queue_action('nucleus-hide-2')
    session.queue_action('nucleus-confirm-all')
    assert set(saved_labels(session).info['nucleus_labels']) == {'1', '2', '3'}
    assert visible() == [1, 3] and not session.volumes
    assert session.review_status()['confirm_count'] == 0
    committed = manifest.read_bytes()
    session.queue_action('nucleus-show-2')
    session.queue_action('nucleus-hide-3')
    assert visible() == [1, 2]
    assert set(session.viewer.state.layers['nuclei_saved'].segments) == {1, 2}
    assert manifest.read_bytes() == committed
    assert len(session.viewer.state.layers['nucleus_centers'].annotations) == 4
    assert session.items[4].state == 'waiting'


def test_confirm_preserves_a_preview_hidden_in_the_segments_tab(session):
    add_and_predict(session, [90, 114, 22])
    with session.viewer.txn() as state:
        state.layers['nucleus_001_preview'].starred_segments[1] = False
    assert not session.review_status()['jobs'][0]['visible']
    session.queue_action('nucleus-confirm-all')
    saved_labels(session)
    assert session.viewer.state.layers['nuclei_saved'].starred_segments[1] is False
    session.queue_action('nucleus-show-1')
    assert session.review_status()['jobs'][0]['visible']


def test_confirm_all_appends_partial_previews_preserving_colors_visibility_and_id_gaps(session):
    add_and_predict(session, [90, 114, 22])
    session.queue_action('nucleus-confirm-1')
    first = saved_labels(session)
    before = session.saved_volume
    packet = (session.output/'nuclei_saved/mesh/1').read_bytes()
    original_url = session.saved_source
    assert first.mesh.get_manifest(1).num_lods >= 2
    assert 1 not in session.volumes
    with session.viewer.txn() as state:
        layer = state.layers['nuclei_saved']
        layer.selected_alpha = .23
        layer.starred_segments[1] = False
    session.review_objects.save(next_id=513)
    session.workers.options = NucleusOptions(box_size=48, max_radius=3, block_slices=2)
    add_and_predict(session, [130, 114, 22])
    assert session.items[513].state == 'partial'
    session.queue_action('nucleus-hide-flagged')
    assert not session.viewer.state.layers['nucleus_513_preview'].visible
    session.queue_action('nucleus-show-flagged')
    assert session.viewer.state.layers['nucleus_513_preview'].visible
    session.queue_action('nucleus-confirm-all')
    layer = session.viewer.state.layers['nuclei_saved']
    assert set(layer.segments) == {513} and layer.starred_segments[1] is False
    assert layer.selected_alpha == pytest.approx(.23)
    assert layer.segment_colors['513'] == session.items[513].color
    assert json.loads((session.items[513].result['folder']/'accepted.json').read_text())['partial']
    assert not before.data[82:83, 42:43, 12:13].any()
    disk = saved_labels(session)
    assert np.asarray(disk[90:91, 114:115, 22:23]).item() == 1
    assert np.asarray(disk[130:131, 114:115, 22:23]).item() == 513
    assert session.saved_volume.data[82:83, 42:43, 12:13].item() == 513
    assert not session.volumes and session.saved_source != original_url
    assert (session.output/'nuclei_saved/mesh/1').read_bytes() == packet
    assert len(disk.mesh.get(513, lod=0)[513].faces) > 0
    assert session.review_status()['confirm_count'] == 0


def test_batch_confirmation_failure_leaves_the_entire_batch_retryable(session, monkeypatch):
    from probe_em import nucleus_review
    for point in ([90, 114, 22], [104, 114, 22]):
        add_and_predict(session, point)
    before = session.review_objects.path.read_bytes()
    write = nucleus_review.write_json

    def fail_manifest(path, data):
        if path == session.review_objects.path:
            raise OSError('Disk full')
        write(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(nucleus_review, 'write_json', fail_manifest)
        action(session, 'clear')
    assert session.review_objects.path.read_bytes() == before
    assert session.saved_volume is None and session.review_status()['confirm_count'] == 2
    assert not list(session.output.glob('nucleus_*/accepted.json'))
    action(session, 'clear')
    assert set(session.review_objects.objects) == {1, 2}
    saved_labels(session)


def test_label_write_failures_preserve_saved_objects_and_can_be_retried(session, monkeypatch):
    from probe_em import nucleus_session
    add_and_predict(session, [90, 114, 22])

    def fail_write(*args):
        raise OSError('Write interrupted')

    with monkeypatch.context() as patch:
        patch.setattr(nucleus_session, 'write_label_volume', fail_write)
        action(session, 'clear')
        session.label_future.result(timeout=10)
        assert 'Write interrupted' in session.review_status()['label_error']
    assert session.items[1].state == 'saved' and session.saved_volume is not None
    action(session, 'clear')
    assert np.asarray(saved_labels(session)[90:91, 114:115, 22:23]).item() == 1


def test_interrupted_append_keeps_previous_labels_until_retry_across_chunk_boundary(session, monkeypatch):
    from cloudvolume import chunks
    for point in ([110, 114, 22], [114, 114, 22]):
        add_and_predict(session, point)
    session.queue_action('nucleus-confirm-2')
    first = saved_labels(session)
    before = np.asarray(first[first.bounds]).copy()
    previous_mesh = (session.output/'nuclei_saved/mesh/2').read_bytes()
    encode = chunks.encode
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError('Interrupted compression')
        return encode(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(chunks, 'encode', interrupt)
        action(session, 'clear')
        session.label_future.result(timeout=10)
        assert 'Interrupted compression' in session.review_status()['label_error']
        assert json.loads((session.output/'nuclei_saved/info').read_text())['nucleus_labels'].keys() == {'2'}
        np.testing.assert_array_equal(np.asarray(first[first.bounds]), before)
        assert (session.output/'nuclei_saved/mesh/2').read_bytes() == previous_mesh
    action(session, 'clear')
    disk = saved_labels(session)
    np.testing.assert_array_equal(np.asarray(disk[disk.bounds])[..., 0], session.saved_volume.data[:, :, :])
    assert disk[112:113, 114:115, 22:23].item() == 1  # The lower ID was confirmed last.
    assert disk[113:114, 114:115, 22:23].item() == 2
    assert (session.output/'nuclei_saved/mesh/2').read_bytes() != previous_mesh
    assert disk.mesh.get(2)[2].vertices[:, 0].min() == pytest.approx(113*32)


def test_reopening_rebuilds_missing_labels_from_accepted_masks(session):
    add_and_predict(session, [90, 114, 22])
    action(session, 'clear')
    disk = saved_labels(session)
    folder = session.output/'nuclei_saved'/disk.info['scales'][0]['key']
    next(folder.iterdir()).unlink()
    restored = make_session(session.raw, Model(), session.output, auto_run=False)
    try:
        rebuilt = saved_labels(restored)
        assert rebuilt[90:91, 114:115, 22:23].item() == 1
        assert not restored.model.calls
    finally:
        restored.close()


def test_confirm_while_previous_labels_are_writing_publishes_the_latest_set(session, monkeypatch):
    from probe_em import nucleus_session
    started, release = threading.Event(), threading.Event()
    write = nucleus_session.write_label_volume

    def hold_first(labels, folder):
        if len(labels.ids) == 1:
            started.set()
            assert release.wait(10)
        write(labels, folder)

    monkeypatch.setattr(nucleus_session, 'write_label_volume', hold_first)
    try:
        for x in [80, 90, 100]:
            add_and_predict(session, [x, 114, 22])
            action(session, 'clear')
            assert started.wait(5)
        assert session.review_status()['saving_labels']
        assert set(session.viewer.state.layers['nuclei_saved'].segments) == {1, 2, 3}
    finally:
        release.set()
    assert set(saved_labels(session).info['nucleus_labels']) == {'1', '2', '3'}


def test_two_nuclei_share_one_center_layer_and_reload_with_distinct_colors(session, tmp_path):
    from probe_em.nucleus_session import CENTERS
    add_and_predict(session, [90, 114, 22])
    first = session.items[1].result['mask'].copy()
    action(session, 'clear')
    add_and_predict(session, [104, 114, 22])
    action(session, 'clear')
    state = session.viewer.state
    assert [layer.name for layer in state.layers if layer.type == 'annotation'] == [CENTERS]
    assert len(state.layers[CENTERS].annotations) == 2
    assert [layer.name for layer in state.layers if layer.type == 'segmentation'] == ['nuclei_saved']
    saved = state.layers['nuclei_saved']
    assert set(saved.segments) == {1, 2}
    assert saved.segment_colors['1'] != saved.segment_colors['2']
    assert session.review_objects.next_id == 3 and all(item.state == 'saved' for item in session.items.values())
    centers = json.loads((session.output/'nucleus_centers.json').read_text())
    assert len(centers['annotations']) == 2
    restored = make_session(session.raw, Model(), session.output)
    try:
        assert restored.review_objects.next_id == 3
        np.testing.assert_array_equal(restored.review_objects.objects[1]['mask'], first)
        assert len(restored.viewer.state.layers[CENTERS].annotations) == 2
        assert set(restored.viewer.state.layers['nuclei_saved'].segments) == {1, 2}
        assert not restored.model.calls
    finally:
        restored.close()
    action(session, 'negative', mousePosition=[95, 114, 22])
    assert 'negative_points' not in session.viewer.state.layers
    assert 'positive center points only' in session.viewer.config_state.state.status_messages['probe-em-interactive']


def test_legacy_nuclei_reopen_as_saved_labels_without_a_binary_export(session):
    for x in [90, 94]:
        add_and_predict(session, [x, 114, 22])
    action(session, 'clear')
    saved_labels(session)
    path = session.review_objects.path
    data = json.loads(path.read_text())
    data.update(schema_version=2, final={'path': 'missing_export', 'parents': [1, 2]})
    path.write_text(json.dumps(data))
    restored = make_session(session.raw, Model(), session.output, auto_run=False)
    try:
        assert not restored.model.calls
        layers = restored.viewer.state.layers
        assert 'nuclei_final' not in layers and layers['nuclei_saved'].visible
        assert set(layers['nuclei_saved'].segments) == {1, 2}
        bindings = restored.viewer.config_state.state.input_event_bindings
        assert all('keyy' not in scope for scope in (bindings.viewer, bindings.slice_view))
        restored.queue_action('nucleus-merge-1-2')
        assert 'final' not in json.loads(path.read_text())
        assert set(saved_labels(restored).info['nucleus_labels']) == {'1'}
    finally:
        restored.close()


def test_merge_changes_only_the_assigned_voxels_and_preserves_every_center(session):
    from neuroglancer.local_volume import InvalidObjectIdForMesh
    for x in [90, 94, 96]:
        add_and_predict(session, [x, 114, 22])
    action(session, 'clear')
    original = saved_labels(session)
    previous = np.asarray(original[original.bounds])[..., 0]
    original_masks = {item.result['folder']/'prediction.npz' for item in session.items.values()}
    predictions = {path: path.read_bytes() for path in original_masks}
    mesh = session.output/'nuclei_saved/mesh'
    third_mesh = (mesh/'3').read_bytes()
    add_and_predict(session, [128, 114, 22])
    pending = session.items[4]
    ids = {key: obj.center_id for key, obj in session.items.items()}
    with session.viewer.txn() as state:
        layer = state.layers['nuclei_saved']
        layer.starred_segments[2] = layer.starred_segments[3] = False
        layer.segment_colors['2'] = '#114477'
        layer.selected_alpha = .25
    session.queue_action('nucleus-merge-2-1')
    assert list(session.items) == [2, 3, 4]
    assert session.items[4] is pending and 'nucleus_004_preview' in session.viewer.state.layers
    assert session.review_status()['confirm_count'] == 1
    job = session.review_status()['jobs'][0]
    assert job['merged_ids'] == [1] and job['center_ids'] == [ids[2], ids[1]]
    layer = session.viewer.state.layers['nuclei_saved']
    assert layer.selected_alpha == .25 and layer.segment_colors['2'] == '#114477'
    assert '1' not in layer.segment_colors and 1 not in layer.starred_segments
    assert set(layer.segments) == {2} and layer.starred_segments[3] is False
    expected = np.where(previous == 1, 2, previous)
    np.testing.assert_array_equal(session.saved_volume.data[:, :, :], expected)
    with pytest.raises(InvalidObjectIdForMesh):
        session.saved_volume.get_object_mesh(1)
    assert session.saved_volume.get_object_mesh(2)
    disk = saved_labels(session)
    np.testing.assert_array_equal(np.asarray(disk[disk.bounds])[..., 0], expected)
    assert set(disk.info['nucleus_labels']) == set(disk.info['nucleus_meshes']) == {'2', '3'}
    assert disk.info['nucleus_labels']['2']['merged']['1']['center_id'] == ids[1]
    assert not (mesh/'1').exists() and not (mesh/'1.index').exists()
    assert (mesh/'3').read_bytes() == third_mesh
    assert len(disk.mesh.get(2, lod=0)[2].faces)
    assert all(path.read_bytes() == value for path, value in predictions.items())
    assert len(disk.scales) == 4
    for mip in range(4):
        disk.mip = mip
        assert 1 not in np.asarray(disk[disk.bounds])
    restored = make_session(session.raw, Model(), session.output, auto_run=False)
    try:
        assert list(restored.items) == [2, 3, 4] and not restored.model.calls
        np.testing.assert_array_equal(restored.saved_volume.data[:, :, :], expected)
        annotations = restored.viewer.state.layers['nucleus_centers'].annotations
        assert {a.id for a in annotations} == set(ids.values())
        assert next(a for a in annotations if a.id == ids[1]).description == 'Nucleus 002 (saved)'
        action(restored, 'positive', mousePosition=[90, 114, 22])
        assert restored.review_objects.next_id == 5
        action(restored, 'clear')
        assert set(saved_labels(restored).info['nucleus_labels']) == {'2', '3', '4'}
    finally:
        restored.close()


def test_merge_groups_can_be_merged_again_and_retired_ids_stay_reserved(session):
    for x in [70, 90, 110, 125]:
        add_and_predict(session, [x, 114, 22])
    action(session, 'clear')
    session.queue_action('nucleus-merge-1-4')
    session.queue_action('nucleus-merge-2-3')
    for key in [1, 2]:
        session.queue_action(f'nucleus-hide-{key}')
    session.queue_action('nucleus-merge-1-2')
    assert not session.viewer.state.layers['nuclei_saved'].segments
    assert not session.review_status()['can_merge']
    disk = saved_labels(session)
    assert set(disk.info['nucleus_meshes']) == {'1'}
    assert set(disk.info['nucleus_labels']['1']['merged']) == {'2', '3', '4'}
    assert np.unique(np.asarray(disk[disk.bounds])).tolist() == [0, 1]
    restored = NucleusReview(session.output, session.raw, 'fixture-32nm')
    assert list(restored.items) == [1]
    assert sorted(item.object_id for owner, item in restored.centers() if owner == 1) == [1, 2, 3, 4]
    assert restored.next_id == 5
    with pytest.raises(ValueError, match='current saved'):
        session.queue_action('nucleus-merge-1-4')
    doc = json.loads(restored.path.read_text())
    doc['next_object_id'] = 4
    restored.path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='next nucleus ID'):
        NucleusReview(session.output, session.raw, 'fixture-32nm')


def test_merge_rejects_non_saved_ids_and_failed_writes_can_be_retried(session, monkeypatch):
    from probe_em import nucleus_review, nucleus_session
    for x in [90, 94, 110]:
        add_and_predict(session, [x, 114, 22])
    session.queue_action('nucleus-confirm-1')
    session.queue_action('nucleus-confirm-2')
    original = saved_labels(session)
    before = session.review_objects.path.read_bytes()
    for pair in ('1-1', '1-3', '1-99', '1-2-3', '0-1', '1--2'):
        with pytest.raises(ValueError):
            session.queue_action('nucleus-merge-'+pair)

    def fail_write(*_):
        raise OSError('Disk full')

    with monkeypatch.context() as patch:
        patch.setattr(nucleus_review, 'write_json', fail_write)
        with pytest.raises(OSError, match='Disk full'):
            session.queue_action('nucleus-merge-1-2')
    assert session.review_objects.path.read_bytes() == before
    assert session.saved_volume.labels.ids == (1, 2)
    assert list(session.review_objects.objects) == [1, 2]
    with monkeypatch.context() as patch:
        patch.setattr(nucleus_session, 'write_label_volume', fail_write)
        session.queue_action('nucleus-merge-1-2')
        session.label_future.result(timeout=10)
        assert 'Disk full' in session.label_error and session.saved_source is None
        assert session.saved_volume.labels.ids == (1,)
        assert original[94:95, 114:115, 22:23].item() == 2
    session.queue_action('nucleus-remove-3')
    action(session, 'clear')
    assert saved_labels(session)[94:95, 114:115, 22:23].item() == 1


def test_unpredicted_center_survives_acceptance_and_restart(session):
    from probe_em.nucleus_session import CENTERS
    action(session, 'positive', mousePosition=[90, 114, 22])
    action(session, 'clear')
    assert not session.review_objects.objects
    assert session.items[1].state == 'waiting'
    restored = make_session(session.raw, Model(), session.output)
    try:
        assert len(restored.viewer.state.layers[CENTERS].annotations) == 1
        action(restored, 'undo')
        assert not restored.viewer.state.layers[CENTERS].annotations
    finally:
        restored.close()


def test_editing_center_during_prediction_discards_stale_result(session):
    from probe_em.nucleus_session import CENTERS
    session.model.release = threading.Event()
    action(session, 'positive', mousePosition=[90, 114, 22])
    action(session, 'propagate')
    assert session.model.started.wait(5)
    with session.viewer.txn() as state:
        state.layers[CENTERS].annotations[0].point = [92, 114, 22]
    session.model.release.set()
    finish(session)
    assert session.items[1].result is None and not session.review_objects.objects
    assert session.items[1].point == (92, 114, 22)
    assert not list(session.output.glob('nucleus_*/accepted.json'))


def test_default_propagation_shows_a_closed_mesh_for_a_solid_tight_crop(tmp_path):
    value = make_session(Raw(), Model(), tmp_path/'auto')
    try:
        action(value, 'positive', mousePosition=[90, 114, 22])
        finish(value)
        assert value.items[1].ready and not value.review_objects.objects
        assert value.viewer.state.layers['nucleus_001_preview'].visible
        mesh = value.volumes[1].mesh_report()
        assert mesh['objects']['1']['triangles'] > 0
        assert mesh['native_voxel_offset_xyz'] == [86, 110, 16]
        assert value.items[1].result['mask'].shape == (11, 7, 7)
        assert not list(value.output.glob('nucleus_*/accepted.json'))
    finally:
        value.close()


def test_corrupt_saved_mask_is_rejected_without_overwriting_review(session):
    add_and_predict(session, [90, 114, 22])
    action(session, 'clear')
    manifest = (session.output/'nuclei.json').read_bytes()
    path = session.review_objects.objects[1]['folder']/'prediction.npz'
    with np.load(path, allow_pickle=False) as value:
        arrays = {key: value[key].copy() for key in value.files}
    arrays['mask_zyx'][0, 0, 0] = False
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match='checksum'):
        NucleusReview(session.output, session.raw, 'fixture-32nm')
    assert (session.output/'nuclei.json').read_bytes() == manifest


class ControlledModel(Model):
    """Release individual seed sections to test scheduling without wall-clock assumptions."""

    def __init__(self):
        super().__init__()
        self.started_on = {z: threading.Event() for z in range(17, 28)}
        self.release_on = {z: threading.Event() for z in self.started_on}
        self.fail_on = set()

    def predict_refined(self, image, points, labels):
        z = int(image[0, 0, 0])
        self.started_on[z].set()
        assert self.release_on[z].wait(15)
        if z in self.fail_on:
            raise RuntimeError('Test prediction failed')
        return super().predict_refined(image, points, labels)

    def release_all(self):
        for event in self.release_on.values():
            event.set()


@pytest.fixture
def concurrent_session(tmp_path):
    model = ControlledModel()
    value = make_session(Raw(), model, tmp_path/'parallel')
    try:
        yield value
    finally:
        model.release_all()
        value.close()
        value.executor.shutdown(wait=True)


def click(value, point, **state):
    value.viewer.actions.invoke('nucleus-click', dict(mousePosition=point, **state))


def test_model_switch_retires_workers_and_preserves_completed_masks(concurrent_session):
    session = concurrent_session
    original = session.workers
    click(session, [90, 114, 22])
    assert session.model.started_on[22].wait(10)
    replacement = Model()
    replacement.label = 'New predictor'
    with pytest.raises(ValueError, match='queue'):
        session.set_model(replacement)
    session.model.release_all()
    finish(session)
    previous = session.items[1]
    assert previous.ready
    session.set_model(replacement)
    assert original.closed and session.workers.model is replacement
    assert session.workers.max_workers == original.max_workers
    assert session.items[1] is previous
    click(session, [95, 119, 21])
    finish(session)
    assert replacement.calls and session.items[2].ready
    assert session.items[1] is previous


def test_rapid_clicks_run_in_parallel_and_out_of_order_results_keep_their_ids(concurrent_session):
    from probe_em.nucleus_session import CENTERS
    value = concurrent_session
    original = value.viewer.state.to_json()
    # All three events were sent before the first annotation reached the browser.
    for point in ([75, 110, 21.5], [90, 116, 22.5], [104, 120, 23.5]):
        click(value, point, viewerState=original)
    assert value.model.started_on[21].wait(5) and value.model.started_on[22].wait(5)
    assert not value.model.started_on[23].is_set()
    assert [j['state'] for j in value.review_status()['jobs']] == ['running', 'running', 'queued']
    assert [c.point[2] for c in value.viewer.state.layers[CENTERS].annotations] == [21, 22, 23]
    with value.lock:
        second = value.runs[2].future
    value.model.release_on[22].set()
    second.result(timeout=10)
    assert value.model.started_on[23].wait(5)
    assert value.review_status()['confirm_count'] == 1 and value.review_status()['busy']
    preview = value.viewer.state.layers['nucleus_002_preview']
    assert preview.visible and preview.segment_colors['1'] == '#42c5f5'
    assert value.volumes[2].mesh_report()['objects']['1']['triangles'] > 0
    action(value, 'clear')
    assert list(value.review_objects.objects) == [2]
    assert 'nuclei_saved' in value.viewer.state.layers and 'nucleus_002_preview' not in value.viewer.state.layers
    assert set(value.viewer.state.layers['nuclei_saved'].segments) == {2}
    assert value.review_status()['busy']
    assert not value.review_status()['can_merge']
    value.model.release_all()
    finish(value)
    assert list(value.items) == [1, 2, 3]
    assert [item.state for item in value.items.values()] == ['ready', 'saved', 'ready']
    assert value.review_status()['confirm_count'] == 2
    action(value, 'clear')
    assert [item.state for item in value.items.values()] == ['saved']*3
    assert set(value.viewer.state.layers['nuclei_saved'].segments) == {1, 2, 3}
    assert not any(layer.name.endswith('_preview') for layer in value.viewer.state.layers)
    assert len({item.color for item in value.items.values()}) == 3
    assert len({r.result['folder'] for r in value.items.values()}) == 3
    assert len(value.viewer.state.layers[CENTERS].annotations) == 3
    assert value.review_status()['can_merge']
    assert not list(value.output.glob('nucleus_*/video-*'))


def test_stop_remove_and_retry_cannot_publish_stale_jobs(concurrent_session):
    value = concurrent_session
    original = value.viewer.state.to_json()
    for z in [19, 20, 21, 22]:
        click(value, [80+z, 110, z], viewerState=original)
    assert value.model.started_on[19].wait(5) and value.model.started_on[20].wait(5)
    with value.lock:
        first = value.runs[1].future
    value.queue_action('nucleus-stop-1')
    value.queue_action('nucleus-remove-3')
    action(value, 'undo')
    assert list(value.items) == [1, 2] and value.items[1].state == 'stopped'
    value.queue_action('nucleus-retry-1')
    value.model.release_all()
    first.result(timeout=10)
    finish(value)
    assert all(item.ready for item in value.items.values())
    assert not any(value.model.started_on[z].is_set() for z in [21, 22])
    assert value.review_objects.next_id == 5
    assert set(value.volumes) == {1, 2}
    action(value, 'clear')
    assert set(value.review_objects.objects) == {1, 2}
    assert all(item.state == 'saved' for item in value.items.values())
    with pytest.raises(ValueError, match='Confirmed'):
        value.queue_action('nucleus-remove-1')


def test_failed_center_visibility_retains_points_and_resets_on_retry(concurrent_session):
    value = concurrent_session
    value.model.fail_on.add(21)
    value.model.release_all()
    click(value, [90, 114, 21])
    click(value, [128, 114, 22])
    finish(value)
    assert [item.state for item in value.items.values()] == ['failed', 'ready']
    manifest = value.output/'nuclei.json'
    before = manifest.read_bytes()

    def markers():
        return [(p.id, p.props[0]) for p in value.viewer.state.layers['nucleus_centers'].annotations]

    first, second = (item.center_id for item in value.items.values())
    assert markers() == [(first, 0), (second, 0)]
    value.queue_action('nucleus-hide-flagged')
    assert markers() == [(first, 1), (second, 0)]
    assert [job['visible'] for job in value.review_status()['jobs']] == [False, True]
    value.queue_action('nucleus-show-1')
    assert [job['visible'] for job in value.review_status()['jobs']] == [True, True]
    value.queue_action('nucleus-hide-1')
    assert manifest.read_bytes() == before
    value.queue_action('nucleus-confirm-2')
    assert markers() == [(first, 1), (second, 0)]
    value.model.fail_on.clear()
    value.queue_action('nucleus-retry-1')
    finish(value)
    assert value.items[1].ready and markers() == [(first, 0), (second, 0)]


def test_failed_job_does_not_block_others_and_ready_previews_survive_restart(concurrent_session):
    value = concurrent_session
    value.model.fail_on.add(21)
    value.model.release_all()
    for z in [21, 22, 23]:
        click(value, [90, 114, z])
    finish(value)
    assert [item.state for item in value.items.values()] == ['failed', 'ready', 'ready']
    assert 'Test prediction failed' in value.items[1].detail
    assert not value.review_status()['can_merge']
    value.queue_action('nucleus-confirm-3')
    value.close()
    restored = make_session(value.raw, Model(), value.output)
    try:
        assert [item.state for item in restored.items.values()] == ['failed', 'ready', 'saved']
        assert 'nucleus_002_preview' in restored.viewer.state.layers
        assert set(restored.viewer.state.layers['nuclei_saved'].segments) == {3}
        assert not restored.model.calls
        action(restored, 'propagate')
        finish(restored)
        assert restored.items[1].ready and restored.items[2].ready
        assert restored.items[2].result['folder'] == value.items[2].result['folder']
        assert not restored.review_status()['can_merge']
        restored.queue_action('nucleus-confirm-2')
        assert restored.review_status()['can_merge']
    finally:
        restored.close()


def test_manual_batch_placement_duplicate_clicks_and_saved_center_protection(session):
    session.queue_action('nucleus-clicks')
    click(session, [90, 110, 21])
    assert not session.items
    action(session, 'positive', mousePosition=[90, 110, 21])
    session.queue_action('nucleus-clicks')
    click(session, [90.4, 110.6, 21.5])
    click(session, [109, 112, 22])
    assert len(session.items) == 2 and not session.runs and not session.model.calls
    action(session, 'propagate')
    finish(session)
    session.queue_action('nucleus-confirm-2')
    session.queue_action('nucleus-focus-2')
    np.testing.assert_allclose(session.viewer.state.position, [109, 112, 22.5])
    with session.viewer.txn() as state:
        state.layers['nucleus_centers'].annotations[0].point = [91, 110, 21]
    session.queue_action('nucleus-focus-2')
    assert session.items[1].state == 'waiting' and session.items[1].result is None
    assert 'nucleus_001_preview' not in session.viewer.state.layers
    assert list(session.review_objects.objects) == [2]


def test_restart_resumes_the_queue_but_stopped_centers_wait_for_v(concurrent_session):
    value = concurrent_session
    for z in [19, 20, 21]:
        click(value, [80, 110, z])
    assert value.model.started_on[19].wait(5)
    value.queue_action('nucleus-stop-2')
    value.close()
    value.model.release_all()
    value.executor.shutdown(wait=True)
    restored = make_session(value.raw, Model(), value.output)
    try:
        finish(restored)
        assert [item.state for item in restored.items.values()] == ['ready', 'stopped', 'ready']
        action(restored, 'propagate')
        finish(restored)
        assert all(item.ready for item in restored.items.values())
    finally:
        restored.close()


def test_version_one_reviews_keep_confirmed_objects_and_the_active_center(session):
    add_and_predict(session, [90, 114, 22])
    action(session, 'clear')
    review = session.review_objects
    data = json.loads(review.path.read_text())
    data['schema_version'] = 1
    del data['pending']
    data['active'] = {'id': 'existing-center', 'point': [97, 114, 22]}
    review.path.write_text(json.dumps(data))
    restored = make_session(session.raw, Model(), session.output)
    try:
        assert restored.items[1].state == 'saved'
        assert restored.items[2].center == data['active']
        assert restored.items[2].state == 'waiting' and not restored.runs
        action(restored, 'propagate')
        finish(restored)
        assert restored.items[2].ready
        assert json.loads(review.path.read_text())['schema_version'] == 3
    finally:
        restored.close()


def _interrupted_predictor(connection, cancel, raw_options, model_options, workers):
    """Simulate a child exiting mid-block and a successful replacement process."""
    from probe_em.nucleus_workers import _trace
    with connection:
        point, work, options = connection.recv()
        if model_options['interrupt']:
            (work/'video-incomplete').mkdir()
            (work/'video-incomplete'/'frame.jpg').write_bytes(b'incomplete')
            (work/'prediction.npz').write_bytes(b'incomplete')
            return
        result = _trace(Raw(), Model(), point, work, options, cancel,
                        lambda detail: connection.send(('progress', detail)))
        connection.send(('complete', result))
        assert connection.recv() is None


def test_spawned_worker_exit_is_recoverable_without_leaving_frames(tmp_path, monkeypatch):
    from probe_em import nucleus_workers
    monkeypatch.setattr(nucleus_workers, '_serve', _interrupted_predictor)
    raw, model = Raw(), Model()
    raw.url, raw.info = 'fixture', {}
    model.worker_options = lambda count: dict(interrupt=True)
    value = make_session(raw, model, tmp_path/'review', workers=1)
    try:
        click(value, [90, 114, 22])
        finish(value)
        assert value.items[1].state == 'failed' and 'worker exited' in value.items[1].detail
        assert not list(value.output.rglob('video-*')) and not list(value.output.rglob('prediction.npz'))
        model.worker_options = lambda count: dict(interrupt=False)
        value.queue_action('nucleus-retry-1')
        finish(value)
        assert value.items[1].ready and value.volumes[1].mesh_report()['objects']['1']['triangles'] > 0
        assert not list(value.output.rglob('work-*'))
        worker, = value.workers.processes.values()
        assert worker.process.is_alive()
    finally:
        value.close()
        value.executor.shutdown(wait=True)
    assert not worker.process.is_alive()


def test_toolbar_confirms_completed_batch_and_row_actions_keep_stable_ids(concurrent_session):
    from probe_em.window_browser import WindowCollection
    value = concurrent_session
    collection = WindowCollection([{'name': 'Nuclei'}], lambda *args: value.viewer)
    try:
        collection.request(0)
        collection.futures[0].result(timeout=5)
        for z in [19, 20, 21]:
            click(value, [80, 110, z])
        assert value.model.started_on[19].wait(5) and value.model.started_on[20].wait(5)
        with value.lock:
            first, second = value.runs[1].future, value.runs[2].future
        value.model.release_on[20].set()
        second.result(timeout=10)
        review = collection.status(0)['review']
        assert review['confirm_count'] == 1 and review['busy'] and not review['can_merge']
        value.model.release_on[19].set()
        first.result(timeout=10)
        assert collection.status(0)['review']['confirm_count'] == 2
        review = collection.review_action(0, 'nucleus-confirm-2')['review']
        assert review['confirm_count'] == 1 and review['busy']
        assert [j['state'] for j in review['jobs']][:2] == ['ready', 'saved']
        with pytest.raises(ValueError, match='Unknown nucleus'):
            collection.review_action(0, 'nucleus-remove-99')
        with pytest.raises(ValueError, match='completed preview'):
            collection.review_action(0, 'nucleus-confirm-2')
        assert list(value.review_objects.objects) == [2]
        review = collection.review_action(0, 'nucleus-confirm-all')['review']
        assert review['confirm_count'] == 0 and review['busy']
        assert list(value.review_objects.objects) == [1, 2]
        for operation in ['accept', 'confirm', 'cancel']:
            with pytest.raises(ValueError, match='Merge IDs'):
                collection.review_action(0, operation)
        review = collection.review_action(0, 'nucleus-merge-2-1')['review']
        assert review['busy'] and not review['can_merge']
        assert review['jobs'][0]['id'] == 2 and review['jobs'][0]['merged_ids'] == [1]
        assert review['confirmation_stage'] is None
        value.model.release_all()
        finish(value)
        assert value.items[3].ready
        assert set(value.viewer.state.layers['nuclei_saved'].segments) == {2}
        assert len(value.viewer.state.layers['nucleus_centers'].annotations) == 3
    finally:
        value.model.release_all()
        collection.close()


def test_prediction_status_write_failure_can_be_retried(concurrent_session, monkeypatch):
    from probe_em import nucleus_review
    value = concurrent_session
    click(value, [90, 114, 22])
    assert value.model.started_on[22].wait(5)
    with monkeypatch.context() as patch:
        def fail_write(*args):
            raise OSError('Volume unavailable')
        patch.setattr(nucleus_review, 'write_json', fail_write)
        value.model.release_all()
        finish(value)
    assert not value.runs and value.items[1].state == 'failed'
    assert 'Volume unavailable' in value.items[1].detail
    assert 'nucleus_001_preview' not in value.viewer.state.layers
    action(value, 'propagate')
    finish(value)
    assert value.items[1].ready
