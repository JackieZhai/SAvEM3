"""Neuron gestures, section conditioning, queued review and spatial recovery."""
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from test_interactive import action, point, session
from probe_em.neuron_queue import NeuronQueue
from probe_em.neuron_tracing import OverviewRaw, SectionGrid, trace_sections
from probe_em.propagation import PropagationCancelled
from probe_em.review_objects import ReviewObjects, object_color


def section_model(session, wait=None):
    """Provide deterministic native masks and record the actual decoder inputs."""
    model = session.model
    model.backend, model.preset, model.label = 'saem2', 'saem2-profile', 'P2'
    model.supports_box_tracking = True

    def predict(image, points, labels, box=None):
        model.calls.append((points.copy(), labels.copy(), box))
        if wait and box is None:
            model.started.set()
            assert wait.wait(10)
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[4:12, 4:13] = True
        return mask, dict(backend='saem2', active_decoder='P2')

    model.predict_section = predict
    return model


def gesture(session, coords, auto=False, **kwargs):
    payload = dict(kind='box' if len(coords) == 5 else 'point', coordinates=coords,
                   auto=auto, aligned=session.mode['aligned'])
    session.traces.action('trace-prompt', dict(payload, **kwargs))


def test_model_specific_layers_follow_active_prompts_and_undo(session):
    from test_interactive import FakeModel
    profile = FakeModel()
    profile.backend, profile.label = 'saem2', 'P2'
    profile.predict_section = lambda *args: None
    profile.supports_box_tracking = True
    session.set_model(profile)
    assert session.review_status()['supports_boxes']
    assert session.review_status()['supports_tracing']
    assert not any(name in session.viewer.state.layers for name in session.prompt_layers)
    gesture(session, [107, 202, 116, 210, 301])
    assert 'saem2_boxes' in session.viewer.state.layers
    assert 'saem2_points' not in session.viewer.state.layers
    point(session, [109, 207, 301])
    point(session, [116, 215, 301], 0)
    snapshot = session._snapshot()
    with session.viewer.txn() as state:
        state.selected_layer.layer = 'saem2_negative_points'
    video = FakeModel()
    video.backend, video.label = 'microsam2', 'MicroSAM2 Tiny'
    session.set_model(video)
    for suffix in ('points', 'negative_points', 'boxes'):
        assert 'saem2_'+suffix not in session.viewer.state.layers
        assert len(session.viewer.state.layers['microsam2_'+suffix].annotations) == 1
    assert session.viewer.state.selected_layer.layer == 'microsam2_negative_points'
    action(session, 'toggle-alignment')
    assert session._same_prompts(session._snapshot(), snapshot)
    for suffix in ('negative_points', 'points', 'boxes'):
        action(session, 'prompt-undo')
        assert 'microsam2_'+suffix not in session.viewer.state.layers
    assert not session.has_draft and session.viewer.state.selected_layer.layer == 'raw'
    section_only = FakeModel()
    section_only.backend, section_only.label = 'saem2', 'Local SAEM²'
    session.set_model(section_only)
    assert not session.review_status()['supports_boxes']
    assert not session.review_status()['supports_tracing']
    with pytest.raises(ValueError, match='points only'):
        gesture(session, [107, 202, 116, 210, 301])


def test_box_and_signed_points_follow_the_native_section_through_realignment(session):
    model = section_model(session)
    gesture(session, [107, 202, 116, 210, 301])
    with pytest.raises(ValueError, match='One box'):
        gesture(session, [108, 202, 116, 210, 301])
    point(session, [109, 207, 301])
    point(session, [116, 215, 301], 0)
    action(session, 'prompt-run')
    session.future.result(timeout=10)
    points, labels, box = model.calls[0]
    np.testing.assert_array_equal(box, [4, 4, 13, 12])
    assert sorted(zip(map(tuple, points), labels)) == [((9, 7), 1), ((16, 15), 0)]
    for _ in range(3):
        action(session, 'toggle-alignment')
        assert session._matches(session.preview['snapshot'])
    action(session, 'prompt-clear')
    assert session.accepted and 'boxes' not in session.viewer.state.layers
    saved = session.accepted['folder']
    with np.load(saved/'prediction.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(data['boxes_xyz'], [[104, 204, 113, 212, 301]])
    action(session, 'toggle-alignment')
    annotation = session.viewer.state.layers['sam_object_001_boxes'].annotations[0]
    np.testing.assert_array_equal(annotation.point_a, [107, 202, 301])
    np.testing.assert_array_equal(annotation.point_b, [116, 210, 302])


def test_box_only_volume_and_undo_reject_stale_or_invalid_input(session):
    section_model(session)
    for coords in ([107, 202, 111, 202, 301], [900, 850, 901, 851, 301], [0, float('nan'), 301]):
        with pytest.raises(ValueError):
            gesture(session, coords)
    with pytest.raises(ValueError, match='realignment'):
        gesture(session, [106, 206, 300], aligned=False)
    gesture(session, [107, 202, 116, 210, 301])
    action(session, 'prompt-undo')
    assert not session.has_draft and 'boxes' not in session.viewer.state.layers
    gesture(session, [107, 202, 116, 210, 301])
    action(session, 'prompt-propagate')
    session.future.result(timeout=10)
    assert session.preview['mask'].shape == (3, 20, 24)
    # The fixture shifts by four pixels in both axes at 302. A stationary
    # prediction there has too little overlap with this small aligned target.
    np.testing.assert_array_equal(session.preview['mask'].any((1, 2)), [True, True, False])
    assert [s['z'] for s in session.preview['stops']] == [302]
    assert session.preview['snapshot']['points'].shape == (0, 3)
    with session.viewer.txn() as state:
        state.layers['boxes'].annotations[0].point_b = [117, 210, 302]
    action(session, 'prompt-clear')
    assert session.accepted is None and not session.preview


def test_independent_queue_pins_colors_allows_out_of_order_confirmation_and_restore(session):
    gate = threading.Event()
    model = section_model(session, gate)
    try:
        gesture(session, [109, 205, 301], auto=True)
        assert model.started.wait(10)
        gesture(session, [107, 202, 116, 210, 301], auto=True)
        first, second = session.traces.jobs.values()
        second.future.result(timeout=10)
        assert first.running and second.state == 'ready'
        session.traces.action('trace-toggle-2')
        assert not session.viewer.state.layers['sam_trace_002_preview'].visible
        action(session, 'prompt-clear')
        assert list(session.review_objects.objects) == [2]
        assert session.accepted['color'] == object_color(2)
        assert 'sam_object_002_boxes' in session.viewer.state.layers
        assert 'sam_object_002_negative_points' not in session.viewer.state.layers
        assert first.running and len(session.traces.jobs) == 1
        action(session, 'toggle-alignment')
    finally:
        gate.set()
    first.future.result(timeout=10)
    session.traces.close()
    session.traces = NeuronQueue(session)
    assert session.traces.jobs[1].state == 'ready'
    session.traces.action('trace-confirm-1')
    review = ReviewObjects(session.output, session.raw.shape, session.offset, session.resolution, session.source)
    assert list(review.objects) == [1, 2] and review.next_id == 3
    assert review.objects[1]['color'] == object_color(1)
    assert review.objects[1]['annotations'][0]['label'] == 1
    assert review.objects[2]['annotations'][0]['box'] == [104, 204, 113, 212, 301]
    assert not session.traces.jobs


def test_recovery_rejects_mismatched_prompts_and_damaged_previews(session):
    section_model(session)
    gesture(session, [109, 205, 301], auto=True)
    job = session.traces.jobs[1]
    job.future.result(timeout=10)
    assert job.state == 'ready'
    path = session.traces.path
    data = json.loads(path.read_text())
    record = data['traces'][0]
    record['annotations'][0]['point'][0] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='prompts differ'):
        NeuronQueue(session)
    record['annotations'][0]['point'][0] -= 1
    record['mask_sha256'] = '0'*64
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='checksum'):
        NeuronQueue(session)


def test_range_follows_prompts_after_reset_and_excludes_unavailable_sections(session):
    section_model(session)
    session.radius = 1
    session.propagation_range = [300, 301]
    session.explicit_range = True
    assert session.trace_range([301]) == (300, 301)
    with pytest.raises(ValueError, match='outside'):
        gesture(session, [109, 205, 302], auto=True)
    assert session.review_objects.next_id == 1
    session.traces.action('trace-reset-range')
    assert not session.explicit_range and session.trace_range([302]) == (301, 302)
    assert session.trace_range([300, 302]) == (300, 302)
    gesture(session, [109, 205, 302], auto=True)
    job = session.traces.jobs[1]
    job.future.result(timeout=10)
    assert job.state == 'ready' and job.bounds == (301, 302)


def test_stop_remove_and_retry_do_not_resurrect_stale_jobs(session):
    gate = threading.Event()
    model = section_model(session, gate)
    try:
        gesture(session, [109, 205, 301], auto=True)
        assert model.started.wait(10)
        job = session.traces.jobs[1]
        session.traces.action('trace-stop-1')
    finally:
        gate.set()
    job.future.result(timeout=10)
    assert job.state == 'stopped' and not session.review_objects.objects
    session.traces.action('trace-retry-1')
    job.future.result(timeout=10)
    assert job.state == 'ready'
    session.traces.action('trace-remove-1')
    assert not session.traces.jobs and 'sam_trace_001_preview' not in session.viewer.state.layers
    with pytest.raises(ValueError):
        session.traces.action('trace-confirm-1')


def test_mixed_manual_draft_and_automatic_trace_keep_their_ids(session):
    section_model(session)
    gesture(session, [107, 202, 116, 210, 301])
    gesture(session, [109, 205, 301], auto=True)
    job = session.traces.jobs[2]
    job.future.result(timeout=10)
    assert session.current_id == 1 and session.review_objects.next_id == 3
    action(session, 'prompt-propagate')
    session.future.result(timeout=10)
    assert session.preview['snapshot']['object_id'] == 1
    action(session, 'prompt-clear')
    assert session.current_id == 3 and list(session.review_objects.objects) == [1, 2]
    assert not session.has_draft


def test_video_proposals_condition_the_section_decoder_without_replacing_its_masks(tmp_path):
    raw = np.zeros((40, 30, 3), np.uint8)
    grid = SectionGrid(raw, [80, 90, 100], 100, 102)
    prompts = dict(points=np.empty((0, 3)), labels=np.empty(0, np.int32), boxes=[[84, 94, 103, 113, 101]])
    calls = []

    def section(image, points, labels, box=None):
        calls.append(box)
        mask = np.zeros(image.shape[:2], bool)
        mask[5:20, 5:20] = True
        return mask, {'active_decoder': 'P2'}

    def video(frames, points, *, mask_inputs, cancel):
        assert len(list(Path(frames).glob('*.jpg'))) == 3 and not points
        assert list(mask_inputs) == [1] and mask_inputs[1].sum() == 225
        for i in [1, 2, 0]:
            proposal = mask_inputs[1].copy()
            proposal[5:20, 20] = True
            yield i, proposal

    model = SimpleNamespace(backend='saem2', predict_section=section,
                            tracker=SimpleNamespace(backend='sam2', metadata={}, propagate=video))
    cancel = threading.Event()
    masks, info = trace_sections(model, grid, prompts, cancel, lambda *args: None, tmp_path)
    assert len(calls) == 3 and info['method'] == 'saem2_video_boxes'
    np.testing.assert_array_equal(calls[0], [4, 4, 23, 23])
    np.testing.assert_array_equal(calls[1], [4, 4, 22, 21])
    assert masks.sum() == 675 and not masks[:, :, 20].any()
    assert info['steps'][0]['box_xyxy'] == [84, 94, 102, 111]
    assert not list(tmp_path.iterdir())
    cancel.set()
    with pytest.raises(PropagationCancelled):
        trace_sections(model, grid, prompts, cancel, lambda *args: None, tmp_path)


def test_dense_reprompt_recovers_a_thin_extension_and_rejects_one_sided_growth():
    from probe_em.neuron_tracing import _profile_from_box

    grid = SectionGrid(np.zeros((40, 30, 1), np.uint8), [80, 90, 100], 100, 100)
    prior = np.zeros((30, 40), bool)
    prior[6:16, 5:25] = True

    def decode(image, points, labels, box=None, *, mask_logits=None):
        mask = np.zeros_like(prior)
        if mask_logits is None:
            mask[6:16, 5:15] = True
        else:
            np.testing.assert_array_equal(box, [5, 6, 25, 16])
            np.testing.assert_array_equal(mask_logits > 0, prior)
            mask[6:16, 6:29] = True
        return mask, {}

    model = SimpleNamespace(backend='saem2', predict_section=decode, supports_dense_prompts=True)
    mask, _, record = _profile_from_box(model, grid, 100, prior, threading.Event())
    assert record['mask_prompt'] and record['clipped_expansion']
    assert mask.sum() == 190 and mask[8, 24] and not mask[8, 25]
    assert not mask[8, 5]  # No filling from the prior.


def test_overview_clips_to_patch_and_persists_sparse_crops(tmp_path):
    base = np.array([192, 288, 0])
    shape = np.array([8640, 8160, 1583])
    windows = [(np.array([6900, 4000, 10]), np.array([512, 512, 63]), tmp_path)]
    raw = OverviewRaw(base, shape, windows=windows)
    anchor = dict(points=np.empty((0, 3)), boxes=[[7400, 4400, 7412, 4512, 10]])
    a, b, _ = raw.bounds(anchor, [6, 14], clip_depth=True)
    np.testing.assert_array_equal(a, [6900, 4000, 10])
    np.testing.assert_array_equal(b, [7412, 4512, 15])
    with pytest.raises(ValueError, match='green test window'):
        raw.bounds(dict(points=np.array([[400, 450, 13]])), [12, 15])
    full = OverviewRaw(base, shape, source=tmp_path)
    with pytest.raises(ValueError, match='crop'):
        full.bounds(dict(points=np.array([[400, 450, 13], [1000, 900, 15]])), [12, 15])
    review = ReviewObjects(tmp_path, shape, base, [8, 8, 30])
    folder = tmp_path/'result'
    folder.mkdir()
    mask = np.ones((5, 6, 7), bool)
    np.savez_compressed(folder/'prediction.npz', mask_zyx=mask, frame_z=np.arange(10, 15),
                        voxel_offset_xyz=[6900, 4000, 10])
    result = dict(mask=mask, folder=folder, z_start=10, xy_offset=[6900, 4000], snapshot=dict(scope='volume'))
    review.accept(result)
    restored = ReviewObjects(tmp_path, shape, base, [8, 8, 30])
    assert restored.objects[1]['xy_offset'] == [6900, 4000]
    with pytest.raises(ValueError, match='crops'):
        restored.merge()
    doc = json.loads(review.path.read_text())
    doc['objects'][0]['xy_offset'] = [6901, 4000]
    review.path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='ROI grid'):
        ReviewObjects(tmp_path, shape, base, [8, 8, 30])
