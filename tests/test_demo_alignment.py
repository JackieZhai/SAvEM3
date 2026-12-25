"""Registration geometry, lossless IDs, and synchronized Neuroglancer controls."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'probe-em'))
from probe_em.z_align import ZAffineField, _estimate_pair_affine, estimate_z_affine_field, warp_slice
from probe_em.demo_alignment import (map_points, prepare_field, register_arrays, skeleton_lines,
                                      translation, validate_field)


def test_pair_estimation_has_correct_xy_direction():
    rng = np.random.default_rng(4)
    image = cv2.GaussianBlur(rng.uniform(0, 255, (96, 80)).astype(np.float32), (5, 5), 0)
    moved = warp_slice(image, translation([4, -3]))
    matrix = _estimate_pair_affine(image, moved)
    assert matrix is not None
    np.testing.assert_allclose(matrix[:2, 2], [-4, 3], atol=0.2)
    corrected = warp_slice(moved, matrix)
    assert np.abs(corrected[8:-8, 8:-8]-image[8:-8, 8:-8]).mean() < 1.0



def test_alignment_chains_from_middle_and_reloads_both_directions(tmp_path):
    rng = np.random.default_rng(42)
    image = cv2.GaussianBlur(rng.uniform(0, 255, (120, 100)).astype(np.float32), (5, 5), 0)

    class RawVolume:
        resolution = (8, 8, 30)
        stack = np.stack([warp_slice(image, translation([z, -z])) for z in range(5)], axis=2)

        def __getitem__(self, selection):
            return self.stack[selection]

    field = estimate_z_affine_field(RawVolume(), 0, 4, [0, 0, 120, 100], est_mip=0)
    assert field.ref_z == 2
    for z in range(5):
        np.testing.assert_allclose(field.mats[z][:2, 2], [2 - z, z - 2], atol=0.25)
    path = tmp_path / "field.npz"
    field.save(path)
    restored = ZAffineField.load(path)
    points = np.array([[10., 20., 0.], [30., 40., 4.]])
    np.testing.assert_allclose(restored.inverse_pts(field.forward_pts(points)), points, atol=1e-8)


def shifted_bundle():
    offset = np.array([100, 200, 300])
    raw = np.zeros((16, 16, 3), np.uint8)
    seg = np.zeros(raw.shape, np.uint64)
    matrices, vertices = {}, []
    label = 2**63+7
    for z, xy in enumerate(([6, 6], [9, 4], [4, 8])):
        raw[xy[0], xy[1], z] = 255
        seg[xy[0], xy[1], z] = label
        matrices[300+z] = translation(np.array([6, 6])-xy)
        vertices.append(offset + [*xy, z])
    field = ZAffineField(300, 302, matrices, 300, [100, 200, 116, 216])
    return raw, seg, offset, field, np.asarray(vertices)


def test_expanded_grid_and_skeleton_use_same_global_transform():
    raw, seg, offset, field, vertices = shifted_bundle()
    aligned_raw, aligned_seg, aligned_offset = register_arrays(raw, seg, offset, field)
    assert aligned_seg.dtype == np.uint64
    assert set(np.unique(aligned_seg)) == {0, 2**63+7}
    assert np.count_nonzero(aligned_seg) == 3
    np.testing.assert_array_equal(aligned_raw[aligned_seg > 0], 255)
    locations = np.argwhere(aligned_seg > 0) + aligned_offset
    np.testing.assert_array_equal(locations[:, :2], [[106, 206]]*3)
    mapped = map_points(field, vertices)
    np.testing.assert_allclose(mapped[:, :2], [[106, 206]]*3)
    np.testing.assert_allclose(map_points(field, mapped, inverse=True), vertices)
    skeleton = {'vertices': (vertices * [8, 8, 30]).tolist(), 'edges': [[0, 1], [1, 2]]}
    for _, a, b in skeleton_lines(skeleton, [8, 8, 30], field):
        np.testing.assert_allclose([a[:2], b[:2]], [[106, 206]]*2)
    with pytest.raises(ValueError, match='max-voxels'):
        register_arrays(raw, seg, offset, field, max_voxels=1)


def test_rotated_crop_conjugates_nonzero_origin():
    image = np.zeros((9, 9), np.uint64)
    image[2, 4] = 2**63+7
    local = np.vstack([cv2.getRotationMatrix2D((4, 4), 90, 1), [0, 0, 1]])
    origin = np.array([1000, 2000])
    global_matrix = translation(origin) @ local @ translation(-origin)
    field = ZAffineField(30, 30, {30: global_matrix}, 30, [1000, 2000, 1009, 2009])
    expected = warp_slice(image, local, seg=True)
    result = field.align_cutout(image, 30, seg=True, origin_xy=origin)
    np.testing.assert_array_equal(result, expected)


def test_dense_affine_mapping_preserves_fractional_sections_and_inverse():
    first = np.array([[1.2, .1, 30], [-.2, .9, -45], [0, 0, 1]])
    second = first.copy()
    second[:2, 2] += [8, -4]
    field = ZAffineField(300, 301, {300: first, 301: second}, 300, [0, 0, 2000, 2000])
    points = np.random.default_rng(9).uniform(100, 1800, (12000, 3))
    points[:, 2] = np.tile([299., 299.5, 300., 300.25, 301., 302.], 2000)
    expected = points.copy()
    inside = (points[:, 2] >= 299.5) & (points[:, 2] <= 301)
    fraction = np.clip(points[inside, 2]-300, 0, 1)
    expected[inside, 0] = 1.2*points[inside, 0]+.1*points[inside, 1]+30+8*fraction
    expected[inside, 1] = -.2*points[inside, 0]+.9*points[inside, 1]-45-4*fraction
    actual = map_points(field, points)
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    np.testing.assert_allclose(map_points(field, actual, inverse=True), points, atol=1e-10)


def test_field_cache_matches_data_and_configuration(tmp_path, monkeypatch):
    import probe_em.demo_alignment as alignment
    rng = np.random.default_rng(5)
    base = cv2.GaussianBlur(rng.integers(0, 255, (64, 64), dtype=np.uint8), (5, 5), 0)
    raw = np.stack([base, warp_slice(base, translation([1, 0])), base], axis=2)
    field, report = prepare_field(raw, [8, 9, 30], [100, 200, 300], cache_dir=tmp_path)
    assert report['source'] == 'estimated'
    monkeypatch.setattr(alignment, 'estimate_local_field', lambda *a, **k: pytest.fail('Matching cache was ignored'))
    cached, report = prepare_field(raw, [8, 9, 30], [100, 200, 300], cache_dir=tmp_path)
    assert report['source'] == 'cache'
    np.testing.assert_allclose(cached.transform(300), field.transform(300))
    monkeypatch.undo()
    different = raw.copy()
    different[0, 0, 0] ^= 1
    for data, resolution in [(different, [8, 9, 30]), (raw, [9, 9, 30])]:
        _, changed = prepare_field(data, resolution, [100, 200, 300], cache_dir=tmp_path)
        assert changed['source'] == 'estimated'
        assert changed['field_path'] != report['field_path']
    with pytest.raises(ValueError, match='cover'):
        validate_field(cached, [100, 200, 299], 3)


def test_viewer_alignment_defaults_on_and_toggle_preserves_review(tmp_path, monkeypatch):
    pytest.importorskip('neuroglancer')
    spec = importlib.util.spec_from_file_location('aligned_demo', ROOT / 'probe-em/scripts/demo.py')
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    raw, seg, offset, field, vertices = shifted_bundle()
    resolution = np.array([8, 8, 30])
    monkeypatch.setattr(demo, 'load_local', lambda p, *a: (raw if Path(p).name == 'raw' else seg, resolution, offset))
    field_path = tmp_path / 'field.npz'
    field.save(field_path)
    label = 2**63+7
    (tmp_path / 'traced_skeletons.json').write_text(json.dumps({str(label): {
        'vertices': (vertices * resolution).tolist(), 'edges': [[0, 1], [1, 2]]}}))
    viewer, report = demo.build_viewer(tmp_path, [label], label, tmp_path / 'reviews', align_field=field_path)
    assert report['alignment']['enabled'] is True
    for bindings in (viewer.config_state.state.input_event_bindings.viewer,
                     viewer.config_state.state.input_event_bindings.slice_view):
        assert bindings['keyr'] == 'toggle-alignment'
        assert bindings['shift+keyr'] == 'restore-result'
        assert 'keya' not in bindings
    assert 'R: toggle local realignment' in viewer.config_state.state.status_messages['probe-em']
    assert 'compare alignment' not in viewer.config_state.state.status_messages['probe-em']
    original_state = viewer.state.to_json()
    assert original_state['showSlices'] is False
    assert report['show_slices'] is False
    assert report['meshes']['policy'] == 'near_isotropic'
    np.testing.assert_allclose(report['meshes']['registered']['mesh_resolution_xyz_nm'], [32, 32, 30])
    np.testing.assert_allclose(report['meshes']['original']['native_resolution_xyz_nm'], [8, 8, 30])
    position = np.array(viewer.state.position)
    viewer.actions.invoke('toggle-alignment', {})
    assert 'Local realignment: OFF' in viewer.config_state.state.status_messages['probe-em']
    assert viewer.state.to_json()['layers'][0]['source'] != original_state['layers'][0]['source']
    viewer.actions.invoke('save-review', {})
    saved = json.loads(next((tmp_path / 'reviews').glob('*.json')).read_text())
    assert saved['display_space'] == 'original' and saved['segments'] == [str(label)]
    viewer.actions.invoke('toggle-alignment', {})
    assert 'Local realignment: ON' in viewer.config_state.state.status_messages['probe-em']
    np.testing.assert_allclose(viewer.state.position, position)
    assert viewer.state.to_json()['layers'][0]['source'] == original_state['layers'][0]['source']
    assert list(viewer.state.layers['manual_correction'].segments) == [label]
    assert viewer.state.show_slices is False
    assert viewer.state.show_axis_lines is True
    state = viewer.state.to_json()
    assert state['layout']['type'] == '4panel-alt' and state['layout']['orthographicProjection'] is True
    assert state['gpuMemoryLimit'] == 4_000_000_000
    assert state['systemMemoryLimit'] == 8_000_000_000
    assert 'Mesh grid: 32x32x30 nm' in viewer.config_state.state.status_messages['probe-em']

    monkeypatch.setattr('probe_em.demo_alignment.prepare_field', lambda *a, **k: pytest.fail('Disabled alignment was executed'))
    disabled, report = demo.build_viewer(tmp_path, [label], label, tmp_path / 'reviews',
                                       align_z=False, mesh_isotropic=False)
    assert report['alignment']['enabled'] is False
    assert report['meshes']['policy'] == 'native'
    assert report['meshes']['original']['downsample_xyz'] == [1, 1, 1]
    assert disabled.state.to_json()['showSlices'] is False
    disabled.actions.invoke('toggle-alignment', {})
    assert 'disabled at startup' in disabled.config_state.state.status_messages['probe-em']


def test_aligned_cloudvolume_keeps_channel_and_nonzero_bounds(tmp_path):
    pytest.importorskip('cloudvolume')
    spec = importlib.util.spec_from_file_location('bridge', ROOT / 'probe-em/scripts/export_savem3.py')
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    from probe_em.z_align import AlignedVolume
    raw, seg, offset, field, _ = shifted_bundle()
    volume = bridge.write_precomputed(tmp_path / 'seg', seg, [8, 8, 30], offset, segmentation=True)
    wrapped = AlignedVolume(volume, field)
    result = wrapped[100:116, 200:216, 301:302]
    assert result.shape == (16, 16, 1, 1) and result.dtype == np.uint64
    assert result[6, 6, 0, 0] == 2**63+7


def test_auxiliary_images_and_masks_follow_alignment_and_validate_grid(tmp_path, monkeypatch):
    pytest.importorskip('neuroglancer')
    spec = importlib.util.spec_from_file_location('auxiliary_demo', ROOT / 'probe-em/scripts/demo.py')
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    raw, seg, offset, field, _ = shifted_bundle()
    resolution = np.array([8, 8, 30])
    datasets = {'raw': raw, 'seg': seg, 'context': raw.copy(), 'mask': (seg > 0).astype(np.uint8)}
    monkeypatch.setattr(demo, 'load_local', lambda p, *a: (datasets[Path(p).name], resolution, offset))
    path = tmp_path/'field.npz'
    field.save(path)
    viewer, report = demo.build_viewer(tmp_path, [], 2**63+7, tmp_path/'reviews', align_field=path,
                                      image_layers={'contrast': tmp_path/'context'},
                                      label_layers={'sam2_ecc': tmp_path/'mask'})
    assert report['auxiliary_layers']['contrast']['type'] == 'image'

    def source(name):
        token = viewer.state.layers[name].source[0].url.rsplit('.', 1)[-1]
        return viewer.volume_manager.volumes[token]

    for aligned in [True, False, True]:
        for name in ['contrast', 'sam2_ecc']:
            volume = source(name)
            array = np.asarray(volume.data[:, :, :])
            positions = np.argwhere(array > 0)+volume.voxel_offset
            if aligned:
                np.testing.assert_array_equal(positions[:, :2], [[106, 206]]*3)
            else:
                expected = datasets['context' if name == 'contrast' else 'mask']
                np.testing.assert_array_equal(array, expected)
                np.testing.assert_array_equal(volume.voxel_offset, offset)
            assert viewer.state.layers[name].visible is False
        viewer.actions.invoke('toggle-alignment', {})
    with pytest.raises(ValueError, match='Reserved'):
        demo.build_viewer(tmp_path, [], 2**63+7, tmp_path/'reviews', align_z=False,
                          image_layers={'raw': tmp_path/'context'})
    datasets['mask'] = datasets['mask'][:-1]
    with pytest.raises(ValueError, match='share the raw'):
        demo.build_viewer(tmp_path, [], 2**63+7, tmp_path/'reviews', align_z=False,
                          label_layers={'prediction': tmp_path/'mask'})
