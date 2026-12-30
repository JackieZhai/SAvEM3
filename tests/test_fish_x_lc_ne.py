"""Bundled data integrity and consistent example, full and nucleus views."""
import importlib.util
import json
from pathlib import Path
import shlex
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'probe-em'))
from probe_em.fish_x_lc_ne import (BUNDLE, DATASET_NAME, RESOLUTIONS, VOLUMES,
                                  _extract, prepare_dataset, review_folder, sha256)
from probe_em.window_browser import read_windows


@pytest.fixture(scope='module')
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp('fish-x')
    return root, prepare_dataset('examples', root/'dataset')


@pytest.fixture
def full_metadata(tmp_path):
    """Build the four released volume headers with a placeholder chunk at each scale."""
    assert VOLUMES == ('raw', 'lc', 'lcpre', 'lcsyn')
    root = tmp_path/'full'
    for name in VOLUMES:
        directory = root/f'zfishlc_{name}'
        scales = []
        for resolution in RESOLUTIONS:
            factor = [r//native for r, native in zip(resolution, RESOLUTIONS[0])]
            key = '_'.join(map(str, resolution))
            scale = dict(resolution=resolution, key=key,
                         voxel_offset=[v//f for v, f in zip([192, 288, 0], factor)],
                         size=[(v+f-1)//f for v, f in zip([8640, 8160, 1583], factor)])
            scales.append(scale)
            (directory/key).mkdir(parents=True)
            (directory/key/'fixture').write_bytes(b'fixture')
        (directory/'info').write_text(json.dumps(dict(
            type='image' if name == 'raw' else 'segmentation', scales=scales)))
    return root


def test_documented_fish_x_downloads_match_the_bundled_release():
    manifest = json.loads((BUNDLE/'manifest.json').read_text(encoding='utf-8'))
    repository, revision = manifest['source_repository'], manifest['source_revision']
    guide = (ROOT/'docs/LC_NE_TEST.md').read_text(encoding='utf-8')
    commands = [shlex.split(line) for line in guide.splitlines() if line.startswith('hf download ')]
    assert len(commands) == 2
    for args in commands:
        assert args[2] == repository
        assert args[args.index('--revision')+1] == revision
    models = (ROOT/'models/README.md').read_text(encoding='utf-8')
    assert f'https://huggingface.co/datasets/{repository}/tree/{revision}' in models


def test_bundle_contains_only_the_selected_process_windows():
    manifest = json.loads((BUNDLE/'manifest.json').read_text())
    ids = {30003, 30004, 30005}
    files = {f'neuron_{seed}.zip' for seed in ids}
    assert {p.name for p in BUNDLE.glob('neuron_*.zip')} == files
    assert {a['file'] for a in manifest['archives'] if a['file'].startswith('neuron_')} == files
    with zipfile.ZipFile(BUNDLE/'starter_session.zip') as archive:
        assert {name.split('/')[1] for name in archive.namelist()} == {f'neuron_{seed}' for seed in ids}


def test_bundled_boxes_have_native_geometry_labels_and_matching_local_fields(prepared):
    _, path = prepared
    windows, initial = read_windows(path)
    assert initial == 0 and len(windows) == 4
    assert windows[0]['segments'] == [30003, 30004, 30005]
    assert windows[0]['kind'] == 'overview' and 'raw_path' not in windows[0]
    assert set(windows[0]['label_layers']) == {'lcpre', 'lcsyn'}
    assert not windows[0]['visible_layers']
    assert [entry['seed'] for entry in windows[1:]] == [30003, 30004, 30005]
    assert [entry['name'] for entry in windows[1:]] == [
        'Test window 1 (LC 30003)', 'Test window 2 (LC 30004)', 'Test window 3 (LC 30005)']
    assert json.loads(path.read_text())['dataset'] == DATASET_NAME
    for entry in windows[1:]:
        assert entry['kind'] == 'roi' and entry['image_layers'] == {}
        infos = [json.loads((Path(entry['local_dir'])/name/'info').read_text())
                 for name in ('raw', 'seg', 'target')]
        grids = [{key: info['scales'][0][key] for key in ('size', 'resolution', 'voxel_offset')}
                 for info in infos]
        assert grids[0] == grids[1] == grids[2]
        assert grids[0]['resolution'] == [8, 8, 30] and grids[0]['size'] == [512, 512, 63]
        field = Path(entry['align_field'])
        metadata = json.loads(field.with_suffix('.json').read_text())
        assert field.is_file() and metadata['voxel_offset_xyz'] == grids[0]['voxel_offset']
        assert metadata['algorithm'] == 'wide-context-ecc-preserve-global-trend-v1'
        assert metadata['reference_z'] == grids[0]['voxel_offset'][2]+31


def test_full_option_starts_at_overview_and_keeps_identical_boxes_and_review_paths(prepared, full_metadata):
    root, examples_path = prepared
    examples, _ = read_windows(examples_path)
    full, initial = read_windows(prepare_dataset('full', root/'dataset', full_metadata))
    assert initial == 0 and len(full) == 5
    assert full[0]['segments'] == examples[0]['segments']
    assert full[1:4] == examples[1:]
    nuclei = full[4]
    assert nuclei['name'] == 'Fish-X LC-NE Test nuclei'
    assert nuclei['review_mode'] == 'nuclei' and nuclei['raw_resolution'] == [32, 32, 30]
    assert nuclei['label_layers'] == {}
    for key in ('raw_path', 'seg_path', 'position_group', 'nuclei_starter', 'segments'):
        assert nuclei[key] == full[0][key]
    assert review_folder(root, nuclei, 4, supplied_dataset=True) == root/'nuclei'
    assert all('position_group' not in w for w in full[1:4])
    assert full[0]['name'] == 'Fish-X LC-NE Test overview'
    assert full[0]['overview_tracing'] == examples[0]['overview_tracing']
    assert full[0]['image_layers'] == {}
    assert set(full[0]['label_layers']) == {'lcpre', 'lcsyn'}
    assert full[0]['visible_layers'] == []
    from probe_em.overview import roi_boxes
    raw_info = json.loads((full_metadata/'zfishlc_raw/info').read_text())
    boxes = roi_boxes(full, raw_info)
    assert len(boxes) == 3
    for index, (entry, box) in enumerate(zip(examples[1:], boxes), 1):
        assert box['bounds_nm'] == entry['bounds_nm']
        first = review_folder(root, entry, index, supplied_dataset=True)
        second = review_folder(root, full[index], index, supplied_dataset=True)
        assert first == second == root/f'neuron_{entry["seed"]}'
    assert review_folder(root, examples[1], 1, supplied_dataset=False) == root/'window_001'


def test_extraction_reuses_good_files_and_repairs_damaged_or_missing_cache(prepared):
    root, path = prepared
    windows, _ = read_windows(path)
    raw = Path(windows[1]['local_dir'])/'raw'
    chunk = next((raw/'8_8_30').iterdir())
    original, modified = chunk.read_bytes(), chunk.stat().st_mtime_ns
    prepare_dataset('examples', root/'dataset')
    assert chunk.stat().st_mtime_ns == modified
    chunk.write_bytes(bytes([original[0] ^ 1])+original[1:])
    missing = Path(windows[2]['align_field'])
    expected = sha256(missing)
    missing.unlink()
    saved = root/'neuron_30003/interactive/review_objects.json'
    saved.parent.mkdir(parents=True)
    saved.write_text('saved objects')
    prepare_dataset('examples', root/'dataset')
    assert chunk.read_bytes() == original and sha256(missing) == expected
    assert saved.read_text() == 'saved objects'


def test_moved_process_window_keeps_the_previous_raw_data_and_review(tmp_path):
    root, cache = tmp_path, tmp_path/'dataset'
    previous = cache/'process_windows/neuron_30003/cache/raw/info'
    previous.parent.mkdir(parents=True)
    old_origin = [7532, 4067, 485]
    header = json.dumps({'scales': [{'voxel_offset': old_origin}]})
    previous.write_text(header)
    saved = root/'neuron_30003/interactive/review_objects.json'
    saved.parent.mkdir(parents=True)
    review = json.dumps({'context': {'voxel_offset_xyz': old_origin}, 'objects': []})
    saved.write_text(review)

    path = prepare_dataset('examples', cache)
    windows, _ = read_windows(path)
    item = windows[1]
    raw = Path(item['local_dir'])/'raw/info'
    assert json.loads(raw.read_text())['scales'][0]['voxel_offset'] == [6124, 400, 181]
    assert Path(item['align_field']).is_file()
    assert (Path(item['label_layers']['ground_truth'])/'info').is_file()
    output = review_folder(root, item, 1, supplied_dataset=True)
    assert output == root/'neuron_30003/region_6124_400_181'
    assert previous.read_text() == header and saved.read_text() == review
    assert review_folder(root, windows[3], 3, supplied_dataset=True) == root/'neuron_30005'


def test_full_option_requires_extracted_volumes_before_creating_cache(tmp_path):
    cache = tmp_path/'cache'
    with pytest.raises(ValueError, match='requires --data-root'):
        prepare_dataset('full', cache)
    with pytest.raises(ValueError, match='Missing extracted volume'):
        prepare_dataset('full', cache, tmp_path/'not-extracted')
    with pytest.raises(ValueError, match='only used with --dataset full'):
        prepare_dataset('examples', cache, tmp_path)
    assert not cache.exists()


@pytest.mark.parametrize('invalid', ['wrong-grid', 'missing-volume', 'empty-scale'])
def test_full_option_rejects_incompatible_or_incomplete_setup(full_metadata, tmp_path, invalid):
    path = full_metadata/'zfishlc_lcsyn/info'
    if invalid == 'wrong-grid':
        info = json.loads(path.read_text())
        info['scales'][0]['voxel_offset'][0] += 1
        path.write_text(json.dumps(info))
    elif invalid == 'missing-volume':
        path.unlink()
    else:
        (path.parent/'256_256_240/fixture').unlink()
    with pytest.raises(ValueError, match='geometry|Missing extracted|No extracted chunks'):
        prepare_dataset('full', tmp_path/'cache', full_metadata)


def test_archive_integrity_and_containment_are_checked_before_writing(tmp_path):
    archive = tmp_path/'invalid.zip'
    with zipfile.ZipFile(archive, 'w') as stream:
        stream.writestr('../outside', b'not a dataset member')
    destination = tmp_path/'cache'
    destination.mkdir()
    with pytest.raises(ValueError, match='checksum mismatch'):
        _extract(archive, destination, dict(sha256='0'*64, files=1))
    with pytest.raises(ValueError, match='Invalid bundled archive member'):
        _extract(archive, destination, dict(sha256=sha256(archive), files=1))
    assert not (tmp_path/'outside').exists() and list(destination.iterdir()) == []


def test_cli_prepares_default_and_full_options_without_model_or_server(prepared, full_metadata, capsys):
    spec = importlib.util.spec_from_file_location('fish_x_demo_cli', ROOT/'probe-em/scripts/demo_windows.py')
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    root, _ = prepared
    script.main(['--prepare-only', '--output-dir', str(root)])
    output = capsys.readouterr().out
    assert 'Fish-X LC-NE Test: examples; 4 views' in output
    assert 'Window manifest:' in output
    script.main(['--dataset', 'full', '--data-root', str(full_metadata),
                 '--prepare-only', '--output-dir', str(root)])
    assert 'Fish-X LC-NE Test: full; 5 views' in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        script.main(['--dataset', 'full', '--windows', 'custom.json', '--prepare-only', '--output-dir', str(root)])
    assert error.value.code == 2


def test_bundled_lc_overview_loads_all_scales_meshes_and_saved_boxes(prepared, tmp_path):
    import gzip
    from probe_em.overview import build_overview
    from probe_em.precomputed_files import PrecomputedFiles
    _, path = prepared
    windows, _ = read_windows(path)
    item = windows[0]
    info = json.loads((Path(item['seg_path'])/'info').read_text())
    assert [scale['resolution'] for scale in info['scales']] == RESOLUTIONS
    assert info['scales'][0]['size'] == [8640, 8160, 1583]
    assert info['probe_em_filename_encoding'] == 'percent'
    viewer, report = build_overview(item, windows, None, info, None, 'precomputed://http://localhost/lc')
    assert {layer.name for layer in viewer.state.layers} == {'lc', 'test_windows'}
    assert report['raw_source'] is None and report['alignment'] == {'enabled': False}
    assert viewer.state.title == 'Fish-X LC-NE Test overview'
    assert viewer.state.layers['test_windows'].annotation_color == '#39f56b'
    assert json.loads((BUNDLE/'test_windows.json').read_text())['annotationColor'] == '#39f56b'
    annotations = viewer.state.layers['test_windows'].annotations
    assert [a.id for a in annotations] == ['window_1', 'window_2', 'window_3']
    assert [a.description for a in annotations] == [w['name'] for w in windows[1:]]
    assert set(viewer.state.layers['lc'].segments) == {30003, 30004, 30005}
    assert viewer.state.show_axis_lines and not viewer.state.show_slices
    state = viewer.state.to_json()
    assert state['layout']['type'] == '4panel-alt' and state['layout']['orthographicProjection'] is True
    assert state['gpuMemoryLimit'] == 4_000_000_000
    assert state['systemMemoryLimit'] == 8_000_000_000
    assert not hasattr(viewer, 'probe_em_interactive')
    files = PrecomputedFiles(tmp_path/'served')
    files.register('lc', item['seg_path'])
    # The complete LC segmentation still includes meshes outside the selected windows.
    for neuron in range(30001, 30006):
        mesh, _ = files.resolve(f'lc/mesh/{neuron}:0')
        assert ':' not in mesh.name
        fragments = json.loads(mesh.read_text())['fragments']
        assert fragments
        for fragment in fragments:
            local, compressed = files.resolve(f'lc/mesh/{fragment}')
            assert ':' not in local.name and compressed
            assert len(gzip.decompress(local.read_bytes())) > 4
    from probe_em.viewer_status import attach_toolbar_status
    status = attach_toolbar_status(viewer).snapshot()
    assert 'bundled lc labels' in status[0]['text'] and 'full raw' not in status[0]['text']


def test_full_mode_reuses_available_meshes_and_upgrades_legacy_labels(full_metadata, tmp_path):
    for name, encoding in [('lcpre', 'neuroglancer_multilod_draco'), ('lcsyn', 'neuroglancer_legacy_mesh')]:
        mesh = full_metadata/f'zfishlc_{name}'/'mesh'
        mesh.mkdir()
        (mesh/'info').write_text(json.dumps({'@type': encoding}))
    path = prepare_dataset('full', tmp_path/'full-cache', full_metadata)
    windows, _ = read_windows(path)
    assert windows[0]['seg_path'] == str(full_metadata/'zfishlc_lc')
    assert not (path.parent/'zfishlc_lc').exists()
    assert not (path.parent/'zfishlc_lcpre').exists()
    assert windows[0]['label_layers'] == {'lcpre': str(full_metadata/'zfishlc_lcpre'),
                                          'lcsyn': str(path.parent/'zfishlc_lcsyn')}
    assert len(list((path.parent/'zfishlc_lcsyn/mesh').glob('*.index'))) == 800
    assert (path.parent/'overview_tracing/prompts.json').is_file()


def test_saved_completion_requires_one_native_record_per_prompt():
    import numpy as np
    from probe_em.overview_example import _completion_data

    data = {'boxes': [[30001, 1, 2, 3, 5, 6]], 'points': [[30001, 4, 5, 6]]}
    low, high = np.array([1, 2, 3]), np.array([10, 10, 10])
    assert _completion_data(data, low, high) == (None, [])
    entries = [None, {'position_xyz': [1, 2, 3], 'voxels': 12}]
    data['tracing'] = dict(method='saem2_3d_completion', initial_boxes=1, completions=entries)
    assert _completion_data(data, low, high) == (1, entries)
    for bad in ([None], [None, {'position_xyz': [10, 2, 3], 'voxels': 12}],
                [None, {'position_xyz': [1, 2, 3], 'voxels': 0}]):
        data['tracing']['completions'] = bad
        with pytest.raises(ValueError):
            _completion_data(data, low, high)


def test_saved_overview_prediction_reference_and_prompts_share_one_native_grid(prepared, tmp_path):
    from probe_em.overview import build_overview
    from probe_em.overview_example import OverviewExample
    from probe_em.precomputed_files import PrecomputedFiles

    _, path = prepared
    windows, _ = read_windows(path)
    item = windows[0]
    source = Path(item['overview_tracing'])
    expected = json.loads((BUNDLE/'manifest.json').read_text())['overview_tracing']
    info = json.loads((Path(item['seg_path'])/'info').read_text())
    labels = {name: (json.loads((Path(folder)/'info').read_text()), f'precomputed://http://localhost/{name}')
              for name, folder in item['label_layers'].items()}
    viewer, report = build_overview(item, windows, None, info, None, 'precomputed://http://localhost/lc',
                                    label_sources=labels)
    volumes = PrecomputedFiles(tmp_path/'volume-cache')
    report['interactive'] = {'raw_patches': len(report['boxes'])}
    example = OverviewExample(viewer, report, source, lambda p: volumes.publish('http://localhost/', p))
    assert expected['neurons'] == list(range(30001, 30006))
    assert example.status()['context'] == {'lcpre': False, 'lcsyn': False}
    for name, count in [('lcpre', 29), ('lcsyn', 800)]:
        root = Path(item['label_layers'][name])
        meta = labels[name][0]
        assert [s['resolution'] for s in meta['scales']] == RESOLUTIONS
        for scale in meta['scales']:
            assert scale['sharding']['@type'] == 'neuroglancer_uint64_sharded_v1'
            assert (root/scale['key']/'0.shard').stat().st_size
        mesh = root/meta['mesh']
        header = json.loads((mesh/'info').read_text())
        assert header['@type'] == 'neuroglancer_multilod_draco'
        assert header['transform'][::5] == [32, 32, 30]
        ids = {int(p.stem) for p in mesh.glob('*.index')}
        assert len(ids) == count and ids == set(viewer.state.layers[name].segments)
        assert all((mesh/str(i)).stat().st_size and (mesh/f'{i}.index').stat().st_size for i in ids)
        with viewer.txn() as state:
            state.layers[name].segments = []
        example.update({name: True})
        assert viewer.state.layers[name].visible and set(viewer.state.layers[name].segments) == ids
        assert example.status()['context'][name] and example.status()['view'] == 'prediction'
        example.update({name: False})
        assert not viewer.state.layers[name].visible
    remainder = expected['lc_minus_gt']['layer']
    assert remainder == 'lc - lc_GT'
    for label, folder in [('saem2_prediction', 'prediction'), ('lc_GT', 'ground_truth'),
                          (remainder, 'lc_minus_gt')]:
        assert sorted(viewer.state.layers[label].segments) == expected['neurons']
        volume = source/folder
        meta = json.loads((volume/'info').read_text())
        assert [s['resolution'] for s in meta['scales']] == RESOLUTIONS
        for scale in meta['scales']:
            assert scale['sharding']['@type'] == 'neuroglancer_uint64_sharded_v1'
            assert (volume/scale['key']/'0.shard').stat().st_size > 0
        mesh = volume/meta['mesh']
        assert json.loads((mesh/'info').read_text())['transform'][::5] == [32, 32, 30]
        for neuron in expected['neurons']:
            assert (mesh/str(neuron)).stat().st_size and (mesh/f'{neuron}.index').stat().st_size
    layers = viewer.state.layers
    assert layers[remainder].visible
    assert dict(layers[remainder].segment_colors) == dict(layers['saem2_prediction'].segment_colors)
    assert len({layers[name].source[0].url for name in ('lc', 'lc_GT', remainder, 'saem2_prediction')}) == 4
    boxes, points = layers['saem2_boxes'].annotations, layers['saem2_points'].annotations
    assert len(boxes) == expected['boxes'] == 479
    assert len(points) == expected['points'] == 20
    assert all(a.point_b[2]-a.point_a[2] == 1 for a in boxes)
    assert len(example.menu) == len(boxes) + len(points) == 499
    assert example.status()['initial_boxes'] == expected['initial_boxes'] == 440
    assert all(a.description.endswith(' · initial') for a in list(boxes)[:440])
    assert all(a.description.endswith(' · correction') for a in list(boxes)[440:] + list(points))
    assert report['overview_tracing']['method'] == expected['method'] == 'saem2_3d_completion'
    assert sum(entry['voxels'] for entry in example.completions if entry) == 5_008_119
    assert sum(entry is not None for entry in example.completions) == 475
    assert example.status()['view'] == 'prediction'
    assert len(layers['test_windows'].annotations) == 3
    assert layers['test_windows'].annotation_color != layers['saem2_boxes'].annotation_color
    home = list(viewer.state.position)
    example.update({'view': 'truth'})
    assert example.status()['view'] == 'truth'
    assert viewer.state.layers[remainder].visible
    assert viewer.state.layers['lc_GT'].visible and not viewer.state.layers['lc'].visible
    assert not viewer.state.layers['saem2_prediction'].visible
    assert viewer.state.layers['lc_GT'].source[0].url != viewer.state.layers['lc'].source[0].url
    example.update({'view': 'overlay'})
    assert viewer.state.layers[remainder].visible
    assert viewer.state.layers['lc_GT'].visible and viewer.state.layers['saem2_prediction'].visible
    assert not viewer.state.layers['lc'].visible
    example.update({'boxes': False})
    assert not example.status()['boxes'] and example.status()['points']
    assert example.window_prompts == {1: 63, 2: 80, 3: 41}
    for box, z in zip(report['boxes'], (195, 1044, 1094)):
        index = example.window_prompts[box['window_index']]
        example.update({'focus': index})
        assert viewer.state.position[2] == z+.5
        assert all(lo <= p < hi for lo, p, hi in zip(box['point_a'], viewer.state.position, box['point_b']))
    example.update({'boxes': False})
    example.update({'focus': 1})
    assert example.status()['boxes'] and viewer.state.position[2] == boxes[0].point_a[2]+.5
    example.update({'focus': 499})
    assert list(viewer.state.position) == list(points[-1].point)
    example.update({'view': 'overlay'})
    example.update({'completion': 63})
    assert example.status()['completion'] == {'position_xyz': [6471, 499, 197], 'voxels': 26852}
    assert example.status()['focus'] == 63 and example.status()['view'] == 'overlay'
    assert list(viewer.state.position) == [6471.5, 499.5, 197.5]
    example.update({'focus': 63})
    assert viewer.state.position[2] == 195.5
    example.update({'focus': 80})
    assert example.status()['completion'] is None
    for invalid in (0, 80, 500, True):
        with pytest.raises(ValueError):
            example.update({'completion': invalid})
    example.update({'focus': 0})
    assert example.status()['completion'] is None
    assert list(viewer.state.position) == home
    example.update({'view': 'lc'})
    assert viewer.state.layers[remainder].visible
    assert viewer.state.layers['lc'].visible and not viewer.state.layers['saem2_prediction'].visible
    assert not viewer.state.layers['lc_GT'].visible
    assert sorted(viewer.state.layers['lc'].segments) == expected['neurons']
    assert dict(viewer.state.layers['lc'].segment_colors) == dict(viewer.state.layers['saem2_prediction'].segment_colors)
    with pytest.raises(ValueError):
        example.update({'focus': 500})
    example.update({'completion': 499})
    assert example.status()['view'] == 'prediction'
    assert viewer.state.layers[remainder].visible
    assert list(viewer.state.position) == [6315.5, 1945.5, 481.5]


def test_lc_remainder_preserves_neuron_ids_at_each_native_reference_boundary(prepared):
    import numpy as np
    from cloudvolume import CloudVolume

    _, path = prepared
    windows, _ = read_windows(path)
    source = Path(windows[0]['overview_tracing'])
    full, distal, remainder = [
        CloudVolume(folder.as_uri(), fill_missing=True, progress=False)
        for folder in (Path(windows[0]['seg_path']), source/'ground_truth', source/'lc_minus_gt')
    ]
    # Each strip crosses from a proximal segment to the tested part of the same LC neuron.
    boundaries = [(8777, 2834, 826), (6793, 3032, 557), (6870, 2306, 370),
                  (8546, 5131, 175), (8600, 3228, 415)]
    for neuron, (x, y, z) in enumerate(boundaries, 30001):
        complete, tested, rest = [
            np.asarray(volume[x-8:x+8, y:y+1, z:z+1]).ravel()
            for volume in (full, distal, remainder)
        ]
        assert np.all(complete == neuron)
        assert np.all(rest[:8] == neuron) and np.all(tested[8:] == neuron)
        assert not np.any((rest != 0) & (tested != 0))
        np.testing.assert_array_equal(rest + tested, complete)


def test_process_windows_match_the_tested_lc_labels_on_every_section(prepared):
    import numpy as np
    from cloudvolume import CloudVolume

    _, path = prepared
    windows, _ = read_windows(path)
    source = Path(windows[0]['overview_tracing'])/'ground_truth'
    reference = CloudVolume(source.as_uri(), fill_missing=True, progress=False)
    for window in windows[1:]:
        target = CloudVolume(Path(window['label_layers']['ground_truth']).as_uri(), progress=False)
        truth = np.asarray(target[target.bounds])[..., 0].astype(bool)
        distal = np.asarray(reference[target.bounds])[..., 0]
        assert np.all(truth.any(axis=(0, 1)))
        np.testing.assert_array_equal(truth.astype(np.uint32) * window['seed'], distal)

        # Fit the section centroids in physical units to distinguish the three slopes.
        x, y, z = np.nonzero(truth)
        xy = np.column_stack([np.bincount(z, weights=axis) for axis in (x, y)]) / np.bincount(z)[:, None]
        spacing = np.asarray(target.resolution)
        depth = np.arange(len(xy)) * spacing[2]
        slope = np.polyfit(depth, xy * spacing[:2], 1)[0]
        angle = np.degrees(np.arctan(np.linalg.norm(slope)))
        assert angle == pytest.approx({30003: 66.2, 30004: 18.6, 30005: 42.3}[window['seed']], abs=.1)


def test_bundled_starter_masks_and_annotations_match_all_process_windows(prepared, tmp_path):
    import numpy as np
    from cloudvolume import CloudVolume
    from probe_em.review_objects import ReviewObjects
    from probe_em.starter_session import seed_review

    spec = importlib.util.spec_from_file_location('bundled_review_demo', ROOT/'probe-em/scripts/demo.py')
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    _, path = prepared
    windows, _ = read_windows(path)
    source = Path(windows[0]['overview_tracing'])
    prediction = CloudVolume((source/'prediction').as_uri(), fill_missing=True, progress=False)
    prompts = json.loads((source/'prompts.json').read_text())
    starter = json.loads((BUNDLE/'manifest.json').read_text())['starter_session']
    assert starter['method'] == 'overview_crop' and starter['source_layer'] == 'saem2_prediction'
    assert [entry['neuron'] for entry in starter['windows']] == [w['seed'] for w in windows[1:]]
    for window, counts in zip(windows[1:], starter['windows']):
        raw, resolution, offset = demo.load_local(Path(window['local_dir'])/'raw')
        output = tmp_path/f'neuron_{window["seed"]}'/'interactive'
        saved = seed_review(window['starter_session'], output, raw, offset, resolution, window['local_dir'])
        restored = ReviewObjects(output, raw.shape, offset, resolution, window['local_dir'])
        assert saved['neuron_id'] == counts['neuron'] == window['seed']
        assert len(restored.objects) == counts['objects'] == 1
        assert counts['positive'] == counts['negative'] == 0
        result = restored.objects[1]
        assert len(result['annotations']) == counts['boxes'] == 1
        meta = json.loads((result['folder']/'metadata.json').read_text())
        assert meta['preset'] == 'saem2-profile' and meta['active_decoder'] == 'P2'
        assert meta['method'] == starter['method'] and meta['source_layer'] == starter['source_layer']
        assert meta['source_method'] == starter['source_method'] == prompts['tracing']['method']
        assert meta['source_segment'] == window['seed']
        assert meta['source_box_ids'] == [counts['source_box_id']]
        neuron, x, y, z, x2, y2 = prompts['boxes'][counts['source_box_id']-1]
        assert neuron == window['seed']
        assert meta['source_boxes_xyxyz'] == [[x, y, x2, y2, z]]
        end = np.asarray(offset) + raw.shape
        box = [max(offset[0], x), max(offset[1], y), min(end[0], x2), min(end[1], y2), z]
        assert result['annotations'][0]['box'] == box
        assert counts['box_clipped_to_window'] == meta['box_clipped_to_window'] == (neuron == 30005)
        if neuron == 30005:
            assert x == 4097 and box == [4242, 2106, 4526, 2213, 1094]
        assert result['overview_example']
        assert set(saved['layers']) == {'raw', 'ground_truth', 'sam_object_001', 'saem2_boxes'}
        assert saved['position_native_xyz'] == window['position_xyz']
        assert saved['position_native_xyz'][2] == z + .5
        if neuron == 30003:
            from repro.emneuron.example import example
            section, volume = example()
            np.testing.assert_array_equal(section, raw[:, :, z-offset[2]].T)
            np.testing.assert_array_equal(volume, raw[176:416, 48:288, :30].T)
        assert saved['view']['crossSectionScale'] == window['cross_section_scale']
        assert saved['view']['projectionScale'] == window['projection_scale']
        target = CloudVolume(Path(window['label_layers']['ground_truth']).as_uri(), progress=False)
        low, high = map(np.asarray, (target.bounds.minpt, target.bounds.maxpt))
        inside = [i for i, (_, x0, y0, section, x1, y1) in enumerate(prompts['boxes'], 1)
                  if np.all([x0, y0, section] < high) and np.all([x1, y1, section+1] > low)]
        assert inside == meta['source_box_ids']
        assert not any(np.all(low <= point) and np.all(point < high) for _, *point in prompts['points'])
        crop = np.asarray(prediction[target.bounds])[..., 0]
        with np.load(result['folder']/'prediction.npz', allow_pickle=False) as data:
            np.testing.assert_array_equal(data['boxes_xyz'], [box])
            assert data['points_xyz'].shape == (0, 3)
            np.testing.assert_array_equal(data['frame_z'], np.arange(raw.shape[2]) + offset[2])
            assert data['mask_zyx'].any((1, 2)).all()
            np.testing.assert_array_equal(data['mask_zyx'].T.astype(np.uint32) * neuron, crop)


def test_nucleus_example_round_trip_keeps_merged_center_and_never_replaces_work(prepared, tmp_path):
    pytest.importorskip('neuroglancer')
    from types import SimpleNamespace
    from probe_em.nucleus_example import seed_nuclei_review
    from probe_em.nucleus_review import NucleusReview

    _, path = prepared
    windows, _ = read_windows(path)
    sample = windows[0]['nuclei_starter']
    raw = SimpleNamespace(shape=(2160, 2040, 1583), offset=(48, 72, 0))
    output = tmp_path/'interactive'
    assert seed_nuclei_review(sample, output, raw, 'local')
    review = NucleusReview(output, raw, 'local')
    assert len(review.items) == len(review.objects) == 599
    assert len(list(review.centers())) == 600
    assert 388 not in review.items and [p.object_id for p in review.items[475].merged] == [388]
    assert all(item.state == 'saved' and item.result['model_label'] == 'MicroSAM2 EM nuclei (Small)'
               for _, item in review.centers())
    work = (output/'nuclei.json').read_bytes()
    assert not seed_nuclei_review(sample, output, raw, 'other')
    assert (output/'nuclei.json').read_bytes() == work


@pytest.mark.parametrize('cached', [False, True])
def test_overview_nuclei_are_aligned_and_can_be_hidden_while_publishing(prepared, tmp_path, monkeypatch, cached):
    ng = pytest.importorskip('neuroglancer')
    import threading
    from types import SimpleNamespace
    import numpy as np
    from probe_em import nucleus_example

    _, path = prepared
    windows, _ = read_windows(path)
    sample = windows[0]['nuclei_starter']
    viewer = ng.Viewer()
    with viewer.txn() as state:
        state.dimensions = ng.CoordinateSpace(names=['x', 'y', 'z'], units='nm', scales=[8, 8, 30])
    session = SimpleNamespace(viewer=viewer, raw=SimpleNamespace(shape=np.array([8640, 8160, 1583])),
                              offset=np.array([192, 288, 0]), resolution=np.array([8, 8, 30]),
                              lock=threading.RLock(), closed=False, status=lambda message: None)
    started, release = threading.Event(), threading.Event()

    def publish(labels, directory):
        assert labels.shape == (2160, 2040, 1583) and len(labels.ids) == 599
        started.set()
        assert release.wait(20)

    monkeypatch.setattr(nucleus_example, 'write_label_volume', publish)
    url = 'precomputed://http://localhost/nuclei_saved'
    if cached:
        (tmp_path/'info').write_text('{}')
    example = nucleus_example.NucleiExample(session, sample, tmp_path, lambda directory: url)
    try:
        example.toggle()
        assert started.wait(30), example.error
        if cached:
            assert not example.status()['available'] and not viewer.volume_manager.volumes
            release.set()
            example.future.result(timeout=10)
            assert not example.error and example.status()['visible']
            assert viewer.state.layers['nuclei_saved'].source[0].url == url
            assert not viewer.volume_manager.volumes
            return
        assert example.status()['visible'] and example.status()['loading']
        layers = viewer.state.layers
        assert len(layers['nucleus_centers'].annotations) == 600
        assert len(layers['nuclei_saved'].segments) == 599
        volume, = viewer.volume_manager.volumes.values()
        np.testing.assert_array_equal(volume.voxel_offset, [48, 72, 0])
        np.testing.assert_allclose(volume.dimensions.scales, [32e-9, 32e-9, 30e-9], atol=1e-14)
        example.toggle()
        assert not example.status()['visible']
        release.set()
        example.future.result(timeout=10)
        assert not example.error and not example.status()['visible']
        assert viewer.state.layers['nuclei_saved'].source[0].url == url
        example.toggle()
        assert example.status()['visible'] and not example.status()['loading']
    finally:
        release.set()
        example.close()


def test_nuclei_option_needs_only_32nm_raw_and_keeps_process_reviews_separate(prepared, full_metadata):
    root, _ = prepared
    path = prepare_dataset('nuclei', root/'dataset', full_metadata)
    windows, initial = read_windows(path)
    item = windows[0]
    assert initial == 0 and len(windows) == 4
    assert windows[0]['segments'] == [30003, 30004, 30005]
    assert item['name'] == 'Fish-X LC-NE Test nuclei'
    assert item['review_mode'] == 'nuclei' and item['raw_resolution'] == [32, 32, 30]
    assert item['seg_path'] == str(path.parent/'zfishlc_lc')
    assert 'test_windows_path' not in item  # Box coordinates are recomputed on the 32 nm grid.
    assert 'overview_tracing' not in item
    assert item['image_layers'] == {} and item['label_layers'] == {}
    assert review_folder(root, item, 0, supplied_dataset=True) == root/'nuclei'
    assert review_folder(root, windows[1], 1, supplied_dataset=True) == root/'neuron_30003'
    # Other full-volume metadata is not needed for nuclei mode.
    for label in ('lc', 'lcpre', 'lcsyn'):
        (full_metadata/f'zfishlc_{label}/info').unlink()
    prepare_dataset('nuclei', root/'dataset', full_metadata)
    with pytest.raises(ValueError, match='requires --data-root'):
        prepare_dataset('nuclei', root/'dataset')


def test_32nm_overview_serves_filtered_metadata_without_modifying_the_source(full_metadata, tmp_path):
    import numpy as np
    from probe_em.precomputed_files import PrecomputedFiles
    from probe_em.overview import build_overview
    source = full_metadata/'zfishlc_raw'
    original = (source/'info').read_bytes()
    files = PrecomputedFiles(tmp_path/'cache')
    info = files.register('raw32', source, resolution=[32, 32, 30])
    served, _ = files.resolve('raw32/info')
    assert json.loads(served.read_text()) == info
    assert info['scales'][0]['resolution'] == [32, 32, 30] and len(info['scales']) == 4
    assert (source/'info').read_bytes() == original
    seg_info = json.loads((full_metadata/'zfishlc_lc/info').read_text())
    viewer, report = build_overview(dict(name='Nuclei overview', raw_path=str(source),
        seg_path=str(full_metadata/'zfishlc_lc')), [], info, seg_info,
        'precomputed://http://localhost/raw32', 'precomputed://http://localhost/lc')
    assert report['resolution_xyz_nm'] == [32, 32, 30]
    assert np.allclose(viewer.state.dimensions.scales, [32e-9, 32e-9, 30e-9], rtol=1e-6, atol=0)
    for scale in info['scales'][1:]:
        (source/scale['key']/'fixture').unlink()
    only32 = files.register('raw32_only', source, resolution=[32, 32, 30])
    assert [scale['resolution'] for scale in only32['scales']] == [[32, 32, 30]]
