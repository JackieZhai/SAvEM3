from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'probe-em' / 'scripts'))
import cache_regions as regions
from compare_alignment import compare


def test_region_manifest_checks_names_bounds_and_overlap():
    first = {'name': 'left', 'offset': [10, 4, 8], 'shape': [3, 5, 6]}
    adjacent = dict(first, name='right', offset=[13, 4, 8])
    regions.validate_regions([first, adjacent])
    with pytest.raises(ValueError, match='overlap'):
        regions.validate_regions([first, dict(adjacent, offset=[12, 4, 8])])
    with pytest.raises(ValueError, match='unique'):
        regions.validate_regions([first, dict(adjacent, name='left')])
    for name in ('', '..', '../unsafe', r'..\unsafe'):
        with pytest.raises(ValueError, match='simple'):
            regions.validate_regions([dict(first, name=name)])
    for size in ([1, 0, 3], [3, 4], [512, 512, 512], [1.5, 2, 3]):
        with pytest.raises(ValueError, match='bounds'):
            regions.validate_regions([dict(first, shape=size)])
    with pytest.raises(ValueError, match='nonempty'):
        regions.validate_regions([])


def test_seed_selection_uses_geometry_and_physical_offsets():
    labels = np.zeros((120, 120, 60), np.uint64)
    labels[40:50, 45:55, 20:40] = 2**63 + 7
    labels[:35, 60:70, 20:40] = 9
    resolution, offset = np.array([20, 20, 50]), np.array([100, 200, 300])
    skeletons = {}
    for label, points in ((2**63+7, [[45, 50, 22], [45, 50, 37]]),
                          (9, [[26, 65, 25], [28, 65, 35]])):
        skeletons[str(label)] = {'vertices': ((np.array(points) + offset) * resolution).tolist(),
                                 'edges': [[0, 1]]}
    seed, report = regions.select_seed(labels, skeletons, resolution, offset)
    assert seed == 2**63+7
    assert report['candidate_count'] == 2 and not report['seed_touches_roi_boundary']
    assert report['interior_endpoint_count'] == 2
    with pytest.raises(ValueError, match='No suitable'):
        regions.select_seed(labels, {}, resolution, offset)


def test_cache_reuse_verifies_content_and_coordinates(tmp_path):
    pytest.importorskip('cloudvolume')
    from export_savem3 import export_bundle
    region = {'name': 'small', 'offset': [10, 20, 30], 'shape': [12, 8, 4]}
    raw = np.arange(384, dtype=np.uint16).reshape(4, 8, 12).astype(np.uint8)
    labels = np.full(raw.shape, 2**63+7, np.uint64)
    directory = tmp_path / 'small'
    export_bundle(raw, labels, directory / 'cache', [8, 8, 30], region['offset'])
    sources = ('file:///raw', 'file:///seg')
    report = {'region': region, 'sources': {'raw': sources[0], 'seg': sources[1], 'mip': 0},
              'resolution_xyz_nm': [8, 8, 30], 'sha256_decoded_xyz': {
                  'raw': regions.array_hash(raw.transpose(2, 1, 0)),
                  'seg': regions.array_hash(labels.transpose(2, 1, 0))}}
    regions.write_json(directory / 'region.json', report)
    assert regions.prepare_region(tmp_path, region, *sources) == report
    with pytest.raises(ValueError, match='provenance'):
        regions.prepare_region(tmp_path, region, 'file:///other', sources[1])
    report['sha256_decoded_xyz']['raw'] = 'invalid'
    regions.write_json(directory / 'region.json', report)
    with pytest.raises(ValueError, match='checksum/coordinates changed'):
        regions.prepare_region(tmp_path, region, *sources)


def test_alignment_sanity_check_uses_global_coordinates_and_shared_support():
    pytest.importorskip('cv2')
    from probe_em.z_align import ZAffineField
    texture = np.random.default_rng(7).integers(0, 256, (64, 64), dtype=np.uint8)
    raw = np.stack([np.roll(texture, 3*index, axis=0) for index in range(3)], axis=2)
    matrices = {30+index: np.array([[1., 0., -3*index], [0., 1., 0.], [0., 0., 1.]])
                for index in range(3)}
    field = ZAffineField(30, 32, matrices, 30, [100, 200, 164, 264])
    report = compare(raw, np.zeros_like(raw), [8, 8, 30], [100, 200, 30],
                     {'unregistered': None, 'ecc': field})
    assert report['mean_ncc']['ecc'] > 0.99 and report['mean_ncc']['unregistered'] < 0.1
    assert len(report['pairs']) == 2
