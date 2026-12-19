"""Sparse nucleus label scales, incremental confirmation and repair."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

CloudVolume = pytest.importorskip('cloudvolume').CloudVolume
pytest.importorskip('neuroglancer')
pytest.importorskip('DracoPy')

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'probe-em'))
from probe_em.nucleus_labels import NucleusLabels, write_label_volume
from probe_em.nucleus_pyramid import _mode_2x
from probe_em.nucleus_review import PackedMask


def _box(key, offset, size):
    mask = np.ones(size[::-1], bool)
    return dict(mask=PackedMask(mask), offset=np.array(offset), center=np.array(offset)+np.array(size)//2,
                center_id=str(key), color='#102030', mask_sha256=hashlib.sha256(mask).hexdigest())


def _info(root):
    return json.loads((root/'info').read_text())


def _contents(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def _reference(data, origin):
    """Vote on the in-bounds portion of each cell, independent of the chunk layout."""
    shape = np.array(data.shape)
    first = origin//2
    result = np.empty((origin+shape+1)//2-first, np.uint32)
    for index in np.ndindex(result.shape):
        low = 2*(first+index)-origin
        region = tuple(slice(max(0, v), v+2) for v in low)
        votes = Counter(data[region].ravel())
        result[index] = min(votes, key=lambda k: (-votes[k], k == 0, k))
    return result, first


def _check_scales(root, labels):
    cv = CloudVolume(root.as_uri(), fill_missing=True, progress=False)
    assert list(cv.available_mips) == [0, 1, 2, 3]
    data = labels[:, :, :]
    origin = labels.offset
    for level, resolution in enumerate([[32, 32, 30], [64, 64, 60], [128, 128, 120], [256, 256, 240]]):
        cv.mip = level
        if level:
            data, origin = _reference(data, origin)
        np.testing.assert_array_equal(cv.resolution, resolution)
        np.testing.assert_array_equal(cv.bounds.minpt, origin)
        np.testing.assert_array_equal(cv.shape[:3], data.shape)
        assert cv.info['scales'][level]['encoding'] == 'compressed_segmentation'
        np.testing.assert_array_equal(cv[cv.bounds][..., 0], data)


def test_vote_respects_background_ties_and_full_uint32_ids():
    high = 2**32-1
    cells = [[0]*5+[91]*3, [0]*4+[high]*4, [high]*4+[41]*4,
             [8]*3+[0]*3+[9]*2, [8, 41, 5, 6, 4, 9, 0, high]]
    block = np.array(cells, np.uint32).reshape(-1, 2, 2)
    np.testing.assert_array_equal(_mode_2x(block, np.zeros(3, int))[:, 0, 0], [0, high, 41, 8, 4])


@pytest.mark.parametrize('offset', [(48, 72, 0), (3, -5, 7)])
def test_absolute_grid_and_partial_blocks_across_chunk_seams(tmp_path, offset):
    low = np.array(offset)
    objects = {2: _box(2, low, [2, 4, 3]), 65539: _box(65539, low+[58, 2, 1], [16, 8, 5]),
               51: _box(51, low+[120, 4, 4], [19, 9, 7])}
    labels = NucleusLabels(objects, [139, 13, 11], low)
    write_label_volume(labels, tmp_path)
    _check_scales(tmp_path, labels)


def test_upgrade_repair_and_noop_reopen_keep_native_labels_and_meshes(tmp_path, monkeypatch):
    labels = NucleusLabels({15: _box(15, [8, 0, 2], [15, 11, 8])}, [32, 19, 16], [0, 0, 0])
    write_label_volume(labels, tmp_path)
    original = _contents(tmp_path)
    legacy = _info(tmp_path)
    for scale in legacy['scales'][1:]:
        shutil.rmtree(tmp_path/scale['key'])
    legacy['scales'] = legacy['scales'][:1]
    del legacy['nucleus_chunk_counts']
    (tmp_path/'info').write_text(json.dumps(legacy))
    monkeypatch.setattr(labels, 'read', lambda *args: pytest.fail('Native labels were regenerated'))
    monkeypatch.setattr('probe_em.nucleus_labels.write_mesh', lambda *args: pytest.fail('Mesh was regenerated'))
    write_label_volume(labels, tmp_path)
    assert _contents(tmp_path) == original
    second = tmp_path/_info(tmp_path)['scales'][2]['key']
    next(second.iterdir()).unlink()
    write_label_volume(labels, tmp_path)
    assert _contents(tmp_path) == original
    next(second.iterdir()).write_bytes(b'')
    write_label_volume(labels, tmp_path)
    assert _contents(tmp_path) == original
    monkeypatch.setattr('probe_em.nucleus_pyramid.LabelScale.stage', lambda *args: pytest.fail('Unexpected write'))
    write_label_volume(labels, tmp_path)


def test_append_reads_unchanged_neighbors_and_stages_all_levels_before_publication(tmp_path, monkeypatch):
    objects = {1: _box(1, [26, 3, 0], [19, 7, 7]), 4: _box(4, [710, 0, 0], [10, 7, 8])}
    shape = [725, 11, 10]
    write_label_volume(NucleusLabels(objects, shape, [0, 0, 0]), tmp_path)
    old = _contents(tmp_path)
    scales = _info(tmp_path)['scales']
    distant = [max((tmp_path/s['key']).iterdir(), key=lambda p: int(p.name.split('-')[0])) for s in scales]
    times = [p.stat().st_mtime_ns for p in distant]
    objects[7] = _box(7, [109, 2, 1], [25, 7, 7])
    labels = NucleusLabels(objects, shape, [0, 0, 0])
    from probe_em.nucleus_pyramid import LabelScale
    reduce = LabelScale._reduce

    def interrupt(self, *args):
        if self.factor == 4:
            raise OSError('Interrupted last scale')
        return reduce(self, *args)

    with monkeypatch.context() as patch:
        patch.setattr(LabelScale, '_reduce', interrupt)
        with pytest.raises(OSError, match='last scale'):
            write_label_volume(labels, tmp_path)
    assert _contents(tmp_path) == old
    write_label_volume(labels, tmp_path)
    assert _info(tmp_path)['scales'] == scales
    assert [p.stat().st_mtime_ns for p in distant] == times
    _check_scales(tmp_path, labels)


def test_new_overlap_can_remove_a_previously_nonempty_coarse_chunk(tmp_path):
    objects = {1: _box(1, [0, 0, 0], [2, 2, 1])}
    objects[1]['center'] = np.array([0, 0, 0])
    write_label_volume(NucleusLabels(objects, [2]*3, [0]*3), tmp_path)
    assert _info(tmp_path)['nucleus_chunk_counts'] == [1, 1, 1, 1]
    objects[2] = _box(2, [1, 0, 0], [1, 2, 1])
    objects[2]['center'] = np.array([1, 0, 0])
    labels = NucleusLabels(objects, [2]*3, [0]*3)
    write_label_volume(labels, tmp_path)
    assert _info(tmp_path)['nucleus_chunk_counts'] == [1, 0, 0, 0]
    _check_scales(tmp_path, labels)
