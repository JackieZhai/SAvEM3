"""CloudVolume and HTTP interoperability of disk-backed nucleus layers."""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

import numpy as np
import pytest

CloudVolume = pytest.importorskip('cloudvolume').CloudVolume
DracoPy = pytest.importorskip('DracoPy')
pytest.importorskip('neuroglancer')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'probe-em'))
from probe_em.nuclei import RESOLUTION
from probe_em.nucleus_labels import NucleusLabels, write_label_volume
from probe_em.nucleus_mesh import NucleusPreview
from probe_em.nucleus_review import PackedMask
from probe_em.precomputed_files import PrecomputedFiles
from probe_em.window_browser import WindowCollection, serve_windows


@pytest.fixture
def labels():
    offset = np.array([53, 78, 16])
    z, y, x = np.indices((41, 47, 53))
    mask = ((z-20)/20)**2 + ((y-23)/23)**2 + ((x-26)/26)**2 <= 1
    obj = dict(mask=PackedMask(mask), offset=offset, center=offset+[26, 23, 20], center_id='center',
               color='#123456', mask_sha256=hashlib.sha256(mask).hexdigest())
    return NucleusLabels({65539: obj}, [152, 100, 91], [13, 52, 4])


def test_distant_merged_components_keep_the_gap_empty_at_all_mesh_levels(labels, tmp_path):
    obj = labels.objects[65539]
    shift = np.array([10000, 8000, 9000])
    part = dict(obj, object_id=27, center_id='second', center=obj['center']+shift, offset=obj['offset']+shift)
    combined = NucleusLabels({65539: dict(obj, merged=(part,))}, labels.shape+shift, labels.offset)
    write_label_volume(combined, tmp_path)
    disk = CloudVolume(tmp_path.as_uri(), fill_missing=True, progress=False)
    assert set(disk.info['nucleus_meshes']) == {'65539'}
    assert disk.info['nucleus_chunk_count'] <= 16
    for mip in range(4):
        disk.mip = mip
        for point, expected in [(obj['center'], 65539), (part['center'], 65539), (obj['center']+shift//2, 0)]:
            assert disk[tuple(slice(x, x+1) for x in point//(2**mip))].item() == expected
    for lod in range(disk.mesh.get_manifest(65539).num_lods):
        mesh = disk.mesh.get(65539, lod=lod)[65539]
        x = mesh.vertices[:, 0]/RESOLUTION[0]
        assert np.isfinite(x).all() and x.min() < 150 and x.max() > 10000
        assert np.ptp(x[mesh.faces], axis=1).max() < 60


def test_packed_rows_and_preview_slices_preserve_the_native_halo(labels, tmp_path):
    import neuroglancer
    obj = labels.objects[65539]
    packed = obj['mask']
    dense = np.asarray(packed)
    assert packed.bits.nbytes < dense.nbytes/6
    for region in [(slice(1, 4), slice(8, 39), slice(3, 52)), (0, 23, 26), (20, 23, -1),
                   (slice(None), 18, slice(48, 53)), (5, 23, slice(2, 50, 3))]:
        np.testing.assert_array_equal(packed[region], dense[region])
    for x in (dense.shape[2], -dense.shape[2]-1):
        with pytest.raises(IndexError):
            packed[0, 0, x]
    space = neuroglancer.CoordinateSpace(names=['x', 'y', 'z'], units='nm', scales=RESOLUTION)
    preview = NucleusPreview(dict(obj, folder=tmp_path), space)
    np.testing.assert_array_equal(preview.data[:, :, :], np.pad(dense.T, 1))
    np.testing.assert_array_equal(preview.data[8:37, 10:37, 21:40], dense.T[7:36, 9:36, 20:39])
    assert preview.mesh_report()['objects']['1']['triangles'] > 0
    packet = preview.get_object_mesh(1)
    count = int.from_bytes(packet[:4], 'little')
    vertices = np.frombuffer(packet, '<f4', count=3*count, offset=4).reshape(-1, 3)
    xyz = vertices/space.scales + preview.voxel_offset
    np.testing.assert_allclose(xyz.min(axis=0), obj['offset'], atol=1e-5)
    np.testing.assert_allclose(xyz.max(axis=0), obj['offset']+np.array(dense.shape[::-1]), atol=1e-5)
    original = next(tmp_path.glob('mesh/*/1.bin')).read_bytes()
    assert hashlib.sha256(original).hexdigest() == preview.result['mesh_sha256']
    assert packet[4+vertices.nbytes:] == original[4+vertices.nbytes:]
    assert not any(isinstance(v, bytes) for v in vars(preview).values())


def test_multiresolution_draco_round_trip_and_http_ranges(labels, tmp_path):
    root = tmp_path/'nuclei_saved'
    write_label_volume(labels, root)
    disk = CloudVolume(root.as_uri(), fill_missing=True, progress=False)
    assert disk.info['mesh'] == 'mesh'
    assert disk.mesh.meta.info['@type'] == 'neuroglancer_multilod_draco'
    key = 65539
    obj = labels.objects[key]
    manifest = disk.mesh.get_manifest(key)
    assert manifest.num_lods == 4
    np.testing.assert_array_equal(manifest.lod_scales, [1, 2, 4, 8])
    np.testing.assert_array_equal(manifest.grid_origin, obj['offset'])
    counts = []
    for lod in range(4):
        mesh = disk.mesh.get(key, lod=lod)[key]
        counts.append(len(mesh.faces))
        assert np.isfinite(mesh.vertices).all() and mesh.faces.max() < len(mesh.vertices)
        xyz = mesh.vertices/RESOLUTION-obj['offset']
        assert np.all(xyz >= 0) and np.all(xyz <= obj['mask'].shape[::-1])
        if lod == 0:
            np.testing.assert_array_equal(xyz.min(axis=0), [0, 0, 0])
            np.testing.assert_array_equal(xyz.max(axis=0), obj['mask'].shape[::-1])
    assert counts[0] > counts[1] > counts[2] > counts[3] > 0

    volumes = PrecomputedFiles(tmp_path/'cache')
    collection = WindowCollection([dict(name='Nuclei')], lambda *args: None)
    server, url = serve_windows(collection, volumes=volumes)
    try:
        source = volumes.publish(url, root)
        assert source != volumes.publish(url, root)
        base = source.removeprefix('precomputed://')
        with urllib.request.urlopen(base+'/info') as response:
            assert json.load(response)['mesh'] == 'mesh'
        lengths = [int(x[0]) for x in manifest.fragment_offsets]
        start, end = sum(lengths[:-1]), sum(lengths)-1
        request = urllib.request.Request(f'{base}/mesh/{key}', headers={'Range': f'bytes={start}-{end}'})
        with urllib.request.urlopen(request) as response:
            assert response.status == 206
            assert response.headers['Content-Range'] == f'bytes {start}-{end}/{sum(lengths)}'
            data = response.read()
        assert len(data) == lengths[-1] and len(DracoPy.decode(data).faces) == counts[-1]
        assert not list(volumes.cache.iterdir())
    finally:
        server.shutdown()
        server.server_close()
        collection.close()


@pytest.mark.parametrize('shape', [(1, 1, 1), (6, 6, 6), (17, 16, 15), (49, 31, 9)])
def test_small_solid_masks_only_publish_cheaper_levels(shape, tmp_path):
    root = tmp_path/'nuclei_saved'
    mask = np.ones(shape, bool)
    offset = np.array([4, -18, 19])
    obj = dict(mask=PackedMask(mask), offset=offset, center=offset+np.array(shape[::-1])//2,
               center_id='point', color='#321456', mask_sha256=hashlib.sha256(mask).hexdigest())
    write_label_volume(NucleusLabels({19: obj}, np.array(shape[::-1])+8, offset-2), root)
    disk = CloudVolume(root.as_uri(), fill_missing=True, progress=False)
    manifest = disk.mesh.get_manifest(19)
    assert 1 <= manifest.num_lods <= 4
    sizes = [len(disk.mesh.get(19, lod=i)[19].faces) for i in range(manifest.num_lods)]
    assert sizes[-1] > 0 and all(a > b for a, b in zip(sizes, sizes[1:]))


def test_reload_reuses_meshes_and_recovers_missing_or_truncated_files(labels, tmp_path, monkeypatch):
    from probe_em import nucleus_labels
    root = tmp_path/'nuclei_saved'
    write_label_volume(labels, root)
    calls = []
    encode = nucleus_labels.write_mesh

    def record(*args):
        calls.append(args[1])
        return encode(*args)

    monkeypatch.setattr(nucleus_labels, 'write_mesh', record)
    write_label_volume(labels, root)
    assert not calls
    (root/'mesh/65539.index').unlink()
    write_label_volume(labels, root)
    (root/'mesh/65539').write_bytes(b'')
    write_label_volume(labels, root)
    assert calls == [65539, 65539]
    assert CloudVolume(root.as_uri(), progress=False).mesh.get_manifest(65539).num_lods == 4
