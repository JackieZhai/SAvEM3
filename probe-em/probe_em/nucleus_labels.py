"""Sparse instance labels for confirmed nuclei on the native overview grid."""
import itertools
import json
import os
from pathlib import Path
import re
import tempfile
import uuid

import neuroglancer
from neuroglancer.local_volume import InvalidObjectIdForMesh
import numpy as np

from probe_em.nuclei import RESOLUTION
from probe_em.nucleus_workers import nucleus_volume
from probe_em.review_objects import write_json


SAVED = 'nuclei_saved'
_CHUNK = np.array([64, 64, 64])
_FORMAT = 'probe-em-nucleus-labels-v1'


def _zyx(low, high):
    return tuple(slice(a, b) for a, b in zip(low, high))[::-1]


class NucleusLabels:
    """Immutable uint32 XYZ array backed by the confirmed ZYX crops.

    Only intersections need a tie-break. Each voxel belongs to the closest
    covering center voxel in physical space. Equal distances favor the lower ID.
    Original predictions remain available for review and binary union export.
    """

    dtype = np.dtype('uint32')

    def __init__(self, objects, shape, offset):
        self.shape = tuple(map(int, shape))
        self.offset = np.asarray(offset, dtype=np.int64)
        self.ids = tuple(sorted(objects))
        if not self.ids or self.ids[0] < 1 or self.ids[-1] > np.iinfo(self.dtype).max:
            raise ValueError('Saved nuclei require positive uint32 IDs')
        self.objects = {key: objects[key] for key in self.ids}
        self.masks = {key: obj['mask'] for key, obj in self.objects.items()}
        self.starts = np.array([obj['offset'] for obj in self.objects.values()], dtype=np.int64)
        self.ends = self.starts + [mask.shape[::-1] for mask in self.masks.values()]
        centers = np.floor([obj['center'] for obj in self.objects.values()]).astype(np.int64)
        if len(set(map(tuple, centers))) != len(centers):
            raise ValueError('Two nuclei share a center voxel. Move one center before confirming.')
        for i, (start, end) in enumerate(zip(self.starts, self.ends)):
            for j in self._intersections(start, end, i):
                self._split(j, i, centers)
        for mask in self.masks.values():
            mask.setflags(write=False)

    def _intersections(self, start, end, limit=None):
        return np.flatnonzero(np.all((self.starts[:limit] < end) & (self.ends[:limit] > start), axis=1))

    def _split(self, i, j, centers):
        low = np.maximum(self.starts[i], self.starts[j])
        high = np.minimum(self.ends[i], self.ends[j])
        # Bound the temporary coordinate arrays even when two large masks coincide.
        depth = max(1, min(8, 262144 // int(np.prod(high[:2]-low[:2]))))
        for z in range(low[2], high[2], depth):
            start, end = low.copy(), high.copy()
            start[2], end[2] = z, min(z + depth, high[2])
            a, b = (self.masks[self.ids[k]][_zyx(start-self.starts[k], end-self.starts[k])] for k in (i, j))
            overlap = a & b
            if not overlap.any():
                continue
            xyz = np.column_stack(np.nonzero(overlap)[::-1]) + start
            first, second = (np.square((xyz-centers[k])*RESOLUTION).sum(axis=1) for k in (i, j))
            for k, remove in ((i, first > second), (j, second >= first)):
                if not remove.any():
                    continue
                key = self.ids[k]
                if self.masks[key] is self.objects[key]['mask']:
                    self.masks[key] = self.masks[key].copy()
                local = xyz[remove] - self.starts[k]
                self.masks[key][tuple(local.T[::-1])] = False

    def read(self, start, end):
        """Read an absolute, half-open XYZ box without allocating the whole overview."""
        start, end = np.asarray(start), np.asarray(end)
        if (np.any(start < self.offset) or np.any(end > self.offset+self.shape) or np.any(end < start)):
            raise ValueError('Nucleus label request outside the overview')
        output = np.zeros((end-start)[::-1], dtype=self.dtype)
        for i in self._intersections(start, end):
            origin = self.starts[i]
            lo, hi = np.maximum(start, origin), np.minimum(end, self.ends[i])
            mask = self.masks[self.ids[i]][_zyx(lo-origin, hi-origin)]
            output[_zyx(lo-start, hi-start)][mask] = self.ids[i]
        return output.T

    def __getitem__(self, key):
        # LocalVolume requests contiguous boxes and applies downsampling separately.
        if len(key) != 3 or any(not isinstance(s, slice) or s.step not in (1, None) for s in key):
            raise IndexError('Use three contiguous XYZ slices')
        start, end, _ = zip(*(s.indices(n) for s, n in zip(key, self.shape)))
        return self.read(self.offset + start, self.offset + np.maximum(start, end))

    def chunks(self, ids):
        indices = set()
        for key, start, end in zip(self.ids, self.starts, self.ends):
            if key in ids:
                first, last = (start-self.offset)//_CHUNK, (end-self.offset-1)//_CHUNK
                indices.update(itertools.product(*(range(a, b+1) for a, b in zip(first, last))))
        for index in sorted(indices):
            start = self.offset + index*_CHUNK
            yield start, np.minimum(start+_CHUNK, self.offset+self.shape)


class NucleusLabelVolume(neuroglancer.LocalVolume):
    """Serve one label source, with each cached crop mesh in the shared coordinate frame."""

    def __init__(self, labels, volumes, dimensions):
        super().__init__(labels, dimensions=dimensions, voxel_offset=labels.offset, volume_type='segmentation',
                         max_voxels_per_chunk_log2=16, max_downsampling=64)
        self.labels = labels
        self.meshes = {}
        for key, obj in labels.objects.items():
            mask = labels.masks[key]
            self.meshes[key] = (volumes[key] if mask is obj['mask']
                                else nucleus_volume(dict(obj, mask=mask), dimensions))

    def get_object_mesh(self, object_id):
        volume = self.meshes.get(int(object_id))
        if volume is None:
            raise InvalidObjectIdForMesh()
        # A mesh packet starts with a vertex count followed by local XYZ positions
        # in meters. Translate a copy so the original cached mesh stays reusable.
        packet = bytearray(volume.get_object_mesh(1))
        count = int.from_bytes(packet[:4], 'little')
        points = np.frombuffer(packet, '<f4', count=3*count, offset=4).reshape(-1, 3)
        points += (volume.voxel_offset-self.voxel_offset)*self.dimensions.scales
        return bytes(packet)


def _chunk_count(directory):
    with os.scandir(directory) as entries:
        return sum(entry.is_file(follow_symlinks=False) and not entry.name.startswith('.') for entry in entries)


def write_label_volume(labels, directory):
    """Materialize a sparse precomputed volume. Only added masks can change existing labels."""
    from cloudvolume import chunks

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'info'
    index = {str(key): dict(color=obj['color'], center_id=obj['center_id'], point_xyz=obj['center'].tolist(),
                            mask_sha256=obj['mask_sha256'], voxel_offset_xyz=obj['offset'].tolist())
             for key, obj in labels.objects.items()}
    scale = dict(resolution=RESOLUTION, voxel_offset=labels.offset.tolist(), size=list(labels.shape),
                 chunk_sizes=[_CHUNK.tolist()], encoding='compressed_segmentation',
                 compressed_segmentation_block_size=[8, 8, 8])
    try:
        previous = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        previous = {}
    old = previous.get('nucleus_labels', {})
    existing = (previous.get('scales') or [{}])[0]
    key = existing.get('key', '')
    incremental = (previous.get('format') == _FORMAT and re.fullmatch('32_32_30-[0-9a-f]{32}', key)
                   and all(existing.get(k) == v for k, v in scale.items())
                   and all(index.get(k) == v for k, v in old.items()))
    scale['key'] = key if incremental else '32_32_30-' + uuid.uuid4().hex
    target = directory/scale['key']
    if target.resolve().parent != directory.resolve() or target.is_symlink():
        raise ValueError('Invalid saved nucleus scale directory')
    target.mkdir(exist_ok=True)
    changed = set(labels.ids)
    if incremental and previous.get('nucleus_chunk_count') == _chunk_count(target):
        changed.difference_update(map(int, old))
        if not changed:
            return
    # Encode the full batch before touching the last readable volume. The info
    # file marks completion. Interrupted commits rebuild from the review masks.
    with tempfile.TemporaryDirectory(dir=directory) as work:
        for start, end in labels.chunks(changed):
            block = labels.read(start, end)
            if not block.any():
                continue
            name = '_'.join(f'{a}-{b}' for a, b in zip(start, end))
            (Path(work)/name).write_bytes(chunks.encode(block[..., None], 'compressed_segmentation', block_size=[8]*3))
        if incremental:
            path.unlink()
        for temporary in list(Path(work).iterdir()):
            temporary.replace(target/temporary.name)
        write_json(path, dict(type='segmentation', data_type='uint32', num_channels=1, scales=[scale],
                              format=_FORMAT, nucleus_labels=index, nucleus_chunk_count=_chunk_count(target)))
