"""Disk-backed nucleus previews and unsharded Neuroglancer multiresolution meshes."""
import hashlib

import neuroglancer
from neuroglancer.local_volume import InvalidObjectIdForMesh
import numpy as np

from probe_em.meshes import MeshVolume
from probe_em.nuclei import RESOLUTION


_BITS = 16
_MAX_VERTEX = (1 << _BITS) - 1
_DIMENSIONS = neuroglancer.CoordinateSpace(names=['x', 'y', 'z'], units='nm', scales=RESOLUTION)
MESH_INFO = {
    '@type': 'neuroglancer_multilod_draco',
    'vertex_quantization_bits': _BITS,
    'lod_scale_multiplier': 1,
    'transform': np.diag([*RESOLUTION, 1])[:3].ravel().tolist(),
}


def _cached_packet(result):
    """Reuse the original surface only when its checksum matches the prediction."""
    expected = result.get('mesh_sha256')
    if expected:
        for path in (result['folder']/'mesh').glob('*/1.bin'):
            packet = path.read_bytes()
            if hashlib.sha256(packet).hexdigest() == expected:
                return packet
    return None


def _surface(mask, *, simplify=True):
    # A background halo closes the surface even for a tight, solid crop.
    padded = np.pad(np.asarray(mask), 1).view(np.uint8)
    options = {} if simplify else {'max_quadrics_error': -1}
    volume = neuroglancer.LocalVolume(padded.T, dimensions=_DIMENSIONS, volume_type='segmentation',
                                     mesh_options=options)
    return volume.get_object_mesh(1)


class _PreviewData:
    """Expose the packed ZYX mask as a padded, sliceable uint8 XYZ array."""

    dtype = np.dtype('uint8')

    def __init__(self, mask):
        self.mask = mask
        self.shape = tuple(n+2 for n in mask.shape[::-1])

    def __getitem__(self, region):
        start, end, _ = np.array([s.indices(n) for s, n in zip(region, self.shape)]).T
        output = np.zeros(end-start, self.dtype)
        lo, hi = np.maximum(1, start), np.minimum(np.subtract(self.shape, 1), end)
        if np.all(hi > lo):
            dest = tuple(slice(a, b) for a, b in zip(lo-start, hi-start))
            source = tuple(slice(a-1, b-1) for a, b in zip(lo, hi))
            output[dest] = self.mask[source[::-1]].T
        return output


class NucleusPreview(neuroglancer.LocalVolume):
    """Read mesh packets on demand. Keep neither native generators nor packet bytes."""

    def __init__(self, result, dimensions):
        self.result = result
        self._report = None
        super().__init__(_PreviewData(result['mask']), dimensions=dimensions, volume_type='segmentation',
                         voxel_offset=np.asarray(result['offset'], dtype=np.int64)-1)

    def mesh_report(self):
        if self._report is None:
            data = np.pad(np.asarray(self.result['mask']), 1).view(np.uint8)
            volume = MeshVolume(data.T, dimensions=self.dimensions, voxel_offset=self.voxel_offset,
                                mesh_cache=self.result['folder']/'mesh')
            self._report = volume.precompute_meshes([1])
            self.result['mesh_sha256'] = self._report['objects']['1']['sha256']
        return self._report

    def get_object_mesh(self, object_id):
        if int(object_id) != 1:
            raise InvalidObjectIdForMesh()
        # Native packets put voxel centers at integer coordinates. The label
        # grid uses half-integers. Translate the response, leaving the cache intact.
        packet = bytearray(_cached_packet(self.result) or _surface(self.result['mask']))
        points = _vertices(packet)
        points += .5*self.dimensions.scales
        return bytes(packet)


def _reduce(mask):
    """Majority-pool pairs of neighboring voxels, including odd-sized boundary blocks."""
    counts = mask.view(np.uint8)
    sizes = []
    for axis, n in enumerate(mask.shape):
        starts = np.arange(0, n, 2)
        counts = np.add.reduceat(counts, starts, axis=axis, dtype=np.uint8)
        sizes.append(np.diff(np.append(starts, n)))
    threshold = sizes[0][:, None, None] * sizes[1][None, :, None] * sizes[2]
    pooled = 2*counts >= threshold
    return pooled if pooled.any() else counts == counts.max()


def _vertices(packet):
    count = int.from_bytes(packet[:4], 'little')
    return np.frombuffer(packet, '<f4', count=3*count, offset=4).reshape(-1, 3)


def _geometry(packet):
    vertices = _vertices(packet)
    faces = np.frombuffer(packet, '<u4', offset=4+vertices.nbytes).reshape(-1, 3)
    return vertices, faces


def _compact_parts(parts):
    """Mesh touching masks together. Keep distant crops separate to bound memory."""
    compact = []
    for offset, mask in parts:
        start = np.asarray(offset, dtype=np.int64)
        end = start + mask.shape[::-1]
        i = 0
        while i < len(compact):
            other, data = compact[i]
            stop = other + data.shape[::-1]
            low, high = np.minimum(start, other), np.maximum(end, stop)
            if (np.any(start > stop) or np.any(other > end) or np.prod(high-low) > 64*1024**2):
                i += 1
                continue
            # A common binary crop removes the internal surface along a split.
            combined = np.zeros((high-low)[::-1], bool)
            for corner, part in ((start, mask), (other, data)):
                pos = (corner-low)[::-1]
                combined[tuple(slice(a, a+n) for a, n in zip(pos, part.shape))] |= np.asarray(part)
            compact.pop(i)
            start, end, mask = low, high, combined
            i = 0
        compact.append((start, mask))
    return compact


def _level_geometry(parts, current, origin, *, simplify, cached=None):
    """Combine surfaces in one XYZ coordinate system without filling any gaps."""
    vertices, triangles = [], []
    count = 0
    for (offset, full), mask in zip(parts, current):
        points, faces = _geometry(cached or _surface(mask, simplify=simplify))
        # Remove the halo and place voxel centers at i+0.5. Coarse grids
        # span the same physical box even for nondivisible dimensions.
        scale = np.divide(full.shape[::-1], mask.shape[::-1])
        vertices.append((points/_DIMENSIONS.scales-.5)*scale + (offset-origin))
        triangles.append(faces+count if count else faces)
        count += len(points)
    if len(vertices) == 1:
        return vertices[0], triangles[0]
    return np.concatenate(vertices), np.concatenate(triangles)


def _coarser(masks):
    return [_reduce(mask) if min(mask.shape) >= 6 else mask for mask in masks]


def provisional_mesh(parts, offset):
    """Serve a lightweight surface while the precomputed dataset is being published."""
    parts = _compact_parts(parts)
    current = [np.asarray(mask) for _, mask in parts]
    points, faces = _level_geometry(parts, _coarser(_coarser(current)), offset, simplify=False)
    xyz = np.asarray(points*_DIMENSIONS.scales, '<f4')
    return len(xyz).to_bytes(4, 'little') + xyz.tobytes() + np.asarray(faces, '<u4').tobytes()


def write_mesh(directory, key, result, parts):
    """Write one independently range-addressable Draco fragment per level per nucleus.

    A compact nucleus fits inside a single finest octree cell. Coarser levels
    occupy its ancestors' first octant. No triangle crosses a child boundary.
    Coordinates are absolute voxels transformed to nanometers by mesh/info.
    """
    import DracoPy
    from cloudvolume.datasource.precomputed.mesh.multilod import MultiLevelPrecomputedMeshManifest

    parts = _compact_parts(parts)
    origin = np.min([offset for offset, _ in parts], axis=0)
    size = np.max([offset + mask.shape[::-1] for offset, mask in parts], axis=0) - origin
    # Power-of-two spacing exactly represents the native half-voxel lattice.
    # Leave headroom so the last point cannot round into a neighboring octant.
    spacing = np.exp2(np.ceil(np.log2((size+8)/_MAX_VERTEX)))
    sizes = []
    current = [np.asarray(mask) for _, mask in parts]
    reusable = len(parts) == 1 and parts[0][1] is result['mask']
    previous_faces = np.inf
    with (directory/str(key)).open('wb') as stream:
        for level in range(4):
            cached = _cached_packet(result) if level == 0 and reusable else None
            xyz, faces = _level_geometry(parts, current, origin, simplify=level == 0, cached=cached)
            # A tiny, flat-sided mask can have fewer triangles at its simplified
            # native level than after pooling. Avoid advertising a costlier LOD.
            if len(faces) >= previous_faces:
                xyz, faces = _level_geometry(parts, current, origin, simplify=True)
                if len(faces) >= previous_faces:
                    break
            previous_faces = len(faces)
            quantized = np.rint(xyz / (spacing * 2**level))
            if not len(faces) or not np.all((quantized >= 0) & (quantized <= _MAX_VERTEX)):
                raise ValueError(f'Invalid mesh geometry for nucleus {key}, level {level}')
            data = DracoPy.encode(quantized.astype(np.uint32), faces, compression_level=7)
            stream.write(data)
            sizes.append(len(data))
            if level == 3 or all(min(mask.shape) < 6 for mask in current):
                break
            current = _coarser(current)
    levels = len(sizes)
    manifest = MultiLevelPrecomputedMeshManifest(
        segment_id=key, chunk_shape=spacing*_MAX_VERTEX, grid_origin=origin,
        num_lods=levels, lod_scales=[2**i for i in range(levels)], vertex_offsets=np.zeros((levels, 3)),
        num_fragments_per_lod=[1]*levels, fragment_positions=[[[0, 0, 0]]]*levels,
        fragment_offsets=sizes)
    encoded = manifest.to_binary()
    (directory/f'{key}.index').write_bytes(encoded)
    return dict(levels=levels, bytes=sum(sizes), index_bytes=len(encoded))
