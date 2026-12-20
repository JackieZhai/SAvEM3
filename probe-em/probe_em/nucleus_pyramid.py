"""Sparse, globally aligned segmentation scales for the Fish-X nucleus review."""
import itertools
import os

import numpy as np

from probe_em.nuclei import RESOLUTION


FACTORS = (1, 2, 4, 8)
_SIDE = 64
_BLOCK = [8, 8, 8]
_OCTANTS = tuple(tuple(slice(i, None, 2) for i in offset)
                 for offset in itertools.product((0, 1), repeat=3))


def _mode_2x(block, origin):
    """Vote on the absolute XYZ grid. Ties favor foreground, then the lowest ID."""
    # A partial pair at a dataset boundary has just one valid child. Repeating
    # it gives every in-bounds sample the same voting weight.
    pad = np.stack((origin % 2, (origin + block.shape) % 2), axis=1)
    if pad.any():
        block = np.pad(block.T, pad[::-1], mode='edge').T
    # Keep X contiguous and sort only cells that span a label boundary.
    cells = np.stack([block[region].T for region in _OCTANTS]).reshape(8, -1)
    mixed = np.flatnonzero(cells.min(axis=0) != cells.max(axis=0))
    result = cells[0]
    if mixed.size:
        votes = np.sort(cells[:, mixed], axis=0)
        winner = votes[0].copy()
        longest = run = np.ones(mixed.size, dtype=np.int8)
        for previous, label in zip(votes, votes[1:]):
            run = np.where(previous == label, run+1, 1)
            better = (run > longest) | ((run == longest) & (winner == 0))
            np.copyto(winner, label, where=better)
            longest = np.maximum(longest, run)
        result[mixed] = winner
    return result.reshape(tuple(n//2 for n in block.shape[::-1])).T


def _slices(start, end):
    return tuple(slice(a, b) for a, b in zip(start, end))


class LabelScale:
    """Stage a sparse scale and expose its pending chunks to the next coarser one."""

    def __init__(self, labels, directory, factor, revision):
        self.factor = factor
        self.origin = labels.offset//factor
        self.limit = (labels.offset + labels.shape + factor-1)//factor
        resolution = [n*factor for n in RESOLUTION]
        key = '_'.join(map(str, resolution)) + '-' + revision
        self.directory = directory/key
        if self.directory.is_symlink() or self.directory.resolve().parent != directory.resolve():
            raise ValueError('Invalid saved nucleus scale directory')
        self.info = dict(resolution=resolution, voxel_offset=self.origin.tolist(),
                         size=(self.limit-self.origin).tolist(), chunk_sizes=[[_SIDE]*3],
                         encoding='compressed_segmentation', compressed_segmentation_block_size=_BLOCK, key=key)
        self.pending = {}

    def chunk_count(self):
        if not self.directory.is_dir():
            return None
        with os.scandir(self.directory) as entries:
            return sum(e.is_file(follow_symlinks=False) and not e.name.startswith('.') and e.stat().st_size > 0
                       for e in entries)

    def _indices(self, low, high):
        first = (low-self.origin)//_SIDE
        last = (high-1-self.origin)//_SIDE
        return itertools.product(*(range(a, b+1) for a, b in zip(first, last)))

    def _chunk(self, index):
        start = self.origin + np.asarray(index)*_SIDE
        end = np.minimum(start+_SIDE, self.limit)
        return start, end, '_'.join(f'{a}-{b}' for a, b in zip(start, end))

    def _reduce(self, start, end):
        """Read at most 128 cubed finer voxels, including unchanged neighboring chunks."""
        from cloudvolume import chunks

        low, high = np.maximum(start*2, self.origin), np.minimum(end*2, self.limit)
        # On the Fish-X grid each finer chunk maps to a disjoint output region.
        # For odd offsets, a voting block can straddle two chunks. Assemble the
        # clipped neighborhood first so chunk seams cannot bias the vote.
        aligned = not np.any(self.origin % 2)
        block = np.zeros(end-start if aligned else high-low, np.uint32, order='F')
        for index in self._indices(low, high):
            a, b, name = self._chunk(index)
            path = self.pending.get(name, self.directory/name)
            if path is None or not path.is_file():
                continue
            data = chunks.decode(path.read_bytes(), self.info['encoding'], shape=tuple(b-a),
                                 dtype=np.uint32, block_size=_BLOCK)
            if aligned:
                block[_slices(a//2-start, (b+1)//2-start)] = _mode_2x(data, a)
            else:
                left, right = np.maximum(a, low), np.minimum(b, high)
                block[_slices(left-low, right-low)] = data[_slices(left-a, right-a)]
        return block if aligned else _mode_2x(block, low)

    def stage(self, work, labels, ids, finer):
        from cloudvolume import chunks

        indices = set()
        for key, low, high in zip(labels.source_ids, labels.starts, labels.ends):
            if key in ids:
                indices.update(self._indices(low//self.factor, (high+self.factor-1)//self.factor))
        folder = work/self.directory.name
        folder.mkdir()
        for i, index in enumerate(sorted(indices)):
            labels.scale_progress = (self.info['resolution'], i, len(indices))
            start, end, name = self._chunk(index)
            block = labels.read(start, end) if finer is None else finer._reduce(start, end)
            if not block.any():
                # Splitting a label can turn a previous foreground vote into background.
                self.pending[name] = None
                continue
            path = folder/name
            path.write_bytes(chunks.encode(block[..., None], self.info['encoding'], block_size=_BLOCK))
            self.pending[name] = path

    def publish(self):
        self.directory.mkdir(exist_ok=True)
        for name, path in self.pending.items():
            if path is None:
                (self.directory/name).unlink(missing_ok=True)
            else:
                path.replace(self.directory/name)
