"""Persist the nucleus queue, cropped masks and sparse binary unions."""
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import uuid

import numpy as np

from probe_em.model_catalog import prediction_label
from probe_em.nuclei import RESOLUTION
from probe_em.propagation import check_cancelled
from probe_em.review_objects import object_color, write_json


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class PackedMask:
    """Keep immutable ZYX predictions at one bit per voxel. Decode only requested rows."""

    def __init__(self, mask):
        self.shape = mask.shape
        self.bits = np.packbits(mask, axis=2, bitorder='little')
        self.bits.setflags(write=False)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, region):
        z, y, x = region
        if isinstance(x, (int, np.integer)):
            if x < 0:
                x += self.shape[2]
            if not 0 <= x < self.shape[2]:
                raise IndexError('Mask coordinate outside the crop')
            return (self.bits[z, y, x//8] & (1 << (x % 8))) != 0
        start, stop, step = x.indices(self.shape[2])
        if step != 1:
            return np.asarray(self)[region]
        rows = self.bits[z, y, start//8:(stop+7)//8]
        block = np.unpackbits(rows, axis=-1, bitorder='little').view(bool)
        return block[..., start % 8:start % 8 + max(0, stop-start)]

    def __array__(self, dtype=None, copy=None):
        result = np.unpackbits(self.bits, axis=2, count=self.shape[2], bitorder='little').view(bool)
        return result if dtype is None else result.astype(dtype, copy=False)

    def copy(self):
        return np.asarray(self)


@dataclass(frozen=True, eq=False)
class Nucleus:
    """Identity and color are allocated on placement, independent of completion order."""
    object_id: int
    center_id: str
    point: tuple
    color: str
    state: str = 'waiting'
    result: dict | None = None
    detail: str = ''

    @property
    def center(self):
        return dict(id=self.center_id, point=list(self.point))

    @property
    def ready(self):
        return self.state in ('ready', 'partial')

    def record(self):
        record = dict(object_id=self.object_id, center=self.center, color=self.color,
                      state=self.state, detail=self.detail)
        if self.result is not None:
            record.update(prediction_dir=self.result['folder'].name,
                          mask_sha256=self.result['mask_sha256'])
        return record


class NucleusReview:
    """Commit immutable queue snapshots to a single manifest under the session lock."""

    def __init__(self, output, raw, source):
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.path = self.output/'nuclei.json'
        self.context = dict(source=str(source), shape_xyz=list(map(int, raw.shape)),
                            voxel_offset_xyz=list(map(int, raw.offset)), resolution_xyz_nm=RESOLUTION)
        self.items, self.next_id, self.final = {}, 1, None
        if not self.path.is_file():
            return
        data = json.loads(self.path.read_text())
        version = data.get('schema_version')
        if version not in (1, 2) or data.get('context') != self.context:
            raise ValueError('Saved nuclei belong to another dataset or voxel grid. Use a new output directory.')
        self.next_id, self.final = data['next_object_id'], data.get('final')
        records = [dict(record, state='saved') for record in data['objects']]
        if version == 1 and data.get('active') is not None:
            # One-center reviews had no durable reference to an unconfirmed mask.
            records.append(dict(object_id=self.next_id, center=data['active'],
                                color=object_color(self.next_id), state='waiting'))
            self.next_id += 1
        if version == 2:
            records.extend(data['pending'])
        center_ids = set()
        for record in records:
            key, center = record['object_id'], record['center']
            state = record['state']
            if (type(key) is not int or key < 1 or key in self.items
                    or not isinstance(center['id'], str) or not center['id'] or center['id'] in center_ids
                    or state not in ('waiting', 'queued', 'stopped', 'failed', 'ready', 'partial', 'saved')):
                raise ValueError('Invalid or duplicate nucleus record')
            center_ids.add(center['id'])
            self.validate_center(center['point'])
            item = Nucleus(key, center['id'], tuple(center['point']), record['color'],
                           state, detail=record.get('detail', ''))
            if item.ready or state == 'saved':
                folder = (self.output/record['prediction_dir']).resolve()
                if folder.parent != self.output:
                    raise ValueError('Invalid saved nucleus directory')
                if state == 'saved' and not (folder/'accepted.json').is_file():
                    raise ValueError('Saved nucleus is missing its confirmation')
                result = self.load_prediction(item, folder)
                if result['mask_sha256'] != record['mask_sha256']:
                    raise ValueError('Saved nucleus mask checksum differs')
                metadata = folder/'metadata.json'
                if metadata.is_file():
                    meta = json.loads(metadata.read_text())
                    result['model_label'] = prediction_label(meta.get('model', {}))
                    result['mesh_sha256'] = meta.get('mesh', {}).get('sha256')
                item = replace(item, result=result)
            self.items[key] = item
        self.items = dict(sorted(self.items.items()))
        if type(self.next_id) is not int or self.next_id <= max(self.items, default=0):
            raise ValueError('Invalid next nucleus ID')
        if self.final is not None:
            folder = (self.output/self.final['path']).resolve()
            if (folder.parent != self.output or not (folder/'accepted.json').is_file()
                    or not (folder/'precomputed/info').is_file()
                    or not set(self.final['parents']) <= self.objects.keys()):
                raise ValueError('Invalid saved nuclei union')

    @property
    def objects(self):
        return {key: item.result for key, item in self.items.items() if item.state == 'saved'}

    def shared_centers(self):
        """Flag previews when both predictions contain both centers, without merging IDs."""
        if not any(item.ready for item in self.items.values()):
            return {}
        predictions = {k: item.result for k, item in self.items.items() if item.result is not None}
        keys = list(predictions)
        centers = np.floor([obj['center'] for obj in predictions.values()]).astype(np.int64)
        covered = {}
        for key, obj in predictions.items():
            local = centers - np.asarray(obj['offset'], dtype=np.int64)
            mask = obj['mask']
            inside = np.all((local >= 0) & (local < mask.shape[::-1]), axis=1)
            covered[key] = {keys[i] for i in np.flatnonzero(inside)
                            if keys[i] != key and mask[tuple(local[i, ::-1])]}
        return {key: sorted(other for other in others if key in covered[other])
                for key, others in covered.items() if others and self.items[key].ready}

    def validate_center(self, center):
        center = np.asarray(center, float)
        low, shape = np.array(self.context['voxel_offset_xyz']), np.array(self.context['shape_xyz'])
        if center.shape != (3,) or not np.isfinite(center).all() or np.any(center < low) or np.any(center >= low+shape):
            raise ValueError('Nucleus center must be inside the 32 nm raw volume')

    def validate_prediction(self, item, result):
        mask, offset = result['mask'], np.asarray(result['offset'])
        low, shape = np.array(self.context['voxel_offset_xyz']), np.array(self.context['shape_xyz'])
        if (mask.dtype != bool or mask.ndim != 3 or not mask.any()
                or offset.shape != (3,) or offset.dtype.kind not in 'iu'
                or np.any(offset < low) or np.any(offset+mask.shape[::-1] > low+shape)):
            raise ValueError('Nucleus mask must be nonempty and inside the 32 nm grid')
        self.validate_center(result['center'])
        if not np.allclose(result['center'], item.point, atol=.01, rtol=0):
            raise ValueError('Nucleus prediction belongs to a different center')
        point = np.floor(result['center']).astype(int)-offset.astype(int)
        if np.any(point < 0) or np.any(point >= mask.shape[::-1]) or not mask[tuple(point[::-1])]:
            raise ValueError('Saved nucleus mask must contain its center')
        # Results are immutable. Rehashing every prior mask on every click would
        # put the latency of a long review directly on the viewer thread.
        mask.setflags(write=False)
        result.update(object_id=item.object_id, center_id=item.center_id, color=item.color,
                      mask_sha256=hashlib.sha256(np.ascontiguousarray(mask)).hexdigest())

    def load_prediction(self, item, folder):
        with np.load(folder/'prediction.npz', allow_pickle=False) as value:
            offset = value['voxel_offset_xyz']
            result = dict(mask=value['mask_zyx'], offset=offset, center=np.array(item.point), folder=folder)
            if (not np.array_equal(value['resolution_xyz_nm'], RESOLUTION)
                    or offset.shape != (3,) or not np.array_equal(value['frame_z'],
                        np.arange(offset[2], offset[2]+len(result['mask'])))
                    or not np.array_equal(value['point_labels'], [1])
                    or value['points_xyz'].shape != (1, 3)
                    or not np.allclose(value['points_xyz'][0], item.point, atol=.01, rtol=0)):
                raise ValueError('Saved nucleus coordinates or resolution differ')
        self.validate_prediction(item, result)
        result['mask'] = PackedMask(result['mask'])
        return result

    def save(self, *, items=None, next_id=None, final=...):
        items = self.items if items is None else items
        next_id = self.next_id if next_id is None else next_id
        final = self.final if final is ... else final
        objects, pending = [], []
        for item in items.values():
            (objects if item.state == 'saved' else pending).append(item.record())
        write_json(self.path, dict(schema_version=2, context=self.context, objects=objects,
            next_object_id=next_id, pending=pending, final=final, updated_at=timestamp()))
        self.items, self.next_id, self.final = items, next_id, final

    def add(self, point, state):
        self.validate_center(point)
        key = self.next_id
        item = Nucleus(key, uuid.uuid4().hex, tuple(map(float, point)), object_color(key), state)
        self.save(items={**self.items, key: item}, next_id=key+1)
        return item

    def update(self, item, **changes):
        if self.items.get(item.object_id) is not item:
            raise ValueError('Nucleus changed during review')
        new = replace(item, **changes)
        self.save(items={**self.items, item.object_id: new})
        return new

    def accept(self, keys):
        items = self.items.copy()
        confirmations = {}
        accepted_at = timestamp()
        for key in keys:
            item = items[key]
            if not item.ready:
                raise ValueError('Only a completed preview can be confirmed')
            confirmations[item.result['folder']/'accepted.json'] = dict(
                accepted_at=accepted_at, object_id=key, center_id=item.center_id,
                color=item.color, partial=item.state == 'partial')
            items[key] = replace(item, state='saved')
        # Commit the whole batch with one manifest replacement. A failed
        # confirmation leaves every preview available to retry.
        created = []
        try:
            for path, data in confirmations.items():
                if not path.exists():
                    created.append(path)
                write_json(path, data)
            self.save(items=items)
        except OSError:
            for path in created:
                path.unlink(missing_ok=True)
            raise


def export_union(objects, folder, cancel, progress):
    """Write sparse gzip-compressed precomputed chunks, using binary union semantics."""
    folder = Path(folder)
    root = folder/'precomputed'
    scale_key = '32_32_30'
    (root/scale_key).mkdir(parents=True, exist_ok=False)
    values = list(objects.values())
    low = np.min([r['offset'] for r in values], axis=0)
    high = np.max([r['offset']+r['mask'].shape[::-1] for r in values], axis=0)
    chunk_size = np.array([64, 64, 32])
    chunks = {}
    for result in values:
        check_cancelled(cancel)
        start = (result['offset']-low)//chunk_size
        end = (result['offset']+result['mask'].shape[::-1]-1-low)//chunk_size
        for chunk in itertools.product(*(range(int(a), int(b)+1) for a, b in zip(start, end))):
            chunks.setdefault(chunk, []).append(result)
    files = []
    voxels = 0
    for index, chunk in enumerate(sorted(chunks)):
        check_cancelled(cancel)
        first = low+np.array(chunk)*chunk_size
        last = np.minimum(high, first+chunk_size)
        merged = np.zeros(last-first, dtype=np.uint8)
        for result in chunks[chunk]:
            begin, end = np.maximum(first, result['offset']), np.minimum(last, result['offset']+result['mask'].shape[::-1])
            if np.any(begin >= end):
                continue
            target = tuple(slice(a, b) for a, b in zip(begin-first, end-first))
            source = tuple(slice(a, b) for a, b in zip(begin-result['offset'], end-result['offset']))
            merged[target] |= result['mask'][source[::-1]].transpose(2, 1, 0)
        if merged.any():
            name = '_'.join(f'{a}-{b}' for a, b in zip(first, last))+'.gz'
            content = gzip.compress(merged.tobytes(order='F'), mtime=0)
            (root/scale_key/name).write_bytes(content)
            files.append(dict(file=name, sha256=hashlib.sha256(content).hexdigest()))
            voxels += int(merged.sum())
        progress(f'Saving nucleus union: {index+1}/{len(chunks)} chunks.')
    check_cancelled(cancel)
    write_json(root/'info', dict(type='segmentation', data_type='uint8', num_channels=1,
        scales=[dict(key=scale_key, resolution=RESOLUTION, voxel_offset=low.tolist(),
                     size=(high-low).tolist(), chunk_sizes=[chunk_size.tolist()], encoding='raw')]))
    write_json(folder/'metadata.json', dict(operation='binary_union', parents=list(objects),
        resolution_xyz_nm=RESOLUTION, missing_chunks='zero', chunks=files, mask_voxels=voxels))
    write_json(folder/'accepted.json', dict(accepted_at=timestamp(), confirmations=2))
    return dict(path=folder.name, parents=list(objects))
