"""Cache paired CloudVolume regions and select a seed from each local skeleton."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def validate_regions(regions):
    if not isinstance(regions, list) or not regions:
        raise ValueError('Expected a nonempty JSON list of regions')
    names = set()
    for index, region in enumerate(regions):
        if not isinstance(region, dict) or not {'name', 'offset', 'shape'} <= region.keys():
            raise ValueError('Each region needs a name, offset and shape')
        name = region['name']
        if (not isinstance(name, str) or not name.strip() or name in names
                or Path(name).name != name or '\\' in name or name in ('.', '..')):
            raise ValueError('Region names must be unique, simple directory names')
        names.add(name)
        lo, shape = np.asarray(region['offset']), np.asarray(region['shape'])
        if (lo.shape != (3,) or shape.shape != (3,)
                or lo.dtype.kind not in 'iu' or shape.dtype.kind not in 'iu'
                or np.any(lo < 0) or np.any(shape <= 0)
                or np.prod(shape, dtype=object) > 128_000_000):
            raise ValueError('Invalid XYZ region bounds or excessive ROI size')
        for previous in regions[:index]:
            other = np.asarray(previous['offset'])
            if np.all(lo < other + previous['shape']) and np.all(other < lo + shape):
                raise ValueError('Regions must not overlap')


def select_seed(labels, skeletons, resolution, offset):
    """Prefer uncut, modestly branched central fragments with interior endpoints."""
    ids, counts = np.unique(labels, return_counts=True)
    counts = dict(zip(map(int, ids), map(int, counts)))
    boundary = set(map(int, np.unique(np.concatenate([
        labels[0].ravel(), labels[-1].ravel(), labels[:, 0].ravel(),
        labels[:, -1].ravel(), labels[:, :, 0].ravel(), labels[:, :, -1].ravel()]))))
    shape, resolution, offset = map(np.asarray, (labels.shape, resolution, offset))
    candidates = []
    for key, skeleton in skeletons.items():
        label = int(key)
        if label == 0 or counts.get(label, 0) < 1000 or not skeleton['edges']:
            continue
        vertices = np.asarray(skeleton['vertices']) / resolution - offset
        degree = np.bincount(np.asarray(skeleton['edges']).ravel(), minlength=len(vertices))
        endpoints = vertices[degree == 1]
        if not 2 <= len(endpoints) <= 8 or np.ptp(vertices[:, 2]) < 5:
            continue
        clearance = np.minimum(endpoints, shape - 1 - endpoints) * resolution
        interior = int(np.sum(np.min(clearance, axis=1) >= 500))
        if not interior:
            continue
        distance = float(np.linalg.norm((vertices.mean(0) - (shape-1)/2) / shape))
        candidates.append((label in boundary, distance, label, len(endpoints), interior))
    if not candidates:
        raise ValueError('No suitable central seed with an interior endpoint; choose another ROI')
    cut, distance, seed, endpoint_count, interior_count = min(candidates)
    return seed, {'method': 'uncut-first-central-skeleton-v1', 'candidate_count': len(candidates),
                  'seed_voxels': counts[seed], 'seed_touches_roi_boundary': bool(cut),
                  'endpoint_count': endpoint_count, 'interior_endpoint_count': interior_count,
                  'normalized_center_distance': distance}


def prepare_region(root, region, raw_source, seg_source):
    validate_regions([region])
    from cloudvolume import CloudVolume
    from demo import load_local
    from export_savem3 import export_bundle
    from probe_em.demo_alignment import prepare_field

    directory = root / region['name']
    report_path = directory / 'region.json'
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        if (report['region'] != region or report['sources']['raw'] != raw_source
                or report['sources']['seg'] != seg_source or report['sources']['mip'] != 0):
            raise ValueError(f'Existing cache has different provenance: {directory}')
        for name in ('raw', 'seg'):
            data, resolution, offset = load_local(directory / 'cache' / name)
            if (data.shape != tuple(region['shape']) or array_hash(data) != report['sha256_decoded_xyz'][name]
                    or not np.array_equal(offset, region['offset'])
                    or not np.array_equal(resolution, report['resolution_xyz_nm'])):
                raise ValueError(f'Cached {name} checksum/coordinates changed: {directory}')
        print(f'[{region["name"]}] verified existing local cache', flush=True)
        return report

    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'cache').exists():
        raise FileExistsError(f'Incomplete cache at {directory}; choose a new --output-dir')
    lo, hi = np.array(region['offset']), np.array(region['offset']) + region['shape']

    def download(source):
        volume = CloudVolume(source, mip=0, fill_missing=False, parallel=False,
                             progress=False, cache=False)
        if volume.info['num_channels'] != 1:
            raise ValueError(f'Expected a single channel for {source}')
        if np.any(lo < volume.bounds.minpt) or np.any(hi > volume.bounds.maxpt):
            raise ValueError(f'ROI outside source bounds: {source}')
        data = np.asarray(volume[tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))])[..., 0]
        if data.shape != tuple(region['shape']):
            raise ValueError(f'Incomplete source cutout: {data.shape}')
        return data, np.asarray(volume.resolution), volume.info

    print(f'[{region["name"]}] downloading XYZ {lo.tolist()} .. {hi.tolist()}', flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        raw_result, seg_result = list(pool.map(download, (raw_source, seg_source)))
    raw, resolution, raw_info = raw_result
    labels, seg_resolution, seg_info = seg_result
    if not np.array_equal(resolution, seg_resolution) or raw.dtype != np.uint8:
        raise ValueError('Source raw/seg resolution mismatch or unsupported raw dtype')
    if raw.std() < 1 or not np.any(labels):
        raise ValueError('ROI contains no usable EM texture or foreground segmentation')
    print(f'[{region["name"]}] downloaded; caching losslessly and skeletonizing ROI', flush=True)
    export_bundle(raw.transpose(2, 1, 0), labels.transpose(2, 1, 0),
                  directory / 'cache', resolution, lo, skeletonize=True)
    labels = labels.astype(np.uint64)
    hashes = {'raw': array_hash(raw), 'seg': array_hash(labels)}
    for name, expected in (('raw', raw), ('seg', labels)):
        actual, local_resolution, local_offset = load_local(directory / 'cache' / name)
        if (not np.array_equal(actual, expected) or not np.array_equal(local_offset, lo)
                or not np.array_equal(local_resolution, resolution)):
            raise ValueError(f'Local {name} round-trip did not preserve the downloaded data')
    skeletons = json.loads((directory / 'cache' / 'traced_skeletons.json').read_text())
    seed, selection = select_seed(labels, skeletons, resolution, lo)
    _, alignment = prepare_field(raw, resolution, lo, cache_dir=directory / 'alignment')
    report = {'schema_version': 1, 'region': region, 'seed': str(seed), 'selection': selection,
              'sources': {'raw': raw_source, 'seg': seg_source, 'mip': 0},
              'source_info': {'raw': raw_info, 'seg': seg_info},
              'downloaded_at_utc': datetime.now(timezone.utc).isoformat(),
              'resolution_xyz_nm': resolution.tolist(), 'sha256_decoded_xyz': hashes,
              'cache_roundtrip_exact': True, 'alignment': alignment,
              'skeleton_source': 'kimimaro on ROI labels',
              'foreground_fraction': float(np.count_nonzero(labels) / labels.size)}
    write_json(report_path, report)
    print(f'[{region["name"]}] ready; seed {seed}, rejected alignment pairs '
          f'{len(alignment["rejected_pair_slices"])}/{raw.shape[2]-1}', flush=True)
    return report


def source_uri(value):
    return value if '://' in value else Path(value).expanduser().resolve().as_uri()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-path', required=True, type=source_uri, help='Precomputed image path or URI')
    parser.add_argument('--seg-path', required=True, type=source_uri, help='Precomputed label path or URI')
    parser.add_argument('--regions', required=True, type=Path,
                        help='JSON list of name, offset and shape in absolute mip-0 XYZ voxels')
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    regions = json.loads(args.regions.read_text(encoding='utf-8'))
    validate_regions(regions)
    for region in regions:
        prepare_region(args.output_dir, region, args.raw_path, args.seg_path)


if __name__ == '__main__':
    main()
