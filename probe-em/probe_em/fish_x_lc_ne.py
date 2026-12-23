"""Prepare the bundled examples or full Fish-X LC-NE Test viewer manifest."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import zipfile
import zlib


DATASET_NAME = 'Fish-X LC-NE Test'
BUNDLE = Path(__file__).resolve().parents[1]/'examples/fish_x_lc_ne'
VOLUMES = ('raw', 'lc', 'lcpre', 'lcsyn')
RESOLUTIONS = [[8, 8, 30], [16, 16, 30], [32, 32, 30],
               [64, 64, 60], [128, 128, 120], [256, 256, 240]]


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def _matches(path, member):
    if not path.is_file() or path.stat().st_size != member.file_size:
        return False
    checksum = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            checksum = zlib.crc32(block, checksum)
    return checksum == member.CRC


def _extract(archive_path, destination, record):
    """Reuse matching cached members and atomically repair interrupted extraction."""
    if sha256(archive_path) != record['sha256']:
        raise ValueError(f'Bundled archive checksum mismatch: {archive_path}')
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        if len(members) != record['files'] or len({m.filename for m in members}) != len(members):
            raise ValueError('Bundled archive membership mismatch')
        targets = []
        for member in members:
            relative = PurePosixPath(member.filename)
            target = destination.joinpath(*relative.parts)
            if (relative.is_absolute() or '..' in relative.parts or not relative.parts
                    or '\\' in member.filename or ':' in member.filename
                    or stat.S_ISLNK(member.external_attr >> 16) or member.is_dir()
                    or target.is_symlink() or not target.resolve().is_relative_to(destination)):
                raise ValueError('Invalid bundled archive member')
            targets.append(target)
        for member, target in zip(members, targets):
            if _matches(target, member):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.extract-', delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    with archive.open(member) as source:
                        shutil.copyfileobj(source, stream)
                except BaseException:
                    stream.close()
                    temporary.unlink(missing_ok=True)
                    raise
            try:
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)


def _full_overview(data_root):
    if data_root is None:
        raise ValueError('--dataset full requires --data-root pointing to the extracted '
                         'Fish-X LC-NE Test volumes. See docs/LC_NE_TEST.md.')
    root = Path(data_root).expanduser().resolve()
    for name in VOLUMES:
        source = root/f'zfishlc_{name}'
        if not (source/'info').is_file():
            raise ValueError(f'Missing extracted volume: {source}. Download the full dataset '
                             'from Hugging Face and restore its archives first; see docs/LC_NE_TEST.md.')
        info = json.loads((source/'info').read_text(encoding='utf-8'))
        scales = info.get('scales', [])
        expected_type = 'image' if name == 'raw' else 'segmentation'
        if (info.get('type') != expected_type or [s.get('resolution') for s in scales] != RESOLUTIONS
                or scales[0].get('voxel_offset') != [192, 288, 0]
                or scales[0].get('size') != [8640, 8160, 1583]):
            raise ValueError(f'{source} does not match the released Fish-X LC-NE Test geometry')
        for scale in scales:
            folder = source/scale['key']
            if not folder.is_dir() or not any(p.is_file() for p in folder.iterdir()):
                raise ValueError(f'No extracted chunks at {folder}. Complete archive restoration first.')
    return dict(kind='overview', name=f'{DATASET_NAME} overview',
                raw_path=str(root/'zfishlc_raw'), seg_path=str(root/'zfishlc_lc'),
                image_layers={},
                label_layers={name: str(root/f'zfishlc_{name}') for name in ('lcpre', 'lcsyn')},
                visible_layers=[])


def _nuclei_overview(raw, seg):
    return dict(kind='overview', name=f'{DATASET_NAME} nuclei', review_mode='nuclei',
                raw_path=str(raw), seg_path=str(seg), raw_resolution=[32, 32, 30],
                image_layers={}, label_layers={}, visible_layers=[])


def _window_origin(item):
    return [int(value // spacing) for value, spacing in zip(item['bounds_nm'][0], RESOLUTIONS[0])]


def _region_name(origin):
    return 'region_' + '_'.join(map(str, origin))


def _process_cache(cache, window):
    """Leave a different crop of the same neuron available to its original review."""
    origin = _window_origin(window)
    region = _region_name(origin)
    previous = cache / window['local_dir'] / 'raw/info'
    if not (cache/region).exists():
        if not previous.is_file():
            return cache
        try:
            stored = json.loads(previous.read_text(encoding='utf-8'))['scales'][0]['voxel_offset']
        except (ValueError, KeyError, TypeError, IndexError):
            return cache  # Archive verification repairs an incomplete header.
        if stored == origin:
            return cache

    for key in ('local_dir', 'align_field'):
        window[key] = f'{region}/{window[key]}'
    for key in ('image_layers', 'label_layers'):
        window[key] = {name: f'{region}/{path}' for name, path in window[key].items()}
    return cache/region


def prepare_dataset(mode, cache, data_root=None, *, bundle=BUNDLE):
    """Return a local manifest; full-volume downloading is a separate setup step."""
    if mode not in ('examples', 'full', 'nuclei'):
        raise ValueError('Dataset option must be examples, full, or nuclei')
    if mode == 'examples' and data_root is not None:
        raise ValueError('--data-root is only used with --dataset full or nuclei')
    bundle, cache = Path(bundle).resolve(), Path(cache).expanduser().resolve()
    if mode == 'full':
        overview = _full_overview(data_root)
    elif mode == 'nuclei':
        if data_root is None:
            raise ValueError('--dataset nuclei requires --data-root containing zfishlc_raw at 32 x 32 x 30 nm')
        raw = Path(data_root).expanduser().resolve()/'zfishlc_raw'
        if not (raw/'info').is_file():
            raise ValueError('Missing extracted zfishlc_raw/info; download and restore the raw volume first')
        info = json.loads((raw/'info').read_text())
        scales = [s for s in info.get('scales', []) if s['resolution'] == [32, 32, 30]]
        if (info.get('type') != 'image' or len(scales) != 1
                or scales[0]['voxel_offset'] != [48, 72, 0] or scales[0]['size'] != [2160, 2040, 1583]):
            raise ValueError('Raw does not match the released 32 x 32 x 30 nm Fish-X LC-NE Test geometry')
        folder = raw/scales[0]['key']
        if not folder.is_dir() or not any(p.is_file() for p in folder.iterdir()):
            raise ValueError('No extracted 32 x 32 x 30 nm raw chunks')
        overview = _nuclei_overview(raw, cache/'zfishlc_lc')
    else:
        overview = dict(kind='overview', name=f'{DATASET_NAME} overview',
                        seg_path=str(cache/'zfishlc_lc'),
                        image_layers={}, label_layers={}, visible_layers=[])
    release = json.loads((bundle/'manifest.json').read_text(encoding='utf-8'))
    if sha256(bundle/'windows.json') != release['windows_sha256']:
        raise ValueError('Bundled window manifest checksum mismatch')
    manifest = json.loads((bundle/'windows.json').read_text(encoding='utf-8'))
    annotation_path = bundle/'test_windows.json'
    if sha256(annotation_path) != release['test_windows_sha256']:
        raise ValueError('Bundled test_windows annotation checksum mismatch')
    cache.mkdir(parents=True, exist_ok=True)
    process_caches = {f'neuron_{item["seed"]}.zip': _process_cache(cache, item)
                      for item in manifest['windows']}
    for record in release['archives']:
        if mode not in record.get('modes', ('examples', 'full', 'nuclei')):
            continue
        filename = record['file']
        if Path(filename).name != filename:
            raise ValueError('Archive names must be immediate files')
        name = Path(filename).stem
        if name in release.get('context_labels', {}):
            supplied = overview['label_layers'].get(name)
            if supplied:
                header = Path(supplied)/'mesh/info'
                # The earlier Fish-X release used legacy meshes. Its voxel
                # labels match this bundle, so the rebuilt surfaces also fit.
                if (header.is_file() and
                        json.loads(header.read_text(encoding='utf-8')).get('@type') == 'neuroglancer_multilod_draco'):
                    continue
            overview['label_layers'][name] = str(cache/f'zfishlc_{name}')
        _extract(bundle/filename, process_caches.get(filename, cache), record)
    if mode != 'nuclei':
        overview['test_windows_path'] = str(annotation_path)
        if release.get('overview_tracing'):
            overview['overview_tracing'] = str(cache/'overview_tracing')
    windows = manifest['windows']
    segments = [window['seed'] for window in windows]
    windows.insert(0, overview)
    if mode == 'full':
        # Keep the three process windows at the same indices in every mode.
        windows.append(_nuclei_overview(overview['raw_path'], overview['seg_path']))
    for item in windows:
        if item['kind'] != 'overview':
            continue
        item['segments'] = segments
        if mode == 'full':
            item['position_group'] = 'fish-x-lc-ne'
        if release.get('nuclei_session'):
            item['nuclei_starter'] = str(cache/'nuclei_session')
    manifest.update(dataset=DATASET_NAME, dataset_option=mode, initial_index=0)
    # Each mode has a separate manifest and shares the cached process windows.
    path = cache/f'windows.{mode}.json'
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=cache, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(manifest, stream, indent=2)
            stream.write('\n')
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def review_folder(output, item, index, *, supplied_dataset):
    """Share a review across modes only for the same native process window."""
    if not supplied_dataset:
        return Path(output)/f'window_{index:03d}'
    if item.get('review_mode') == 'nuclei':
        return Path(output)/'nuclei'
    if item['kind'] == 'overview':
        return Path(output)/'overview'
    folder = Path(output)/f'neuron_{item["seed"]}'
    origin = _window_origin(item)
    region = folder/_region_name(origin)
    if region.exists():
        return region
    saved = folder/'interactive/review_objects.json'
    if saved.is_file():
        try:
            stored = json.loads(saved.read_text(encoding='utf-8'))['context']['voxel_offset_xyz']
        except (ValueError, KeyError, TypeError):
            return folder  # Let the review loader report an invalid manifest.
        if stored != origin:
            return region
    return folder
