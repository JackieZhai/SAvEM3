"""Multiscale dataset overview and physical bounds of cached test ROIs."""
import json
from pathlib import Path

import neuroglancer
import numpy as np

from probe_em.viewer_defaults import apply_viewer_defaults
from probe_em.viewer_status import set_status


TEST_WINDOW_COLOR = '#39f56b'


def geometry(info):
    scale = info['scales'][0]
    resolution = np.asarray(scale['resolution'], dtype=float)
    offset = np.asarray(scale.get('voxel_offset', [0, 0, 0]), dtype=float)
    size = np.asarray(scale['size'], dtype=float)
    if (any(value.shape != (3,) or not np.isfinite(value).all() for value in (resolution, offset, size))
            or np.any(resolution <= 0) or np.any(size <= 0) or np.any(size != np.floor(size))
            or np.any(offset != np.floor(offset))):
        raise ValueError('Precomputed geometry requires finite XYZ resolution, integer size and offset')
    return resolution, offset, size


def roi_boxes(windows, overview_info):
    """Return half-open bounds in the overview's native voxel coordinates."""
    resolution, offset, size = geometry(overview_info)
    boxes = []
    for index, item in enumerate(windows):
        if item.get('kind', 'roi') != 'roi':
            continue
        info = json.loads((Path(item['local_dir'])/'raw/info').read_text(encoding='utf-8'))
        roi_resolution, roi_offset, roi_size = geometry(info)
        low = roi_offset*roi_resolution/resolution
        high = (roi_offset+roi_size)*roi_resolution/resolution
        if np.any(low < offset-1e-6) or np.any(high > offset+size+1e-6):
            raise ValueError(f'Test window {item["name"]!r} is outside the overview volume')
        boxes.append({'id': f'window_{index}', 'name': item['name'], 'window_index': index,
                      'point_a': low.tolist(), 'point_b': high.tolist(),
                      'bounds_nm': [(roi_offset*roi_resolution).tolist(),
                                    ((roi_offset+roi_size)*roi_resolution).tolist()]})
    return boxes


def context_layer(name, url, path=None):
    """Select the meshed Fish-X labels so enabling a layer also displays it in 3D."""
    segments = []
    if path and name in ('lcpre', 'lcsyn'):
        mesh = Path(path)/'mesh'
        segments = sorted(int(p.stem) for p in mesh.glob('*.index') if p.stem.isdecimal() and int(p.stem))
    return neuroglancer.SegmentationLayer(source=url, segments=segments, hover_highlight=False)


def build_overview(item, windows, raw_info, seg_info, raw_url, seg_url,
                   image_sources=None, label_sources=None):
    if (raw_info is None) != (raw_url is None):
        raise ValueError('Overview raw metadata and source must be supplied together')
    base_info = raw_info if raw_info is not None else seg_info
    resolution, offset, size = geometry(base_info)
    seg_resolution, seg_offset, seg_size = geometry(seg_info)
    if not (np.allclose(offset*resolution, seg_offset*seg_resolution)
            and np.allclose((offset+size)*resolution, (seg_offset+seg_size)*seg_resolution)):
        raise ValueError('Overview raw and labels must cover the same physical volume')
    boxes = roi_boxes(windows, base_info)
    dimensions = neuroglancer.CoordinateSpace(names=['x', 'y', 'z'], units='nm', scales=resolution)
    segments = item.get('segments', sorted({entry['seed'] for entry in windows if entry.get('kind', 'roi') == 'roi'}))
    if any(type(value) is not int or not 0 < value < 2**64 for value in segments):
        raise ValueError('Overview segments must be positive uint64 integers')
    viewer = neuroglancer.Viewer()
    image_sources = image_sources or {}
    label_sources = label_sources or {}
    names = {'raw', 'lc', 'test_windows'}
    for sources, kind in ((image_sources, 'image'), (label_sources, 'segmentation')):
        for name, (info, _) in sources.items():
            if name in names or info.get('type') != kind:
                raise ValueError(f'Overview context layers need distinct names and {kind} volumes')
            names.add(name)
            context_resolution, context_offset, context_size = geometry(info)
            if not (np.allclose(context_offset*context_resolution, offset*resolution)
                    and np.allclose((context_offset+context_size)*context_resolution, (offset+size)*resolution)):
                raise ValueError(f'Overview context layer {name!r} must cover the same physical volume as the overview')
    annotations = neuroglancer.LocalAnnotationLayer(
        dimensions=dimensions, annotation_color=TEST_WINDOW_COLOR,
        annotations=[neuroglancer.AxisAlignedBoundingBoxAnnotation(
            id=box['id'], description=box['name'], point_a=box['point_a'], point_b=box['point_b'])
            for box in boxes])
    if item.get('test_windows_path'):
        supplied = json.loads(Path(item['test_windows_path']).read_text(encoding='utf-8'))
        # Viewer exports include the layer name and can carry an older display color.
        if isinstance(supplied, dict):
            if supplied.get('name') == 'test_windows':
                del supplied['name']
            supplied['annotationColor'] = TEST_WINDOW_COLOR
        if supplied != annotations.to_json():
            raise ValueError('Saved test_windows annotations do not match the window geometry')
    with viewer.txn() as state:
        state.title = item['name']
        state.dimensions = dimensions
        if raw_url is not None:
            state.layers['raw'] = neuroglancer.ImageLayer(source=raw_url)
        state.layers['lc'] = neuroglancer.SegmentationLayer(source=seg_url, segments=segments,
                                                          selected_alpha=.25 if raw_url is not None else .8,
                                                          object_alpha=.75,
                                                          hover_highlight=False)
        for name, (_, source) in image_sources.items():
            state.layers[name] = neuroglancer.ImageLayer(source=source)
            state.layers[name].visible = name in item.get('visible_layers', [])
        for name, (_, source) in label_sources.items():
            state.layers[name] = context_layer(name, source, item.get('label_layers', {}).get(name))
            state.layers[name].visible = name in item.get('visible_layers', [])
        state.layers['test_windows'] = annotations
        state.position = offset+size/2
        state.cross_section_scale = max(size*resolution)/(resolution[0]*600)
        state.projection_scale = 1.6*max(size*resolution)/resolution[0]
        state.projection_orientation = [.2, .3, 0, .9327379053088815]
        apply_viewer_defaults(state)
        state.show_default_annotations = False

    def navigate(action, step):
        with viewer.txn() as state:
            position = np.asarray(state.position).copy()
            position[2] = np.clip(np.floor(position[2])+step, offset[2], offset[2]+size[2]-1)+.5
            state.position = position
        set_status(viewer, 'overview-navigation',
                   f'Current z={int(position[2])}. D/F: previous/next slice. Select a test window for SAM2 review.')

    viewer.actions.add('overview-previous-section', lambda action: navigate(action, -1))
    viewer.actions.add('overview-next-section', lambda action: navigate(action, 1))
    from probe_em.viewer_navigation import install_section_navigation
    install_section_navigation(viewer, int(offset[2]), int(offset[2]+size[2])-1)
    with viewer.config_state.txn() as state:
        for scope in (state.input_event_bindings.viewer, state.input_event_bindings.slice_view):
            scope['keyd'] = 'overview-previous-section'
            scope['keyf'] = 'overview-next-section'
    contents = 'full raw and lc volume' if raw_url is not None else 'bundled lc labels and neuron meshes'
    set_status(viewer, 'overview',
               f'{item["name"]}: {contents}. Local alignment: OFF. '
               f'{len(boxes)} test-window boxes in dataset coordinates. Data cached as viewed.')
    set_status(viewer, 'overview-navigation',
               'D/F: previous/next slice. Select a test window for point prediction and SAM2 propagation.')
    report = {'kind': 'overview', 'alignment': {'enabled': False}, 'show_slices': False,
              'resolution_xyz_nm': resolution.tolist(), 'voxel_offset_xyz': offset.tolist(),
              'shape_xyz': size.astype(int).tolist(), 'boxes': boxes, 'segments': segments,
              'raw_source': item.get('raw_path'), 'seg_source': item['seg_path'],
              'test_windows_source': item.get('test_windows_path'),
              'image_layers': list(image_sources),
              'label_layers': list(label_sources),
              'meshes': 'Precomputed meshes supplied with the dataset'}
    return viewer, report


def attach_overview_tracing(viewer, report, model, output, *, raw_path=None, raw_url=None, patches=(),
                            propagation_radius=4, propagation_max_slices=64):
    """Keep overview prediction in native coordinates and read only a bounded crop.

    Bundled examples contribute separate spatially positioned image sources.
    A full overview instead reads directly from its first precomputed scale.
    """
    from probe_em.interactive import InteractiveSession
    from probe_em.neuron_tracing import OverviewRaw

    resolution = report['resolution_xyz_nm']
    if not np.allclose(resolution, (8, 8, 30)):
        raise ValueError('Fish-X tracing requires an 8 × 8 × 30 nm overview')
    windows = []
    for path, _ in patches:
        scale, origin, size = geometry(json.loads((Path(path)/'info').read_text()))
        if not np.allclose(scale, resolution):
            raise ValueError('Overview patches must match the native raw scale')
        windows.append((origin.astype(int), size.astype(int), path))
    if raw_path is None:
        if not windows:
            raise ValueError('Supply overview raw data or test window patches')
        with viewer.txn() as state:
            state.layers['raw'] = neuroglancer.ImageLayer(source=[url for _, url in patches])
            state.layers['lc'].selected_alpha = .25
    raw = OverviewRaw(report['voxel_offset_xyz'], report['shape_xyz'], source=raw_url or raw_path, windows=windows)
    session = InteractiveSession(viewer, raw, raw.offset, resolution, None, raw.shape, raw.offset,
                                 {'aligned': False}, output, {'model': model},
                                 source=raw_path or report['seg_source'],
                                 propagation_radius=propagation_radius,
                                 propagation_max_slices=propagation_max_slices)
    viewer.probe_em_interactive = session
    report['interactive'] = dict(enabled=True, mode='neurons', preset=model.preset,
                                 crop_size_xy=raw.side, raw_patches=len(windows))
    set_status(viewer, 'overview-navigation', 'D/F moves between sections. Trace at native resolution in ' +
               ('any raw region.' if raw_path else 'a green test window.'))
    return session
