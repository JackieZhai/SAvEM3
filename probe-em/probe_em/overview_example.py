"""Display the saved Fish-X process tracing independently of the editable review."""
import json
from pathlib import Path

import neuroglancer as ng
import numpy as np

from probe_em.overview import geometry


PREDICTION = 'saem2_prediction'
REFERENCE = 'lc_GT'
LC_REMAINDER = 'lc - lc_GT'
BOXES = 'saem2_boxes'
POINTS = 'saem2_points'
COLORS = ('#ff9859', '#76bcff', '#bda2ff', '#3ce2b3', '#ffcf59')
# Keep the outlines legible on a section without obscuring thin processes in 3D.
BOX_SHADER = """void main() {
  setColor(defaultColor());
  if (PROJECTION_VIEW) {
    setBoundingBoxBorderWidth(0.7);
    setBoundingBoxBorderColor(vec4(defaultColor(), 0.30));
  }
}"""
VIEWS = {'prediction': (PREDICTION,), 'truth': (REFERENCE,),
         'overlay': (PREDICTION, REFERENCE), 'lc': ('lc',)}


def _completion_data(data, low, high):
    """Read optional per-prompt destinations on the saved prediction grid."""
    tracing = data.get('tracing')
    if tracing is None:
        return None, []
    if not isinstance(tracing, dict) or tracing.get('method') != 'saem2_3d_completion':
        raise ValueError('Unknown saved tracing method')
    initial = tracing.get('initial_boxes')
    entries = tracing.get('completions')
    if (type(initial) is not int or not 0 <= initial <= len(data['boxes'])
            or not isinstance(entries, list) or len(entries) != len(data['boxes']) + len(data['points'])):
        raise ValueError('Saved completion records must match the prompt order')
    for entry in entries:
        if entry is None:
            continue
        point = entry.get('position_xyz') if isinstance(entry, dict) else None
        if (not isinstance(point, list) or len(point) != 3 or any(type(v) is not int for v in point)
                or np.any(point < low) or np.any(point >= high)
                or type(entry.get('voxels')) is not int or entry['voxels'] <= 0):
            raise ValueError('Invalid saved completion location or volume')
    return initial, entries


class OverviewExample:
    """One native-grid prediction, reference labels and their input gestures."""

    def __init__(self, viewer, report, directory, publish):
        self.viewer = viewer
        root = Path(directory)
        data = json.loads((root/'prompts.json').read_text(encoding='utf-8'))
        ids = data['neurons']
        if (len(ids) != len(COLORS) or len(set(ids)) != len(ids)
                or any(type(i) is not int or i <= 0 for i in ids)):
            raise ValueError('Invalid neuron IDs in the Fish-X tracing example')
        resolution = report['resolution_xyz_nm']
        low = np.asarray(report['voxel_offset_xyz'])
        high = low + report['shape_xyz']
        if not np.array_equal(data['resolution_nm'], resolution):
            raise ValueError('Example prompts must use the overview resolution')
        for folder in ('prediction', 'ground_truth', 'lc_minus_gt'):
            info = json.loads((root/folder/'info').read_text(encoding='utf-8'))
            scale, offset, size = geometry(info)
            if (info.get('type') != 'segmentation' or not np.array_equal(scale, resolution)
                    or not np.array_equal(offset, low) or not np.array_equal(offset+size, high)):
                raise ValueError(f'Example {folder} must match the overview grid')

        self.menu = []
        self.locations = []
        self.context = {name: list(viewer.state.layers[name].segments) for name in ('lcpre', 'lcsyn')
                        if name in viewer.state.layers and viewer.state.layers[name].segments}
        self.focus = 0
        self.patch_only = bool(report.get('interactive', {}).get('raw_patches'))
        self.counts = {key: len(data[key]) for key in ('boxes', 'points')}
        self.initial_boxes, self.completions = _completion_data(data, low, high)
        boxes, points = [], []
        # Boxes are half-open in XY. Points denote the centers of native voxels.
        for kind, records in (('box', data['boxes']), ('point', data['points'])):
            for index, row in enumerate(records, 1):
                if len(row) != (6 if kind == 'box' else 4) or any(type(v) is not int for v in row):
                    raise ValueError(f'Invalid example {kind}')
                neuron, x, y, z, *end = row
                position = np.array([x, y, z])
                if neuron not in ids or np.any(position < low) or np.any(position >= high):
                    raise ValueError('Example prompt is outside the overview or has an unknown ID')
                description = f'LC {neuron} · {kind} {index} · z {z}'
                if self.initial_boxes is not None:
                    description += ' · initial' if end and index <= self.initial_boxes else ' · correction'
                self.menu.append(description)
                if end:
                    x2, y2 = end
                    if not (x < x2 <= high[0] and y < y2 <= high[1]):
                        raise ValueError('Invalid example box bounds')
                    boxes.append(ng.AxisAlignedBoundingBoxAnnotation(
                        id=f'box-{index}', description=description,
                        point_a=[x, y, z], point_b=[x2, y2, z+1]))
                    self.locations.append(([(x+x2)/2, (y+y2)/2, z+.5], max(x2-x, y2-y), BOXES))
                else:
                    point = [x+.5, y+.5, z+.5]
                    points.append(ng.PointAnnotation(id=f'point-{index}', description=description, point=point))
                    self.locations.append((point, 90, POINTS))

        # Map each green window to a saved prompt on the same native grid.
        self.window_prompts = {}
        for window in report.get('boxes', []):
            for index, (point, _, _) in enumerate(self.locations, 1):
                if all(a <= p < b for a, p, b in zip(window['point_a'], point, window['point_b'])):
                    self.window_prompts[window['window_index']] = index
                    break
        colors = dict(zip(map(str, ids), COLORS))
        self.layers = {
            # Keep the original neuron IDs outside the evaluated region in every comparison.
            LC_REMAINDER: ng.SegmentationLayer(
                source=publish(root/'lc_minus_gt'), segments=ids, hover_highlight=False,
                segment_colors=colors, selected_alpha=.30, not_selected_alpha=0),
            PREDICTION: ng.SegmentationLayer(
                source=publish(root/'prediction'), segments=ids, hover_highlight=False,
                segment_colors=colors, selected_alpha=.55, not_selected_alpha=0),
            # The bundled reference contains only the evaluated distal parts of each neuron.
            REFERENCE: ng.SegmentationLayer(
                source=publish(root/'ground_truth'), segments=ids, hover_highlight=False,
                segment_colors={str(i): '#ff549a' for i in ids}, selected_alpha=.5, not_selected_alpha=0),
            BOXES: ng.LocalAnnotationLayer(dimensions=viewer.state.dimensions, shader=BOX_SHADER,
                                          annotation_color='#fff5ab', annotations=boxes),
            POINTS: ng.LocalAnnotationLayer(dimensions=viewer.state.dimensions,
                                           annotation_color='#51f5ff', annotations=points),
        }
        with viewer.txn() as state:
            self.home = {key: getattr(state, key) for key in (
                'position', 'cross_section_scale', 'projection_scale', 'projection_orientation')}
            # The saved tracing covers five neurons, including two without a process window.
            state.layers['lc'].layer.segments = ids
            state.layers['lc'].layer.segment_colors = colors
            for name, layer in self.layers.items():
                state.layers[name] = layer
            self._show(state, 'prediction')
        report['segments'] = ids
        report['overview_tracing'] = dict(neurons=ids, boxes=len(boxes), points=len(points))
        if self.initial_boxes is not None:
            report['overview_tracing'].update(method=data['tracing']['method'], initial_boxes=self.initial_boxes)

    @staticmethod
    def _show(state, view):
        state.layers[LC_REMAINDER].visible = True
        for name in (PREDICTION, REFERENCE, 'lc'):
            state.layers[name].visible = name in VIEWS[view]
        reference = state.layers[REFERENCE].layer
        reference.selected_alpha = .30 if view == 'overlay' else .55
        reference.object_alpha = .30 if view == 'overlay' else 1.

    def status(self):
        layers = self.viewer.state.layers
        visible = {layer.name for layer in layers if layer.visible}
        selected = visible.intersection((PREDICTION, REFERENCE, 'lc'))
        view = next((name for name, group in VIEWS.items() if set(group) == selected), None)
        return dict(view=view, boxes=BOXES in visible, points=POINTS in visible, focus=self.focus,
                    counts=self.counts, patch_only=self.patch_only,
                    initial_boxes=self.initial_boxes,
                    completion=self.completions[self.focus-1] if self.focus and self.completions else None,
                    context={name: name in visible for name in self.context if name in layers})

    def update(self, payload):
        if not isinstance(payload, dict) or len(payload) != 1:
            raise ValueError('Expected one overview display control')
        key, value = next(iter(payload.items()))
        with self.viewer.txn() as state:
            for name, layer in self.layers.items():
                if name not in state.layers:
                    state.layers[name] = layer
            if key == 'view' and isinstance(value, str) and value in VIEWS:
                if 'lc' not in state.layers:
                    raise ValueError('Restore the lc layer by reopening the viewer')
                self._show(state, value)
            elif key in self.context and key in state.layers and type(value) is bool:
                layer = state.layers[key]
                if value and not layer.segments:
                    layer.segments = self.context[key]
                layer.visible = value
            elif key in ('boxes', 'points') and type(value) is bool:
                state.layers[BOXES if key == 'boxes' else POINTS].visible = value
            elif key == 'completion' and type(value) is int and 1 <= value <= len(self.completions):
                entry = self.completions[value-1]
                if entry is None:
                    raise ValueError('This prompt has no separate 3D addition')
                state.cross_section_orientation = [0, 0, 0, 1]
                state.position = [v+.5 for v in entry['position_xyz']]
                state.cross_section_scale = .65
                state.projection_scale = 900
                if not state.layers[PREDICTION].visible:
                    self._show(state, 'prediction')
                self.focus = value
            elif key == 'focus' and type(value) is int and 0 <= value <= len(self.locations):
                state.cross_section_orientation = [0, 0, 0, 1]
                if value:
                    position, width, name = self.locations[value-1]
                    state.position = position
                    state.cross_section_scale = max(.45, width/150)
                    state.projection_scale = max(800, width*10)
                    state.layers[name].visible = True
                else:
                    for attr, initial in self.home.items():
                        setattr(state, attr, initial)
                self.focus = value
            else:
                raise ValueError('Unknown overview display control')
