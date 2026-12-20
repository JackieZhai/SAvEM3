"""Bounded neuron tracing from native point and box annotations."""
from pathlib import Path
import tempfile

import cv2
import numpy as np

from probe_em.demo_alignment import map_points
from probe_em.model_catalog import SAM2_BACKENDS
from probe_em.propagation import PropagationGrid, check_cancelled


def box_corners(box):
    """Samples around an XY rectangle, all on the same section."""
    x0, y0, x1, y1, z = box
    corners = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    return np.linspace(corners, np.roll(corners, -1, axis=0), 9, endpoint=False).reshape(-1, 3)


def map_box(box, field, *, inverse=False):
    """Bound the transformed perimeter, including curved edges of elastic fields."""
    if field is None:
        return np.asarray(box, float)
    xy = map_points(field, box_corners(box), inverse=inverse)[:, :2]
    return np.r_[xy.min(axis=0), xy.max(axis=0), box[4]]


def prompt_sections(snapshot):
    points = snapshot['points']
    boxes = np.asarray(snapshot.get('boxes', []), float).reshape(-1, 5)
    return sorted(set(map(int, points[:, 2])) | set(map(int, boxes[:, 4])))


def prompts_at(snapshot, z, offset):
    """Translate absolute native prompts into one crop's local XY space."""
    selected = snapshot['points'][:, 2] == z
    points = snapshot['points'][selected, :2]-offset[:2]
    labels = snapshot['labels'][selected]
    rows = [box for box in snapshot.get('boxes', ()) if box[4] == z]
    if len(rows) > 1:
        raise ValueError(f'Use one box per section for each object at z={z}')
    box = np.asarray(rows[0][:4])-np.tile(offset[:2], 2) if rows else None
    if box is None and not np.any(labels == 1):
        raise ValueError(f'Add a positive point or a box on prompted section z={z}')
    return points, labels, box


def predict_section(model, image, points, labels, box=None, *, mask_logits=None):
    """Use a real box prompt on the section decoder, including for SAM2 video anchors."""
    extra = {} if box is None else {'box': box}
    if mask_logits is not None:
        extra['mask_logits'] = mask_logits
    if model.backend in SAM2_BACKENDS:
        prediction = model.predict_refined(image, points, labels, **extra)
        mask, metadata = prediction['mask'], dict(model.metadata)
    elif hasattr(model, 'predict_section'):
        mask, metadata = model.predict_section(image, points, labels, **extra)
    else:
        raise ValueError('Choose an SAEM², SAM2 or MicroSAM2 model for neuron tracing')
    mask = np.asarray(mask)
    if mask.shape != image.shape[:2] or not np.isin(mask, [0, 1]).all():
        raise ValueError('Section model must return a binary mask on the native XY grid')
    return mask.astype(bool), metadata


class OverviewRaw:
    """Read only the native crop around a prompt, even on a whole-volume overview."""
    dtype = np.dtype('uint8')
    ndim = 3

    def __init__(self, offset, shape, *, source=None, windows=(), side=512):
        self.offset = np.asarray(offset, dtype=int)
        self.shape = tuple(map(int, shape))
        self.source = source
        self.windows = list(windows)
        self.side = int(side)
        if self.side < 16 or self.side > 1024:
            raise ValueError('Overview crop width must be between 16 and 1024 pixels')

    def bounds(self, snapshot, z_range, *, clip_depth=False):
        points = [snapshot['points']]
        for box in snapshot.get('boxes', ()):
            # A box can end exactly on the high (exclusive) edge of the volume.
            x0, y0, x1, y1, z = box
            points.append([[x0, y0, z], [np.nextafter(float(x1), x0), np.nextafter(float(y1), y0), z]])
        points = np.concatenate(points)
        if not len(points) or not np.isfinite(points).all():
            raise ValueError('Enter a point or a box in an available raw region')
        low, high = self.offset, self.offset+self.shape
        def inside(a, b):
            return np.all(points >= a) and np.all(points < b)

        if not inside(low, high):
            raise ValueError('Prompt outside overview')
        source = self.source
        if source is None:
            for origin, size, path in self.windows:
                if inside(origin, origin+size):
                    low, high, source = origin, origin+size, path
                    break
            else:
                raise ValueError('Place the prompts inside one yellow test window. Full tracing requires the full raw volume.')
        start, end = map(int, z_range)
        if clip_depth:
            start, end = max(start, int(low[2])), min(end, int(high[2])-1)
        if start > end or start < low[2] or end >= high[2]:
            raise ValueError('Choose a section range inside the available raw window')
        size = np.minimum(self.side, (high-low)[:2])
        center = (points[:, :2].min(axis=0)+points[:, :2].max(axis=0))/2
        xy = np.clip(np.floor(center-size/2).astype(int), low[:2], high[:2]-size)
        a, b = np.r_[xy, start], np.r_[xy+size, end+1]
        if not inside(a, b):
            raise ValueError(f'Keep each trace within one {self.side} × {self.side} XY crop and the selected Z range')
        return a, b, source

    def grid(self, snapshot, z_range, cancel, *, clip_depth=False):
        from cloudvolume import CloudVolume
        low, high, source = self.bounds(snapshot, z_range, clip_depth=clip_depth)
        check_cancelled(cancel)
        url = str(source).removeprefix('precomputed://')
        if not url.startswith(('http://', 'https://')):
            url = Path(source).resolve().as_uri()
        volume = CloudVolume(url, mip=0, progress=False, fill_missing=False, parallel=False)
        if not np.allclose(volume.resolution, [8, 8, 30]):
            raise ValueError('Fish-X overview tracing requires the 8 × 8 × 30 nm raw scale')
        raw = np.asarray(volume[tuple(slice(a, b) for a, b in zip(low, high))])[..., 0]
        if raw.dtype != np.uint8 or tuple(high-low) != raw.shape:
            raise ValueError('Incomplete overview raw crop')
        check_cancelled(cancel)
        return SectionGrid(raw, low, int(low[2]), int(high[2])-1)


class SectionGrid(PropagationGrid):
    """A native single section or a bounded sequence with optional registration."""

    def __init__(self, raw, offset, start, end, **kwargs):
        if start != end:
            super().__init__(raw, offset, start, end, **kwargs)
        else:
            self.raw, self.offset = raw, np.asarray(offset)
            self.z_start = self.z_end = int(start)
            self.field = None
            if not self.offset[2] <= start < self.offset[2]+raw.shape[2]:
                raise ValueError('Section outside the available raw volume')

    def image(self, z):
        section = self.raw[:, :, z-int(self.offset[2])].T
        return np.repeat(section[..., None], 3, axis=2)


def _translated(mask, previous, z, grid):
    """Estimate the next profile position from the field and local image motion."""
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    shift = np.zeros(2)
    if grid.field is not None:
        center = np.array([[x+w/2, y+h/2, 0.]])+grid.offset
        center[0, 2] = previous
        aligned = map_points(grid.field, center)
        aligned[0, 2] = z
        shift = (map_points(grid.field, aligned, inverse=True)-center)[0, :2]
    before = grid.raw[:, :, previous-grid.offset[2]].T
    after = grid.raw[:, :, z-grid.offset[2]].T
    # A robust displacement of interior landmarks follows slanted processes.
    corners = cv2.goodFeaturesToTrack(before, 48, .01, 5, mask=mask.view(np.uint8))
    if corners is not None and len(corners) >= 4:
        moved, found, _ = cv2.calcOpticalFlowPyrLK(before, after, corners, None, winSize=(23, 23), maxLevel=2)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None, winSize=(23, 23), maxLevel=2)
        delta = (moved-corners)[:, 0]
        stable = ((found & valid).ravel() > 0) & (np.linalg.norm((back-corners)[:, 0], axis=1) < 2)
        stable &= np.linalg.norm(delta-shift, axis=1) < min(36, max(10, .45*min(w, h)))
        if np.count_nonzero(stable) >= 4:
            shift = np.median(delta[stable], axis=0)
    matrix = np.column_stack((np.eye(2), shift))
    return cv2.warpAffine(mask.view(np.uint8), matrix, mask.shape[::-1], flags=cv2.INTER_NEAREST).astype(bool)


def _match(prediction, prior):
    """Discard detached islands and measure continuity with the preceding section."""
    count, regions = cv2.connectedComponents(prediction.view(np.uint8))
    overlap = np.bincount(regions[prior], minlength=count)
    overlap[0] = 0
    selected = (overlap >= max(1, .05*overlap.max()))[regions]
    intersection = np.count_nonzero(prior & selected)
    return intersection / max(1, np.count_nonzero(prior | selected)), selected


def _profile_from_box(model, grid, z, prior, cancel, *, adjacent=False):
    if not prior.any():
        return None, 0., None
    image = grid.image(z)
    x, y, w, h = cv2.boundingRect(prior.view(np.uint8))
    # A video proposal already follows the section outline. A translated mask
    # needs a little more room for changes in the profile.
    pad = max(2, round(.025*min(w, h))) if adjacent else 1
    options = [(pad, False), (0, True), (-min(3, (min(w, h)-1)//3), True)]
    best = None
    for padding, center in options:
        check_cancelled(cancel)
        box = np.array([max(0, x-padding), max(0, y-padding),
                        min(image.shape[1], x+w+padding), min(image.shape[0], y+h+padding)])
        points = np.empty((0, 2))
        if center:
            distance = cv2.distanceTransform(prior.view(np.uint8), cv2.DIST_L2, 5)
            py, px = np.unravel_index(distance.argmax(), prior.shape)
            points = np.array([[px, py]])
        prediction, _ = predict_section(model, image, points, np.ones(len(points), np.int32), box)
        score, matched = _match(prediction, prior)
        if best is None or score > best[0]:
            best = score, matched, box, points
        if score >= .74 and .75 <= matched.sum()/prior.sum() <= 1.16:
            break
    score, matched, box, points = best
    use_mask = clipped = False
    if not adjacent and getattr(model, 'supports_dense_prompts', False):
        area = np.count_nonzero(prior)
        if score < .86 or abs(np.count_nonzero(matched)-area) > .05*area:
            # Recover thin extensions that a rectangular prompt cannot distinguish
            # from neighbors. A translated adjacent mask is too uncertain for this.
            check_cancelled(cancel)
            inside = cv2.distanceTransform(prior.view(np.uint8), cv2.DIST_L2, 5)
            outside = cv2.distanceTransform((~prior).view(np.uint8), cv2.DIST_L2, 5)
            logits = np.clip(2*(inside-outside), -12., 12.)
            tight = np.array([x, y, x+w, y+h])
            empty = np.empty((0, 2))
            prediction, _ = predict_section(model, image, empty, np.empty(0, np.int32), tight,
                                             mask_logits=logits)
            overlap, candidate = _match(prediction, prior)
            if overlap > score:
                score, matched, box, points, use_mask = overlap, candidate, tight, empty, True
        # A one-sided expansion may have crossed a membrane. Retain the
        # intersection in that case, never filling pixels absent from the decoder.
        added = np.count_nonzero(matched & ~prior)
        lost = np.count_nonzero(prior & ~matched)
        if added > max(.05*area, 2*lost):
            matched &= prior
            clipped = True
    step = dict(z=z, box_xyxy=(box+np.tile(grid.offset[:2], 2)).tolist(), overlap=score,
                positive_xy=(points+grid.offset[:2]).tolist(), mask_prompt=use_mask, clipped_expansion=clipped)
    return matched if score >= .25 else None, score, step


def _video_masks(video, grid, native, cancel, work):
    """Run one private memory bank per trace. Restore the exact native anchors."""
    first = grid.z_start
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        frames = Path(temporary) / 'frames'
        grid.encode(frames, cancel, lossless=video.backend == 'microsam2')
        seeds = {z-first: grid.video_mask(mask, z) for z, mask in native.items()}
        seen = set()
        for index, prediction in video.propagate(frames, {}, mask_inputs=seeds, cancel=cancel):
            check_cancelled(cancel)
            if not 0 <= index <= grid.z_end-first or index in seen:
                raise ValueError('Unexpected or duplicate SAM2 frame')
            seen.add(index)
            if index not in seeds:
                yield first+int(index), grid.native_mask(prediction, first+index)
        if len(seen) != grid.z_end-first+1:
            raise ValueError('Incomplete SAM2 propagation')


def trace_sections(model, grid, snapshot, cancel, progress, work):
    """Predict all anchor masks, then extend each to its nearest unprompted sections."""
    anchors = prompt_sections(snapshot)
    first, last = grid.z_start, grid.z_end
    if not anchors or anchors[0] < first or anchors[-1] > last:
        raise ValueError('All prompted sections must lie inside the selected range')
    count = last-first+1
    masks = np.zeros((count, grid.raw.shape[1], grid.raw.shape[0]), bool)
    native = {}
    details = dict(anchors={}, stops=[], steps=[])
    for z in anchors:
        check_cancelled(cancel)
        points, labels, box = prompts_at(snapshot, z, grid.offset)
        mask, metadata = predict_section(model, grid.image(z), points, labels, box)
        if not mask.any():
            raise ValueError(f'Empty mask at z={z}. Adjust the points or box.')
        native[z] = masks[z-first] = mask
        details['anchors'][str(z)] = metadata
        progress(z, len(native), count, masks)
    if count == len(native):
        details['method'] = 'prompted_sections'
    elif model.backend in SAM2_BACKENDS or getattr(model, 'tracker', None) is not None:
        video = model if model.backend in SAM2_BACKENDS else model.tracker
        details['method'] = 'sam2_video_memory' if video is model else 'saem2_video_boxes'
        done = len(anchors)
        # Release the video predictor and its lock before decoding the boxes.
        proposals = {}
        for z, prediction in _video_masks(video, grid, native, cancel, work):
            if video is model:
                masks[z-first] = prediction
                done += 1
                progress(z, done, count, masks)
            else:
                proposals[z] = prediction
        if video is not model:
            details['tracker'] = dict(video.metadata)
            for z in sorted(proposals, key=lambda section: min(abs(section-a) for a in anchors)):
                mask, score, step = _profile_from_box(model, grid, z, proposals[z], cancel)
                if mask is None:
                    details['stops'].append(dict(z=z, overlap=score))
                else:
                    masks[z-first] = mask
                    details['steps'].append(step)
                done += 1
                progress(z, done, count, masks)
    elif getattr(model, 'supports_box_tracking', False):
        details['method'] = 'saem2_adjacent_boxes'
        done = len(anchors)
        # Interleave the two directions to show useful results close to each seed first.
        directions = []
        for i, z in enumerate(anchors):
            left = first if not i else (anchors[i-1]+z)//2+1
            right = last if i+1 == len(anchors) else (z+anchors[i+1])//2
            directions.extend([(z, -1, left), (z, 1, right)])
        while directions:
            pending = []
            for previous, step, limit in directions:
                check_cancelled(cancel)
                if previous == limit:
                    continue
                z = previous+step
                prior = _translated(masks[previous-first], previous, z, grid)
                mask, score, record = _profile_from_box(model, grid, z, prior, cancel, adjacent=True)
                if mask is None:
                    details['stops'].append(dict(z=z, step=step, overlap=score))
                    continue
                masks[z-first] = mask
                details['steps'].append(record)
                done += 1
                progress(z, done, count, masks)
                pending.append((z, step, limit))
            directions = pending
    else:
        raise ValueError('This model has no cross-section tracker')
    check_cancelled(cancel)
    return masks, details
