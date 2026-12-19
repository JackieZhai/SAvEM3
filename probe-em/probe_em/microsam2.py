"""MicroSAM2 input geometry for point prompts and SAM 2.1 video memory.

The microscopy checkpoints use 2nd/98th percentile contrast and resize the
longest side, with padding at the right and bottom. Keep the public masks and
prompts in the original pixel grid, including for rectangular process windows.
"""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from probe_em.propagation import check_cancelled


_PERCENTILES = np.array([2, 98], dtype=np.float32)


def _shape(height, width, size):
    scale = size / max(height, width)
    return max(1, int(height * scale + .5)), max(1, int(width * scale + .5))


def _frame(image, size, bounds=None):
    # Computing the percentiles in the same precision as the image matters
    # when an intensity is exactly halfway between two quantized values.
    image = image.astype(np.float32, copy=False)
    if bounds is None:
        lower, upper = np.percentile(image, _PERCENTILES, axis=(0, 1))
    else:
        lower, upper = bounds
    values = np.clip((image - lower) / (upper - lower + 1e-7), 0, 1)
    if bounds is None:
        # The image predictor consumes uint8. Video keeps the normalized floats.
        values = np.rint(values * 255) / 255
    pixels = torch.from_numpy(values.astype(np.float32, copy=False)).permute(2, 0, 1)
    h, w = _shape(*image.shape[:2], size)
    resized = F.interpolate(pixels[None], (h, w), mode='bilinear', align_corners=False, antialias=True)[0]
    square = F.pad(resized, (0, size-w, 0, size-h))
    mean = square.new_tensor([.485, .456, .406])[:, None, None]
    std = square.new_tensor([.229, .224, .225])[:, None, None]
    return (square - mean) / std


class ImageTransforms:
    """SAM2ImagePredictor transforms for the MicroSAM2 point decoder."""

    def __init__(self, resolution):
        self.resolution = resolution

    def __call__(self, image):
        return _frame(image, self.resolution)

    def transform_coords(self, coords, normalize=False, orig_hw=None):
        return coords * (self.resolution / max(orig_hw) if normalize else self.resolution)

    def transform_boxes(self, boxes, normalize=False, orig_hw=None):
        return self.transform_coords(boxes.reshape(-1, 2, 2), normalize, orig_hw)

    def postprocess_masks(self, masks, orig_hw):
        h, w = _shape(*orig_hw, self.resolution)
        square = F.interpolate(masks.float(), (self.resolution, self.resolution),
                               mode='bilinear', align_corners=False)
        return F.interpolate(square[..., :h, :w], orig_hw, mode='bilinear', align_corners=False)


class _VideoFrames:
    """Share contrast across a bounded stack and resize one frame at a time."""

    def __init__(self, volume, size):
        if volume.ndim == 3:
            volume = volume[..., None]
        if volume.ndim != 4 or volume.shape[-1] not in (1, 3) or min(volume.shape) < 1:
            raise ValueError('MicroSAM2 expects a ZYX or ZYXC video block')
        self.volume = volume
        self.bounds = np.percentile(volume.astype(np.float32), _PERCENTILES, axis=(0, 1, 2),
                                    overwrite_input=True)
        self.size = size

    def __getitem__(self, index):
        return _frame(self.volume[index], self.size, self.bounds)


def video_state(predictor, source, offload_state, cancel):
    """Initialize SAM 2.1 memory with lazy frames in a square coordinate system.

    The SAM 2.1 file loader stretches JPEGs to a square. Supply its inference
    state with microscopy-normalized tensors instead, leaving tracking and
    memory updates to the installed video predictor.
    """
    if isinstance(source, np.ndarray):
        volume = source
    else:
        frames = []
        paths = list(Path(source).glob('*.png')) or list(Path(source).glob('*.jpg'))
        for path in sorted(paths, key=lambda p: int(p.stem)):
            check_cancelled(cancel)
            with Image.open(path) as image:
                frames.append(np.array(image if image.mode == 'L' else image.convert('RGB')))
        if not frames:
            raise ValueError('No video frames in the selected range')
        volume = np.stack(frames)
    images = _VideoFrames(volume, predictor.image_size)
    height, width = volume.shape[1:3]
    side = max(height, width)
    state = dict(images=images, num_frames=len(volume), video_height=side, video_width=side,
                 device=predictor.device, storage_device=torch.device('cpu') if offload_state else predictor.device,
                 offload_video_to_cpu=True, offload_state_to_cpu=offload_state, obj_ids=[])
    for key in ('point_inputs_per_obj', 'mask_inputs_per_obj', 'cached_features', 'constants',
                'obj_id_to_idx', 'obj_idx_to_id', 'output_dict_per_obj', 'temp_output_dict_per_obj',
                'frames_tracked_per_obj'):
        state[key] = {}
    return state, (height, width)
