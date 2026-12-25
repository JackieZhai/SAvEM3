"""Score 3D instance segmentations against a dense ground truth volume."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from repro.volume import load_volume, validate_labels


def _metric_labels(volume):
    labels = validate_labels(volume)
    # Sparse external IDs can exceed the addressable size of a contingency table.
    if int(labels.max()) > labels.size:
        ids, inverse = np.unique(labels, return_inverse=True)
        return inverse.reshape(labels.shape) + int(ids[0] != 0)
    return labels


def metrics(gt, seg):
    gt, seg = _metric_labels(gt), _metric_labels(seg)
    if gt.shape != seg.shape or not np.any(gt):
        raise ValueError('Evaluation requires matching shapes and nonempty foreground GT')
    from skimage.metrics import adapted_rand_error, variation_of_information
    arand = adapted_rand_error(gt, seg, ignore_labels=(0,))[0]
    vs, vm = variation_of_information(gt, seg, ignore_labels=(0,))
    return vs, vm, vs + vm, arand


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gt', required=True)
    ap.add_argument('--preds', required=True, nargs='+', help='Space- or comma-separated segmentation paths')
    ap.add_argument('--names', default=None, nargs='+', help='Space- or comma-separated display names (default: filenames)')
    args = ap.parse_args()

    gt = load_volume(args.gt)
    preds = [p for group in args.preds for p in group.split(',') if p]
    names = ([n for group in args.names for n in group.split(',') if n] if args.names else
             [Path(p).name for p in preds])
    if not preds or len(names) != len(preds):
        ap.error('Supply one name for each prediction')

    print(f'{"Method":<22}{"VoI-split":>10}{"VoI-merge":>10}{"VoI":>10}{"ARand":>10}')
    print('-' * 62)
    for name, path in zip(names, preds):
        seg = load_volume(path)
        vs, vm, voi, arand = metrics(gt, seg)
        print(f'{name:<22}{vs:>10.4f}{vm:>10.4f}{voi:>10.4f}{arand:>10.4f}')


if __name__ == '__main__':
    main()
