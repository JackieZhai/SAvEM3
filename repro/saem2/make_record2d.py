"""Export calibrated membrane TIFFs from configured sections for SAEM² training."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data_engine'))
from common import DATA_ROOT, cv_path, ranges_of, open_cv, encoder_plane  # noqa: E402

import tifffile  # noqa: E402
import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402


def saem2_name(dataset):
    """Map a location.py dataset name to a SAEM² record name."""
    if dataset == 'snemi':
        return 'SNEMI'
    if dataset == 'ac3':
        return 'AC3'
    if dataset.startswith('cremi'):
        return {'cremi_a': 'cremiA', 'cremi_b': 'cremiB', 'cremi_c': 'cremiC'}.get(dataset, dataset)
    if dataset == 'fib25':
        return 'FIB25'
    if dataset.startswith('hemibrain'):
        return 'HB-' + dataset.split('_', 1)[1]          # HB-fb-inner ...
    if dataset.startswith('axonem-h'):
        return 'AxonEM-H/seg_' + dataset.split('_', 1)[1]  # seg_950-0-0
    if dataset.startswith('axonem-m'):
        return 'AxonEM-M/seg_' + dataset.split('_', 1)[1]
    if dataset.startswith('j0126'):
        return 'J0126/' + dataset.split('_', 1)[1]
    if dataset.startswith('segem'):
        return 'SegEM/' + dataset.split('_', 1)[1]
    return dataset


def export_mem_tifs(dataset, out_root, xy_nm=4.0):
    """Export membrane TIFFs, deriving missing membrane layers from eroded labels."""
    ds_name = saem2_name(dataset)
    out_dir = os.path.join(out_root, 'prepared_segments_mul_mem', ds_name)
    os.makedirs(out_dir, exist_ok=True)

    mem_path = cv_path(dataset, 'mem')
    mem_vol = open_cv(dataset, 'mem') if mem_path and os.path.isfile(os.path.join(mem_path, 'info')) else None
    seg_vol = open_cv(dataset, 'seg') if mem_vol is None else None
    if mem_vol is None and seg_vol is None:
        print(f'[{dataset}] No mem/seg layer; skipping')
        return
    (xs, ys, zs), (xe, ye, ze) = ranges_of(dataset)[0]

    need_erode = mem_vol is None
    for z in tqdm(range(zs, ze), desc=ds_name):
        if need_erode:
            import fastmorph
            seg = seg_vol[xs:xe, ys:ye, z][..., 0].copy()
            seg = fastmorph.erode(seg, parallel=4)
            mem = ((seg == 0).astype(np.uint8)) * 255
        else:
            mem = (mem_vol[xs:xe, ys:ye, z][..., 0] > 0).astype(np.uint8) * 255
        resolution = (seg_vol if need_erode else mem_vol).resolution
        mem = encoder_plane(mem, resolution, xy_nm, labels=True).astype(np.uint8)
        tifffile.imwrite(os.path.join(out_dir, '%05d.tif' % (z - zs)), mem)
    print(f'[{dataset}] -> {out_dir} ({ze - zs} sections)')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', type=str, default='snemi,ac3')
    ap.add_argument('--out-root', type=str, default=None,
                    help='Default: $SAVEM3_DATA_ROOT (parent of prepared_segments_mul_mem)')
    ap.add_argument('--xy-nm', type=float, default=4.0, help='Must match precompute_teacher.py --xy-nm')
    args = ap.parse_args()
    out_root = args.out_root or DATA_ROOT
    for name in [d for d in args.datasets.split(',') if d]:
        print(f'== {name} ==')
        export_mem_tifs(name, out_root, args.xy_nm)


if __name__ == '__main__':
    main()
