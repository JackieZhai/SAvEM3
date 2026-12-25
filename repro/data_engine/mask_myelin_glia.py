"""Write cleaned segmentation and validity layers using label and defect exclusions."""
import argparse
import os
import json
import numpy as np
from tqdm import tqdm

from common import BLACKLIST, data_location_list, ranges_of, cv_path, open_cv
from cloudvolume import CloudVolume


def clean_seg(seg, blacklist):
    """Set excluded labels to zero and return (seg_clean, mask_valid)."""
    seg = seg.copy()
    msk = np.ones_like(seg, dtype=np.uint8)
    for b in blacklist:
        hit = (seg == b)
        msk[hit] = 0
        seg[hit] = 0
    return seg, msk


def process(dataset, blacklist, write_msk=True, suffix='_clean'):
    seg_vol = open_cv(dataset, 'seg')
    if seg_vol is None:
        print(f'[{dataset}] No seg layer; skipping')
        return
    (xs, ys, zs), (xe, ye, ze) = ranges_of(dataset)[0]

    # Write to separate label and validity layers.
    dst_seg = CloudVolume('file://' + cv_path(dataset, 'seg') + suffix, info=seg_vol.info, non_aligned_writes=True, fill_missing=True)
    dst_seg.commit_info()
    dst_msk = None
    if write_msk:
        msk_path = cv_path(dataset, 'msk')
        if msk_path is None:   # No msk entry in location.py; place it beside seg.
            msk_path = os.path.join(os.path.dirname(cv_path(dataset, 'seg')), 'msk')
        info = CloudVolume.create_new_info(num_channels=1, layer_type='image',
                                           data_type='uint8', encoding='raw',
                                           resolution=seg_vol.resolution, voxel_offset=list(seg_vol.voxel_offset),
                                           chunk_size=list(seg_vol.chunk_size),
                                           volume_size=list(seg_vol.volume_size))
        dst_msk = CloudVolume('file://' + msk_path + suffix, info=info, non_aligned_writes=True, fill_missing=True)
        dst_msk.commit_info()

    src_msk = open_cv(dataset, 'msk')  # Existing defect mask, possibly None.
    mye_vol = None
    mye_dir = os.path.join(os.path.dirname(cv_path(dataset, 'seg')), 'mye')
    if os.path.isdir(mye_dir):        # Use a dedicated myelin layer if available.
        mye_vol = CloudVolume('file://' + mye_dir, mip=0, fill_missing=True)
        print(f'[{dataset}] Using myelin layer {mye_dir}')
    for z in tqdm(range(zs, ze), desc=dataset):
        seg = seg_vol[xs:xe, ys:ye, z][..., 0]
        seg_c, msk = clean_seg(seg, blacklist)
        if mye_vol is not None:
            mye = mye_vol[xs:xe, ys:ye, z][..., 0] > 0
            seg_c[mye] = 0
            msk[mye] = 0
        if src_msk is not None:
            msk *= (src_msk[xs:xe, ys:ye, z][..., 0] > 0).astype(np.uint8)
        dst_seg[xs:xe, ys:ye, z] = seg_c[..., None]
        if dst_msk is not None:
            dst_msk[xs:xe, ys:ye, z] = msk[..., None]
    print(f'[{dataset}] Wrote {cv_path(dataset, "seg")}{suffix}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default='',
                    help='Comma-separated datasets; defaults to all datasets with exclusion lists')
    ap.add_argument('--blacklist-json', type=str, default=None,
                    help='Optional JSON: {dataset_name: [labels...]}, overriding common.BLACKLIST')
    ap.add_argument('--no-msk', action='store_true', help='Do not write the msk weight layer')
    args = ap.parse_args()

    bl = dict(BLACKLIST)
    if args.blacklist_json:
        with open(args.blacklist_json) as f:
            bl.update(json.load(f))

    requested = args.datasets.split(',') if args.datasets else sorted(bl)
    names = []
    for group in requested:
        group = group.strip()
        matches = [name for name in data_location_list if name == group or name.startswith(group + '_')]
        if not matches:
            ap.error(f'Unknown dataset or group: {group}')
        names.extend(matches)
    for name in dict.fromkeys(names):
        print(f'== {name} ==')
        process(name, bl.get(name, bl.get(name.split('_', 1)[0], [])), write_msk=not args.no_msk)


if __name__ == '__main__':
    main()
