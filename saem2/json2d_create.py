"""Convert prepared membrane TIFFs into per-section labels and SAEM² records."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage
import tifffile


def mem2label(mem_img):
    """Keep 8-connected interiors larger than 0.01 percent of the section."""
    if mem_img.ndim != 2 or not mem_img.size:
        raise ValueError("Expected a nonempty 2D membrane image")
    labels, _ = ndimage.label(mem_img == 0, structure=np.ones((3, 3), bool))
    keep = np.bincount(labels.ravel()) > int(mem_img.size * 0.0001)
    keep[0] = False
    ids = np.flatnonzero(keep)
    labels[~keep[labels]] = 0
    dtype = np.uint32 if ids.size and ids[-1] > np.iinfo(np.uint16).max else np.uint16
    return labels.astype(dtype), ids.tolist()


def section_files(root, name):
    """Validate cache-relative dataset names and sort section numbers numerically."""
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Expected a relative dataset directory: {name}")
    paths = {}
    for path in (root / relative).glob("*.tif"):
        if not path.stem.isdecimal() or not path.is_file():
            continue
        index = int(path.stem)
        if index in paths:
            raise ValueError(f"Duplicate section {index} in {name}")
        paths[index] = path
    if not paths:
        raise ValueError(f"No numbered membrane TIFFs in {root / relative}")
    return sorted(paths.items())


def make_records(datasets, membrane_root, label_root, output):
    """Write labels and a record mapping dataset and section to instance IDs."""
    record = {}
    for name in datasets:
        directory = label_root / name
        sections = section_files(membrane_root, name)
        if directory.resolve() == (membrane_root / name).resolve():
            raise ValueError("The membrane and label directories must be different")
        directory.mkdir(parents=True, exist_ok=True)
        record[name] = {}
        for index, path in sections:
            labels, ids = mem2label(tifffile.imread(path))
            tifffile.imwrite(directory / f"{index:05d}.tif", labels)
            record[name][index] = ids
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output} ({sum(map(len, record.values()))} sections)")


def main():
    root = Path(os.environ.get("SAVEM3_DATA_ROOT", "."))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True, help="Training folders under the membrane root")
    parser.add_argument("--valid", nargs="+", default=[], help="Separate validation folders")
    parser.add_argument("--mem-root", type=Path,
                        default=os.environ.get("SAVEM3_MEM_ROOT", root / "prepared_segments_mul_mem"))
    parser.add_argument("--label-root", type=Path,
                        default=os.environ.get("SAVEM3_LABEL_ROOT", root / "prepared_segments_mul_2d"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    names = [str(Path(name)) for name in args.train + args.valid]
    if len(set(names)) != len(names):
        parser.error("Choose distinct dataset folders for training and validation")
    make_records(args.train, args.mem_root, args.label_root, args.output_dir / "record2d_train.json")
    if args.valid:
        make_records(args.valid, args.mem_root, args.label_root, args.output_dir / "record2d_test.json")


if __name__ == "__main__":
    main()
