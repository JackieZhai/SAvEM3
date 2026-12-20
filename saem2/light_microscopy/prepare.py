"""Prepare the labeled sections and record files for one light-microscopy dataset."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .settings import PREFIXES


def split_files(dataset, files):
    """Use the same train and validation membership as the original experiments."""
    if dataset == "elong":
        train = [143, 144, 529, 548]
        valid = [142, 528, 547]
        return ([f"cell_{i:05d}_label.tiff" for i in train],
                [f"cell_{i:05d}_label.tiff" for i in valid])
    if dataset == "bbbc":
        files = sorted(files)
        size = 100
    elif dataset == "weak":
        # The weak-cell experiment split the input directory in listing order.
        size = 141
    else:
        raise ValueError(f"Unknown dataset {dataset!r}")
    if len(files) != 2 * size:
        raise ValueError(f"Expected {2 * size} labels for {dataset}, found {len(files)}")
    return files[:size], files[size:]


def label2mem(label):
    """Mark both sides of each 8-connected label boundary."""
    if label.ndim != 2:
        raise ValueError("Expected a single 2D label image")
    height, width = label.shape
    padded = np.pad(label, 1, mode="edge")
    membrane = np.zeros_like(label, dtype=bool)
    for y in range(3):
        for x in range(3):
            if (y, x) != (1, 1):
                membrane |= label != padded[y:y + height, x:x + width]
    return membrane.astype(np.uint8) * 255


def prepare(dataset):
    from skimage import io, transform
    from tqdm import tqdm

    root = Path(os.environ.get("SAVEM3_DATA_ROOT", "."))
    prefix = PREFIXES[dataset]
    source = root / "prepared_segments" / f"{prefix}_labels"
    labels = Path(os.environ.get("SAVEM3_LABEL_ROOT", root / "prepared_segments_mul_2d")) / prefix
    membranes = Path(os.environ.get("SAVEM3_MEM_ROOT", root / "prepared_segments_mul_mem")) / prefix
    train, valid = split_files(dataset, os.listdir(source))
    labels.mkdir(parents=True, exist_ok=True)
    membranes.mkdir(parents=True, exist_ok=True)
    for split, files in (("train", train), ("val", valid)):
        records = {}
        for name in tqdm(files, desc=f"{prefix} {split}"):
            stem = Path(name).stem.removesuffix("_label")
            image = io.imread(source / name)
            label = transform.resize(image, (1024, 1024), order=0, mode="constant",
                                     preserve_range=True, anti_aliasing=False)
            records[stem] = np.unique(label[label != 0]).tolist()
            io.imsave(membranes / f"{stem}.tif", label2mem(label), check_contrast=False)
            io.imsave(labels / f"{stem}.tif", label, check_contrast=False)
        with (root / f"{prefix}_{split}.json").open("w", encoding="utf-8") as handle:
            json.dump({prefix: records}, handle, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PREFIXES, required=True)
    prepare(parser.parse_args().dataset)
