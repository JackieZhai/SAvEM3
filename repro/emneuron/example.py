"""Extract a reproducible section and 3D crop from the bundled Fish-X window."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def example(*, section_z=195):
    """Use the first window's saved box section or another plane in the first block."""
    folder = Path(__file__).resolve().parents[2] / "probe-em" / "examples" / "fish_x_lc_ne"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    path = folder / "neuron_30003.zip"
    expected = next(a["sha256"] for a in manifest["archives"] if a["file"] == path.name)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected Fish-X archive at {path}")

    # Only the first block of Z sections is needed. The stored chunks are XYZ,
    # with X varying fastest. Read them directly as ZYX in NumPy.
    prefix = f"process_windows/{path.stem}/cache/raw/"
    with ZipFile(path) as archive:
        scale = json.loads(archive.read(prefix + "info"))["scales"][0]
        x0, y0, z0 = scale["voxel_offset"]
        width, height, _ = scale["size"]
        dx, dy, dz = scale["chunk_sizes"][0]
        if not z0 <= section_z < z0 + dz:
            raise ValueError(f"Expected a section in the first block, Z = {z0} to {z0 + dz - 1}")
        slab = np.empty((dz, height, width), dtype=np.uint8)
        for y in range(0, height, dy):
            for x in range(0, width, dx):
                name = f"{x0+x}-{x0+x+dx}_{y0+y}-{y0+y+dy}_{z0}-{z0+dz}.gz"
                data = gzip.decompress(archive.read(prefix + scale["key"] + "/" + name))
                slab[:, y:y+dy, x:x+dx] = np.frombuffer(data, np.uint8).reshape(dz, dy, dx)
    return slab[section_z - z0].copy(), slab[:30, 48:288, 176:416].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New directory for section.npy and volume.npy")
    args = parser.parse_args()
    section, volume = example()
    if args.directory.exists():
        parser.error("Choose a new directory to preserve existing files")
    args.directory.mkdir(parents=True)
    for name, array in (("section.npy", section), ("volume.npy", volume)):
        path = args.directory / name
        with path.open("xb") as stream:
            np.save(stream, array, allow_pickle=False)
        print(path, array.shape)


if __name__ == "__main__":
    main()
