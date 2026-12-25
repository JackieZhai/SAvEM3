"""Volume and trusted skeleton I/O for the AxonEM evaluator."""
from pathlib import Path
import pickle

import h5py
import numpy as np


HDF5_EXTENSIONS = {".h5", ".hdf", ".hdf5"}
TIFF_EXTENSIONS = {".tif", ".tiff"}


def mkdir(fn, opt=""):
    path = Path(fn)
    if opt == "parent":
        path = path.parent
    path.mkdir(parents=True, exist_ok=True)


def read_vol(filename, dataset_name=None, chunk_id=0, chunk_num=1):
    """Read an HDF5 slab or a complete TIFF stack."""
    extension = Path(filename).suffix.lower()
    if extension in HDF5_EXTENSIONS:
        return read_h5(filename, dataset_name, chunk_id=chunk_id, chunk_num=chunk_num)
    if extension in TIFF_EXTENSIONS:
        if chunk_num != 1 or chunk_id:
            raise ValueError("Use HDF5 for chunked ERL evaluation")
        from tifffile import imread

        return imread(filename)
    raise ValueError(f"Unsupported volume format: {filename}")


def read_pkl(filename):
    """Read sequential pickle objects from a trusted source."""
    data = []
    with open(filename, "rb") as fid:
        while True:
            try:
                data.append(pickle.load(fid))
            except EOFError:
                break
    return data


def write_pkl(filename, content):
    """Store each list item as a separate pickle object."""
    with open(filename, "wb") as stream:
        for item in content if isinstance(content, list) else [content]:
            pickle.dump(item, stream)


def read_h5(filename, dataset_names=None, chunk_id=0, chunk_num=1):
    """Use main when available, or read each named array in order."""
    if not 0 <= chunk_id < chunk_num:
        raise ValueError("Invalid HDF5 chunk index")
    with h5py.File(filename, "r") as handle:
        if dataset_names is None:
            dataset_names = ["main"] if "main" in handle else list(handle)
        elif isinstance(dataset_names, str):
            dataset_names = [dataset_names]
        out = []
        for name in dataset_names:
            dataset = handle[name]
            depth = (dataset.shape[0] + chunk_num - 1) // chunk_num
            out.append(dataset[chunk_id * depth:(chunk_id + 1) * depth])
    return out[0] if len(out) == 1 else out


def write_vol(filename, data, dataset_names=None):
    """Write a volume or a set of named arrays for tile evaluation."""
    extension = Path(filename).suffix.lower()
    arrays = list(data) if isinstance(data, (tuple, list)) else [data]
    if dataset_names is None or isinstance(dataset_names, str):
        dataset_names = [dataset_names or "main"]
    if len(arrays) != len(dataset_names):
        raise ValueError("Supply one dataset name per array")
    if extension in HDF5_EXTENSIONS:
        with h5py.File(filename, "w") as handle:
            for name, array in zip(dataset_names, arrays):
                handle.create_dataset(name, data=array)
    elif extension in TIFF_EXTENSIONS and len(arrays) == 1:
        from tifffile import imwrite

        imwrite(filename, np.asarray(arrays[0]), photometric="minisblack")
    else:
        raise ValueError(f"Unsupported output volume: {filename}")
