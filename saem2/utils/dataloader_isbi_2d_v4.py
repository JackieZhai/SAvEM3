# Copyright by HQ-SAM team
# All rights reserved.

"""Read matching membrane labels, instance masks and frozen encoder features."""
import json
import os
from pathlib import Path
import random

import cv2
import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms


def get_im_gt_name_dict(datasets, flag="valid", max_train=3000000, max_val=1000000, val_r=10):
    """Use whole split records when val_r is None, otherwise reserve the last 1/val_r."""
    if flag not in ("train", "valid"):
        raise ValueError(f"Unknown dataset split: {flag}")
    limit = max_train if flag == "train" else max_val
    records = []
    for source in datasets:
        with open(source["path"], encoding="utf-8") as stream:
            volumes = json.load(stream)
        for name, sections in volumes.items():
            dataset_name = name.replace("/seg_", "/", 1) if name.startswith("AxonEM-") else name
            selected = sorted(sections.items(), key=lambda item: int(item[0]))
            if val_r is not None:
                if val_r < 2 or len(selected) < val_r:
                    raise ValueError(f"{name} needs at least {val_r} sections or separate validation records")
                n_valid = len(selected) // val_r
                selected = selected[:-n_valid] if flag == "train" else selected[-n_valid:]
            samples = [(int(z), int(label)) for z, ids in selected for label in ids]
            if not samples:
                continue
            samples = random.Random(42).sample(samples, min(limit, len(samples)))
            layers, labels = zip(*samples)
            records.append({"dataset_name": dataset_name, "part": [None] * len(samples),
                            "layer": list(layers), "label": list(labels)})
    if not records:
        raise ValueError(f"No labeled instances in the {flag} split")
    return records


class EpochRecords:
    """Apply the training bank's sampling limits to available instances."""
    _limits = {"cremiA": 18000, "cremiC": 12000, "FIB25": 20000,
               "HB-fb-inner": 10000, "SNEMI": 18000}

    def __init__(self, records, validation=False):
        self.records = records
        self.validation = validation

    def get_list(self):
        result = []
        for record in self.records:
            name = record["dataset_name"]
            count = len(record["label"])
            limit = 1500 if name.startswith("AxonEM-") else self._limits.get(name)
            if limit is not None:
                count = min(count, limit // 100 if self.validation else limit)
            indices = random.sample(range(len(record["label"])), count)
            result.append({"dataset_name": name, **{
                key: [record[key][i] for i in indices] for key in ("part", "layer", "label")
            }})
        return result


def create_dataloaders(name_im_gt_list, my_transforms=(), batch_size=1, training=False):
    if not name_im_gt_list:
        return [], []
    datasets = [OnlineDataset([record], transform=transforms.Compose(my_transforms),
                              eval_ori_resolution=not training) for record in name_im_gt_list]
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    if training:
        default = 8 if batch_size > 8 else 4 if batch_size > 4 else 2 if batch_size > 1 else 0
        workers = int(os.environ.get("SAVEM3_NUM_WORKERS", default))
        dataset = ConcatDataset(datasets)
        sampler = DistributedSampler(dataset) if distributed else RandomSampler(dataset)
        batches = torch.utils.data.BatchSampler(sampler, batch_size, drop_last=True)
        if not len(batches):
            raise ValueError("Too few training instances for a full batch. Reduce --batch-size-train")
        return DataLoader(dataset, batch_sampler=batches, num_workers=workers), dataset

    loaders = []
    for dataset in datasets:
        sampler = DistributedSampler(dataset, shuffle=False) if distributed else SequentialSampler(dataset)
        loaders.append(DataLoader(dataset, batch_size, sampler=sampler, num_workers=0))
    return loaders, datasets


class OnlineDataset(Dataset):
    """Load an instance, a membrane map and the corresponding frozen features."""

    def __init__(self, name_im_gt_list, transform=None, eval_ori_resolution=False):
        self.transform = transform
        self.eval_ori_resolution = eval_ori_resolution
        root = Path(os.environ.get("SAVEM3_DATA_ROOT", "."))
        self.embed_root = Path(os.environ.get("SAVEM3_EMBED_ROOT", root / "prepared_embedding"))
        self.label_root = Path(os.environ.get("SAVEM3_LABEL_ROOT", root / "prepared_segments_mul_2d"))
        self.mem_root = Path(os.environ.get("SAVEM3_MEM_ROOT", root / "prepared_segments_mul_mem"))
        self.samples = [
            (record["dataset_name"], layer, label)
            for record in name_im_gt_list
            for layer, label in zip(record["layer"], record["label"])
        ]

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def read_tensor_from_folder(folder_path, layer, label, flag="gt"):
        path = Path(folder_path) / f"{layer:05d}.tif"
        if not path.is_file() and flag == "mem":
            # Record creation also accepts unpadded section numbers.
            path = path.with_name(f"{layer}.tif")
        array = tifffile.imread(path)
        if flag in ("gt", "mem"):
            foreground = array == label if flag == "gt" else array > 0
            resized = cv2.resize(foreground.astype(np.uint8), (1024, 1024), interpolation=cv2.INTER_NEAREST)
            return torch.from_numpy(resized).float().unsqueeze(0) * 255
        if flag != "embed" or array.ndim != 3:
            raise ValueError(f"Expected a three-dimensional feature array in {path}")
        # ViT-B, ViT-L and ViT-H use 768, 1024 and 1280 intermediate channels.
        if array.shape[-1] in (256, 768, 1024, 1280):
            array = array.transpose(2, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))

    def __getitem__(self, idx):
        name, layer, label = self.samples[idx]
        labels = embeddings = Path(name)
        if name.startswith("AxonEM-") and "/" in name:
            group, block = name.split("/", 1)
            labels = Path(group) / ("seg_" + block)
            embeddings = labels
            if not (self.embed_root / embeddings).is_dir():
                embeddings = Path(group) / ("im_" + block)

        read = self.read_tensor_from_folder
        gt = read(self.label_root / labels, layer, label)
        sample = {
            "imidx": torch.tensor(idx),
            "gt_c": gt,
            "mem_c": read(self.mem_root / labels, layer, label, "mem"),
            "embed_c": read(self.embed_root / embeddings / "embed", layer, label, "embed"),
            "embed0_c": read(self.embed_root / embeddings / "embed_interm_0", layer, label, "embed"),
            "shape": torch.tensor(gt.shape[-2:]),
        }
        if self.transform:
            sample = self.transform(sample)
        if self.eval_ori_resolution:
            sample["ori_label"] = gt.to(torch.uint8)
        return sample
