"""Check the shared light-microscopy entry points without importing the training stack."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pytest

from saem2.light_microscopy.prepare import label2mem, split_files
from saem2.light_microscopy.settings import parse_options, records


def test_source_splits():
    files = [f"cell_{i:05d}_label.tiff" for i in reversed(range(282))]
    train, valid = split_files("bbbc", files[:200])
    assert len(train) == len(valid) == 100
    assert train + valid == sorted(files[:200])
    train, valid = split_files("weak", files)
    assert train == files[:141] and valid == files[141:]
    train, valid = split_files("elong", [])
    assert [int(name[5:10]) for name in train] == [143, 144, 529, 548]
    assert [int(name[5:10]) for name in valid] == [142, 528, 547]
    with pytest.raises(ValueError, match="282"):
        split_files("weak", files[:-1])


def test_membranes_use_diagonal_neighbors_and_keep_wide_ids():
    labels = np.zeros((5, 5), dtype=np.uint16)
    labels[2, 2] = 256
    expected = np.zeros_like(labels, dtype=np.uint8)
    expected[1:4, 1:4] = 255
    assert np.array_equal(label2mem(labels), expected)


def options(monkeypatch, *args):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    parser.add_argument("--restore-model")
    parser.add_argument("--start_epoch", type=int)
    parser.add_argument("--max_epoch_num", type=int)
    monkeypatch.setattr(sys, "argv", ["train_saem2", *args])
    return parse_options(parser, "runs/{dataset}", membrane=True)


@pytest.mark.parametrize("dataset, prefix", [
    ("bbbc", "BBBC039v1"), ("elong", "cell_part_elong"), ("weak", "cell_part_weak"),
])
def test_record_and_epoch_defaults(monkeypatch, tmp_path, dataset, prefix):
    monkeypatch.setenv("SAVEM3_DATA_ROOT", str(tmp_path))
    args = options(monkeypatch, "--dataset", dataset)
    train, valid = records(args)
    assert train[0]["path"] == str(tmp_path / f"{prefix}_train.json")
    assert valid[0]["path"] == str(tmp_path / f"{prefix}_val.json")
    if dataset == "elong":
        assert (args.start_epoch, args.max_epoch_num) == (12, 48)
        assert args.restore_model == str(Path("runs/elong/epoch_11.pth"))
    else:
        assert (args.start_epoch, args.max_epoch_num, args.restore_model) == (0, 12, None)


def test_fresh_fit_and_record_overrides(monkeypatch):
    args = options(monkeypatch, "--dataset", "elong", "--start_epoch", "0",
                   "--record-train", "train.json", "--record-valid", "valid.json")
    assert args.restore_model is None
    train, valid = records(args)
    assert train[0]["path"] == "train.json" and valid[0]["path"] == "valid.json"
