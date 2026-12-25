"""SAEM² record generation, split isolation and AC4 configuration contracts."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_ac4_configs_are_reproducible_without_a_training_run(tmp_path):
    yaml = pytest.importorskip("yaml")
    from repro.savem3.gen_ablation_cfg import ABLATIONS, BASE

    base = yaml.safe_load(Path(BASE).read_text())
    assert base["TRAIN"]["resume"] is False
    assert base["TRAIN"]["load_path"] is None
    generator = ROOT / "repro" / "savem3" / "gen_ablation_cfg.py"
    subprocess.run([sys.executable, str(generator), "--out-dir", str(tmp_path)], check=True)
    assert {p.stem for p in tmp_path.glob("*.yaml")} == set(ABLATIONS)
    for name in ABLATIONS:
        config = yaml.safe_load((tmp_path / f"{name}.yaml").read_text())
        assert config["NAME"] == name and config["MODEL"] == base["MODEL"]
        assert config["TRAIN"]["resume"] is False and config["TRAIN"]["model_id"] is None
        active = config["TRAIN"]
        flow = name == "ab5_bdy_embed_feat_2nd"
        assert (config["DATA"]["dataset_name"] == "ac4-triplet-flow") == flow
        assert (active["loss_motion_func"] is not None) == flow
        assert (active["loss_smooth_func"] is not None) == flow
        if name == "ab1_bdy_only":
            assert active["loss_lambda_func"] is None
        elif name == "ab3_bdy_embed":
            assert active["loss_lambda_embed"] == 1 and active["loss_lambda_feat"] == 0
        else:
            assert active["loss_lambda_feat"] == active["loss_lambda_embed"] == 1


def test_membrane_conversion_preserves_diagonal_connectivity_and_excludes_dust():
    pytest.importorskip("scipy")
    pytest.importorskip("tifffile")
    from saem2.json2d_create import mem2label

    membrane = np.ones((100, 100), np.uint8)
    membrane[1, 1] = membrane[2, 2] = membrane[7, 7] = 0
    labels, ids = mem2label(membrane)
    assert len(ids) == 1
    assert labels[1, 1] == labels[2, 2] == ids[0]
    assert labels[7, 7] == 0


def test_spatially_separate_records_load_every_section(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("cv2")
    tifffile = pytest.importorskip("tifffile")
    from saem2.json2d_create import main
    from saem2.utils.dataloader_isbi_2d_v4 import EpochRecords, create_dataloaders, get_im_gt_name_dict

    for key in ("SAVEM3_EMBED_ROOT", "SAVEM3_MEM_ROOT", "SAVEM3_LABEL_ROOT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SAVEM3_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("SAVEM3_NUM_WORKERS", "0")
    for name in ("SNEMI", "AC3"):
        mem = tmp_path / "prepared_segments_mul_mem" / name
        mem.mkdir(parents=True)
        for z in (12, 4, 2):
            image = np.zeros((48, 48), np.uint8)
            image[:, 23:25] = 255
            tifffile.imwrite(mem / f"{z:05d}.tif", image)
            for layer, channels in (("embed", 256), ("embed_interm_0", 1280)):
                folder = tmp_path / "prepared_embedding" / name / layer
                folder.mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(folder / f"{z:05d}.tif", np.full((4, 4, channels), z, np.float32),
                                 photometric="minisblack")
    monkeypatch.setattr(sys, "argv", ["json2d_create", "--train", "SNEMI", "--valid", "AC3",
                                     "--output-dir", str(tmp_path)])
    main()
    for flag, split, name in (("train", "train", "SNEMI"), ("valid", "test", "AC3")):
        path = tmp_path / f"record2d_{split}.json"
        assert list(json.loads(path.read_text())[name]) == ["2", "4", "12"]
        records = get_im_gt_name_dict([{"path": path}], flag=flag, val_r=None)
        epoch = EpochRecords(records, validation=flag == "valid").get_list()
        assert epoch[0]["dataset_name"] == name
        assert sorted(epoch[0]["layer"]) == [2, 2, 4, 4, 12, 12]
        loader, dataset = create_dataloaders(epoch, batch_size=6, training=True)
        assert loader.num_workers == 0 and len(loader) == 1
        example = dataset[0]
        assert example["embed_c"].shape == (256, 4, 4)
        assert example["embed0_c"].shape == (1280, 4, 4)
        assert example["embed_c"][0, 0, 0].item() == epoch[0]["layer"][0]
        assert not (example["gt_c"] * example["mem_c"]).any()


def test_single_record_reserves_highest_sections_for_validation(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("cv2")
    pytest.importorskip("tifffile")
    from saem2.utils.dataloader_isbi_2d_v4 import get_im_gt_name_dict

    path = tmp_path / "data.json"
    path.write_text(json.dumps({"volume": {z: [1] for z in reversed(range(20))}}))
    source = [{"path": path}]
    train = get_im_gt_name_dict(source, flag="train")[0]["layer"]
    valid = get_im_gt_name_dict(source, flag="valid")[0]["layer"]
    assert sorted(train) == list(range(18))
    assert sorted(valid) == [18, 19]


@pytest.mark.parametrize("channels", [768, 1024, 1280])
def test_intermediate_features_accept_hwc_and_chw_layouts(tmp_path, channels):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("cv2")
    tifffile = pytest.importorskip("tifffile")
    from saem2.utils.dataloader_isbi_2d_v4 import OnlineDataset

    expected = np.arange(channels * 12, dtype=np.float32).reshape(channels, 3, 4)
    for array in (expected, expected.transpose(1, 2, 0)):
        tifffile.imwrite(tmp_path / "00000.tif", array, photometric="minisblack")
        restored = OnlineDataset.read_tensor_from_folder(tmp_path, 0, None, flag="embed")
        np.testing.assert_array_equal(restored.numpy(), expected)


@pytest.mark.parametrize("dtype", [np.uint32, np.uint64])
def test_ac4_rotation_preserves_large_label_ids_and_xy_order(dtype):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("torch")
    from savem3.augmentation.rotation import Rotate

    labels = np.zeros((2, 6, 9), dtype=dtype)
    large_id = np.iinfo(dtype).max - 1
    labels[:, 2, 3] = large_id
    labels[:, 2, 4] = large_id + 1
    labels[:, -1, -1] = 42
    transform = np.array([[1., 0., 2.], [0., 1., -1.]])
    rotated = Rotate().rotate(labels, transform, cv2.INTER_NEAREST)
    assert rotated.shape == labels.shape and rotated.dtype == dtype
    assert np.all(rotated[:, 1, 5] == large_id) and np.all(rotated[:, 1, 6] == large_id + 1)
    assert not rotated[:, :, :2].any() and not rotated[:, -1, :].any()
