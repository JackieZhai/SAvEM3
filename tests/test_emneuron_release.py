"""Public model inventory, verification and prompt routing without downloaded weights."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from repro.emneuron import __main__ as cli
from repro.emneuron import weights
from repro.emneuron.example import example


ROOT = Path(__file__).resolve().parents[1]


def test_five_models_and_one_separate_encoder():
    data = json.loads((ROOT / "models/manifest.json").read_text(encoding="utf-8"))
    models = data["models"]
    assert set(models) == {"J4_refined", "P2", "ZF2_contrast", "C1", "SAvEM3"}
    assert models["SAvEM3"]["requires"] == []
    assert models["C1"]["requires"] == ["encoder", "ZF2_contrast"]
    assert weights.PRESETS == {"recommended": "J4_refined", "profile": "P2",
                               "specialist": "ZF2_contrast", "signed": "C1"}
    records = [*models.values(), data["encoder"]]
    assert len({r["file"] for r in records}) == len({r["sha256"] for r in records}) == 6
    for entry in records:
        assert Path(entry["file"]).name == entry["file"]
        assert entry["bytes"] > 0 and len(bytes.fromhex(entry["sha256"])) == 32


def test_downloaded_manifest_cannot_override_a_digest(tmp_path):
    model = weights.MODELS["P2"]
    path = tmp_path / model.path
    path.write_bytes(b"corrupt")
    data = json.loads((ROOT / "models/manifest.json").read_text(encoding="utf-8"))
    data["models"]["P2"]["sha256"] = weights.digest(path)
    (tmp_path / "manifest.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checksum mismatch for P2"):
        weights.Checkpoints(tmp_path).checked("P2")


def test_flat_and_nested_installs_use_the_same_digests(tmp_path):
    kit = tmp_path / "emneuron_runs"
    (kit / "saem2_tune").mkdir(parents=True)
    records = weights.Checkpoints(tmp_path)
    assert records.root == kit
    assert records.path("SAvEM3") == kit / "savem3/best.pt"
    assert records.path("P2") == kit / "saem2_tune/specialist/profiles/full/P2/best.pth"
    assert records.records["P2"].sha256 == weights.MODELS["P2"].sha256
    current = tmp_path / weights.MODELS["SAvEM3"].path
    current.touch()
    files = weights.Checkpoints(tmp_path)
    assert files.path("SAvEM3") == current
    with pytest.raises(FileNotFoundError, match="ViT-H"):
        files.checked("encoder")


def test_example_matches_the_native_fishx_window():
    section, volume = example()
    assert section.dtype == volume.dtype == np.uint8
    assert section.shape == (512, 512) and volume.shape == (30, 240, 240)
    assert hashlib.sha256(section.tobytes()).hexdigest() == (
        "46f4f7231829bd17061f64d8411365ed372be44aebe667ad8363fd43bd152429"
    )
    assert hashlib.sha256(example(section_z=212)[0].tobytes()).hexdigest() == (
        "272b92319da7bccf17a7468567076ed48415a0467ca8a8175bf153f4c4999faf"
    )
    with pytest.raises(ValueError, match="first block"):
        example(section_z=180)
    assert hashlib.sha256(volume.tobytes()).hexdigest() == (
        "93389a773922104901088fc2ef544653128c2f89f96bc6227ea1f60d3ce85b3a"
    )


@pytest.mark.parametrize("preset,prompt,head", [
    ("profile", "--point 5 6", "P2"),
    ("recommended", "--box 0 2 15 13", "J4_refined"),
    ("specialist", "--point 1 4", "ZF2_contrast"),
    ("signed", "--point 1 4", "ZF2_contrast"),
    ("signed", "--box 0 2 15 13", "ZF2_contrast"),
    ("signed", "--point 1 4 --point 5 6", "C1"),
    ("signed", "--point 5 6 --negative 1 4", "C1"),
])
def test_section_cli_uses_active_checkpoint(tmp_path, monkeypatch, preset, prompt, head):
    from saem2 import predictor

    checked = []

    def checked_file(self, key):
        checked.append(key)
        return self.path(key)

    class Predictor:
        def __init__(self, encoder, decoder, model_type, device):
            assert encoder.name == weights.ENCODER.path
            assert decoder.name == weights.MODELS[head].path
            assert str(device) == "cpu" and model_type == "vit_h"
            self.refiner = object()

        def set_image(self, image):
            assert image.shape == (14, 16, 3)

        def predict(self, **query):
            if "--negative" in prompt:
                assert query == {"point_coords": [[5, 6], [1, 4]], "point_labels": [1, 0]}
            if "--box" in prompt:
                assert query == {"box": [0, 2, 15, 13]}
            return {k: np.zeros((14, 16), bool) for k in ("mask", "membrane", "logits")}

    src, dst = tmp_path / "section.npy", tmp_path / "result.npz"
    np.save(src, np.zeros((14, 16), np.uint8))
    monkeypatch.setattr(predictor, "SAEM2Predictor", Predictor)
    monkeypatch.setattr(weights.Checkpoints, "checked", checked_file)
    monkeypatch.setattr(sys, "argv", ["predict", "--models", str(tmp_path), "--image", str(src), "--preset",
                                     preset, *prompt.split(), "--device", "cpu", "--output", str(dst)])
    cli.main()
    assert set(checked) == {"encoder", head} | ({"ZF2_contrast"} if head == "C1" else set())
    with np.load(dst, allow_pickle=False) as data:
        info = json.loads(data["metadata"].item())
        assert info["active_decoder"] == head
        assert info["checkpoint_sha256"] == weights.MODELS[head].sha256
    with pytest.raises(SystemExit):
        cli.main()


@pytest.mark.parametrize("prompt", [
    "--point 16 1", "--point nan 1", "--negative 1 4",
    "--box 0 2 17 10", "--box 0 2 8 10 --negative 1 1",
    "--point 1 3 --box 0 2 8 10", "--point 2 3 --preset excluded",
])
def test_bad_prompt_or_unknown_model_is_rejected_before_loading(tmp_path, monkeypatch, prompt):
    src = tmp_path / "section.npy"
    np.save(src, np.zeros((14, 16), np.uint8))
    monkeypatch.setattr(weights.Checkpoints, "checked", lambda *_: pytest.fail("unexpected weight access"))
    monkeypatch.setattr(sys, "argv", ["predict", "--models", str(tmp_path), "--image", str(src),
                                     *prompt.split(), "--output", str(tmp_path / "result.npz")])
    with pytest.raises(SystemExit):
        cli.main()
    assert not (tmp_path / "result.npz").exists()
