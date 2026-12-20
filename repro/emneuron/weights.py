"""Resolve the five EMNeuron models and the separate HQ-SAM encoder."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


@dataclass(frozen=True)
class Weight:
    path: str
    sha256: str


# Only the repository owns the expected digests. Never trust a manifest from
# the user-supplied checkpoint directory to authenticate its own files.
_MANIFEST = Path(__file__).resolve().parents[2] / "models" / "manifest.json"
_DATA = json.loads(_MANIFEST.read_text(encoding="utf-8"))
ENCODER = Weight(_DATA["encoder"]["file"], _DATA["encoder"]["sha256"])
MODELS = {k: Weight(v["file"], v["sha256"]) for k, v in _DATA["models"].items()}
PRESETS = {v["preset"]: k for k, v in _DATA["models"].items() if "preset" in v}

# The existing combined kit and research directory use the same checkpoint bytes.
_KIT_PATHS = {
    "encoder": "weights/sam_hq_vit_h.pth",
    "J4_refined": "saem2_tune/trials/J4_refined/best.pth",
    "P2": "saem2_tune/specialist/profiles/full/P2/best.pth",
    "ZF2_contrast": "saem2_tune/specialist/full/ZF2_contrast/best.pth",
    "C1": "saem2_tune/specialist/signed/full/C1/best.pth",
    "SAvEM3": "savem3/best.pt",
}


def digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Checkpoints:
    """Choose one layout for the entire installation, including partial installations."""

    def __init__(self, path):
        root = Path(path).expanduser().resolve()
        records = {"encoder": ENCODER, **MODELS}
        if not any((root / w.path).is_file() for w in records.values()):
            if (root / "emneuron_runs").is_dir():
                root /= "emneuron_runs"
            if (root / "saem2_tune").is_dir() or (root / _KIT_PATHS["SAvEM3"]).is_file():
                records = {k: Weight(_KIT_PATHS[k], w.sha256) for k, w in records.items()}
        self.root = root
        self.records = records

    def path(self, key):
        return self.root / self.records[key].path

    def checked(self, key):
        path = self.path(key)
        if not path.is_file():
            hint = " Download the full HQ-SAM ViT-H checkpoint." if key == "encoder" else ""
            raise FileNotFoundError(f"Missing {key} checkpoint at {path}.{hint}")
        if digest(path) != self.records[key].sha256:
            raise ValueError(f"Checkpoint checksum mismatch for {key} at {path}")
        return path


def main():
    parser = argparse.ArgumentParser(description="Verify the five released checkpoints against this checkout.")
    parser.add_argument("directory", type=Path, help="Extracted SAvEM3-models directory")
    parser.add_argument("--encoder", action="store_true", help="Also check the separate HQ-SAM ViT-H file")
    args = parser.parse_args()
    files = Checkpoints(args.directory)
    try:
        for key in [*MODELS, *(["encoder"] if args.encoder else [])]:
            print("OK", files.checked(key))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
