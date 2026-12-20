"""Run one native grayscale EM image through a verified EMNeuron SAEM² model."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def weights(run, preset):
    study = run / "saem2_tune"
    locked = read(study / "finalists.json")
    if preset == "specialist":
        root = study / "specialist"
        lock = read(root / "locked.json")
        key = lock["recommended"]
        choice = read(root / "selection.json")
        if (
            key not in {"ZF1_native", "ZF2_contrast", "ZF3_large", "ZF4_mira"}
            or choice["recommended"] != key
            or lock["selection_sha256"] != sha(root / "selection.json")
            or lock["features_sha256"] != sha(root / "features.json")
            or choice["selected"][key]["epoch"] != lock["weights"][key]["epoch"]
        ):
            raise ValueError("Inconsistent specialist selection")
        encoder = read(root / "features.json")["hq_sha256"]
        expected = lock["weights"][key]["sha256"]
        decoder = root / "full" / key / "best.pth"
    elif preset == "profile":
        root = study / "specialist/profiles"
        lock = read(root / "locked.json")
        key = lock["selected"]
        choice = read(root / "selection.json")
        decoder = root / "full" / key / "best.pth"
        if (
            key not in {"P1", "P2", "P3", "P4"}
            or choice["selected"] != key
            or lock["selection_sha256"] != sha(root / "selection.json")
            or choice["features_sha256"] != sha(root / "views.json")
            or choice["plan_sha256"] != sha(root / "PLAN.md")
            or choice["epoch"] != 16
            or lock["weights"][key]["epoch"] != 16
            or read(decoder.parent / "config.json")["selection_sha256"] != lock["selection_sha256"]
        ):
            raise ValueError("Inconsistent profile follow-up selection")
        encoder = read(root / "views.json")["hq_sha256"]
        expected = lock["weights"][key]["sha256"]
    elif preset == "excluded":
        root = study / "zfish/holdout"
        info = read(root / "audit.json")
        key = "excluded"
        decoder = root / "trials" / key / "best.pth"
        expected = info["tuned_sha256"]
        if info["recipe_from"] != locked["recommended"]:
            raise ValueError("The reduced fit used a different recipe")
        encoder = info["hq_sha256"]
    else:
        key = locked[preset]
        record = next(row for row in locked["candidates"] if row["key"] == key)
        folder = study / "trials" / key
        decoder = folder / "best.pth"
        cfg = folder / "config.json"
        if sha(cfg) != record["config_sha256"]:
            raise ValueError("Incompatible selected configuration")
        encoder = read(cfg)["hq_sha256"]
        expected = record["sha256"]
    hq = run / "weights/sam_hq_vit_h.pth"
    if sha(decoder) != expected or sha(hq) != encoder:
        raise ValueError("Model checksum differs from the training record")
    return key, hq, decoder, expected


def point_prompt(positive, negative, height, width):
    """Build one joint prompt, in the same order used to evaluate the saved traces."""
    coords = []
    labels = []
    for group, label in [(positive, 1), (negative, 0)]:
        if group is None:
            continue
        a = np.atleast_2d(np.asarray(group, dtype=np.float64))
        if (
            a.ndim != 2
            or a.shape[1] != 2
            or not len(a)
            or not np.isfinite(a).all()
            or (a < 0).any()
            or (a >= [width, height]).any()
        ):
            raise ValueError("Each point must be finite and lie in the image")
        coords.extend(a.tolist())
        labels.extend([label] * len(a))
    if 1 not in labels:
        raise ValueError("Supply at least one positive point")
    return {"point_coords": coords, "point_labels": labels}


def inputs(args):
    negative = getattr(args, "negative", None)
    if negative is not None and (args.point is None or args.box is not None):
        raise ValueError("--negative requires at least one --point on a custom image")
    if args.example is not None:
        if args.point is not None or args.box is not None:
            raise ValueError("The example uses its first saved positive point")
        folder = args.run / "saem2_tune/fishx"
        spec = read(folder / "starter_examples.json")
        archive = folder / "starter_examples.npz"
        if sha(archive) != spec["sha256"] or not 0 <= args.example < len(spec["targets"]):
            raise ValueError("Wrong example archive or index")
        with np.load(archive, allow_pickle=False) as data:
            raw = data["raw"][args.example]
            target = int(data["targets"][args.example])
            if target != spec["targets"][args.example]:
                raise ValueError("Wrong example index")
        prompts = read(folder / "targets.json")
        row = next(r for r in prompts["saved"] if r["status"] == "matched" and r["target"] == target)
        point = row["xy"]
    else:
        if args.point is None and args.box is None:
            raise ValueError("Supply --point X Y or --box LEFT TOP RIGHT BOTTOM")
        if args.image.suffix.lower() == ".npy":
            raw = np.load(args.image, allow_pickle=False)
        elif args.image.suffix.lower() in (".tif", ".tiff"):
            import tifffile

            raw = tifffile.imread(args.image)
        else:
            raise ValueError("Use a grayscale TIFF or NumPy .npy image")
        point = args.point
    if raw.ndim != 2 or raw.dtype != np.uint8 or not raw.size:
        raise ValueError("Expected one 2D grayscale uint8 section")
    h, w = raw.shape
    if point is not None:
        prompt = point_prompt(point, negative, h, w)
    else:
        x, y, r, b = args.box
        if not (0 <= x < r <= w and 0 <= y < b <= h):
            raise ValueError("Invalid box on the original image")
        prompt = {"box": args.box}
    return raw, prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="A single grayscale uint8 .tif, .tiff or .npy section")
    source.add_argument("--example", type=int, help="An included Fish-X example index, from 0 to 10")
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument(
        "--point",
        nargs=2,
        type=float,
        action="append",
        metavar=("X", "Y"),
        help="Positive point on the object. Repeat for a joint prompt.",
    )
    parser.add_argument(
        "--negative",
        nargs=2,
        type=float,
        action="append",
        metavar=("X", "Y"),
        help="Negative point off the object. Repeat as needed with --point.",
    )
    prompt.add_argument("--box", nargs=4, type=float, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument(
        "--preset",
        choices=["recommended", "standard", "excluded", "specialist", "profile", "signed"],
        default="recommended",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--output", required=True, type=Path, help="New .npz containing mask, logits and membrane probability"
    )
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("Choose a new .npz output")
    raw, query = inputs(args)
    import torch

    if args.preset == "signed":
        from ..specialist.signed.predict import SignedPredictor

        model = SignedPredictor(args.run, device=args.device)
        key = model.model
    else:
        from saem2.predictor import SAEM2Predictor

        key, hq, decoder, expected = weights(args.run, args.preset)
        model = SAEM2Predictor(hq, decoder, model_type="vit_h", device=args.device)
    with torch.inference_mode():
        model.set_image(np.repeat(raw[..., None], 3, axis=-1))
        output = model.predict(**query)
    arrays = {k: output[k] for k in ("mask", "logits", "membrane")}
    if any(v.shape != raw.shape or not np.isfinite(v).all() for v in arrays.values()):
        raise RuntimeError("Invalid predictor output")
    if args.preset == "signed":
        expected = model.checkpoints[output["decoder"]]
    metadata = {
        "model": key,
        "checkpoint_sha256": expected,
        "shape": list(raw.shape),
        "prompt": query,
        "foreground_pixels": int(arrays["mask"].sum()),
        "raw_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
    }
    if args.preset == "signed":
        metadata["active_decoder"] = output["decoder"]
    with args.output.open("xb") as f:
        np.savez_compressed(f, **arrays, metadata=json.dumps(metadata))
    print(args.output, json.dumps(metadata))


if __name__ == "__main__":
    main()
