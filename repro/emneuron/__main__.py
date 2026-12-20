"""Predict a native-resolution EM mask from a point set or a tight box."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .weights import Checkpoints, MODELS, PRESETS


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
    if args.negative is not None and args.point is None:
        raise ValueError("--negative requires at least one --point")
    if args.image.suffix.lower() == ".npy":
        raw = np.load(args.image, allow_pickle=False)
    elif args.image.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        raw = tifffile.imread(args.image)
    else:
        raise ValueError("Use a grayscale TIFF or NumPy .npy image")
    point = args.point
    negative = args.negative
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
    parser.add_argument("--models", type=Path, required=True, help="Extracted SAvEM3-models directory")
    parser.add_argument("--image", type=Path, required=True, help="A grayscale uint8 .tif, .tiff or .npy section")
    prompt = parser.add_mutually_exclusive_group(required=True)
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
    parser.add_argument("--preset", choices=PRESETS, default="recommended",
                        help="recommended (J4), profile (P2), specialist (ZF2) or signed (ZF2 then C1)")
    parser.add_argument("--device", default="auto", choices=("cpu", "cuda", "mps", "auto"))
    parser.add_argument("--output", required=True, type=Path, help="New .npz containing mask, logits and membrane")
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("Choose a new .npz output")
    try:
        raw, query = inputs(args)
        files = Checkpoints(args.models)
        key = PRESETS[args.preset]
        if args.preset == "signed":
            # A CLI call predicts one complete prompt. Only instantiate its active head.
            first = PRESETS["specialist"]
            initial = files.checked(first)
            if len(query.get("point_labels", ())) < 2:
                key = first
            decoder = initial if key == first else files.checked(key)
        else:
            decoder = files.checked(key)
        hq = files.checked("encoder")
    except (ValueError, OSError) as error:
        parser.error(str(error))

    import torch

    from repro.sam import resolve_device
    from saem2.predictor import SAEM2Predictor

    model = SAEM2Predictor(hq, decoder, model_type="vit_h", device=resolve_device(args.device))
    if model.refiner is None:
        raise RuntimeError("The released decoder requires its native refiner")
    with torch.inference_mode():
        model.set_image(np.repeat(raw[..., None], 3, axis=-1))
        output = model.predict(**query)
    arrays = {k: output[k] for k in ("mask", "logits", "membrane")}
    if any(v.shape != raw.shape or not np.isfinite(v).all() for v in arrays.values()):
        raise RuntimeError("Invalid predictor output")
    metadata = {
        "model": "ZF2_contrast+C1" if args.preset == "signed" else key,
        "preset": args.preset,
        "active_decoder": key,
        "checkpoint_sha256": MODELS[key].sha256,
        "shape": list(raw.shape),
        "prompt": query,
        "foreground_pixels": int(arrays["mask"].sum()),
        "raw_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
    }
    with args.output.open("xb") as f:
        np.savez_compressed(f, **arrays, metadata=json.dumps(metadata))
    print(args.output, json.dumps(metadata))


if __name__ == "__main__":
    main()
