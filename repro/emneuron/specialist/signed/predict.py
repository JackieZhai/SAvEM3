"""An optional second decoder for cumulative point prompts with one shared image embedding."""

from copy import copy

import numpy as np

from ...tune.predict import read, sha, weights
from . import CANDIDATES, EPOCHS, REFERENCE, ROOT


def signed_query(point_coords=None, point_labels=None, box=None):
    if point_coords is None:
        return False
    xy = np.asarray(point_coords)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy):
        raise ValueError("Provide one or more XY locations on the same target")
    labels = np.asarray(point_labels)
    if labels.shape != (len(xy),) or not np.isin(labels, (0, 1)).all() or not (labels == 1).any():
        raise ValueError("Provide one binary label per point and at least one positive")
    return box is None and len(xy) >= 2


def paths(run):
    key, hq, first, base = weights(run, "specialist")
    root = run / ROOT
    lock = read(root / "locked.json")
    sel = read(root / "selection.json")
    model = lock["selected"]
    if (
        key != REFERENCE
        or model not in CANDIDATES
        or model != sel["selected"]
        or lock["selection_sha256"] != sha(root / "selection.json")
        or sel["plan_sha256"] != sha(root / "PLAN.md")
        or lock["plan_sha256"] != sel["plan_sha256"]
        or lock["base_sha256"] != sha(root.parent / "locked.json")
        or lock["initial"] != base
    ):
        raise ValueError("Inconsistent correction selection")
    path = root / "full" / model / "best.pth"
    cfg = read(path.parent / "config.json")
    record = lock["weights"][model]
    if (
        cfg["initial_sha256"] != base
        or cfg["selection_sha256"] != lock["selection_sha256"]
        or cfg["model"] != model
        or record["epoch"] != EPOCHS
        or cfg["epochs"] != EPOCHS
        or sha(path) != record["sha256"]
        or cfg["stage"] != "full"
        or cfg["dev"] is not None
        or cfg["train"] != [0, 1, 2, 3]
    ):
        raise ValueError("Invalid secondary decoder")
    return hq, first, path, model, base, record["sha256"]


class SignedPredictor:
    """Load both verified heads. Only the image and prompt encoders are shared."""

    def __init__(self, run, device="cuda"):
        from repro.savem3.export_teacher import load_decoder
        from saem2.predictor import SAEM2Predictor

        hq, first, second, key, h1, h2 = paths(run)
        self.primary = SAEM2Predictor(hq, first, "vit_h", device)
        self.secondary = copy(self.primary)
        self.secondary.decoder, self.secondary.refiner = load_decoder(
            second, "vit_h", device, with_refiner=True
        )
        if self.primary.refiner is None or self.secondary.refiner is None:
            raise ValueError("Both native refinement modules are required")
        self.branch = key
        self.model = REFERENCE + "+" + key
        self.checkpoints = {REFERENCE: h1, key: h2}

    def set_image(self, image):
        self.primary.set_image(image)
        self.secondary.gray = self.primary.gray

    def predict(self, point_coords=None, point_labels=None, box=None):
        joint = signed_query(point_coords, point_labels, box)
        decoder = self.secondary if joint else self.primary
        result = decoder.predict(point_coords=point_coords, point_labels=point_labels, box=box)
        result["decoder"] = self.branch if joint else REFERENCE
        return result
