"""An optional MiRA-ZF decoder for point-only prompts with at least two clicks."""

from .. import OUT

ROOT = OUT / "signed"
REFERENCE = "ZF2_contrast"
CANDIDATES = ("C1", "C2")
PILOT_SEED = 20261225
FULL_SEED = 20261226
REPEATS = (20261227, 20261228)
BATCH = 8
EPOCHS = 8
SIGN_WEIGHT = {"C1": 0.0, "C2": 0.2}


def tag(fold, seed):
    if fold is not None:
        if type(fold) is not int or fold not in range(4) or seed != PILOT_SEED:
            raise ValueError("Check development stack and seed")
        return f"fold{fold}"
    if seed == FULL_SEED:
        return "full"
    if seed in REPEATS:
        return "repeat" + str(seed)
    raise ValueError("Only predefined correction seeds are allowed")


def budget(step):
    if type(step) is not int or step < 1:
        raise ValueError("Global steps start at one")
    return 2 + (step - 1) % 4
