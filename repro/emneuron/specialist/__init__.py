"""SAEM² specialization on vEM2 for evaluation on separate Fish-X crops."""

from pathlib import Path

OUT = Path("saem2_tune/specialist")
MIRA = Path("saem2_tune/zfish")
FIELDS = (42, 36, 41, 36)
MODELS = ("ZF1_native", "ZF2_contrast", "ZF3_large", "ZF4_mira")
