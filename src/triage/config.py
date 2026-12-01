"""Project paths and names; the paths assume an editable install."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
PREDICTIONS_DIR = ROOT / "results" / "predictions"
RETRAINED_DIR = ROOT / "results" / "retrained"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

DATASETS = ("ksdd2", "casting")
