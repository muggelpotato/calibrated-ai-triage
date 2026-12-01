"""Result tables as JSON files."""

import json
import math
from typing import Any

import numpy as np

from triage.config import TABLES_DIR

SIGNIFICANT_DIGITS = 10


def write_table(name: str, data: dict[str, Any]) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_plain(data), indent=2)
    (TABLES_DIR / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")


def read_table(name: str) -> dict[str, Any]:
    return json.loads((TABLES_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _plain(value: Any) -> Any:
    """Convert to JSON types, round floats and replace NaN and infinity by null."""
    if hasattr(value, "_asdict"):
        value = value._asdict()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic | np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, float):
        return float(f"{value:.{SIGNIFICANT_DIGITS}g}") if math.isfinite(value) else None
    return value
