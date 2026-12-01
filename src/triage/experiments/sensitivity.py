"""Savings of triage across the input ranges of Tab. 1 (Sections 5.4 and 6.3, Fig. 8)."""

from collections.abc import Mapping
from dataclasses import fields, replace
from itertools import product
from typing import Any

from triage.inspector import TYPICAL_INSPECTOR
from triage.parameters import BASE_PREVALENCE, CASE_STUDIES, RANGES
from triage.policies import ai_only, manual_inspection, saving_pct, triage
from triage.predictions import Predictions, calibrate, load_splits
from triage.stats import Range, value_range

INSPECTOR_INPUTS = ("hit_rate", "false_reject_rate", "reaction", "skill_factor")


def run() -> dict[str, Any]:
    predictions = calibrate(load_splits("ksdd2"))
    single_inputs = {
        name: {
            "low": _triage_savings(predictions, {name: low}),
            "high": _triage_savings(predictions, {name: high}),
        }
        for name, (low, high) in RANGES.items()
    }
    combinations = [
        _triage_savings(predictions, dict(zip(INSPECTOR_INPUTS, values, strict=True)))
        for values in product(*(RANGES[name] for name in INSPECTOR_INPUTS))
    ]
    ends = [end for pair in single_inputs.values() for end in pair.values()]
    return {
        "base": _triage_savings(predictions, {}),
        "single_inputs": single_inputs,
        "inspector_combinations": {"count": len(combinations), **_span(combinations)},
        "all_variations": _span(ends + combinations),
    }


def _triage_savings(predictions: Predictions, changes: Mapping[str, float]) -> dict[str, float]:
    """Savings of triage when some inputs of Tab. 1 differ from the base case."""
    costs = _change(CASE_STUDIES["ksdd2"], changes).costs
    inspector = _change(TYPICAL_INSPECTOR, changes)
    stream = predictions.at_prevalence(changes.get("prevalence", BASE_PREVALENCE))
    triaged = triage(stream, inspector, costs)
    manual = manual_inspection(stream, inspector, costs)
    return {
        "vs_manual_inspection_pct": saving_pct(triaged, manual),
        "vs_ai_only_pct": saving_pct(triaged, ai_only(stream, costs)),
        "referred_pct": 100 * triaged.referred,
    }


def _change(inputs: Any, changes: Mapping[str, float]) -> Any:
    names = {field.name for field in fields(inputs)} & changes.keys()
    return replace(inputs, **{name: changes[name] for name in names})


def _span(results: list[dict[str, float]]) -> dict[str, Range]:
    names = ("vs_manual_inspection_pct", "vs_ai_only_pct")
    return {name: value_range([result[name] for result in results]) for name in names}
