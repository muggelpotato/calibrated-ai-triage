"""Paired bootstrap of the savings on KolektorSDD2 (Tab. 2, Sections 5.2 to 5.5 and 6.3)."""

from dataclasses import replace
from typing import Any

import numpy as np

from triage.inspector import SEE_INSPECTOR, SIEMENS_RATES, TYPICAL_INSPECTOR
from triage.parameters import BASE_PREVALENCE, CASE_STUDIES, PREVALENCES
from triage.policies import (
    ai_only,
    compare_policies,
    planned_cost,
    saving_pct,
    triage,
    triage_for_rates,
)
from triage.predictions import Predictions, calibrate, load_splits
from triage.stats import BOOTSTRAP_SAMPLES, Estimate, percentile_interval
from triage.stream import Stream

SEED = 2027

NO_HARDER_PARTS = replace(TYPICAL_INSPECTOR, skill_factor=1.0)

# pairs of a policy and its reference
SAVINGS = (
    ("triage", "manual_inspection"),
    ("triage", "ai_only"),
    ("triage", "ai_only_at_accept_threshold"),
    ("triage_no_harder_parts", "ai_only_at_accept_threshold"),
    ("human_aware_triage", "triage"),
)


def run() -> dict[str, Any]:
    splits = load_splits("ksdd2")
    rng = np.random.default_rng(SEED)
    point = _compare(calibrate(splits))
    draws = [
        _compare(calibrate(split.resample(rng) for split in splits))
        for _ in range(BOOTSTRAP_SAMPLES)
    ]

    def samples(prevalence: float, name: str) -> np.ndarray:
        return np.array([draw[prevalence][name] for draw in draws])

    vs_ai_only = samples(BASE_PREVALENCE, "triage_vs_ai_only_pct")
    over_plan = samples(BASE_PREVALENCE, "realized_over_planned_cost")
    return {
        "samples": BOOTSTRAP_SAMPLES,
        "comparisons": {
            prevalence: {
                name: Estimate(value, percentile_interval(samples(prevalence, name)))
                for name, value in comparisons.items()
            }
            for prevalence, comparisons in point.items()
        },
        "share_of_samples_pct": {
            "triage_cheaper_than_ai_only": 100 * np.mean(vs_ai_only > 0),
            "cost_above_plan": 100 * np.mean(over_plan > 1),
        },
    }


def _compare(predictions: Predictions) -> dict[float, dict[str, float]]:
    """Comparisons by prevalence, in the base case also with the plan and other inspectors."""
    streams = {prevalence: predictions.at_prevalence(prevalence) for prevalence in PREVALENCES}
    table = {prevalence: _savings(stream) for prevalence, stream in streams.items()}
    table[BASE_PREVALENCE] |= _base_case(streams[BASE_PREVALENCE])
    return table


def _savings(stream: Stream) -> dict[str, float]:
    costs = CASE_STUDIES["ksdd2"].costs
    outcomes = compare_policies(stream, TYPICAL_INSPECTOR, costs)
    outcomes["triage_no_harder_parts"] = triage(stream, NO_HARDER_PARTS, costs)
    savings = {
        f"{policy}_vs_{reference}_pct": saving_pct(outcomes[policy], outcomes[reference])
        for policy, reference in SAVINGS
    }
    by_threshold = outcomes["ai_only"].cost - outcomes["ai_only_at_accept_threshold"].cost
    return savings | {"ai_only_at_accept_threshold_vs_ai_only_per_10k": 10_000 * by_threshold}


def _base_case(stream: Stream) -> dict[str, float]:
    costs = CASE_STUDIES["ksdd2"].costs
    reference = ai_only(stream, costs)
    see_inspectors = triage(stream, SEE_INSPECTOR, costs)
    siemens_workers = triage_for_rates(stream, SIEMENS_RATES, costs)
    planned = planned_cost(stream, TYPICAL_INSPECTOR, costs)
    realized = triage(stream, TYPICAL_INSPECTOR, costs).cost
    return {
        "triage_see_inspectors_vs_ai_only_pct": saving_pct(see_inspectors, reference),
        "triage_siemens_workers_vs_ai_only_pct": saving_pct(siemens_workers, reference),
        "planned_cost_per_10k": 10_000 * planned,
        "realized_over_planned_cost": realized / planned,
    }
