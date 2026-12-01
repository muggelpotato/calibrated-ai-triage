"""Design rule, numerical example and saving map (Sections 3.2 and 5.4, Fig. 2 and 7)."""

from itertools import product
from typing import Any, NamedTuple

import numpy as np

from triage.config import DATASETS
from triage.decision import (
    action_costs,
    max_inspection_cost,
    needed_advantage,
    optimal_thresholds,
)
from triage.inspector import SEE_INSPECTOR, SIEMENS_RATES, TYPICAL_INSPECTOR, Rates
from triage.parameters import BASE_PREVALENCE, CASE_STUDIES, Costs
from triage.policies import ai_only, saving_pct, triage, triage_for_rates
from triage.predictions import calibrate, load_splits
from triage.stats import count_labels
from triage.stream import Stream

EXAMPLE_PROBABILITY = 0.02


class SavingMap(NamedTuple):
    """Savings of triage by hit rate (rows) and false-reject rate (columns) on referred parts."""

    hit: np.ndarray
    false_reject: np.ndarray
    saving_vs_ai_only_pct: np.ndarray
    referred_pct: np.ndarray


def run() -> dict[str, Any]:
    stream = calibrate(load_splits("ksdd2")).at_prevalence(BASE_PREVALENCE)
    costs = CASE_STUDIES["ksdd2"].costs
    grid = saving_map(stream, costs)
    rule_holds = grid.hit[:, None] - grid.false_reject > needed_advantage(costs)
    return {
        "rule": {dataset: _rule(CASE_STUDIES[dataset].costs) for dataset in DATASETS},
        "example": _example(stream, costs),
        "stations": _stations(stream, costs),
        "saving_map": {
            "min_saving_above_rule_pct": np.nanmin(grid.saving_vs_ai_only_pct[rule_holds]),
            "max_referred_below_rule_pct": np.nanmax(grid.referred_pct[~rule_holds]),
        },
    }


def saving_map(stream: Stream, costs: Costs) -> SavingMap:
    """Grid in steps of 0.25 percentage points, NaN where the rates are no better than chance."""
    hit, false_reject = np.arange(40, 401) / 400, np.arange(161) / 400
    saving, referred = np.full((2, hit.size, false_reject.size), np.nan)
    reference = ai_only(stream, costs)
    for row, column in product(range(hit.size), range(false_reject.size)):
        if hit[row] > false_reject[column]:
            station = triage_for_rates(stream, Rates(hit[row], false_reject[column]), costs)
            saving[row, column] = saving_pct(station, reference)
            referred[row, column] = 100 * station.referred
    return SavingMap(hit, false_reject, saving, referred)


def _rule(costs: Costs) -> dict[str, float]:
    return {
        "inspection_cost": costs.inspection,
        "max_inspection_cost": max_inspection_cost(costs, TYPICAL_INSPECTOR.rates(BASE_PREVALENCE)),
        "error_cost_at_ai_threshold": costs.error_cost_at_ai_threshold,
        "needed_advantage": needed_advantage(costs),
    }


def _example(stream: Stream, costs: Costs) -> dict[str, Any]:
    """A part just above the AI-only threshold, seen by the typical inspector."""
    triaged = triage(stream, TYPICAL_INSPECTOR, costs)
    expected = action_costs(EXAMPLE_PROBABILITY, costs, TYPICAL_INSPECTOR.rates(stream.prevalence))
    return {
        "probability": EXAMPLE_PROBABILITY,
        "thresholds": triaged.thresholds,
        "ai_threshold": costs.ai_threshold,
        "expected_costs": expected,
        "cheapest_action": expected._fields[np.argmin(expected)],
        "reject_threshold_at_referred_rates": optimal_thresholds(costs, triaged.rates).reject,
    }


def _stations(stream: Stream, costs: Costs) -> dict[str, Any]:
    """Markers of Fig. 7: rates on the parts triage refers, saving of stations designed for them."""
    outcomes = {
        "typical_inspector": triage(stream, TYPICAL_INSPECTOR, costs),
        "see_inspectors": triage(stream, SEE_INSPECTOR, costs),
        "siemens_workers": triage_for_rates(stream, SIEMENS_RATES, costs),
    }
    reference = ai_only(stream, costs)
    table = {}
    for name, outcome in outcomes.items():
        referred = stream.zones(outcome.thresholds).refer
        designed = triage_for_rates(stream, outcome.rates, costs)
        table[name] = {
            "rates": outcome.rates,
            "referred_by_triage": count_labels(stream.defective[referred]),
            "saving_if_designed_for_rates_pct": saving_pct(designed, reference),
        }
    return table
