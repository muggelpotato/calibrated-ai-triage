"""Planned and realized cost of triage on KolektorSDD2 (Section 5.3, Tab. 3)."""

from dataclasses import replace
from itertools import product
from typing import Any

from triage.decision import Thresholds, optimal_thresholds
from triage.inspector import TYPICAL_INSPECTOR, Rates
from triage.parameters import BASE_PREVALENCE, CASE_STUDIES, PREVALENCES, Costs
from triage.policies import evaluate, planned_cost, referred_rates, triage
from triage.predictions import calibrate, load_splits
from triage.stats import value_range
from triage.stream import Stream

REACTIONS = (0.0, 0.35, 0.7, 1.0)
SKILL_FACTORS = (0.5, 0.7, 0.85, 1.0)


def run() -> dict[str, Any]:
    costs = CASE_STUDIES["ksdd2"].costs
    predictions = calibrate(load_splits("ksdd2"))
    grid = _inspector_grid(predictions.at_prevalence(BASE_PREVALENCE), costs)
    columns = {
        name: [row[name] for row in grid]
        for name in ("cost_over_plan", "plan_rise_pct", "cost_over_adapted_plan")
    }
    return {
        "by_prevalence": {
            prevalence: _plan_and_outcome(predictions.at_prevalence(prevalence), costs)
            for prevalence in PREVALENCES
        },
        "grid": grid,
        "grid_ranges": {name: value_range(values) for name, values in columns.items()},
    }


def _plan_and_outcome(stream: Stream, costs: Costs) -> dict[str, Any]:
    """What the probabilities predict and what the test images show."""
    planned_rates = TYPICAL_INSPECTOR.rates(stream.prevalence)
    thresholds = optimal_thresholds(costs, planned_rates)
    realized_rates = referred_rates(stream, thresholds, TYPICAL_INSPECTOR)
    return {
        "planned": _cost_by_zone(stream.predicted(), thresholds, costs, planned_rates),
        "realized": _cost_by_zone(stream, thresholds, costs, realized_rates),
    }


def _cost_by_zone(
    stream: Stream, thresholds: Thresholds, costs: Costs, rates: Rates
) -> dict[str, Any]:
    """Total cost, cost of each zone and escapes among accepted parts."""
    # each zone is evaluated alone by giving all other parts zero weight
    zones = {
        zone: evaluate(replace(stream, weights=stream.weights * inside), thresholds, costs, rates)
        for zone, inside in stream.zones(thresholds)._asdict().items()
    }
    return {
        "cost_per_10k": 10_000 * sum(outcome.cost for outcome in zones.values()),
        "zone_costs_per_10k": {zone: 10_000 * outcome.cost for zone, outcome in zones.items()},
        "accepted_escapes_per_10k": 10_000 * zones["accept"].escapes,
    }


def _inspector_grid(stream: Stream, costs: Costs) -> list[dict[str, float]]:
    """Cost relative to the plan by reaction and skill factor of the inspector."""
    rows = []
    for reaction, skill_factor in product(REACTIONS, SKILL_FACTORS):
        inspector = replace(TYPICAL_INSPECTOR, reaction=reaction, skill_factor=skill_factor)
        cost = triage(stream, inspector, costs).cost
        plan = planned_cost(stream, inspector, costs)
        adapted_plan = planned_cost(stream, inspector, costs, adapt_rates=True)
        rows.append(
            {
                "reaction": reaction,
                "skill_factor": skill_factor,
                "cost_over_plan": cost / plan,
                "plan_rise_pct": 100 * (adapted_plan - plan) / plan,
                "cost_over_adapted_plan": cost / adapted_plan,
            }
        )
    return rows
