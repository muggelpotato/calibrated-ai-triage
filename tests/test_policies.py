from dataclasses import replace

import pytest

from triage.decision import optimal_thresholds
from triage.inspector import TYPICAL_INSPECTOR
from triage.policies import (
    ai_only,
    evaluate,
    human_aware_thresholds,
    human_aware_triage,
    manual_inspection,
    planned_cost,
    triage,
)


def test_manual_inspection_follows_the_inspector(stream, costs):
    outcome = manual_inspection(stream, TYPICAL_INSPECTOR, costs)
    hit, false_reject = TYPICAL_INSPECTOR.rates(stream.prevalence)
    assert outcome.referred == pytest.approx(1)
    assert outcome.escapes == pytest.approx(0.03 * (1 - hit))
    assert outcome.false_rejects == pytest.approx(0.97 * false_reject)


def test_ai_only_refers_nothing(stream, costs):
    assert ai_only(stream, costs).referred == 0


def test_triage_plan_beats_ai_only_and_manual_inspection(stream, costs):
    predicted = stream.predicted()
    plan = planned_cost(stream, TYPICAL_INSPECTOR, costs)
    assert plan < ai_only(predicted, costs).cost
    assert plan < manual_inspection(predicted, TYPICAL_INSPECTOR, costs).cost


def test_human_aware_search_finds_the_closed_form_for_a_static_inspector(stream, costs):
    static = replace(TYPICAL_INSPECTOR, reaction=0.0, skill_factor=1.0)
    rates = static.rates(stream.prevalence)
    searched = human_aware_thresholds(stream, static, costs)
    closed_form = optimal_thresholds(costs, rates)
    predicted = stream.predicted()
    assert evaluate(predicted, searched, costs, rates).cost == pytest.approx(
        evaluate(predicted, closed_form, costs, rates).cost
    )


def test_human_aware_plan_is_never_worse_than_triage(stream, costs):
    predicted = stream.predicted()
    aware = human_aware_triage(predicted, TYPICAL_INSPECTOR, costs)
    assert aware.cost <= triage(predicted, TYPICAL_INSPECTOR, costs).cost + 1e-12
