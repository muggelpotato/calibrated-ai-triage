from dataclasses import replace

import pytest

from triage.decision import action_costs, max_inspection_cost, needed_advantage, optimal_thresholds
from triage.inspector import Rates

RATES = Rates(hit=0.8, false_reject=0.05)


def test_thresholds_lie_where_two_actions_cost_the_same(costs):
    thresholds = optimal_thresholds(costs, RATES)
    at_accept = action_costs(thresholds.accept, costs, RATES)
    at_reject = action_costs(thresholds.reject, costs, RATES)
    assert at_accept.refer == pytest.approx(at_accept.accept)
    assert at_reject.refer == pytest.approx(at_reject.reject)


def test_accepting_and_rejecting_cost_the_same_at_the_ai_threshold(costs):
    at_threshold = action_costs(costs.ai_threshold, costs, RATES)
    assert at_threshold.accept == pytest.approx(at_threshold.reject)
    assert at_threshold.accept == pytest.approx(costs.error_cost_at_ai_threshold)


@pytest.mark.parametrize("share", [0.5, 0.99, 1.01, 2.0])
def test_band_exists_exactly_below_the_design_rule(costs, share):
    inspection = share * max_inspection_cost(costs, RATES)
    thresholds = optimal_thresholds(replace(costs, inspection=inspection), RATES)
    assert (thresholds.accept < thresholds.reject) == (share < 1)


def test_needed_advantage_makes_the_inspection_break_even(costs):
    rates = Rates(hit=0.05 + needed_advantage(costs), false_reject=0.05)
    assert max_inspection_cost(costs, rates) == pytest.approx(costs.inspection)
