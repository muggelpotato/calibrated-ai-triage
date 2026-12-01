"""Cost-optimal decision for one part (Eq. 1 to 4)."""

from typing import NamedTuple

from triage.inspector import FloatOrArray, Rates
from triage.parameters import Costs


class Thresholds(NamedTuple):
    accept: float
    reject: float


class ActionCosts(NamedTuple):
    accept: FloatOrArray
    refer: FloatOrArray
    reject: FloatOrArray


def action_costs(probability: FloatOrArray, costs: Costs, rates: Rates) -> ActionCosts:
    """Expected costs of the three actions (Eq. 1)."""
    accept = probability * costs.escape
    reject = (1 - probability) * costs.false_reject
    refer = costs.inspection + (1 - rates.hit) * accept + rates.false_reject * reject
    return ActionCosts(accept, refer, reject)


def optimal_thresholds(costs: Costs, rates: Rates) -> Thresholds:
    """Bounds of the referral band (Eq. 2 and 3); without a band, both are the AI-only threshold."""
    hit, false_reject = rates
    accept = (costs.inspection + false_reject * costs.false_reject) / (
        hit * costs.escape + false_reject * costs.false_reject
    )
    reject = ((1 - false_reject) * costs.false_reject - costs.inspection) / (
        (1 - false_reject) * costs.false_reject + (1 - hit) * costs.escape
    )
    if accept >= reject:
        return Thresholds(costs.ai_threshold, costs.ai_threshold)
    return Thresholds(float(accept), float(reject))


def max_inspection_cost(costs: Costs, rates: Rates) -> float:
    """Inspection cost below which a referral band exists (design rule, Eq. 4)."""
    return float(rates.hit - rates.false_reject) * costs.error_cost_at_ai_threshold


def needed_advantage(costs: Costs) -> float:
    """Margin by which the hit rate must exceed the false-reject rate (Eq. 4)."""
    return costs.inspection / costs.error_cost_at_ai_threshold
