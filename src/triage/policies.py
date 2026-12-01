"""Inspection policies and their cost per part."""

from dataclasses import dataclass

import numpy as np

from triage.decision import Thresholds, optimal_thresholds
from triage.inspector import Inspector, Rates
from triage.parameters import Costs
from triage.stream import Stream

NO_INSPECTOR = Rates(hit=1.0, false_reject=0.0)
REFER_ALL = Thresholds(-np.inf, np.inf)


@dataclass(frozen=True)
class Outcome:
    """Cost per part in EUR; escapes, false rejects and referred parts as shares of all parts."""

    cost: float
    escapes: float
    false_rejects: float
    referred: float
    referred_prevalence: float
    rates: Rates
    thresholds: Thresholds


def evaluate(stream: Stream, thresholds: Thresholds, costs: Costs, rates: Rates) -> Outcome:
    """Outcome of fixed thresholds with the inspector's rates on the referred parts."""
    accept, refer, reject = stream.zones(thresholds)
    defects = stream.weights * stream.defective
    goods = stream.weights * (1 - stream.defective)

    escapes = defects[accept].sum() + defects[refer].sum() * (1 - rates.hit)
    false_rejects = goods[reject].sum() + goods[refer].sum() * rates.false_reject
    referred = stream.weights[refer].sum()
    return Outcome(
        cost=(
            escapes * costs.escape
            + false_rejects * costs.false_reject
            + referred * costs.inspection
        ),
        escapes=escapes,
        false_rejects=false_rejects,
        referred=referred,
        referred_prevalence=defects[refer].sum() / referred if referred else np.nan,
        rates=rates,
        thresholds=thresholds,
    )


def referred_rates(stream: Stream, thresholds: Thresholds, inspector: Inspector) -> Rates:
    """Rates of the inspector on the parts that the thresholds refer."""
    refer = stream.zones(thresholds).refer
    if not refer.any():
        return NO_INSPECTOR
    weights = stream.weights[refer]
    prevalence = np.average(stream.defective[refer], weights=weights)
    return inspector.rates(prevalence, referred=True)


def manual_inspection(stream: Stream, inspector: Inspector, costs: Costs) -> Outcome:
    return evaluate(stream, REFER_ALL, costs, inspector.rates(stream.prevalence))


def ai_only(stream: Stream, costs: Costs, threshold: float | None = None) -> Outcome:
    """Accept up to one threshold and reject above, by default where both cost the same."""
    threshold = costs.ai_threshold if threshold is None else threshold
    return evaluate(stream, Thresholds(threshold, threshold), costs, NO_INSPECTOR)


def triage(stream: Stream, inspector: Inspector, costs: Costs) -> Outcome:
    """Refer the band set by the inspector's rates on all parts."""
    thresholds = optimal_thresholds(costs, inspector.rates(stream.prevalence))
    return evaluate(stream, thresholds, costs, referred_rates(stream, thresholds, inspector))


def triage_for_rates(stream: Stream, rates: Rates, costs: Costs) -> Outcome:
    """Triage with an inspector who reaches the given rates on the referred parts."""
    return evaluate(stream, optimal_thresholds(costs, rates), costs, rates)


def human_aware_triage(stream: Stream, inspector: Inspector, costs: Costs) -> Outcome:
    """Refer the band set by the rates predicted for the referred parts."""
    thresholds = human_aware_thresholds(stream, inspector, costs)
    return evaluate(stream, thresholds, costs, referred_rates(stream, thresholds, inspector))


def compare_policies(stream: Stream, inspector: Inspector, costs: Costs) -> dict[str, Outcome]:
    """The five policies of Tab. 2."""
    triaged = triage(stream, inspector, costs)
    return {
        "manual_inspection": manual_inspection(stream, inspector, costs),
        "ai_only": ai_only(stream, costs),
        "ai_only_at_accept_threshold": ai_only(stream, costs, triaged.thresholds.accept),
        "human_aware_triage": human_aware_triage(stream, inspector, costs),
        "triage": triaged,
    }


def saving_pct(policy: Outcome, reference: Outcome) -> float:
    return 100 * (reference.cost - policy.cost) / reference.cost


def planned_cost(
    stream: Stream, inspector: Inspector, costs: Costs, *, adapt_rates: bool = False
) -> float:
    """Cost of triage predicted from the probabilities.

    The plan uses the inspector's rates on all parts, or with `adapt_rates` those predicted for
    the referred parts.
    """
    rates = inspector.rates(stream.prevalence)
    thresholds = optimal_thresholds(costs, rates)
    predicted = stream.predicted()
    if adapt_rates:
        rates = referred_rates(predicted, thresholds, inspector)
    return evaluate(predicted, thresholds, costs, rates).cost


def human_aware_thresholds(stream: Stream, inspector: Inspector, costs: Costs) -> Thresholds:
    """Thresholds with the lowest planned cost when the rates follow the referred band (Eq. 7)."""
    probability, inverse = np.unique(stream.probability, return_inverse=True)
    weights = np.bincount(inverse, weights=stream.weights)
    mass = np.concatenate([[0.0], np.cumsum(weights)])
    defects = np.concatenate([[0.0], np.cumsum(weights * probability)])

    # each pair refers the sorted probabilities from `start` up to, not including, `stop`
    start, stop = np.triu_indices(len(mass))
    referred = mass[stop] - mass[start]
    referred_defects = defects[stop] - defects[start]
    rejected_goods = (mass[-1] - mass[stop]) - (defects[-1] - defects[stop])
    prevalence = np.divide(
        referred_defects, referred, out=np.full_like(referred, 0.5), where=referred > 0
    )
    hit, false_reject = inspector.rates(prevalence, referred=True)
    cost = (
        defects[start] * costs.escape
        + rejected_goods * costs.false_reject
        + referred * costs.inspection
        + referred_defects * (1 - hit) * costs.escape
        + (referred - referred_defects) * false_reject * costs.false_reject
    )
    best = np.argmin(cost)
    cuts = stream.cut_points()
    return Thresholds(float(cuts[start[best]]), float(cuts[stop[best]]))
