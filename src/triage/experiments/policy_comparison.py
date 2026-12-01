"""Cost and errors of the policies (Tab. 2, Sections 4.2 and 5.1 to 5.4, Fig. 4 and 6)."""

from typing import Any

from triage.config import DATASETS
from triage.inspector import TYPICAL_INSPECTOR
from triage.parameters import BASE_PREVALENCE, CASE_STUDIES, PREVALENCES, CaseStudy, Costs
from triage.policies import Outcome, ai_only, compare_policies, triage
from triage.predictions import Split, calibrate, load_splits
from triage.stats import count_labels
from triage.stream import Stream

# policies over which the paper breaks down the saving of triage, by prevalence
REFERENCES = {
    0.01: ["ai_only_at_accept_threshold"],
    0.03: ["manual_inspection", "ai_only"],
}


def run() -> dict[str, Any]:
    costs = CASE_STUDIES["ksdd2"].costs
    splits = load_splits("ksdd2")
    predictions = calibrate(splits)
    return {
        "policies": {dataset: _policies(dataset) for dataset in DATASETS},
        "saving_shares_pct": {
            prevalence: _saving_shares(predictions.at_prevalence(prevalence), costs, references)
            for prevalence, references in REFERENCES.items()
        },
        "ai_only_tuned_on_validation_images": {
            prevalence: _tuned_ai_only(splits, prevalence, costs) for prevalence in PREVALENCES
        },
        "typical_inspector": _inspector_rates(predictions.at_prevalence(BASE_PREVALENCE), costs),
    }


def _policies(dataset: str) -> dict[float, dict[str, Any]]:
    case = CASE_STUDIES[dataset]
    predictions = calibrate(load_splits(dataset))
    table = {}
    for prevalence in PREVALENCES:
        stream = predictions.at_prevalence(prevalence)
        outcomes = compare_policies(stream, TYPICAL_INSPECTOR, case.costs)
        table[prevalence] = {
            name: _row(stream, outcome, case) for name, outcome in outcomes.items()
        }
    return table


def _row(stream: Stream, outcome: Outcome, case: CaseStudy) -> dict[str, Any]:
    return {
        "cost_per_10k": 10_000 * outcome.cost,
        "escapes_per_10k": 10_000 * outcome.escapes,
        "false_rejects_per_10k": 10_000 * outcome.false_rejects,
        "referred_per_10k": 10_000 * outcome.referred,
        "inspector_hours_per_10k": 10_000 * outcome.referred * case.inspection_seconds / 3600,
        "inspector_rates": outcome.rates if outcome.referred else None,
        "referred_prevalence_pct": 100 * outcome.referred_prevalence,
        "thresholds": outcome.thresholds,
        "zones": {
            zone: count_labels(stream.defective[inside])
            for zone, inside in stream.zones(outcome.thresholds)._asdict().items()
        },
    }


def _saving_shares(stream: Stream, costs: Costs, references: list[str]) -> dict[str, Any]:
    """Shares of the saving of triage that avoided errors and inspections account for."""
    outcomes = compare_policies(stream, TYPICAL_INSPECTOR, costs)
    triaged = outcomes["triage"]
    shares = {}
    for name in references:
        other = outcomes[name]
        saved = {
            "escapes": (other.escapes - triaged.escapes) * costs.escape,
            "false_rejects": (other.false_rejects - triaged.false_rejects) * costs.false_reject,
            "inspections": (other.referred - triaged.referred) * costs.inspection,
        }
        total = other.cost - triaged.cost
        shares[name] = {source: 100 * amount / total for source, amount in saved.items()}
    return shares


def _tuned_ai_only(splits: list[Split], prevalence: float, costs: Costs) -> dict[str, float]:
    """AI only with the threshold that costs least on the validation images."""
    validation = calibrate(split.validation_as_test() for split in splits)
    stream = validation.at_prevalence(prevalence)
    threshold = min(stream.cut_points(), key=lambda value: ai_only(stream, costs, value).cost)
    outcome = ai_only(calibrate(splits).at_prevalence(prevalence), costs, threshold)
    return {"threshold": threshold, "cost_per_10k": 10_000 * outcome.cost}


def _inspector_rates(stream: Stream, costs: Costs) -> dict[str, Any]:
    """Rates of the typical inspector from all parts to the referred parts."""
    inspector = TYPICAL_INSPECTOR
    triaged = triage(stream, inspector, costs)
    all_parts = inspector.rates(stream.prevalence)
    no_harder_parts = inspector.rates(triaged.referred_prevalence)
    drop = all_parts.hit - triaged.rates.hit
    return {
        "reference": inspector.rates(inspector.reference_prevalence),
        "all_parts": all_parts,
        "referred_parts": triaged.rates,
        "hit_drop_from_harder_parts_pct": 100 * (no_harder_parts.hit - triaged.rates.hit) / drop,
    }
