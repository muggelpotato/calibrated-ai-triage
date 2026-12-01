"""Human-aware triage against triage on KolektorSDD2 (Section 5.5)."""

from dataclasses import replace
from typing import Any

import numpy as np

from triage.calibration import fit_isotonic
from triage.inspector import TYPICAL_INSPECTOR
from triage.parameters import CASE_STUDIES, PREVALENCES
from triage.policies import Outcome, human_aware_triage, saving_pct, triage
from triage.predictions import calibrate, load_splits
from triage.stream import Stream

POLICIES = {"triage": triage, "human_aware_triage": human_aware_triage}


def run() -> dict[str, Any]:
    predictions = calibrate(load_splits("ksdd2"))
    return {
        str(prevalence): _comparison(predictions.at_prevalence(prevalence))
        for prevalence in PREVALENCES
    }


def _comparison(stream: Stream) -> dict[str, Any]:
    outcomes = _outcomes(stream)
    aware = outcomes["human_aware_triage"]
    band = stream.zones(aware.thresholds).refer
    predicted_share = np.average(stream.probability[band], weights=stream.weights[band])
    refitted = _outcomes(_refit_in_hindsight(stream))
    return {
        "referred_pct": {name: 100 * outcome.referred for name, outcome in outcomes.items()},
        "escapes_per_10k": {name: 10_000 * outcome.escapes for name, outcome in outcomes.items()},
        "human_aware_band_defect_share_pct": {
            "predicted": 100 * predicted_share,
            "realized": 100 * aware.referred_prevalence,
        },
        "human_aware_saving_after_refit_pct": saving_pct(
            refitted["human_aware_triage"], refitted["triage"]
        ),
    }


def _outcomes(stream: Stream) -> dict[str, Outcome]:
    costs = CASE_STUDIES["ksdd2"].costs
    return {name: policy(stream, TYPICAL_INSPECTOR, costs) for name, policy in POLICIES.items()}


def _refit_in_hindsight(stream: Stream) -> Stream:
    """The stream with its probabilities refitted to its labels by a monotone step function."""
    refitted = fit_isotonic(stream.probability, stream.defective, stream.weights)
    return replace(stream, probability=refitted(stream.probability))
