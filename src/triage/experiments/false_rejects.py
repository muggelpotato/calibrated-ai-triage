"""False rejects that triage avoids against AI only, with a bootstrap (Section 6.1)."""

from typing import Any

import numpy as np

from triage.inspector import TYPICAL_INSPECTOR
from triage.parameters import BASE_PREVALENCE, CASE_STUDIES
from triage.policies import ai_only, triage
from triage.predictions import calibrate, load_splits
from triage.stats import BOOTSTRAP_SAMPLES, Estimate, percentile_interval
from triage.stream import Stream


def run(rng: np.random.Generator) -> dict[str, Any]:
    stream = calibrate(load_splits("ksdd2")).at_prevalence(BASE_PREVALENCE)
    draws = [_avoided_per_10k(stream.resample(rng)) for _ in range(BOOTSTRAP_SAMPLES)]
    return {"avoided_per_10k": Estimate(_avoided_per_10k(stream), percentile_interval(draws))}


def _avoided_per_10k(stream: Stream) -> float:
    """False rejects of the AI-only policy minus those of triage."""
    costs = CASE_STUDIES["ksdd2"].costs
    triaged = triage(stream, TYPICAL_INSPECTOR, costs)
    return 10_000 * (ai_only(stream, costs).false_rejects - triaged.false_rejects)
