"""Sample sizes, payback and inspectors needed (Sections 6.1 and 6.2)."""

from dataclasses import replace
from typing import Any

import numpy as np
from scipy.stats import binom

from triage.experiments.tail_risk import accepted_parts
from triage.inspector import TYPICAL_INSPECTOR
from triage.parameters import (
    BASE_PREVALENCE,
    CASE_STUDIES,
    FULL_TIME_HOURS_PER_YEAR,
    INVESTMENT,
    PARTS_PER_YEAR,
    RANGES,
    RUNNING_COSTS_PER_YEAR,
    CaseStudy,
)
from triage.policies import Outcome, ai_only, manual_inspection, triage
from triage.predictions import calibrate, load_splits

FALSE_ALARM_LIMIT = 0.05
TARGET_POWER = 0.80
LARGEST_SAMPLE = 20_000
PAYBACK_YEARS = 3


def run() -> dict[str, Any]:
    stream = calibrate(load_splits("ksdd2")).at_prevalence(BASE_PREVALENCE)
    case = CASE_STUDIES["ksdd2"]
    fast = replace(case, inspection_seconds=min(RANGES["inspection_seconds"]))
    triaged = triage(stream, TYPICAL_INSPECTOR, case.costs)
    triaged_fast = triage(stream, TYPICAL_INSPECTOR, fast.costs)
    manual = manual_inspection(stream, TYPICAL_INSPECTOR, case.costs)
    rates = accepted_parts()
    return {
        "check_of_accepted_parts": {
            "target_power_pct": 100 * TARGET_POWER,
            "observed_rate": _smallest_check(rates.predicted, rates.observed),
            "lower_bound_of_rate": _smallest_check(rates.predicted, rates.observed_ci.low),
        },
        "payback_months": {
            "triage": _payback_months(triaged, case),
            "ai_only": _payback_months(ai_only(stream, case.costs), case),
            "triage_at_fastest_inspection": _payback_months(triaged_fast, fast),
        },
        "max_investment_for_triage": PAYBACK_YEARS * _yearly_saving(triaged, case),
        "full_time_inspectors": {
            "manual_inspection": _full_time_inspectors(manual, case),
            "triage": _full_time_inspectors(triaged, case),
        },
    }


def _smallest_check(planned: float, actual: float) -> dict[str, float] | None:
    """Smallest sample, if any, from which a test of the planned rate keeps its target power."""
    parts = np.arange(1, LARGEST_SAMPLE + 1)
    alarm = binom.isf(FALSE_ALARM_LIMIT, parts, planned) + 1
    power = binom.sf(alarm - 1, parts, actual)
    false_alarm = binom.sf(alarm - 1, parts, planned)
    # the power drops with every step of the alarm level: start where it stays above the target
    smallest = np.flatnonzero(power < TARGET_POWER)[-1] + 1
    if smallest == LARGEST_SAMPLE:
        return None
    return {
        "parts": int(parts[smallest]),
        "alarm_at_defects": int(alarm[smallest]),
        "power_pct": 100 * power[smallest],
        "false_alarm_pct": 100 * false_alarm[smallest],
    }


def _yearly_saving(policy: Outcome, case: CaseStudy) -> float:
    """Saved inspection cost against manual inspection, less the running costs."""
    saved_per_part = (1 - policy.referred) * case.costs.inspection
    return PARTS_PER_YEAR * saved_per_part - RUNNING_COSTS_PER_YEAR


def _payback_months(policy: Outcome, case: CaseStudy) -> float:
    return 12 * INVESTMENT / _yearly_saving(policy, case)


def _full_time_inspectors(policy: Outcome, case: CaseStudy) -> float:
    hours = PARTS_PER_YEAR * policy.referred * case.inspection_seconds / 3600
    return hours / FULL_TIME_HOURS_PER_YEAR
