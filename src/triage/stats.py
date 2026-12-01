"""Counts, ranges, resampling and confidence intervals."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from scipy.stats import beta

BOOTSTRAP_SAMPLES = 1000
CONFIDENCE = 0.95
TAIL = (1 - CONFIDENCE) / 2


class Interval(NamedTuple):
    low: float
    high: float


class Estimate(NamedTuple):
    point: float
    ci: Interval


class Range(NamedTuple):
    min: float
    max: float


def value_range(values: Sequence[float]) -> Range:
    return Range(min(values), max(values))


def count_labels(labels: np.ndarray) -> dict[str, int]:
    return {"images": len(labels), "defective": int(np.sum(labels))}


def stratified_resample(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices of a bootstrap sample drawn separately for defective and good images."""
    defective, good = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    return np.concatenate([rng.choice(group, len(group)) for group in (defective, good)])


def percentile_interval(values: Sequence[float] | np.ndarray) -> Interval:
    return Interval(*np.quantile(values, [TAIL, 1 - TAIL]).tolist())


def clopper_pearson(events: int, trials: int) -> Interval:
    """Two-sided exact binomial confidence interval."""
    low = 0.0 if events == 0 else beta.ppf(TAIL, events, trials - events + 1)
    high = 1.0 if events == trials else beta.ppf(1 - TAIL, events + 1, trials - events)
    return Interval(float(low), float(high))


def clopper_pearson_upper(events: int, trials: int) -> float:
    """One-sided upper exact binomial confidence bound."""
    return 1.0 if events == trials else float(beta.ppf(CONFIDENCE, events + 1, trials - events))
