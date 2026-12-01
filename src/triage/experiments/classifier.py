"""Image counts, average precision and calibration of the ensembles (Sections 4, 5.1 and 5.3)."""

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from triage.calibration import expected_calibration_error
from triage.config import DATASETS
from triage.inspector import TYPICAL_INSPECTOR
from triage.parameters import BASE_PREVALENCE, CASE_STUDIES, Costs
from triage.policies import triage
from triage.predictions import Predictions, calibrate, load_splits
from triage.stats import (
    BOOTSTRAP_SAMPLES,
    Estimate,
    count_labels,
    percentile_interval,
    stratified_resample,
)
from triage.stream import Stream


def run(rng: np.random.Generator) -> dict[str, Any]:
    return {dataset: _summary(dataset, rng) for dataset in DATASETS}


def _summary(dataset: str, rng: np.random.Generator) -> dict[str, Any]:
    splits = load_splits(dataset)
    predictions = calibrate(splits)
    stream = predictions.at_prevalence(BASE_PREVALENCE)
    return {
        "validation": [
            {**count_labels(split.val_labels), "defective_pct": 100 * split.val_labels.mean()}
            for split in splits
        ],
        "test": count_labels(predictions.labels),
        "average_precision_pct": _average_precision(predictions, rng),
        "expected_calibration_error": expected_calibration_error(
            predictions.probability, predictions.labels
        ),
        **_extreme_probabilities(stream, CASE_STUDIES[dataset].costs),
    }


def _average_precision(predictions: Predictions, rng: np.random.Generator) -> Estimate:
    """Average precision in percent with a confidence interval over bootstrapped test images."""
    labels, logits = predictions.labels, predictions.logits
    draws = []
    for _ in range(BOOTSTRAP_SAMPLES):
        rows = stratified_resample(labels, rng)
        draws.append(100 * average_precision_score(labels[rows], logits[rows]))
    return Estimate(100 * average_precision_score(labels, logits), percentile_interval(draws))


def _extreme_probabilities(stream: Stream, costs: Costs) -> dict[str, float]:
    """Highest probability that triage accepts and lowest that it rejects."""
    zones = stream.zones(triage(stream, TYPICAL_INSPECTOR, costs).thresholds)
    return {
        "highest_accepted_probability": stream.probability[zones.accept].max(),
        "lowest_rejected_probability": stream.probability[zones.reject].min(),
    }
