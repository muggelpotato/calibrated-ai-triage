"""Predicted and observed defect rates on KolektorSDD2 (Sections 5.3 and 6.3, Fig. 5)."""

from itertools import pairwise
from typing import Any, NamedTuple

import numpy as np

from triage.calibration import Fit, fit_beta, fit_platt, fit_temperature, shift_prevalence
from triage.decision import optimal_thresholds
from triage.inspector import TYPICAL_INSPECTOR
from triage.parameters import BASE_PREVALENCE, CASE_STUDIES
from triage.predictions import NETWORKS, calibrate, load_splits
from triage.stats import (
    Estimate,
    Interval,
    clopper_pearson,
    clopper_pearson_upper,
    count_labels,
    value_range,
)
from triage.stream import Stream

CALIBRATIONS: dict[str, Fit] = {
    "platt": fit_platt,
    "temperature": fit_temperature,
    "beta": fit_beta,
}


class DefectRates(NamedTuple):
    """Defect rates of a group of test images, reweighted to the production prevalence."""

    images: int
    defective: int
    predicted: float
    observed: float
    observed_ci: Interval

    @property
    def underestimation(self) -> Estimate:
        """Observed over predicted defect rate."""
        ci = Interval(*(rate / self.predicted for rate in self.observed_ci))
        return Estimate(self.observed / self.predicted, ci)


def run() -> dict[str, Any]:
    splits = load_splits("ksdd2")
    threshold = _accept_threshold()
    stream = calibrate(splits).at_prevalence(BASE_PREVALENCE)
    validation = calibrate(split.validation_as_test() for split in splits)
    accepted_validation = validation.at_prevalence(BASE_PREVALENCE).probability <= threshold
    accepted = _defect_rates(stream, stream.probability <= threshold)
    miss_rate_bound = clopper_pearson_upper(0, int(stream.defective.sum()))
    return {
        "accept_threshold": threshold,
        "bins": _calibration_bins(stream, threshold),
        "accepted_parts": {
            **accepted._asdict(),
            "underestimation": accepted.underestimation,
        },
        "accepted_validation_images": count_labels(validation.labels[accepted_validation]),
        "escape_bound_if_none_accepted_per_10k": 10_000 * BASE_PREVALENCE * miss_rate_bound,
        "robustness": _robustness(),
    }


def _accept_threshold() -> float:
    """Accept threshold of triage with the typical inspector."""
    rates = TYPICAL_INSPECTOR.rates(BASE_PREVALENCE)
    return optimal_thresholds(CASE_STUDIES["ksdd2"].costs, rates).accept


def accepted_parts(fit: Fit = fit_platt, network: int | None = None) -> DefectRates:
    """Defect rates of the parts that triage accepts, judged by the ensemble or one network."""
    stream = calibrate(load_splits("ksdd2", network), fit).at_prevalence(BASE_PREVALENCE)
    return _defect_rates(stream, stream.probability <= _accept_threshold())


def _calibration_bins(stream: Stream, threshold: float) -> list[dict[str, Any]]:
    """Defect rates in the bins of Fig. 5, with the accept threshold as a bin edge."""
    edges = [0.0, 0.001, 0.003, threshold, 0.01, 0.03, 0.1, 0.3, 1.0]
    bins = []
    for low, high in pairwise(edges):
        inside = (stream.probability > low) & (stream.probability <= high)
        bins.append({"low": low, "high": high, **_defect_rates(stream, inside)._asdict()})
    return bins


def _defect_rates(stream: Stream, selected: np.ndarray) -> DefectRates:
    images, defective = int(selected.sum()), int(stream.defective[selected].sum())
    predicted = np.average(stream.probability[selected], weights=stream.weights[selected])
    # the odds correction reweights a share of images to the prevalence of the stream
    shares = np.array([defective / images, *clopper_pearson(defective, images)])
    observed, low, high = shift_prevalence(shares, stream.defective.mean(), stream.prevalence)
    return DefectRates(images, defective, predicted, observed, Interval(low, high))


def _robustness() -> dict[str, Any]:
    """Underestimation among accepted parts by calibration and network."""
    single_networks = [
        accepted_parts(fit, network).underestimation
        for network in range(NETWORKS)
        for fit in CALIBRATIONS.values()
    ]
    return {
        "ensemble_underestimation": {
            name: accepted_parts(fit).underestimation.point for name, fit in CALIBRATIONS.items()
        },
        "single_networks": {
            "combinations": len(single_networks),
            "underestimation": value_range([factor.point for factor in single_networks]),
            "intervals_including_1": sum(ci.low <= 1 <= ci.high for _, ci in single_networks),
        },
    }
