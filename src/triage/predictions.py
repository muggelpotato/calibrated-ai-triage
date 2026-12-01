"""Stored ensemble logits and the calibrated predictions derived from them."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from triage.calibration import Fit, fit_platt, production_weights, shift_prevalence
from triage.config import PREDICTIONS_DIR
from triage.stats import stratified_resample
from triage.stream import Stream

NETWORKS = 5


@dataclass(frozen=True)
class Split:
    """Logits and labels of the validation and test images of one training split."""

    val_logits: np.ndarray
    val_labels: np.ndarray
    test_logits: np.ndarray
    test_labels: np.ndarray

    def resample(self, rng: np.random.Generator) -> "Split":
        """Bootstrap sample of the validation and test images."""
        val = stratified_resample(self.val_labels, rng)
        test = stratified_resample(self.test_labels, rng)
        return Split(
            self.val_logits[val],
            self.val_labels[val],
            self.test_logits[test],
            self.test_labels[test],
        )

    def validation_as_test(self) -> "Split":
        return replace(self, test_logits=self.val_logits, test_labels=self.val_labels)


class Predictions(NamedTuple):
    """Calibrated test predictions at the prevalence of the validation images."""

    logits: np.ndarray
    probability: np.ndarray
    labels: np.ndarray
    source_prevalence: np.ndarray

    def at_prevalence(self, prevalence: float) -> Stream:
        return Stream(
            probability=shift_prevalence(self.probability, self.source_prevalence, prevalence),
            defective=self.labels,
            weights=production_weights(self.labels, prevalence),
            prevalence=prevalence,
        )


def load_splits(dataset: str, network: int | None = None) -> list[Split]:
    """Splits with the mean logit of all networks or the logit of a single network."""

    def combine(logits: np.ndarray) -> np.ndarray:
        logits = logits.astype(np.float64)
        return logits.mean(axis=0) if network is None else logits[network]

    with np.load(PREDICTIONS_DIR / f"{dataset}_logits.npz") as data:
        return [
            Split(
                combine(data[f"val_logits_{i}"]),
                data[f"val_labels_{i}"],
                combine(data[f"test_logits_{i}"]),
                data[f"test_labels_{i}"],
            )
            for i in range(int(data["n_splits"]))
        ]


def calibrate(splits: Iterable[Split], fit: Fit = fit_platt) -> Predictions:
    """Fit a calibration map on each validation set and apply it to the test images."""
    parts = [
        Predictions(
            logits=split.test_logits,
            probability=fit(split.val_logits, split.val_labels)(split.test_logits),
            labels=split.test_labels,
            source_prevalence=np.full(len(split.test_labels), split.val_labels.mean()),
        )
        for split in splits
    ]
    return Predictions(*map(np.concatenate, zip(*parts, strict=True)))
