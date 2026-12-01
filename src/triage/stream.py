"""Production stream of parts with calibrated probabilities."""

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from triage.decision import Thresholds
from triage.stats import stratified_resample


class Zones(NamedTuple):
    accept: np.ndarray
    refer: np.ndarray
    reject: np.ndarray


@dataclass(frozen=True)
class Stream:
    """Test images weighted to a production prevalence."""

    probability: np.ndarray
    defective: np.ndarray
    weights: np.ndarray
    prevalence: float

    def zones(self, thresholds: Thresholds) -> Zones:
        accept = self.probability <= thresholds.accept
        reject = ~accept & (self.probability >= thresholds.reject)
        return Zones(accept, ~accept & ~reject, reject)

    def cut_points(self) -> np.ndarray:
        """Thresholds in every gap between the probabilities and beyond both ends."""
        probability = np.unique(self.probability)
        return np.concatenate([[-np.inf], (probability[1:] + probability[:-1]) / 2, [np.inf]])

    def predicted(self) -> "Stream":
        """The same parts, defective as often as their probabilities predict."""
        return replace(self, defective=self.probability)

    def resample(self, rng: np.random.Generator) -> "Stream":
        """Bootstrap sample of the images."""
        index = stratified_resample(self.defective, rng)
        return replace(
            self,
            probability=self.probability[index],
            defective=self.defective[index],
            weights=self.weights[index],
        )
