"""Signal detection model of the human inspector (Eq. 5 and 6)."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.special import logit, ndtr, ndtri

FloatOrArray = float | np.ndarray


class Rates(NamedTuple):
    """Shares of defective and of good parts that the inspector rejects."""

    hit: FloatOrArray
    false_reject: FloatOrArray


@dataclass(frozen=True)
class Inspector:
    """Inspector with fixed sensitivity whose criterion follows the prevalence.

    The reaction scales the criterion shift (0 = none, 1 = ideal observer), the skill factor
    scales the sensitivity on referred parts.
    """

    hit_rate: float
    false_reject_rate: float
    reference_prevalence: float
    reaction: float
    skill_factor: float

    @property
    def sensitivity(self) -> float:
        return ndtri(self.hit_rate) - ndtri(self.false_reject_rate)

    def criterion(self, prevalence: FloatOrArray) -> FloatOrArray:
        # keeps Eq. 6 finite when no referred part is defective
        prevalence = np.clip(prevalence, 1e-4, 1 - 1e-4)
        shift = logit(self.reference_prevalence) - logit(prevalence)
        return -ndtri(self.false_reject_rate) + self.reaction * shift / self.sensitivity

    def rates(self, prevalence: FloatOrArray, referred: bool = False) -> Rates:
        """Rates at a prevalence, on all parts or on the harder referred parts."""
        criterion = self.criterion(prevalence)
        sensitivity = self.sensitivity * (self.skill_factor if referred else 1.0)
        return Rates(ndtr(sensitivity - criterion), ndtr(-criterion))


TYPICAL_INSPECTOR = Inspector(
    hit_rate=0.8, false_reject_rate=0.05, reference_prevalence=0.05, reaction=0.7, skill_factor=0.85
)
# rates of the inspectors of See 2015
SEE_INSPECTOR = Inspector(
    hit_rate=0.85, false_reject_rate=0.35, reference_prevalence=0.3, reaction=0.0, skill_factor=0.85
)

# hit rate 82.0% and balanced accuracy 88.6% with a black-box AI score (Senoner 2024)
SIEMENS_RATES = Rates(hit=0.820, false_reject=1 - (2 * 0.886 - 0.820))
