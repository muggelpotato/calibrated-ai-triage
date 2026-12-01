import numpy as np
import pytest
from scipy.special import expit, logit

from triage.parameters import Costs
from triage.stream import Stream


@pytest.fixture
def costs() -> Costs:
    return Costs(escape=50.0, false_reject=2.0, inspection=0.3)


@pytest.fixture
def stream() -> Stream:
    """Synthetic, perfectly calibrated parts at 3% prevalence."""
    rng = np.random.default_rng(0)
    prevalence, separation = 0.03, 2.7
    labels = np.repeat([1, 0], [30, 970])
    scores = rng.normal(size=labels.size) + separation * labels
    probability = expit(separation * scores - separation**2 / 2 + logit(prevalence))
    weights = np.full(labels.size, 1 / labels.size)
    return Stream(probability, labels, weights, prevalence)
