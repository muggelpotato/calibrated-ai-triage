"""Calibration maps from logits to defect probabilities and their evaluation."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

Calibrator = Callable[[np.ndarray], np.ndarray]
Fit = Callable[[np.ndarray, np.ndarray], Calibrator]

EPS = 1e-9


@dataclass(frozen=True)
class LogisticMap:
    slope: float
    intercept: float = 0.0

    def __call__(self, logits: np.ndarray) -> np.ndarray:
        return expit(self.slope * logits + self.intercept)


@dataclass(frozen=True)
class BetaMap:
    a: float
    b: float
    c: float

    def __call__(self, logits: np.ndarray) -> np.ndarray:
        features = _beta_features(logits)
        return expit(self.a * features[:, 0] + self.b * features[:, 1] + self.c)


def fit_platt(logits: np.ndarray, labels: np.ndarray) -> LogisticMap:
    # the digits printed in the paper depend on the default solver tolerance
    model = LogisticRegression(C=1e4, max_iter=1000).fit(logits.reshape(-1, 1), labels)
    return LogisticMap(model.coef_[0, 0], model.intercept_[0])


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> LogisticMap:
    def loss(log_temperature: float) -> float:
        return negative_log_likelihood(expit(logits / np.exp(log_temperature)), labels)

    best = minimize_scalar(loss, bounds=(-4, 4), method="bounded")
    return LogisticMap(np.exp(-best.x))


def fit_beta(logits: np.ndarray, labels: np.ndarray) -> BetaMap:
    """Beta calibration; a feature with a negative coefficient is dropped (Kull et al. 2017)."""
    features = _beta_features(logits)
    a, b, c = _fit_logistic(features, labels)
    if a < 0:
        b, c = _fit_logistic(features[:, [1]], labels)
        return BetaMap(0.0, b, c)
    if b < 0:
        a, c = _fit_logistic(features[:, [0]], labels)
        return BetaMap(a, 0.0, c)
    return BetaMap(a, b, c)


def fit_isotonic(
    scores: np.ndarray, labels: np.ndarray, weights: np.ndarray | None = None
) -> Calibrator:
    model = IsotonicRegression(y_min=1e-6, y_max=1 - 1e-6, out_of_bounds="clip")
    return model.fit(scores, labels, sample_weight=weights).predict


def _beta_features(logits: np.ndarray) -> np.ndarray:
    return np.column_stack([log_expit(logits), -log_expit(-logits)])


def _fit_logistic(features: np.ndarray, labels: np.ndarray) -> tuple[float, ...]:
    model = LogisticRegression(C=1e10, max_iter=100_000, tol=1e-10).fit(features, labels)
    return (*model.coef_[0], model.intercept_[0])


def shift_prevalence(
    probability: np.ndarray, source: float | np.ndarray, target: float
) -> np.ndarray:
    """Adapt calibrated probabilities from the source to the target prevalence (odds correction)."""
    probability = np.clip(probability, EPS, 1 - EPS)
    odds = probability / (1 - probability) * (target / (1 - target)) / (source / (1 - source))
    return odds / (1 + odds)


def production_weights(labels: np.ndarray, prevalence: float) -> np.ndarray:
    """Sample weights that sum to 1 and give defective images the weight of the prevalence."""
    defective, good = np.sum(labels == 1), np.sum(labels == 0)
    return np.where(labels == 1, prevalence / defective, (1 - prevalence) / good)


def negative_log_likelihood(probability: np.ndarray, labels: np.ndarray) -> float:
    probability = np.clip(probability, 1e-7, 1 - 1e-7)
    return -np.mean(labels * np.log(probability) + (1 - labels) * np.log(1 - probability))


def expected_calibration_error(
    probability: np.ndarray, labels: np.ndarray, bins: int = 15
) -> float:
    inner_edges = np.linspace(0, 1, bins + 1)[1:-1]
    gaps = np.bincount(np.digitize(probability, inner_edges), weights=probability - labels)
    return float(np.abs(gaps).sum() / len(labels))
