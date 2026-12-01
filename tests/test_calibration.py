import numpy as np
import pytest
from scipy.special import expit, log_expit

from triage.calibration import (
    expected_calibration_error,
    fit_beta,
    fit_isotonic,
    fit_platt,
    fit_temperature,
    production_weights,
    shift_prevalence,
)


@pytest.fixture
def sample():
    rng = np.random.default_rng(0)
    logits = rng.normal(-2, 3, 20_000)
    labels = (rng.random(logits.size) < expit(0.5 * logits - 1)).astype(int)
    return logits, labels


def test_platt_recovers_the_true_map(sample):
    fitted = fit_platt(*sample)
    assert (fitted.slope, fitted.intercept) == pytest.approx((0.5, -1), abs=0.05)


@pytest.mark.parametrize("fit", [fit_platt, fit_beta, fit_isotonic])
def test_calibration_lowers_the_calibration_error(sample, fit):
    logits, labels = sample
    raw = expected_calibration_error(expit(logits), labels)
    assert expected_calibration_error(fit(logits, labels)(logits), labels) < raw / 3


def test_temperature_keeps_the_decision_boundary(sample):
    assert fit_temperature(*sample)(np.array([0.0])) == pytest.approx(0.5)


def test_prevalence_shift_inverts():
    probability = np.array([0.001, 0.2, 0.9])
    shifted = shift_prevalence(probability, 0.1, 0.03)
    assert np.all(shifted < probability)
    assert shift_prevalence(shifted, 0.03, 0.1) == pytest.approx(probability)


def test_production_weights_match_the_prevalence():
    labels = np.array([1, 1, 0, 0, 0])
    weights = production_weights(labels, 0.03)
    assert weights.sum() == pytest.approx(1)
    assert weights[labels == 1].sum() == pytest.approx(0.03)


def test_calibration_error_weights_bins_by_their_images():
    probability, labels = np.array([0.0, 0.0, 0.0, 0.9]), np.array([0, 0, 1, 1])
    expected = 3 / 4 * 1 / 3 + 1 / 4 * 0.1
    assert expected_calibration_error(probability, labels) == pytest.approx(expected)


def test_calibration_error_uses_15_bins():
    probability, labels = np.array([0.06, 0.07]), np.array([0, 1])
    assert expected_calibration_error(probability, labels) == pytest.approx((0.06 + 0.93) / 2)


def test_beta_calibration_drops_a_negative_coefficient():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, 20_000)
    true = expit(-0.5 * log_expit(logits) - 2 * log_expit(-logits) - 1)
    fitted = fit_beta(logits, (rng.random(logits.size) < true).astype(int))
    assert fitted.a == 0
    assert fitted.b > 0


def test_isotonic_fit_uses_the_weights():
    scores, labels = np.zeros(4), np.array([1, 0, 0, 0])
    fitted = fit_isotonic(scores, labels, production_weights(labels, 0.03))
    assert fitted(np.zeros(1)) == pytest.approx(0.03)
