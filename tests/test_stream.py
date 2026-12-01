import numpy as np
import pytest

from triage.calibration import production_weights
from triage.decision import Thresholds
from triage.predictions import Split
from triage.stream import Stream


@pytest.fixture
def small_stream() -> Stream:
    labels = np.array([0, 1, 0, 0, 1])
    return Stream(np.arange(1, 6) / 10, labels, production_weights(labels, 0.03), 0.03)


def test_thresholds_belong_to_accept_and_reject(small_stream):
    zones = small_stream.zones(Thresholds(0.1, 0.5))
    assert zones.accept.tolist() == [True, False, False, False, False]
    assert zones.refer.tolist() == [False, True, True, True, False]
    assert zones.reject.tolist() == [False, False, False, False, True]


def test_part_at_a_single_threshold_is_accepted(small_stream):
    zones = small_stream.zones(Thresholds(0.3, 0.3))
    assert zones.accept.tolist() == [True, True, True, False, False]
    assert zones.reject.tolist() == [False, False, False, True, True]


def test_resample_keeps_the_columns_of_a_part_together(small_stream):
    sample = small_stream.resample(np.random.default_rng(0))
    parts = zip(small_stream.probability, small_stream.defective, small_stream.weights, strict=True)
    drawn = zip(sample.probability, sample.defective, sample.weights, strict=True)
    assert set(drawn) <= set(parts)
    assert sample.weights.sum() == pytest.approx(1)


def test_split_resample_redraws_validation_and_test_images():
    labels = np.repeat([1, 0], [10, 40])
    split = Split(np.arange(50.0), labels, np.arange(100.0, 150.0), labels)
    sample = split.resample(np.random.default_rng(0))
    for logits, drawn, drawn_labels in (
        (split.val_logits, sample.val_logits, sample.val_labels),
        (split.test_logits, sample.test_logits, sample.test_labels),
    ):
        assert set(drawn) < set(logits)
        assert np.array_equal(drawn_labels, labels[np.searchsorted(logits, drawn)])
