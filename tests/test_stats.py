import numpy as np
import pytest

from triage.stats import (
    clopper_pearson,
    clopper_pearson_upper,
    percentile_interval,
    stratified_resample,
)


def test_clopper_pearson_matches_published_values():
    assert clopper_pearson(0, 10) == pytest.approx((0, 0.3085), abs=1e-4)
    assert clopper_pearson(5, 10) == pytest.approx((0.1871, 0.8129), abs=1e-4)
    assert clopper_pearson(10, 10) == pytest.approx((0.6915, 1), abs=1e-4)


def test_one_sided_bound_follows_the_rule_of_three():
    assert clopper_pearson_upper(0, 110) == pytest.approx(3 / 110, rel=0.02)


def test_resample_keeps_the_class_counts():
    labels = np.repeat([1, 0], [7, 50])
    sample = stratified_resample(labels, np.random.default_rng(0))
    assert labels[sample].sum() == 7
    assert sample.size == labels.size


def test_resample_draws_with_replacement():
    labels = np.repeat([1, 0], [7, 50])
    sample = stratified_resample(labels, np.random.default_rng(0))
    assert len(np.unique(sample)) < len(labels)


def test_percentile_interval_covers_the_central_share():
    assert percentile_interval(np.arange(1001)) == pytest.approx((25, 975))
