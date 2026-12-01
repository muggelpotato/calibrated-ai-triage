from dataclasses import replace

import pytest

from triage.inspector import TYPICAL_INSPECTOR


def test_reference_rates_are_reproduced():
    rates = TYPICAL_INSPECTOR.rates(TYPICAL_INSPECTOR.reference_prevalence)
    assert rates == pytest.approx((0.80, 0.05))


def test_rarer_defects_lower_both_rates():
    rare, frequent = TYPICAL_INSPECTOR.rates(0.01), TYPICAL_INSPECTOR.rates(0.10)
    assert rare.hit < frequent.hit
    assert rare.false_reject < frequent.false_reject


def test_static_inspector_ignores_prevalence():
    static = replace(TYPICAL_INSPECTOR, reaction=0.0)
    assert static.rates(0.01) == pytest.approx(static.rates(0.10))


def test_harder_parts_lower_only_the_hit_rate():
    usual, harder = TYPICAL_INSPECTOR.rates(0.03), TYPICAL_INSPECTOR.rates(0.03, referred=True)
    assert harder.hit < usual.hit
    assert harder.false_reject == usual.false_reject
