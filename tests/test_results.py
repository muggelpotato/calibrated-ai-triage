import pytest

from triage import tables
from triage.config import TABLES_DIR
from triage.experiments import run_all

# table, path and value as printed in the paper
PAPER = [
    ("classifier", "ksdd2/average_precision_pct/point", "96.2"),
    ("classifier", "ksdd2/expected_calibration_error", "0.014"),
    ("design_rule", "example/thresholds/accept", "0.0048"),
    ("design_rule", "example/thresholds/reject", "0.062"),
    ("design_rule", "stations/siemens_workers/saving_if_designed_for_rates_pct", "15.9"),
    ("false_rejects", "avoided_per_10k/point", "48"),
    ("false_rejects", "avoided_per_10k/ci/low", "6"),
    ("false_rejects", "avoided_per_10k/ci/high", "99"),
    ("planning", "by_prevalence/0.03/planned/cost_per_10k", "318"),
    ("planning", "grid_ranges/cost_over_plan/min", "4.1"),
    ("planning", "grid_ranges/cost_over_plan/max", "4.8"),
    ("policy_comparison", "policies/casting/0.03/ai_only/cost_per_10k", "58"),
    ("policy_comparison", "policies/ksdd2/0.03/manual_inspection/cost_per_10k", "5486"),
    ("policy_comparison", "policies/ksdd2/0.03/ai_only/cost_per_10k", "1526"),
    ("policy_comparison", "policies/ksdd2/0.03/ai_only_at_accept_threshold/cost_per_10k", "1384"),
    ("policy_comparison", "policies/ksdd2/0.03/human_aware_triage/cost_per_10k", "1344"),
    ("policy_comparison", "policies/ksdd2/0.03/triage/cost_per_10k", "1337"),
    ("policy_comparison", "policies/ksdd2/0.03/triage/referred_per_10k", "190"),
    ("policy_comparison", "policies/ksdd2/0.03/triage/zones/refer/images", "19"),
    ("practice", "check_of_accepted_parts/observed_rate/parts", "1849"),
    ("practice", "payback_months/triage", "11.3"),
    ("savings", "comparisons/0.03/triage_vs_manual_inspection_pct/point", "75.6"),
    ("savings", "comparisons/0.03/triage_vs_manual_inspection_pct/ci/low", "59.5"),
    ("savings", "comparisons/0.03/triage_vs_manual_inspection_pct/ci/high", "88.4"),
    ("savings", "comparisons/0.03/triage_vs_ai_only_pct/point", "12.4"),
    ("savings", "comparisons/0.03/triage_vs_ai_only_pct/ci/low", "-5.9"),
    ("savings", "comparisons/0.03/triage_vs_ai_only_pct/ci/high", "37.7"),
    ("savings", "comparisons/0.03/triage_vs_ai_only_at_accept_threshold_pct/point", "3.4"),
    ("savings", "comparisons/0.03/realized_over_planned_cost/point", "4.2"),
    ("savings", "comparisons/0.03/realized_over_planned_cost/ci/low", "1.3"),
    ("savings", "comparisons/0.03/realized_over_planned_cost/ci/high", "329"),
    ("sensitivity", "all_variations/vs_manual_inspection_pct/min", "54"),
    ("sensitivity", "all_variations/vs_manual_inspection_pct/max", "86"),
    ("sensitivity", "all_variations/vs_ai_only_pct/max", "31"),
    ("tail_risk", "accepted_parts/images", "875"),
    ("tail_risk", "accepted_parts/defective", "8"),
    ("tail_risk", "accepted_parts/underestimation/point", "7.2"),
    ("tail_risk", "accepted_parts/underestimation/ci/low", "3.1"),
    ("tail_risk", "accepted_parts/underestimation/ci/high", "14.3"),
]


@pytest.mark.parametrize(("table", "path", "printed"), PAPER)
def test_stored_table_matches_the_paper(table, path, printed):
    value = tables.read_table(table)
    for key in path.split("/"):
        value = value[key]
    decimals = len(printed.partition(".")[2])
    assert f"{value:.{decimals}f}" == printed


def test_stored_tables_are_reproduced(monkeypatch, tmp_path):
    stored = {path.stem: tables.read_table(path.stem) for path in TABLES_DIR.glob("*.json")}
    del stored["data_checks"]  # needs the images
    monkeypatch.setattr(tables, "TABLES_DIR", tmp_path)
    run_all()
    computed = {name: tables.read_table(name) for name in stored}
    assert dict(leaves(computed)) == {path: pytest.approx(value) for path, value in leaves(stored)}


def leaves(value, path=()):
    if isinstance(value, dict | list):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in items:
            yield from leaves(item, (*path, key))
    else:
        yield path, value
