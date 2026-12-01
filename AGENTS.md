# Guide for coding agents and language models

Read this first, then open only the files you need.

## Purpose

Code and results of the paper "Calibrated AI Triage Cuts the Cost of Visual Inspection" (`paper/`). An inspection station accepts a part, rejects it or refers it to a human inspector. An ensemble of image classifiers provides a calibrated defect probability, costs and the inspector's error rates set two thresholds, and a signal detection model predicts the inspector's rates on referred parts. Everything except training runs in seconds from stored logits, without images, weights or a GPU.

## Commands

| Command | Effect |
| --- | --- |
| `uv sync` | environment with Python 3.13 and the versions of `uv.lock` |
| `uv run triage analyze` | recomputes `results/tables/*.json` except `data_checks.json` (10 s) |
| `uv run triage figures` | redraws `results/figures/*.png` from tables and logits (3 s), laid out for Calibri or Carlito |
| `uv run pytest` | tests, including a full recomputation of the tables (10 s) |
| `uv run ruff check`, `uv run ruff format` | lint and format |
| `uv sync --extra train`, `uv run triage prepare`, `uv run triage train ksdd2` or `casting` | only for retraining, see below |

## Data flow

1. `results/predictions/<dataset>_logits.npz`: logits of five networks, `ksdd2` (KolektorSDD2, one split) and `casting` (five folds)
2. `predictions.load_splits(dataset)`: mean logit of the networks, one `Split` per split
3. `predictions.calibrate(splits)`: Platt scaling fitted on the validation images, applied to the test images
4. `Predictions.at_prevalence(0.03)`: odds correction and weights, a `stream.Stream`
5. a policy from `policies.py` with an `Inspector` and `Costs`: an `Outcome`
6. `experiments/<name>.run()`: `results/tables/<name>.json`
7. `figures/<name>.draw()`: `results/figures/fig<N>_<name>.png`

```python
from triage.inspector import TYPICAL_INSPECTOR
from triage.parameters import CASE_STUDIES
from triage.policies import compare_policies, saving_pct
from triage.predictions import calibrate, load_splits

stream = calibrate(load_splits("ksdd2")).at_prevalence(0.03)
outcomes = compare_policies(stream, TYPICAL_INSPECTOR, CASE_STUDIES["ksdd2"].costs)
saving_pct(outcomes["triage"], outcomes["manual_inspection"])  # 75.6
```

`compare_policies` and the tables use the keys `manual_inspection`, `ai_only`, `ai_only_at_accept_threshold`, `human_aware_triage` and `triage`. `saving_pct(policy, reference)` is the saving of the first against the second.

## Terms and equations

| Paper | Code |
| --- | --- |
| `p` defect probability, `π` prevalence | `Stream.probability`, `Stream.prevalence` |
| `c_E`, `c_F`, `c_M` cost of escape, false reject, inspection | `Costs.escape`, `.false_reject`, `.inspection` (EUR) |
| `t_A`, `t_R` accept and reject threshold | `Thresholds.accept`, `.reject` |
| `h`, `f` hit rate and false-reject rate | `Rates.hit`, `.false_reject` |
| `π_ref`, `k`, `δ`, `d′`, `λ` | `Inspector.reference_prevalence`, `.reaction`, `.skill_factor`, `.sensitivity`, `.criterion()` |
| referral band | `Stream.zones(thresholds).refer` |
| AI only, AI only at `t_A` | `ai_only`, `ai_only_at_accept_threshold` |
| plan, planned cost | `policies.planned_cost` |
| Eq. 1 · Eq. 2 and 3 | `decision.action_costs` · `decision.optimal_thresholds` |
| Eq. 4, design rule | `decision.max_inspection_cost` (bound on `c_M`), `decision.needed_advantage` (margin of `h` over `f`) |
| Eq. 5 and 6 · Eq. 7 | `inspector.Inspector` · `policies.human_aware_thresholds` |
| odds correction, weights | `calibration.shift_prevalence`, `calibration.production_weights` |
| Tab. 1 inputs | `parameters.py`, `TYPICAL_INSPECTOR` and `SEE_INSPECTOR` in `inspector.py` |

An escape is an accepted defective part, a false reject is a rejected good part. `Outcome` holds cost per part and shares of all parts.

## Where the results are

| Paper | Table in `results/tables/`, module in `experiments/` |
| --- | --- |
| 5.1 average precision, calibration error | `classifier` |
| Tab. 2 costs, zones, 5.2 shares of the saving, inspector's rates | `policy_comparison` |
| Tab. 2 savings with intervals, 5.2 to 5.5, 6.3 | `savings` |
| 5.3 and 6.3 risk among accepted parts | `tail_risk` |
| 5.3 and Tab. 3 planned against realized cost | `planning` |
| 3.2 example, 5.4 design rule | `design_rule` |
| 5.4 and Fig. 8 input ranges | `sensitivity` |
| 5.5 human-aware triage | `human_aware` |
| 6.1 and 6.2 sample sizes, payback, inspectors | `practice` |
| 6.1 avoided false rejects | `false_rejects` |
| 4 image counts | `data_checks` (from `triage prepare`) |

Figures 1 to 8: `station`, `cost_lines`, `scores`, `outcomes`, `tail_calibration`, `inspector_rates`, `design_chart`, `savings_range`. Prevalences are keys (`"0.03"`). `_pct` is percent, `_per_10k` refers to 10,000 parts, costs are EUR, `{"point", "ci"}` is the value on all test images with its 95% interval, `null` means undefined or infinite. Examples: `policy_comparison.json` → `policies.ksdd2["0.03"].triage.cost_per_10k`, `savings.json` → `comparisons["0.03"].triage_vs_ai_only_pct`, `tail_risk.json` → `accepted_parts.underestimation`.

## Retraining

Needs a CUDA GPU (20 minutes on an RTX 5090) and both archives:

```bash
mkdir data
curl -L -o data/KolektorSDD2.zip https://data.vicos.si/datasets/KSDD/KolektorSDD2.zip
curl -L -o data/casting.zip https://www.kaggle.com/api/v1/datasets/download/ravirajsinh45/real-life-industrial-dataset-of-casting-product
uv sync --extra train
uv run triage prepare        # data_checks.json and the index files in data/
uv run triage train ksdd2    # logits in results/retrained/
uv run triage train casting
```

Training repeats bit for bit on the same hardware with the locked versions. The networks of the paper were trained without this setting, so `results/predictions/` cannot be recreated and new networks differ. To analyze new networks, copy their logits to `results/predictions/`.

## Changing the code

- After `uv run triage analyze` and `figures`, `git diff results` shows what a change does to the results. The tests recompute the tables, draw every figure and compare 39 numbers with the paper.
- `classifier` and `false_rejects` share one random stream (seed 2026, order in `experiments/__init__.py`), `savings` has its own (2027). An extra draw shifts intervals.
- Other assumptions: `dataclasses.replace(TYPICAL_INSPECTOR, reaction=0.0)` or `replace(CASE_STUDIES["ksdd2"], inspection_seconds=10, false_reject_cost=2.0).costs`.
- Table: `experiments/<name>.py` with `run() -> dict`, registered in `run_all`. Figure: `figures/<name>.py` with `draw() -> Figure`, registered in `FIGURES`.
- Data set: name in `config.DATASETS`, `CaseStudy` in `CASE_STUDIES`, and `<dataset>_logits.npz` with `n_splits` and per split `i` `val_logits_i` and `test_logits_i` (networks × images), `val_labels_i` and `test_labels_i` (1 = defective).

## Limits to state when reporting results

- The inspector is modeled and costs are assumed, no inspector judged the images.
- On KolektorSDD2 at 3% prevalence, triage saves 75.6% against manual inspection (95% CI: 59.5 to 88.4%), but only 12.4% (−5.9 to 37.7%) against AI only. The second interval includes zero and the saving rests on two defective test images.
- The intervals keep the networks fixed. In two further training runs on KolektorSDD2, triage saved 81.2 and 78.7% against manual inspection and 31.4 and 7.0% against AI only, and the probabilities understated the defect rate among accepted parts 2.9- and 4.2-fold (paper: 7.2).
- `fit_platt` keeps the default solver tolerance on purpose. A converged fit changes 6 of the 39 tested numbers, for example the upper bound of cost over plan from 329 to 606, but no conclusion.
- The interval of the avoided false rejects in 6.1 (6 to 99 per 10,000 parts) redraws only the test images. Redrawn and refitted like the cost intervals, it runs from 0 to 133.
- The casting benchmark may contain near-duplicates. The paper is not peer-reviewed.
- Licenses: code and results Unlicense, paper CC BY 4.0, KolektorSDD2 CC BY-NC-SA 4.0, casting images CC BY-NC-ND 4.0. The slides are not covered, their third-party images keep the licenses named on the last slide, logo, icons and template graphics belong to their owners.
