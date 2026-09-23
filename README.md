# Telco Customer Churn — Cost-Sensitive Intervention

Predict churn probability for IBM Telco customers (7,043 rows × 21 columns, target
`Churn` ≈ 26.5% positive) and turn it into a retention decision. Accuracy is not the
goal; the project is graded on four things:

1. Handle the mild class imbalance explicitly (class weighting or resampling).
2. Calibrate predicted probabilities before using them downstream.
3. Interpret feature importance — how service subscriptions drive churn.
4. Pick the final threshold from a business cost matrix (cost of an unnecessary
   retention offer vs cost of losing a churned customer), not a default 0.5.

## Contents

| Path | What it is |
| --- | --- |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | The dataset. `TotalCharges` loads as text with 11 blanks, all rows where `tenure = 0`; `customerID` is a unique key and must be dropped as a feature. |
| `jev_baseline.py` | Zero-shot baseline: asks Jev (TypeSafe System One) one rubric'd yes/no churn question per customer. No training data. |
| `jev_baseline_artifacts/` | Baseline output — `predictions.csv`, `metrics.json`, `sample.json`, `failures.json`. |
| `cost_model.py` | Cost-sensitive retention model: Kaplan-Meier remaining tenure → per-customer CLV → cost-optimal intervention threshold. Needs no API. |
| `cost_model_artifacts/` | Cost-model output — `per_customer.csv`, `threshold_curve.csv`, `metrics.json`, `threshold_vs_cost.png`. |
| `AGENTS.md` | Working notes and repo state. |

## Baseline to beat

Jev `jev-1.13-free`, zero-shot, 300-customer holdout with seed 42. 297 of the 300
calls have returned; the remaining 3 are pending a free-tier rate-limit reset.

| Metric | Value |
| --- | --- |
| Accuracy @ 0.5 | 0.771 (majority-class baseline 0.731) |
| ROC-AUC | 0.807 |
| Balanced accuracy @ 0.5 | 0.662 |
| Best F1 | 0.596 at threshold 0.25 (recall 0.84) |
| Best accuracy | 0.788 at threshold 0.55 |

The baseline probabilities are underconfident, so where the threshold lands matters
more than the ranking — that is exactly where the cost matrix bites.

## Fixed holdout

`jev_baseline_artifacts/sample.json` holds the 300 customer IDs (seed 42). Score any
new model on those same IDs for an apples-to-apples comparison.

## Running

Python 3.14, dependencies pinned in `requirements.txt`:

```bash
python -m venv .venv                                     # one-time setup
.venv/Scripts/python -m pip install -r requirements.txt  # .venv/bin/ on Linux/macOS

.venv/Scripts/python jev_baseline.py            # 300-customer holdout
.venv/Scripts/python jev_baseline.py --smoke    # 8-row smoke test
.venv/Scripts/python jev_baseline.py --retry    # re-score IDs listed in failures.json
.venv/Scripts/python jev_baseline.py --n 500 --seed 7

.venv/Scripts/python cost_model.py                          # default cost params
.venv/Scripts/python cost_model.py --save-rate 0.2 --discount 0.3   # sensitivity runs
```

(Or activate the venv first: `source .venv/Scripts/activate` in Git Bash.)

`jev_baseline.py` additionally requires `OPENCODE_API_KEY` in the environment
(or a stored OpenCode credential); `cost_model.py` needs no API and no
scikit-learn.

## Retention cost model

`cost_model.py` evaluates each customer's remaining value with Kaplan-Meier on
tenure (churn as event, stratified by contract), then compares an unnecessary
offer's cost (`margin·discount·months·MonthlyCharges + outreach`) against the
rescuable CLV (`save_rate · margin · MonthlyCharges · remaining tenure`). The
decision rule is `intervene iff p > c_offer / (s · c_save)`; population means
give the single-threshold version. Under the default hypothetical parameters
(20% discount × 6 months, 50% margin, 30% save rate, $10 outreach) the
cost-optimal threshold on the Jev holdout is **0.18** (plateau 0.14–0.19, naive
0.5 costs ~$9.6k more per 297 customers), and the threshold stays in 0.14–0.31
across the whole sensitivity grid.
