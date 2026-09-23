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

```bash
python jev_baseline.py            # 300-customer holdout
python jev_baseline.py --smoke    # 8-row smoke test
python jev_baseline.py --retry    # re-score IDs listed in failures.json
python jev_baseline.py --n 500 --seed 7
```

Requires `OPENCODE_API_KEY` in the environment (or a stored OpenCode credential),
plus `pandas`, `numpy`, `scikit-learn`.
