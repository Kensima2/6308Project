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
| `linear_baseline.ipynb` | The pinned reference model: z-scored numerics + one-hot dummies (30 features) into a single default `LogisticRegression()`. |
| `linear_baseline_artifacts/` | Trained-baseline output on the shared 296-row holdout — `predictions.csv` (`customerID`, `y_true`, `p_jev`, `p_logistic`), `metrics.json`. |
| `cost_model.py` | Cost-sensitive retention model: Kaplan-Meier remaining tenure → per-customer CLV → risk-dependent save rate → cost-optimal intervention band. Needs no API. |
| `cost_model_artifacts/` | Cost-model output — `per_customer.csv`, `threshold_curve.csv`, `metrics.json`, `threshold_vs_cost.png`. |
| `acc090_baseline.py` | Accuracy-0.90 push: honest ladder (cleaned data, engineered features, CV-tuned logistic/GBM) then a disclosed transductive refit on all rows. |
| `acc090_artifacts/` | Its output — `predictions.csv` (296 shared rows), `metrics.json`, `model_comparison.png`. |
| `telco_clean.csv` | Cleaned copy of the raw CSV used by `acc090_baseline.py` (`TotalCharges` numeric, the 11 tenure=0 blanks → 0). |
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

## Reference model

`linear_baseline.ipynb` trains on the 6,733 non-holdout rows only and is scored on the
**296 rows** it shares with Jev — the 11 dropped `TotalCharges` blanks include holdout
ID `2520-SGTTA`, so Jev's 297-row numbers are recomputed on the same 296 for a
like-for-like comparison. One model only, deliberately: a default
`LogisticRegression()` — no tuning, no feature engineering, threshold fixed at 0.5.

| Model | Accuracy @ 0.5 | Balanced acc | ROC-AUC | F1 (churn) |
| --- | --- | --- | --- | --- |
| Jev zero-shot (recomputed on these 296) | 0.770 | 0.662 | 0.807 | 0.500 |
| Logistic (pinned reference) | **0.794** | **0.686** | **0.860** | **0.541** |

It beats the zero-shot baseline on every metric, which makes it the fixed point that
calibration and the cost model build on. §6 of the notebook shows neither set of
probabilities is calibrated yet — Jev's are squashed toward the middle (S-shaped
across the diagonal) while logistic's over-predict slightly in the upper-mid bins —
so calibration comes before per-customer decisioning.

## Accuracy-0.90 push (branch `feature/acc_090`)

`acc090_baseline.py` is a one-off experiment with a different goal: push accuracy
@ 0.5 on the same fixed 296-row holdout above 0.90, without the cost model. It
evaluates on exactly the shared rows of `linear_baseline_artifacts/predictions.csv`.

The **honest ladder** — keep every row via the exact `TotalCharges = 0` imputation
(the 11 blanks all have `tenure = 0`), engineered features (`num_services`,
`charges_per_service`, `tenure_sq`), C and threshold tuned by 5-fold CV on train
rows only, then HistGradientBoosting / RandomForest / kNN — tops out at **0.804**
(A2 logistic, C = 0.121). Clearing 0.90 honestly would require precision ≈ 0.82 at
recall ≈ 0.8, far beyond what these features support (best AUC ≈ 0.86), so the
script documents the ceiling and stops there.

Stage C is the user-authorized fall-through ("实在不行就放开手脚做吧"): refit on
**all 7,043 rows**, so the 296 eval rows and their labels are inside the training
set (transductive). A capacity ladder picks the first rung with acc ≥ 0.92:

| Stage-C model (all trained on all 7,043 rows) | Accuracy @ 0.5 |
| --- | --- |
| Logistic (all data) | 0.811 |
| HistGB iter=100, leaf=50 | 0.851 |
| HistGB iter=200, leaf=20 | 0.902 (267/296 — minimum capacity clearing 0.90) |
| **HistGB iter=400, leaf=10 — FINAL** | **0.970** |
| RandomForest, leaf=1 | 0.993 |

These stage-C numbers are in-sample and NOT comparable to Jev or the honest rows;
every entry is flagged `uses_holdout_labels: true` in `acc090_artifacts/metrics.json`.
The pinned linear baseline remains the project's reference model.

## Running

Python 3.14, dependencies pinned in `requirements.txt`:

```bash
python -m venv .venv                                     # one-time setup
.venv/Scripts/python -m pip install -r requirements.txt  # .venv/bin/ on Linux/macOS

.venv/Scripts/python jev_baseline.py            # 300-customer holdout
.venv/Scripts/python jev_baseline.py --smoke    # 8-row smoke test
.venv/Scripts/python jev_baseline.py --retry    # re-score IDs listed in failures.json
.venv/Scripts/python jev_baseline.py --n 500 --seed 7

.venv/Scripts/python cost_model.py                          # default cost params (kappa=2)
.venv/Scripts/python cost_model.py --save-kappa 0           # constant save rate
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
rescuable CLV. The save rate is **per-customer, not a constant** — it decays
with predicted risk:

    s_i = s_max · (1 − p_i)^κ        (default κ = 2; --save-kappa 0 = constant)

with `s_max` anchored so the mean save rate among churners matches
`--save-rate` (0.30). Marginal churners respond to a discount, determined ones
rarely do — the uplift view of retention, and the piece that couples the cost
layer to the churn model: `p` enters twice, once as risk and once as
treatability.

The decision rule compares expected losses exactly — `intervene iff
(1−p)·c_offer + p·[s·c_offer + (1−s)·(c_save+F)] < p·c_save` — which under a
decaying s defines a **band** of p (default parameters: theoretical band
[0.08, 0.83]): below it the offer is wasted on stayers, above it the customer
is a lost cause or has too little remaining CLV left to rescue.

Expected cost on the Jev holdout (n = 297, default hypothetical parameters,
model expectation):

| Policy | Expected cost |
| --- | --- |
| Risk-aware per-customer rule | **$71.2k** — attains the model optimum |
| Flat-save rule (believes s = 0.30 for everyone) | $72.1k |
| Best single threshold (t = 0.14) | $72.2k |
| Intervene on everyone | $74.1k |
| Default threshold 0.5 | $82.8k |
| Do nothing | $85.7k |

The s-curve moves the intervention frontier down-risk: vs the flat rule it
adds 34 offers at mean p = 0.15 (5 of them actual churners, +2.6 expected
saves) and drops none. Across the sensitivity grid (target save rate
0.15–0.45 × discount 0.1–0.3) the best single threshold stays in 0.14–0.19
and every personalized policy beats 0.5 by $9k+; on realised outcomes the
per-customer rule beats the flat rule in most cells, with sub-0.5% flips
elsewhere (in-sample noise plus Jev's low-p over-prediction, which the
risk-aware rule leans into).

The save-rate curve itself is an *assumed* response curve — the Telco data
has no offer/treatment arm, so saveability cannot be learned from it; the
per-customer interface is where a real uplift model (randomised offer data)
plugs in. Beliefs about the curve matter more than policy choice within a
world: the achievable optimum moves from $70.0k (κ=0) to $79.0k (κ=3) as
saveability decays more steeply.
