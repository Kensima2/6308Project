# Project 9 — Telecom Customer Churn Prediction and Cost-Sensitive Intervention

## Objective
Predict churn probability from account, demographic, and service-subscription features using the IBM Telco Customer Churn dataset (https://www.kaggle.com/datasets/blastchar/telco-customer-churn). Accuracy alone is not the goal. Required emphasis:

- Handle the mild class imbalance explicitly (class weighting or resampling), don't ignore it.
- Calibrate predicted probabilities before using them downstream.
- Interpret feature importance: how service subscriptions drive churn.
- Pick the final classification threshold from a hypothetical business cost matrix (cost of an unnecessary retention offer vs cost of losing a churned customer), not a default 0.5.

## Dataset (verified locally)
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` — 7,043 rows × 21 columns, one row per customer; target = `Churn` (`Yes` 1,869 / `No` 5,174 → ~26.5% positive).
- `customerID` is a unique identifier — drop from features.
- `TotalCharges` loads as text with 11 blanks, all rows where `tenure` = 0 (brand-new customers). Coerce to numeric, then impute or drop — state which.
- `SeniorCitizen` is already 0/1 numeric; all other categoricals are strings.
- `TotalCharges ≈ tenure × MonthlyCharges` — nearly redundant; keep in mind when ranking feature importance.

## Repo state (Edit when changed)
- GitHub remote: https://github.com/Kensima2/6308Project (private, branch `main`, pushed 2026-09-23). `__pycache__/` is gitignored; dataset CSV is committed so the repo is self-contained.
- Environment: local venv at `.venv/` (Python 3.14.7, gitignored); `requirements.txt` pins numpy 2.5.3, pandas 3.0.6, matplotlib 3.11.2, scikit-learn 1.9.1. Run scripts as `.venv/Scripts/python.exe <script>` (`.venv/bin/python` on Linux/macOS). The venv also ships ipykernel for `analysis.ipynb`.
- `jev_baseline.py` — zero-shot Jev (System One decision LLM) churn baseline; artifacts in `jev_baseline_artifacts/` (`predictions.csv`, `metrics.json`, `sample.json`, `failures.json`). Flags: `--smoke` (8 rows), `--retry` (re-score IDs from `failures.json`), `--n/--seed`.
- Fixed holdout for future trained models: 300 customers, seed 42 — IDs in `sample.json`; score new models on these same IDs for apples-to-apples comparison.
- Jev zero-shot baseline to beat (n=297/300, 3 IDs pending free-tier reset): accuracy@0.5 0.771 (majority 0.731), ROC-AUC 0.807, balanced accuracy 0.662. F1 peaks at threshold 0.25 (0.596, recall 0.84), accuracy at 0.55 (0.788) — its churn probabilities are underconfident, so threshold choice is where the cost matrix bites.
- Jev free tier rate-limits hard under concurrent bursts (429 `FreeUsageLimitError`; 8 workers × 300 calls trips it). Window resets on its own — rerun `--retry` later; don't loop with backoff.
- `cost_model.py` — retention cost model, no API needed; artifacts in `cost_model_artifacts/` (`per_customer.csv`, `threshold_curve.csv`, `metrics.json`, `threshold_vs_cost.png`). KM remaining-tenure (churn as event, stratified by `Contract`, truncated at 72m) is fit on the 6,743 non-holdout rows only; flags `--discount/--months/--margin/--save-rate/--fixed-cost`.
- Cost-model default params (hypothetical): 20% discount × 6 months, γ=0.5 margin, s=0.3 save rate, $10 outreach. Decision rule `intervene iff p > c_offer/(s·c_save)` with c_offer = γdh·MonthlyCharges + F, c_save = γ·MonthlyCharges·R. E[remaining months] at tenure 0: month-to-month 36.6 / one-year 67.0 / two-year 72.4 (72m truncation floor).
- Cost-model results on the Jev holdout (n=297): cost-optimal single threshold 0.18 (plateau 0.14–0.19; theoretical from population means 0.194). Expected cost: t=0.18 $70.0k < per-customer rule $71.8k < intervene-all $74.5k < t=0.5 $79.6k < do-nothing $89.8k. Sensitivity (s 0.15–0.45 × d 0.1–0.3): optimal threshold always in 0.14–0.31, always beats 0.5. Naive matrix threshold (ignoring save rate) collapses to intervene-all — the save rate is what makes deep targeting unprofitable.
- Jev reliability on holdout: over-predicts at low p (band [0,0.2): pred 0.118 vs obs 0.066), slightly under at [0.2,0.4) (0.301 vs 0.341), over at [0.4,0.6) (0.480 vs 0.333) — probabilities are squashed toward the middle, not uniformly underconfident. This is why the in-sample-tuned single threshold edges out the theoretically-correct per-customer rule: calibration first, then per-customer decisioning.

