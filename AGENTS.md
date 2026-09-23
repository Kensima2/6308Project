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
- `jev_baseline.py` — zero-shot Jev (System One decision LLM) churn baseline; artifacts in `jev_baseline_artifacts/` (`predictions.csv`, `metrics.json`, `sample.json`, `failures.json`). Flags: `--smoke` (8 rows), `--retry` (re-score IDs from `failures.json`), `--n/--seed`.
- `jev_fewshot.py` (2026-09-23) — in-context variant of the baseline: pastes 300 labelled raw rows into the Jev prompt and asks it to judge held-out customers by analogy, with **no hand-written rubric** ("don't give the AI the judgment premises"). Flags: `--examples`, `--per-class`, `--backend zen|commandcode`, `--dry-run`. Artifacts in `jev_fewshot_artifacts/`; `predictions.csv` prints the zero-shot `p_churn` beside `p_fewshot` for the same IDs. Examples are sampled from rows outside the holdout; test IDs are stratified from the fixed holdout.
- Jev few-shot probe (10 holdout customers, 300 examples, Command Code): ROC-AUC 0.88 but **all probabilities in 0.21–0.41, none ≥ 0.5** → accuracy@0.5 = 0.50 (it predicts "stay" for everyone). The rubric zero-shot baseline on those same 10 scores acc 0.70 / AUC 0.86. So dropping the rubric preserved ranking but made the probabilities *more* underconfident. n=10 — a probe, not a result; scale up before trusting it.
- Fixed holdout for future trained models: 300 customers, seed 42 — IDs in `sample.json`; score new models on these same IDs for apples-to-apples comparison.
- Jev zero-shot baseline to beat (n=297/300, 3 IDs pending free-tier reset): accuracy@0.5 0.771 (majority 0.731), ROC-AUC 0.807, balanced accuracy 0.662. F1 peaks at threshold 0.25 (0.596, recall 0.84), accuracy at 0.55 (0.788) — its churn probabilities are underconfident, so threshold choice is where the cost matrix bites.
- Jev free tier rate-limits hard under concurrent bursts (429 `FreeUsageLimitError`; 8 workers × 300 calls trips it). Window resets on its own — rerun `--retry` later; don't loop with backoff.
