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
- `cost_model.py` — retention cost model, no API needed; artifacts in `cost_model_artifacts/` (`per_customer.csv`, `threshold_curve.csv`, `metrics.json`, `threshold_vs_cost.png`). KM remaining-tenure (churn as event, stratified by `Contract`, truncated at 72m) is fit on the 6,743 non-holdout rows only; flags `--discount/--months/--margin/--save-rate/--save-kappa/--fixed-cost`. `per_customer.csv` columns now include `save_rate`, `break_even_p_one_sided`, `intervene`, `intervene_if_flat_save_belief`.
- Save rate is per-customer, not a constant (uplift view): `s_i = s_max·(1−p_i)^κ`, default κ=2, s_max anchored so mean s|holdout churners = `--save-rate` (0.30; the anchor peeks at holdout labels, and the cap s_max≤1 binds from κ=3, where the achievable mean drops to 0.227). `--save-kappa 0` restores the constant model. Default-κ curve: s(0.2)=0.574, s(0.5)=0.224, s(0.8)=0.036. The curve is ASSUMED — the Telco data has no offer/treatment arm, so saveability cannot be learned from it; the per-customer s interface is where a real uplift model (randomised offer data) plugs in.
- Decision rule is the exact expected-loss inequality `(1−p)·c_offer + p·[s·c_offer + (1−s)·(c_save+F)] < p·c_save`. The old closed form `p > c_offer/(s·c_save)` was the one-sided approximation; it survives only as the `break_even_p_one_sided` diagnostic. With κ>0 the rule is a BAND of p, not a threshold: theoretical band [0.075, 0.834] at defaults (population means, no holdout peeking; κ=0 degenerates to one-sided 0.175).
- Cost-model results, κ=2 world on the Jev holdout (n=297), model expectation: risk-aware per-customer $71.2k (= the model optimum by construction) < flat-save belief $72.1k < best single t=0.14 $72.2k < intervene-all $74.1k < t=0.5 $82.8k < do-nothing $85.7k. On realised outcomes the in-sample-tuned single threshold ($72.4k) still edges the per-customer rule ($73.3k) — tuning noise, not a real advantage. The s-curve shifts the frontier down-risk: +34 offers at mean p=0.15 (5 actual churners, +2.6 expected saves) vs flat, drops 0; on this holdout the high-p exclusion runs through short remaining CLV (both rules stop offering at p≈0.79), not the lost-cause channel. Sensitivity (target s̄ 0.15–0.45 × d 0.1–0.3 at κ=2): best single threshold 0.14–0.19, always beats 0.5 by $9k+; per-customer beats flat in 5/9 cells on realised cost, sub-0.5% flips in the rest — partly structural: the risk-aware rule leans into Jev's low-p over-prediction (band [0,0.2): pred 0.118 vs obs 0.066), so miscalibration now propagates through BOTH p and s(p).
- κ sweep (belief about the response curve): theory-band top collapses 1.0 → 0.97 → 0.83 → 0.64 as κ goes 0→3; achievable optimum (best single, realised) moves $70.0k → $71.2k → $72.4k → $79.0k. The curve belief moves outcomes more than any policy choice within a world — measuring s (an A/B test on the retention offer) is the highest-value missing data point.
- Jev reliability on holdout: over-predicts at low p (band [0,0.2): pred 0.118 vs obs 0.066), slightly under at [0.2,0.4) (0.301 vs 0.341), over at [0.4,0.6) (0.480 vs 0.333) — probabilities are squashed toward the middle, not uniformly underconfident. Calibration first, then per-customer decisioning — and now doubly so: since s(p) consumes p, the same miscalibration propagates into the save-rate curve and the band edges.

