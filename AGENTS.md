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
- GitHub remote: https://github.com/Kensima2/6308Project (private, branch `main`, pushed 2026-09-23). `__pycache__/` is gitignored; dataset CSV is committed so the repo is self-contained. Work for the tutorial-based pipeline lives on branch `feature/tutorial-based` (pushed 2026-09-28, commit f24e3ee; no PR yet).
- `reference/` (gitignored) — the two tutorials the pipeline combines: IBM `telco-customer-churn-on-icp4d` (dataset's official tutorial; its CSV is byte-identical to ours) and the sklearn `plot_cost_sensitive_learning.py` example source (uses German Credit, not Telco — the churn adaptation is ours).
- `churn_model.py` — main pipeline (branch `feature/tutorial-based`): IBM-tutorial cleaning (customerID dropped; 11 TotalCharges blanks imputed **0**, not the tutorial's mean — all have tenure=0) + sklearn-tutorial decision layer (`class_weight="balanced"`, isotonic `CalibratedClassifierCV`, business gain-matrix scorer, `TunedThresholdClassifierCV`, Elkan cross-check, `cv="prefit"` overfit demo). **Model selection is by 5-fold train-CV AUC (HGB 0.837 > RF 0.826); the holdout never selects anything.** Business comparison includes intervene-none (−$48,000) and intervene-all (+$5,400) policy baselines. Flags: `--smoke` (HGB-only), `--impute {zero,mean,drop}`, `--offer-cost/--churn-value/--p-save`. Artifacts in `churn_model_artifacts/`; 7 hard acceptance gates at end of run (all PASS on 2026-09-28, incl. profit@tuned > intervene-all).
- Tutorial-based pipeline results (fixed 300-ID holdout, 297 common with Jev): final model HGB calibrated — ROC-AUC 0.862 (Jev 0.807), accuracy@0.5 0.805 (0.771), balanced acc 0.681 (0.662). Calibration: Brier 0.138→0.133, ECE 0.089→0.063 — small but real, and isotonic costs HGB 0.007 AUC (0.870→0.863; report honestly, not free). Business matrix (offer $30 / churn $600 / p_save 0.3): CV-tuned threshold 0.051 vs Elkan 0.038 (calibration makes them agree); holdout profit +$7,140 @tuned (216 offers, recall 0.99) vs −$23,580 @0.5, +$5,400 intervene-all, −$48,000 intervene-none; prefit-on-holdout negative control 0.144 → $7,650 (overfit by construction). Importance: Contract > tenure > MonthlyCharges > InternetService > OnlineSecurity > TechSupport. Scenario sweep: threshold interval [0.008, 0.192] across 13 cost scenarios (always ≪ 0.5), profit −$3.9k…+$21.1k; program needs p_save ≳ 0.15 to pay. Imputation robustness: full runs with mean/drop give holdout AUC 0.865/0.864 (vs 0.863), identical @0.5 metrics.
- `make_report_figures.py` — regenerates `report/figures/` (8 PNG figures + 11 mathtext equation SVGs, svg.fonttype=path so PDF conversion needs no JS/fonts) from pipeline artifacts.
- `report/paper.html` + `report/paper.pdf` — English academic paper (course requires English), 15 pp. A4: abstract, 8 sections, 12 references, 8 figures, 7 tables, 11 numbered equations. PDF built via headless Edge `--headless=new --no-pdf-header-footer --print-to-pdf`; verified page-by-page. `report/_shots/` holds PDF-render screenshots (gitignored).
- `analysis.ipynb` — raw-data EDA (Chinese): class balance, churn rates by feature, TotalCharges≈tenure×MonthlyCharges check.
- `jev_baseline.py` — zero-shot Jev (System One decision LLM) churn baseline; artifacts in `jev_baseline_artifacts/` (`predictions.csv`, `metrics.json`, `sample.json`, `failures.json`). Flags: `--smoke` (8 rows), `--retry` (re-score IDs from `failures.json`), `--n/--seed`.
- Fixed holdout for future trained models: 300 customers, seed 42 — IDs in `sample.json`; score new models on these same IDs for apples-to-apples comparison. One holdout row has blank TotalCharges (tenure=0) — never drop holdout rows, impute them.
- Jev zero-shot baseline, now beaten by the trained pipeline on every metric except churn recall (0.413 vs 0.425 — one customer on 80 churners, noise) (n=297/300, 3 IDs pending free-tier reset): accuracy@0.5 0.771 (majority 0.731), ROC-AUC 0.807, balanced accuracy 0.662. F1 peaks at threshold 0.25 (0.596, recall 0.84), accuracy at 0.55 (0.788) — its churn probabilities are underconfident, so threshold choice is where the cost matrix bites.
- Jev free tier rate-limits hard under concurrent bursts (429 `FreeUsageLimitError`; 8 workers × 300 calls trips it). Window resets on its own — rerun `--retry` later; don't loop with backoff.
