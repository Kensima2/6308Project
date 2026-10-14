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
- `.venv/` + `requirements.txt` (rebuild 2026-10-14): **Python 3.15.0** venv for the traditional (scikit-learn) track — pandas 3.0.6, numpy 2.5.4, scikit-learn 1.9.1, imbalanced-learn 0.14.2, matplotlib 3.11.2, seaborn 0.13.2. Jev is not installed on this machine, so trained classical models are the modeling path; pins are `>=` floors so pip resolves current wheels. `.venv/`/`venv/` were already gitignored.
- 2026-10-14: the 3.14 interpreter was uninstalled, which silently broke the old `.venv` (its `pyvenv.cfg` `home` pointed at the deleted `Python314`). Rebuilt on 3.15 from `requirements.txt`; all cp315 win_amd64 wheels exist for every pin. Never call bare `python`/`pip` expecting this venv — since the rebuild they resolve to the *global* 3.15 install, not `.venv`; use `.venv/Scripts/python.exe -m ...`.
- 3.15 compatibility re-verified 2026-10-14: notebook re-executed end-to-end in 28s, 18/18 cells, no error outputs, and `metrics.json`, `holdout_predictions.csv` and all 10 PNGs came out **md5-identical** to the 3.14-era run. No source changes needed.
- `jev_baseline.py` — zero-shot Jev (System One decision LLM) churn baseline; artifacts in `jev_baseline_artifacts/` (`predictions.csv`, `metrics.json`, `sample.json`, `failures.json`). Flags: `--smoke` (8 rows), `--retry` (re-score IDs from `failures.json`), `--n/--seed`.
- Fixed holdout for future trained models: 300 customers, seed 42 — IDs in `sample.json`; score new models on these same IDs for apples-to-apples comparison.
- Jev zero-shot baseline to beat (n=297/300, 3 IDs pending free-tier reset): accuracy@0.5 0.771 (majority 0.731), ROC-AUC 0.807, balanced accuracy 0.662. F1 peaks at threshold 0.25 (0.596, recall 0.84), accuracy at 0.55 (0.788) — its churn probabilities are underconfident, so threshold choice is where the cost matrix bites.
- Jev free tier rate-limits hard under concurrent bursts (429 `FreeUsageLimitError`; 8 workers × 300 calls trips it). Window resets on its own — rerun `--retry` later; don't loop with backoff.
- `churn_traditional_models.ipynb` (2026-09-23, re-executed 2026-10-14 on Python 3.15) — **the traditional track deliverable**, fully executed with outputs and 10 figures embedded. Protocol: 7043 → 300 holdout (`sample.json` IDs, reproduced by `train_test_split(train_size=300, stratify=Churn, random_state=42)`) → 6743 rest split 80/20 into 5394 train / 1349 val. Preprocessor lives inside the `Pipeline`; SMOTE only inside `imblearn.pipeline.Pipeline`. Model family, calibration and threshold all decided on train/val; holdout scored exactly once. Deterministic (two consecutive runs → byte-identical `metrics.json`).
- Traditional-track results: `LogisticRegression + class_weight="balanced"` (best family; HistGradientBoosting ~0.015 ROC-AUC worse). Balanced via sigmoid calibration `CalibratedClassifierCV(FrozenEstimator(base), cv=5)` — ECE 0.153 → 0.023, Brier 0.166 → 0.136, ROC-AUC unchanged at 0.848. Cost matrix c_FP=$100 / c_FN=$500 → K=0.1667; val argmin 0.170, `TunedThresholdClassifierCV` 0.150 → **frozen THRESHOLD = 0.17**. Holdout (300): ROC-AUC 0.8595, bal-acc@0.17 0.7875, acc@0.17 0.7233, cost $10,700 @0.17 vs $23,900 @0.5 (2.2×). Vs Jev (297 common): ROC-AUC 0.8577 vs 0.8071, bal-acc 0.7851 vs 0.6618 — both targets beaten; paired bootstrap AUC diff +0.0505 [95% CI +0.0132, +0.0877]. Note Jev keeps better raw accuracy at 0.5 (0.771 vs 0.788-equivalent).
- `traditional_artifacts/` — `metrics.json`, `holdout_predictions.csv` (300 rows, `jev_p_churn` left-joined for 297), `figures/*.png` (10). Committed alongside the Jev artifacts.
- `requirements.txt` also pins the notebook toolchain (`ipykernel>=6`, `nbclient>=0.10`, `nbformat>=5`) so the `.ipynb` can be executed headlessly. `.venv` is Python 3.15.0 (ipykernel 7.4.0, nbclient 0.11.0, nbformat 5.11.1).
- Headless re-run recipe (writes artifacts back into the repo, no interactive kernel): `NotebookClient(nb, resources={"metadata": {"path": str(repo)}})` executed via `.venv/Scripts/python.exe`; the notebook resolves all paths from `REPO`, so it must run with the repo as cwd. Full run ~30s.
