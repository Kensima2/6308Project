# Project 9 — Telecom Customer Churn Prediction and Cost-Sensitive Intervention

## Objective
Predict churn probability from account, demographic, and service-subscription features using the IBM Telco Customer Churn dataset (https://www.kaggle.com/datasets/blastchar/telco-customer-churn). Accuracy alone is not the goal. Required emphasis:

- Handle the mild class imbalance explicitly (class weighting or resampling), don't ignore it.
- Calibrate predicted probabilities before using them downstream.
- Interpret feature importance: how service subscriptions drive churn.
- Pick the final classification threshold from a hypothetical business cost matrix (cost of an unnecessary retention offer vs cost of losing a churned customer), not a default 0.5.

## Dataset (verified locally)
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` — 7,043 rows × 21 columns, one row per customer; target = `Churn` (`Yes` 1,869 / `No` 5,174 → ~26.5% positive).
- `customerID` is a unique identifier — dropped from features (a leakage guard in `churn_lr_torch.py` fails loudly if it reappears).
- `TotalCharges` loads as text with 11 blanks, all rows where `tenure` = 0 (brand-new customers). Coerced to numeric and **imputed with `MonthlyCharges`** — the first invoice is exactly one month of charges. Policy lives in `telco_data.clean()`; the cleaned copy is committed at `data/WA_Fn-UseC_-Telco-Customer-Churn.cleaned.csv`.
- `SeniorCitizen` is already 0/1 numeric; all other categoricals are strings.
- `TotalCharges ≈ tenure × MonthlyCharges` — nearly redundant. Feature engineering exposes only the *gap* (`charge_gap`), which is where the new information is.
- 18 customer groups (42 rows) share byte-identical feature vectors but disagree on `Churn`. `telco_data.conflicting_duplicate_ids()` finds them; they are dropped from training folds only, never from evaluation.

## Repo state (Edit when changed)
- GitHub remote: https://github.com/Kensima2/6308Project (private, branch `main`).
- Environment: Python 3.14.7 in `.venv/` (gitignored). CUDA PyTorch needs its own index — `.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128`, verified with torch 2.11.0+cu128 on an RTX 4070 Ti SUPER. The sandbox blocks user-site pip installs, so the venv is mandatory here, and `$env:TMP` must point inside the repo when invoking pip.
- `jev_baseline.py` — zero-shot Jev (System One decision LLM) churn baseline; artifacts in `jev_baseline_artifacts/` (`predictions.csv`, `metrics.json`, `sample.json`, `failures.json`). Flags: `--smoke` (8 rows), `--retry` (re-score IDs from `failures.json`), `--n/--seed`.
- Fixed holdout for trained models: 300 customers, seed 42 — IDs in `sample.json`; score new models on these same IDs for apples-to-apples comparison.
- Jev zero-shot baseline to beat (n=297/300, 3 IDs pending free-tier reset): accuracy@0.5 0.771 (majority 0.731), ROC-AUC 0.807, balanced accuracy 0.662. F1 peaks at threshold 0.25 (0.596, recall 0.84), accuracy at 0.55 (0.788) — its churn probabilities are underconfident, so threshold choice is where the cost matrix bites.
- Jev free tier rate-limits hard under concurrent bursts (429 `FreeUsageLimitError`; 8 workers × 300 calls trips it). Window resets on its own — rerun `--retry` later; don't loop with backoff.
- `telco_data.py` — cleaning, `add_features()`, holdout/conflict helpers. Single source of truth for data prep; run it directly to rewrite the cleaned CSV.
- `torch_lr.py` — CUDA logistic-regression library. `BatchedLogisticRegression` fits K models (configs or bootstrap replicates) in one fused tensor program; the objective is identical to scikit-learn's, with `lbfgs` for L2 and FISTA proximal steps for L1/elastic net. `TorchFeatureEncoder` does drop-first one-hot + z-scoring on the device; `knn_churn_feature()` builds the neighbour churn rate.
- `churn_lr_torch.py` — the deliverable pipeline. Defaults are the tuned config: engineered features, elastic net `C=0.1, l1_ratio=0.5`, `class_weight=balanced`, sigmoid calibration, threshold 0.475 chosen by **out-of-fold accuracy**. No cost model in this path, on purpose. Artifacts → `lr_artifacts/`.
- `experiments_accuracy.py` — 323-configuration sweep in ~4 min on GPU; writes `lr_artifacts/experiments.csv` and `experiments_summary.json`.
- `verify_parity.py` — asserts the CUDA fit matches scikit-learn on the same design matrix (L2: max |Δcoef| 2.4e-5; elastic net: relative objective gap 6e-8). Exits non-zero on mismatch.

## Results (tuned model)
- Out-of-fold (n=6,705): accuracy 0.8104, ROC-AUC 0.8480, log-loss 0.4126, Brier 0.1337.
- Fixed 300-row holdout: accuracy 0.8233 @0.475 (0.8267 @0.5), balanced accuracy 0.7165, ROC-AUC 0.8772, precision 0.7647, recall 0.4875. Majority baseline 0.7333.
- On the 297 IDs Jev scored: accuracy 0.8215 vs 0.771; ROC-AUC 0.8756 vs 0.8071.
- Sweep winners by family: tuned LR 0.8104, +neighbour feature 0.8106, +bagging 0.8094, HistGradientBoosting reference 0.7939.

## Accuracy ceiling — do not re-litigate
Full-population accuracy ≥0.90 is **not attainable** here, and no script should claim it:
- A gradient-boosted tree with native categoricals scores *below* logistic regression on the same folds → the error is label noise, not model capacity.
- 18 feature-identical groups carry conflicting labels.
- Row order vs churn corr 0.010; `customerID` numeric prefix corr −0.017; no leakage channel exists.
- An honest ≥0.90 needs a coverage caveat: 0.9048 accuracy on the 70% of customers the model is most confident about (0.9533 at 50% coverage, 0.9889 at 30%). Subgroup framing: two-year contracts 0.9895 (n=95), non-month-to-month 0.9433 (n=141). Quote the coverage or the subgroup, never a bare 0.90.
- Anything printing 0.90+ across all rows means training on evaluation rows, leaking the label, or cherry-picking the population.

## Open items
- The graded cost-matrix threshold is intentionally absent from the accuracy pipeline; apply it as a separate decision layer over the calibrated probabilities in `lr_artifacts/predictions.csv` if the rubric needs it.
- 3 of the 300 holdout IDs are still pending from the Jev baseline (`failures.json`); comparisons use the 297 shared IDs.
