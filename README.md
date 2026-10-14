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
| `churn_traditional_models.ipynb` | **Main deliverable.** The classical (scikit-learn) track: cleaning, EDA, imbalance handling, calibration, cost-matrix threshold, feature interpretation, and the same-holdout comparison against the Jev baseline. Executed, with outputs and figures embedded. |
| `traditional_artifacts/` | Output of the notebook — `metrics.json`, `holdout_predictions.csv` (300 rows with the Jev probability alongside), and `figures/` (10 PNGs). |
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

## Traditional model

`churn_traditional_models.ipynb` is the trained, cost-sensitive counterpart to the LLM baseline.
It uses the same 300-customer holdout (scored **once**, after the model, calibration and threshold
were all frozen), so every number is directly comparable.

**Protocol.** 7043 customers → 300 holdout (the `sample.json` IDs, reproduced by
`train_test_split(..., train_size=300, stratify=..., random_state=42)`) → the remaining 6743 split
80/20 into 5394 train / 1349 validation. The preprocessor lives inside the `Pipeline`, so no
scaling or encoding statistic ever crosses a fold; SMOTE, where used, sits inside an
`imblearn.pipeline.Pipeline` and therefore only resamples the training folds. Model family,
calibration method and threshold are chosen on train/validation only.

**The four graded requirements.**

1. *Imbalance handled explicitly.* Three arms — no treatment / `class_weight="balanced"` / SMOTE —
   under one 5-fold stratified CV. Balanced weighting lifts balanced accuracy `0.724 → 0.765` at
   unchanged ROC-AUC (`0.8425 → 0.8421`); SMOTE(0.5) reaches `0.747`. Resampling bought no extra
   ranking power, so the cheaper, interpretable weighting was kept. `HistGradientBoosting` was
   also tried as a challenger and came in ~0.015 ROC-AUC **worse** (`0.828`), so the linear model
   ships.
2. *Calibrated.* Weighting inflates the mean predicted probability to `0.419` against a `0.265`
   base rate (ECE `0.153`). Sigmoid calibration, fitted with
   `CalibratedClassifierCV(FrozenEstimator(base), cv=5)` on train-only folds, brings ECE to `0.023`
   and Brier `0.166 → 0.136` **without changing ROC-AUC** — the ranking is untouched, only the
   probability level is repaired. Isotonic ties it statistically and was rejected as less stable
   at this sample size.
3. *Feature importance.* Signed standardised coefficients, `permutation_importance` on raw columns,
   and a service-bundle roll-up. Contract term is the strongest product lever after tenure
   (month-to-month churn `0.427` vs two-year `0.028`); `Fiber optic` is the largest positive
   coefficient (`+0.57`) despite its higher price; security/support add-ons are protective and
   cluster (decliners churn `0.418` vs `0.146`). `TotalCharges ≈ tenure × MonthlyCharges`
   (corr `0.9996`) is handled explicitly: its coefficient flips sign, so coefficient
   interpretation is read off the `TotalCharges`-free variant while the scoring model keeps it.
4. *Threshold from a cost matrix.* With `c_FP = $100` (wasted offer) and `c_FN = $500` (lost
   customer), the Bayes cut is `K = 100/600 = 0.1667`. Validation argmin gives `0.170` and
   `TunedThresholdClassifierCV` gives `0.150` — three routes agreeing far below 0.5.
   **The frozen threshold is `0.17`.**

**The result.** On the 300-customer holdout the frozen threshold costs **$10,700** against
**$23,900** at the default 0.5 — same model, same customers, 2.2× the money. What 0.5 buys is
accuracy (`0.790` vs `0.723`); what it costs is missing 44 of the 80 churners instead of 6.

| Rule | Accuracy | Balanced acc. | Recall (churn) | Precision (churn) | Expected cost |
| --- | --- | --- | --- | --- | --- |
| threshold 0.17 (cost matrix) | 0.723 | 0.788 | 0.925 | 0.490 | **$10,700** |
| threshold 0.50 (default) | 0.790 | 0.682 | 0.450 | 0.655 | $23,900 |

**Against Jev, on the 297 customers both models scored:**

| Rule | Accuracy | Balanced acc. | ROC-AUC | Recall | Precision | Expected cost |
| --- | --- | --- | --- | --- | --- | --- |
| Trained model @ frozen 0.17 | 0.721 | **0.785** | **0.858** | 0.925 | 0.490 | **$10,700** |
| Jev zero-shot @ 0.5 | **0.771** | 0.662 | 0.807 | 0.425 | 0.607 | $25,200 |
| Jev zero-shot @ its own best cut | 0.653 | 0.735 | 0.807 | 0.913 | 0.432 | $13,100 |

ROC-AUC `0.858 > 0.807` and balanced accuracy `0.785 > 0.662` — both comparison targets met, with
a paired bootstrap ROC-AUC difference of `+0.051 [95% CI +0.013, +0.088]`, so the ranking edge is
not a 297-row accident. Two caveats are stated rather than hidden: Jev keeps the better raw
accuracy at 0.5, and Jev's "own cut" row is tuned **in sample** on these same 297 rows, which
flatters it, whereas our threshold was frozen before the holdout was scored.

**Reproducing.** Install the environment, then run the notebook top to bottom (it is deterministic
— two consecutive runs produce byte-identical `metrics.json`):

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # or: source .venv/bin/activate && pip install -r requirements.txt
```

Verified byte-for-byte on Python 3.14.7 and 3.15.0 (pandas 3.0.6, scikit-learn 1.9.1): the notebook
re-executes top to bottom in ~30 s and regenerates `traditional_artifacts/` with identical checksums.
Call `.venv/Scripts/python.exe -m pip …` when installing extras — a bare `python`/`pip` on this
machine points at the global interpreter, not the venv.

Everything is offline: the notebook reads only the local CSV and `jev_baseline_artifacts/`.
Full reasoning, figures and per-step output are in the notebook itself.

## Running the Jev baseline

```bash
python jev_baseline.py            # 300-customer holdout
python jev_baseline.py --smoke    # 8-row smoke test
python jev_baseline.py --retry    # re-score IDs listed in failures.json
python jev_baseline.py --n 500 --seed 7
```

Requires `OPENCODE_API_KEY` in the environment (or a stored OpenCode credential),
plus `pandas`, `numpy`, `scikit-learn`.
