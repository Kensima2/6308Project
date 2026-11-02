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
| `churn_model.py` | Main pipeline, built by combining the two reference tutorials (below). Clean → class-weighted models → isotonic calibration → business-threshold tuning → interpretation → fixed-holdout evaluation. |
| `churn_model_artifacts/` | Pipeline output — `metrics.json`, `predictions.csv`, `feature_importance.csv`, and four plots (`calibration.png`, `profit_vs_threshold.png`, `perm_importance.png`, `roc_vs_jev.png`). |
| `make_report_figures.py` | Regenerates the paper's figure set and equation SVGs into `report/figures/` from the pipeline artifacts. |
| `report/paper.html` → `report/paper.pdf` | Academic paper (English, 15 pp., 8 figures, 7 tables, 11 numbered equations): methods, full results, limitations, references. |
| `report/slides.html` | HTML presentation (23 slides, 16:9) in academic-defense structure: outline, four section dividers (Introduction / Data & Method / Results / Discussion & Conclusion), part-labelled content slides, references, Q&A. Arrow keys / click to navigate, prints cleanly to PDF. |
| `make_presentation.py` | Builds `report/presentation.pptx` (23 slides, 16:9 PowerPoint) mirroring the same defense structure; equations re-rendered as transparent PNGs. |
| `analysis.ipynb` | Raw-data EDA (class balance, numeric/categorical churn rates, correlation check of `TotalCharges ≈ tenure × MonthlyCharges`). |
| `jev_baseline.py` | Zero-shot baseline: asks Jev (TypeSafe System One) one rubric'd yes/no churn question per customer. No training data. |
| `jev_baseline_artifacts/` | Baseline output — `predictions.csv`, `metrics.json`, `sample.json`, `failures.json`. |
| `reference/` (gitignored) | The two tutorials this pipeline combines: IBM `telco-customer-churn-on-icp4d` (the dataset's official tutorial repo) and the scikit-learn cost-sensitive learning example source. |
| `AGENTS.md` | Working notes and repo state. |

## The two tutorials, combined

**IBM `telco-customer-churn-on-icp4d`** (official tutorial for this dataset)
contributes the data discipline: drop `customerID`, coerce `TotalCharges` to
numeric, impute the 11 blanks, train/test discipline, and a RandomForest
baseline. Two deliberate deviations: the blanks are imputed with **0**, not the
column mean the notebook used — all 11 rows have `tenure = 0` and
`TotalCharges ≈ tenure × MonthlyCharges`, so 0 is the value consistent with both
facts — and `tenure` is **kept** in the feature set: the IBM notebook's
`VectorAssembler` accidentally omitted it, yet it is the #2 feature here.

**scikit-learn "Post-tuning the decision threshold for cost-sensitive learning"**
contributes the decision layer: `HistGradientBoostingClassifier`,
`class_weight="balanced"` for the imbalance, `CalibratedClassifierCV` for
probabilities, a business gain-matrix scorer via `make_scorer`, and
`TunedThresholdClassifierCV` to pick the threshold by 5-fold CV on training data
only. The Elkan (2001) closed-form threshold — valid *because* the
probabilities are calibrated — is computed as a cross-check, and the tutorial's
`cv="prefit"` pitfall (tuning the threshold on the evaluation set) is kept as a
labelled demonstration, never used.

### Hypothetical cost matrix (stated assumptions)

| Outcome | Gain |
| --- | --- |
| TN — no offer to a stayer | $0 |
| FP — offer wasted on a stayer | −$30 (offer cost) |
| FN — churner missed | −$600 (≈ a year of median charges) |
| TP — offer to a churner | +$150 (30% chance of saving a $600 customer, minus the $30 offer) |

The sweep in `metrics.json → scenario_sweep` varies offer cost ($10–50),
churn value ($200–1000) and save probability (0.1–0.5); the optimal threshold
stays far below 0.5 in every scenario, but profit ranges from −$3.9k to +$21.1k
— the decision is robust in *direction*, sensitive in *magnitude*.

## Results (full run, fixed 300-customer holdout)

Final model: **HistGradientBoosting, class-weighted, isotonic-calibrated** —
selected by 5-fold CV ROC-AUC on the training pool (HGB 0.837 vs RF 0.826);
the holdout is read once, for evaluation only (HGB 0.863 vs RF 0.836).

| Metric @ 0.5 (297 common IDs) | Trained pipeline | Jev zero-shot |
| --- | --- | --- |
| ROC-AUC | **0.862** | 0.807 |
| Accuracy | **0.805** | 0.771 |
| Balanced accuracy | **0.681** | 0.662 |
| F1 (churn) | 0.532 | 0.500 |

The four emphases:

1. **Imbalance** — `class_weight="balanced"` in both models: holdout balanced
   accuracy 0.684 → 0.769 and churn recall 0.45 → 0.74 vs the unweighted fit.
2. **Calibration** — isotonic `CalibratedClassifierCV` (cv=5): Brier
   0.138 → 0.133, ECE 0.089 → 0.063 on holdout. This is what makes the Elkan
   formula usable: it lands within 0.013 of the CV-tuned threshold.
3. **Interpretation** — permutation importance (neg log loss, holdout):
   `Contract` (0.124) > `tenure` (0.082) > `MonthlyCharges` (0.035) >
   `InternetService` (0.028) > `OnlineSecurity` (0.016) > `TechSupport` (0.013).
   Service subscriptions drive churn exactly as the EDA suggests: month-to-month
   contracts churn at 42.7% vs 2.8% for two-year; fiber-optic customers churn at
   41.9% vs 19.0% (DSL) and 7.4% (no internet); lacking OnlineSecurity or
   TechSupport roughly triples churn vs having them. `TotalCharges` ranks low —
   it is nearly `tenure × MonthlyCharges`, so its signal is already carried.
4. **Threshold** — CV-tuned on the business scorer: **0.051** (Elkan: 0.038).
   On the holdout this means offering retention to 216 of 300 customers and
   catching 79 of 80 churners (recall 0.99), for **+$7,140** profit vs
   **−$23,580** at the default 0.5, **+$5,400** for intervene-all and
   **−$48,000** for intervene-none. Accuracy at the tuned threshold is only
   0.54 — which is the point: the cost matrix, not accuracy, picks the
   operating point.

Robustness: full pipeline re-runs with mean and drop imputation land at
holdout ROC-AUC 0.865 / 0.864 (vs 0.863 with zero imputation) with identical
accuracy — the imputation rule is immaterial at 11 rows. The optimal threshold
stays in [0.008, 0.192] across all 13 cost scenarios (always ≪ 0.5), but
profit spans −$3.9k…+$21.1k, and the program only pays if the offer retains
≳15% of targeted churners.

## Fixed holdout

`jev_baseline_artifacts/sample.json` holds the 300 customer IDs (seed 42). Score any
new model on those same IDs for an apples-to-apples comparison.

## Running

```bash
python churn_model.py             # full pipeline (~3 min, HGB + RF)
python churn_model.py --smoke     # HGB-only sanity run (~30 s)
python churn_model.py --impute mean --offer-cost 50 --churn-value 1000
python jev_baseline.py            # zero-shot LLM baseline (needs OPENCODE_API_KEY)
python make_report_figures.py     # paper figures + equation SVGs -> report/figures/
python make_presentation.py       # rebuild report/presentation.pptx (needs python-pptx)
```

The paper PDF is rebuilt with headless Edge (same command prints `slides.html`
to a slide-per-page PDF):

```bash
msedge --headless=new --no-pdf-header-footer \
  --print-to-pdf=report/paper.pdf file:///C:/6308Project/report/paper.html
msedge --headless=new --no-pdf-header-footer \
  --print-to-pdf=slides.pdf file:///C:/6308Project/report/slides.html
```

Requires Python 3.14 + `requirements.txt` (`scikit-learn` ≥ 1.5 is needed for
`TunedThresholdClassifierCV`; the repo pins 1.9.1).
