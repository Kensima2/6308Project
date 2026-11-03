# Telco Customer Churn — Cost-Sensitive Intervention

Predict churn probability for IBM Telco customers (7,043 rows × 21 columns, target
`Churn` ≈ 26.5% positive) and turn it into a retention decision. Accuracy is not the
goal; the project is graded on four things:

1. Handle the mild class imbalance explicitly (class weighting or resampling).
2. Calibrate predicted probabilities before using them downstream.
3. Interpret feature importance — how service subscriptions drive churn.
4. Pick the final threshold from a business cost matrix (cost of an unnecessary
   retention offer vs cost of losing a churned customer), not a default 0.5.

The repo contains **three complementary tracks** that answer that brief from different
angles. They share the raw data, the fixed 300-customer holdout and the Jev baseline,
but they are separate pipelines: do not mix their numbers without saying which track
and which evaluation protocol a figure comes from.

| | **Track A — tutorial-based** (course deliverable) | **Track B — extended modeling** | **Track C — traditional scikit-learn** |
| --- | --- | --- | --- |
| Entry point | `churn_model.py` | `churn_lr_torch.py` → `cost_model.py` → `decision_model.py` | `churn_traditional_models.ipynb` |
| Model | HistGradientBoosting + isotonic calibration | CUDA elastic-net logistic + sigmoid calibration | `LogisticRegression` + sigmoid calibration |
| Imbalance | `class_weight="balanced"` | balanced sample weights inside the objective | `class_weight="balanced"` (SMOTE arm tested, not kept) |
| Decision layer | one global threshold, CV-tuned on a business gain matrix | per-customer expected-loss rule / band, plus joint `(d*, h*)` | one global threshold from a $100/$500 cost matrix, frozen at 0.17 |
| Holdout ROC-AUC | 0.862 (n=297) / 0.863 (n=300) | 0.8751 (n=296) / 0.8772 (n=300) | 0.858 (n=297) / 0.860 (n=300) |
| Holdout accuracy @0.5 | 0.805 (n=297) / 0.807 (n=300) | 0.8243 (n=296) / 0.8267 (n=300) | 0.790 (n=300) |
| Decision evidence | +$7,140 vs −$23,580 @0.5 on 300 | $1,953k vs $1,994k realised OOF cost (n=6,705), 99.95% bootstrap | $10,700 @0.17 vs $23,900 @0.5 on 300 |
| Deliverables | `report/paper.pdf`, `slides.html`, `presentation.pptx` | `report/final_report.pdf`, `decision_model.png` | executed notebook, `traditional_artifacts/` |
| Runtime / deps | ~3–5 min, CPU, scikit-learn | ~30 s on GPU, needs torch (CPU fallback works, slower) | ~30 s, CPU, scikit-learn + imbalanced-learn + seaborn |

**Track A is the graded narrative**: it is the one built by combining the two
reference tutorials, and it ships the paper and the defense deck. **Track B is the
deeper modeling work**: a stronger honest classifier and a per-individual retention
economics layer, kept because it answers “what does calibration buy?” and “is a
single threshold enough?” with dollar figures and confidence intervals. **Track C is
the classical counterpoint**: a single executed notebook that answers the same four
graded requirements with plain scikit-learn and compares itself, on the identical
holdout customers, against the Jev zero-shot baseline.

## Contents

### Shared

| Path | What it is |
| --- | --- |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | The dataset. `TotalCharges` loads as text with 11 blanks, all rows where `tenure = 0`; `customerID` is a unique key and must be dropped as a feature. |
| `analysis.ipynb` | Raw-data EDA (Chinese): class balance, churn rates by feature, `TotalCharges ≈ tenure × MonthlyCharges` check. |
| `jev_baseline.py` | Zero-shot baseline: asks Jev (TypeSafe System One) one rubric'd yes/no churn question per customer. No training data. |
| `jev_baseline_artifacts/` | Baseline output — `predictions.csv`, `metrics.json`, `sample.json` (the fixed holdout IDs), `failures.json`. |
| `reference/` (gitignored) | The two tutorials Track A combines: IBM `telco-customer-churn-on-icp4d` and the scikit-learn cost-sensitive learning example. |
| `requirements.txt` | Dependencies for all three tracks: floors for the scientific stack, `torch==2.11.0` (Track B, CUDA index, 3.14 only), `python-pptx` (deck), and Track C's imbalanced-learn/seaborn/notebook toolchain. |

### Track A — tutorial-based

| Path | What it is |
| --- | --- |
| `churn_model.py` | Clean → class-weighted HGB/RF → isotonic calibration → business-threshold tuning → interpretation → fixed-holdout evaluation. Seven hard acceptance gates. |
| `churn_model_artifacts/` | `metrics.json`, `predictions.csv`, `feature_importance.csv`, and four plots (`calibration.png`, `profit_vs_threshold.png`, `perm_importance.png`, `roc_vs_jev.png`). |
| `make_report_figures.py` | Regenerates `report/figures/` (8 PNG figures + 11 mathtext equation SVGs) from the artifacts. |
| `report/paper.html` → `report/paper.pdf` | Academic paper (English, 15 pp., 8 figures, 7 tables, 11 numbered equations). |
| `report/slides.html` | 15-slide HTML defense deck, the 10-minute cut (16:9, keyboard/click navigation, prints one slide per page). Cost pages synced to the 0.167 layer on 2026-11-04. |
| `make_presentation.py` → `report/presentation.pptx` | The shipped deck: 19 slides = 15 content + 4 navy section dividers, reading every number from `artifacts/metrics.json` and `artifacts/threshold_curve_oof.csv`; equations re-rendered as transparent mathtext PNGs. |

### Track B — extended modeling

| Path | What it is |
| --- | --- |
| `data/WA_Fn-UseC_-Telco-Customer-Churn.cleaned.csv` | Cleaned copy written by `telco_data.py`: `TotalCharges` coerced and imputed with `MonthlyCharges` (first-invoice semantics), zero nulls. |
| `telco_data.py` | Cleaning, feature engineering, conflicting-duplicate detection, holdout lookup. Single source of truth for Track B data prep. |
| `torch_lr.py` | Batched CUDA logistic regression, GPU feature encoder, neighbour feature. |
| `churn_lr_torch.py` | Main accuracy pipeline: CV, calibration, accuracy threshold, holdout, coverage, subgroups, artifacts → `lr_artifacts/`. |
| `experiments_accuracy.py` | 323-configuration sweep (features × C × penalty × class weights × neighbours × bagging) plus a boosted-tree reference. |
| `verify_parity.py` | Asserts CUDA logistic regression == scikit-learn on the same design matrix (L2 max \|Δcoef\| 2.4e-5; EN objective gap 6e-8). |
| `experiments_features.py` | Feature-extension pass on the same OOF folds; nothing beat the shipped configuration. |
| `linear_baseline.ipynb` | Pinned reference model: one default `LogisticRegression()` on 30 z-scored/one-hot features. |
| `cost_model.py` | Kaplan-Meier remaining tenure → per-customer CLV → risk-dependent save rate → expected-loss intervention rule. Artifacts → `cost_model_artifacts/`. |
| `experiments_offer_cost.py` | Margin-factor probe: full forgone contribution vs legacy margin convention. |
| `experiments_discount_curve.py` | Per-customer optimal discount depth `d*(p)` under an assumed saturating response surface. |
| `experiments_duration_curve.py` | Joint `(d, h)` optimisation and the λ×μ belief library. |
| `decision_model.py` | Joins the calibrated LR with the cost model for all 7,043 customers; OOF honesty protocol, dual `s_max` anchors, six hard asserts. Artifacts → `decision_model_artifacts/`. |
| `report/report.html` → `report/final_report.pdf` | Extended report (~14 pp., 12 equations, 17 numbered tables, 4 figures), built by `report/make_report.py`. |

### Track C — traditional scikit-learn

| Path | What it is |
| --- | --- |
| `churn_traditional_models.ipynb` | The classical-track deliverable: cleaning, EDA, imbalance handling, calibration, cost-matrix threshold, feature interpretation, and the same-holdout comparison against the Jev baseline. Executed, with outputs and figures embedded. |
| `traditional_artifacts/` | Output of the notebook — `metrics.json`, `holdout_predictions.csv` (300 rows with the Jev probability alongside), and `figures/` (10 PNGs). |

## Dataset and evaluation protocol

- `WA_Fn-UseC_-Telco-Customer-Churn.csv` — 7,043 rows × 21 columns; `Churn` = 1,869 Yes /
  5,174 No (~26.5% positive).
- `customerID` is a unique identifier — dropped from features. Track B additionally
  fails loudly if it reappears.
- `TotalCharges` loads as text with 11 blanks, all `tenure = 0`. The tracks impute
  them differently **on purpose**: Tracks A and C use **0** (consistent with both
  `tenure = 0` and `TotalCharges ≈ tenure × MonthlyCharges`, and robust in re-runs with
  mean/drop), Track B uses **`MonthlyCharges`** (the first invoice is one month of
  charges). The 11 rows are immaterial to the headline metrics, but the cleaned
  frames are not row-identical. One of the 11 (`2520-SGTTA`) is inside the fixed
  holdout, so Track C fills rather than drops — dropping would shrink the Jev
  comparison from 300 to 299.
- `TotalCharges ≈ tenure × MonthlyCharges` — nearly redundant. Track B exposes only the
  gap (`charge_gap`), where the new information is.
- 18 customer groups (42 rows) share byte-identical feature vectors but disagree on
  `Churn` — direct label-noise evidence. Track B drops them from **training folds
  only**, never from evaluation.
- Row order vs churn correlates 0.010 and the `customerID` numeric prefix −0.017 — no
  leakage channel exists.

`jev_baseline_artifacts/sample.json` holds the fixed **300** customer IDs (seed 42).
Score any new model on those same IDs. Four protocols appear in the artifacts —
always say which one a number is on:

| Protocol | n | What it is |
| --- | --- | --- |
| **300** | 300 | The full fixed holdout. |
| **297** | 297 | The IDs Jev actually scored (3 pending a rate-limit reset). |
| **296** | 296 | Jev's 297 minus `2520-SGTTA` (blank `TotalCharges` in the linear baseline). |
| **OOF** | 6,705 | 5-fold out-of-fold over the non-holdout rows; primary evidence for Track B decision claims. |

## Track A — the tutorial-based pipeline

### What it combines

**IBM `telco-customer-churn-on-icp4d`** (the dataset's official tutorial) contributes
the data discipline: drop `customerID`, coerce `TotalCharges`, impute the 11 blanks,
train/test discipline, and a RandomForest baseline. Two deliberate deviations: the
blanks are imputed with **0**, not the column mean the notebook used (all 11 rows have
`tenure = 0` and `TotalCharges ≈ tenure × MonthlyCharges`), and `tenure` is **kept** in
the feature set — the IBM notebook's `VectorAssembler` accidentally omitted it, yet it
is the #2 feature here.

**scikit-learn “Post-tuning the decision threshold for cost-sensitive learning”**
contributes the decision layer: `HistGradientBoostingClassifier`,
`class_weight="balanced"`, `CalibratedClassifierCV`, a business gain-matrix scorer via
`make_scorer`, and `TunedThresholdClassifierCV` (5-fold CV on training data only). The
Elkan (2001) closed form is computed as a calibration cross-check, and the tutorial's
`cv="prefit"` pitfall is kept as a labelled demonstration, never used.

Model selection is by 5-fold **train-CV** ROC-AUC (HGB 0.837 vs RF 0.826); the holdout
never selects anything. Seven acceptance gates at the end of a run fail loudly
(holdout identity, no NaNs, calibration improves Brier, beats Jev on AUC and balanced
accuracy, profit@tuned > profit@0.5, profit@tuned > intervene-all).

### Results (fixed 300-row holdout)

| Metric @ 0.5 | Track A (n=297) | Jev zero-shot (n=297) |
| --- | --- | --- |
| ROC-AUC | **0.862** | 0.807 |
| Accuracy | **0.805** | 0.771 |
| Balanced accuracy | **0.681** | 0.662 |
| F1 (churn) | 0.532 | 0.500 |

The four emphases:

1. **Imbalance** — `class_weight="balanced"` in both models: holdout balanced
   accuracy 0.684 → 0.769 and churn recall 0.45 → 0.74 vs the unweighted fit.
2. **Calibration** — isotonic `CalibratedClassifierCV` (cv=5): Brier 0.138 → 0.133,
   ECE 0.089 → 0.063 on holdout. This is what makes the Elkan formula usable: it
   lands within 0.013 of the CV-tuned threshold. The cost is real: isotonic’s step
   function gives up 0.007 AUC (0.870 → 0.863).
3. **Interpretation** — permutation importance (neg log loss, holdout):
   `Contract` (0.124) > `tenure` (0.082) > `MonthlyCharges` (0.035) >
   `InternetService` (0.028) > `OnlineSecurity` (0.016) > `TechSupport` (0.013).
   Month-to-month contracts churn at 42.7% vs 2.8% for two-year; fiber-optic at 41.9%
   vs 19.0% (DSL) and 7.4% (no internet); lacking OnlineSecurity or TechSupport roughly
   triples churn. `TotalCharges` ranks low because its signal is already carried by
   tenure × charges.
4. **Threshold** — CV-tuned on the business scorer: **0.051** (Elkan: 0.038). On the
   holdout that means offering retention to 216 of 300 customers and catching 79 of 80
   churners (recall 0.99), for **+$7,140** vs **−$23,580** at 0.5, **+$5,400** for
   intervene-all and **−$48,000** for intervene-none. Accuracy at the tuned threshold
   is only 0.54 — which is the point.

Cost matrix: offer $30, churn value $600, save probability 0.3 → TP +$150, FP −$30,
FN −$600, TN $0. Robustness: 13 scenarios keep the optimal threshold in
[0.008, 0.192] (always ≪ 0.5) while profit spans −$3.9k…+$21.1k; the program only pays
if the offer retains ≳15% of targeted churners. Mean/drop imputation re-runs give
holdout AUC 0.865/0.864 and identical @0.5 metrics.

## Track B — the extended modeling track

### Accuracy model

Plain logistic regression on the GPU (scikit-learn-identical objective, parity-checked)
so hundreds of configurations can be swept in minutes. Shipped configuration: 64
encoded engineered features, elastic net `C=0.1, l1_ratio=0.5`,
`class_weight=balanced`, sigmoid calibration selected by cross-fitted OOF comparison,
accuracy threshold 0.475. No cost model in this path, on purpose.

| Protocol | Accuracy | Balanced acc | ROC-AUC | Notes |
| --- | --- | --- | --- | --- |
| OOF (n=6,705) | 0.8104 | — | 0.8480 | log-loss 0.4126, Brier 0.1337 |
| Holdout (n=300) | 0.8233 @0.475 (0.8267 @0.5) | 0.7165 | 0.8772 | majority 0.7333 |
| Jev IDs (n=297) | 0.8215 | — | 0.8756 | Jev 0.771 / 0.807 |
| Shared (n=296) | **0.8243** | 0.7144 | 0.8751 | F1 0.5938 |

The 323-config sweep and the feature-extension pass close the honest tuning space:
ceiling ≈0.81 OOF / 0.82–0.83 holdout. A gradient-boosted tree with native
categoricals scores *below* logistic regression on the same folds — the remaining
error is label noise, not model capacity.

### Retention cost model

`cost_model.py` values each customer with Kaplan-Meier remaining tenure (churn as
event, stratified by `Contract`, truncated at 72 months; fit on the 6,743
non-holdout rows only). The offer costs `c_offer = d·h·m + F` (no margin — a discount
to a stayer saves no cost; `--offer-margin` restores the legacy convention), a save is
worth `c_save = γ·m·R`, and the save rate decays with predicted risk:
`s_i = s_max·(1−p_i)^κ`, anchored so mean `s` among churners matches `--save-rate`
(0.30). The exact rule compares expected losses,
`(1−p)·c_offer + p·[s·c_offer + (1−s)·(c_save+F)] < p·c_save`, which for κ>0 defines a
**band** of p (defaults: [0.155, 0.77]), not a single threshold.

Realised cost on the Jev holdout (n=297, κ=2): best in-sample single t=0.14 $77.3k <
theory band $77.9k < per-customer rule $78.7k (180 offers) < naive matrix $80.2k <
flat-save $81.2k < intervene-all $85.2k < t=0.5 $88.1k < do-nothing $89.8k. The
single-threshold “win” on 297 rows is tuning noise; the OOF evaluation below settles
it. The save-rate curve is an **assumed response surface** — the Telco data has no
treatment arm, so saveability cannot be learned from it.

### Per-individual decision layer

`decision_model.py` joins the calibrated LR with the cost layer for all 7,043
customers. Honesty protocol: 6,705 train rows scored out-of-fold with cross-fitted
calibration (neither model nor calibrator saw the row), 38 label-conflict rows by the
final never-trained model, 300 holdout rows by the published probabilities (parity
max |Δp| 5e-7). `s_max` is dual-anchored: train-OOF (no peeking, 0.9686) for the
shipped world, holdout-matched (0.9084) for the Jev head-to-head.

Realised OOF cost (n=6,705):

| Policy | Cost | Offers |
| --- | --- | --- |
| Joint `(d*, h*)` per customer | **$1,953k** | 3,711 |
| Per-customer rule (d=0.2, h=6) | $1,973k | 3,470 |
| Flat-save rule | $1,989k | 2,617 |
| Best single threshold (in-sample) | $1,994k | 3,761 |
| Theory band [0.141, 0.785] | $2,000k | 3,536 |
| Naive matrix threshold | $2,008k | 4,206 |
| Default 0.5 | $2,088k | 1,388 |
| Intervene-all | $2,142k | 6,705 |
| Do nothing | $2,169k | 0 |

The per-customer rule beats the in-sample-tuned single threshold by ~$21.0k
(bootstrap B=2,000, threshold re-tuned per resample: 95% CI $7.3k–$29.4k, positive in
1,999/2,000). At κ=0 (flat-save belief) the rule still wins $11.3k (99.55% positive) —
about 55% of the edge is cost structure, 45% the assumed risk-decay curve. Skipping
calibration on the balanced model costs ~$250k (11.2%) **through level-sensitive rules
only**; a pure single-threshold policy is immune because calibration is monotone.

Honest negative: on the 297-row holdout, swapping Jev probabilities for LR does *not*
win realised cost ($80.2k/148 vs $78.7k/180) — 297 rows is noise territory; quote the
OOF table. The full-book, model-expected view (all 7,043) is do-nothing $2,266k →
fixed rule $2,050k → joint $2,032k, a **different basis** from the realised OOF table
and not comparable to it.

## Track C — the traditional scikit-learn pipeline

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

## Strengths and limits, briefly

**Track A** is the cleanest answer to the brief: one pipeline, one narrative, all four
grading points with diagnostics, CPU-only, reproducible in minutes, and the paper and
defense deck are already built. Its limits are a single global threshold (it ignores
per-customer economics), lower accuracy than Track B, a small AUC cost for isotonic
calibration, and no confidence interval on the profit figure.

**Track B** is stronger where the brief gets hard: better honest accuracy, calibration
tied to a dollar figure, a per-customer rule with a bootstrap CI, and explicit
sensitivity to the response-curve beliefs. Its limits are complexity and the number of
protocols (300/297/296/OOF — easy to misquote), an assumed rather than learned
save-rate surface, one anchor variant that peeks at holdout labels (documented and
used only for the hypothetical Jev head-to-head), and a torch/GPU dependency.

**Track C** is the most portable: one executed, deterministic notebook, plain
scikit-learn on CPU, every decision (family, calibration, threshold) settled on
train/validation before the holdout is scored once. Its limits match Track A's — one
global threshold, a flat per-decision cost matrix instead of customer-level CLV — and
its dollars are *expected* cost under that matrix, not realised revenue, so they are
not comparable with Track B's totals.

## Running

All three tracks need `requirements.txt` (`scikit-learn` ≥ 1.5 is required
for `TunedThresholdClassifierCV`; the repo pins 1.9.1). Tracks A and B were developed
on Python 3.14.10, Track C on 3.15.2 — the `>=` floors resolve on both. Torch (Track B
only) must come from the CUDA wheel index and is installed on 3.14 only — `torch==2.11.0`
has no cp315 wheel, and the version marker keeps `pip install -r` working on 3.15. Every
torch script falls back to CPU without a GPU.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Track A:

```bash
python churn_model.py             # full pipeline (~3-5 min, HGB + RF)
python churn_model.py --smoke     # HGB-only sanity run (~30 s)
python churn_model.py --impute mean --offer-cost 50 --churn-value 1000
python make_report_figures.py     # paper figures + equation SVGs -> report/figures/
python make_presentation.py       # rebuild report/presentation.pptx (needs python-pptx)
```

Track B:

```bash
python telco_data.py                          # rewrite the cleaned copy
python verify_parity.py                       # GPU logistic regression == scikit-learn
python churn_lr_torch.py                      # tuned model -> lr_artifacts/
python experiments_accuracy.py                # 323-config sweep (~4 min on GPU)
python experiments_features.py                # feature-extension pass
python cost_model.py                          # cost layer (default κ=2)
python experiments_offer_cost.py              # margin-factor probe
python experiments_discount_curve.py          # per-customer d*(p) + uniform-d sweep
python experiments_duration_curve.py          # joint (d, h) + λ×μ library
python decision_model.py                      # all 7,043 customers, ~30 s on GPU
python report/make_report.py                  # rebuild final_report.html + .pdf
```

Track C (headless, in place; rewrites the notebook outputs and `traditional_artifacts/`,
~30 s, deterministic):

```bash
.venv/Scripts/python.exe -c "import nbformat; from nbclient import NotebookClient; nb = nbformat.read('churn_traditional_models.ipynb', 4); NotebookClient(nb, timeout=900, resources={'metadata': {'path': '.'}}).execute(); nbformat.write(nb, 'churn_traditional_models.ipynb')"
```

Baseline:

```bash
python jev_baseline.py            # zero-shot LLM baseline (needs OPENCODE_API_KEY)
python jev_baseline.py --smoke    # 8-row smoke test
python jev_baseline.py --retry    # re-score IDs listed in failures.json
```

The paper PDF is rebuilt with headless Edge (the same pattern prints `slides.html`
to a slide-per-page PDF):

```bash
msedge --headless=new --no-pdf-header-footer \
  --print-to-pdf=report/paper.pdf file:///C:/6308Project/report/paper.html
msedge --headless=new --no-pdf-header-footer \
  --print-to-pdf=report/slides.pdf file:///C:/6308Project/report/slides.html
```

## Repo state

- GitHub remote: https://github.com/Kensima2/6308Project (private). `main` is the only
  branch and holds all three tracks: the tutorial-based deliverable and the extended
  modeling track were merged into it on 2026-11-02, the traditional scikit-learn
  notebook on 2026-11-03, and the deck was cut to 15 slides the same day.
- The working branches (`feature/tutorial-based`, `feature/acc_090`,
  `feature/linear_regression`, `feature/traditional-churn-models`, `feature/unified`)
  were deleted on 2026-11-03 once their commits were in `main`; every commit survives
  in `main`'s history. Branch off `main` for new work and merge back to it.
- `requirements.txt` is the union of all three tracks: `>=` floors for the scientific
  stack, `torch==2.11.0` (Track B, CUDA index, guarded by `python_version < "3.15"`
  because 2.11.0 ships no cp315 wheel) and `python-pptx==1.0.2` (deck), plus
  imbalanced-learn/seaborn and the ipykernel/nbclient/nbformat notebook toolchain
  for Track C. Installing the file on 3.15 skips torch and still succeeds.
- `__pycache__/`, `.venv/`, `reference/`, `.zcode/`, `report/_shots/` and the smoke
  artifact directory are gitignored. Dataset, cleaned copy and all artifact
  directories are committed so the repo is self-contained.

## Limitations

- All three cost matrices are hypothetical; the Telco data has no offer/treatment arm.
- Track A tunes one global threshold; Track B’s per-customer rule depends on an
  assumed response surface (`s(d, h, p)`), so its `(d*, h*)` numbers are
  belief-conditional, not measured optima. Track C also uses one global threshold and
  reports expected cost rather than realised revenue.
- Full-population accuracy ≥0.90 is not honestly reachable on this dataset. The
  defensible framings are coverage-based (“0.905 accuracy on the 70% of customers the
  model is most confident about”) or subgroup-based (two-year contracts 0.9895); a bare
  0.90 can only come from training on evaluation rows, and a transductive experiment
  that did so (0.9696 in-sample) was removed on 2026-09-25.
- 3 of the 300 holdout IDs are still pending from the Jev baseline; comparisons use
  the 297 or 296 shared IDs depending on the baseline.
