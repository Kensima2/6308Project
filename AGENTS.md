# Project 9 — Telecom Churn Prediction and Cost-Sensitive Intervention

## Objective
Predict churn probability from account, demographic, and service-subscription
features using the IBM Telco Customer Churn dataset
(https://www.kaggle.com/datasets/blastchar/telco-customer-churn). Accuracy
alone is not the goal. Required emphasis:

- Handle the mild class imbalance explicitly (class weighting or resampling).
- Calibrate predicted probabilities before using them downstream.
- Interpret feature importance: how service subscriptions drive churn.
- Pick the final classification threshold from a hypothetical business cost
  matrix (cost of an unnecessary retention offer vs cost of losing a churned
  customer), not a default 0.5.

The deliverable is one pipeline, one paper and one deck. The old Track A/B/C
branches were removed in the Phase 6 cleanup; the tags `legacy/three-track`
(pre-unification) and `legacy/pre-phase6` (before the cleanup) preserve them
in git history.

## Dataset
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` — 7,043 rows × 21 columns; target
  `Churn` (Yes 1,869 / No 5,174, 26.5%).
- `customerID` is an identifier and is never a feature.
- `TotalCharges` loads as text with 11 blanks, all rows where `tenure = 0`.
  The shipped rule imputes the mean of the 6,733 billed training rows,
  **2,283.0888**; the fixed holdout is excluded from the reference. Zero and
  monthly-charges imputations are kept as sensitivity options.
- 18 customer groups (42 rows) share byte-identical feature vectors but
  disagree on `Churn`; 38 are in the training pool and 4 in the holdout. The
  38 are dropped from training only; the 4 stay in evaluation.
- No leakage channel: row order vs churn 0.010; `customerID` prefix −0.017.

## Evaluation protocols — always name one
- **300** — fixed holdout, seed 42, IDs in `jev_baseline_artifacts/sample.json`.
- **297** — the IDs the Jev baseline actually scored.
- **296** — the 297 minus `2520-SGTTA` (blank `TotalCharges`).
- **OOF** — 5-fold, n = 6,705, cross-fitted calibration; primary evidence for
  model, calibration and threshold selection.

The holdout is scored exactly once, after the threshold is frozen. No number
in the paper is selected on it.

## Unified pipeline
- `telco_data.py` — cleaning, fixed holdout, conflict helper, `add_features()`;
  single source of truth.
- `experiments_bakeoff.py` — three-family comparison on identical OOF folds
  (HGB native categoricals, RF one-hot, elastic-net LR on 64 encoded
  engineered features), plus the LR three-arm imbalance ablation.
- `experiments_calibration.py` — raw / Platt / isotonic, cross-fitted a second
  time so the calibrator never sees the row it scores.
- `experiments_holdout.py` — final LR fit, Platt calibration, OOF threshold,
  one-shot holdout evaluation, Jev comparison, 15-scenario sweep, coefficients
  and holdout permutation importance. Artifacts → `artifacts/`.
- `run_all.py` — the whole chain (bake-off → ablation → calibration → holdout
  → figures → PDF → PPTX).

Model: elastic-net `LogisticRegression(C=0.1, l1_ratio=0.5, solver="saga",
class_weight="balanced")` on 40 engineered columns → 64 encoded features.
Calibration: Platt/sigmoid on the OOF scores (`a = 1.0023`, `b = −1.0182`).
Deck: `make_presentation.py` → `report/presentation.pptx` (19 slides = 15
content + 4 navy section dividers) and `report/presentation_10min.pptx`
(15 slides = 11 content + 4 dividers for a 10-minute slot: no agenda, fit
folded into the model-choice slide, imbalance paired with calibration, sweep
and save rate on one slide). Every number read from `artifacts/`. Scripts:
`report/speech_15min.md`, `report/speech_10min.md` (1,179 words, clocked to
9:26 at 125 wpm).
Paper: `report/report.html` → `report/final_report.pdf` (15 pp., 6 figures,
11 tables, 5 numbered equations).

## Key results
- **Bake-off (OOF 6,705):** HGB 0.8375 ROC-AUC, RF 0.8276, EN-LR **0.8480**;
  EN-LR balanced accuracy 0.7686, accuracy at its optimum 0.8100.
- **Imbalance ablation:** AUC is flat — untreated 0.8485, balanced 0.8480,
  SMOTE 0.8482. Balanced lifts balanced@0.5 0.7194 → 0.7686 but pushes ECE
  0.0100 → 0.1480; SMOTE sits between (0.7479 / 0.0453).
- **Calibration (cross-fitted OOF):** balanced raw log-loss 0.4859, Brier
  0.1623, ECE 0.1480; Platt 0.4126 / 0.1337 / 0.0128. Isotonic rejected
  (AUC 0.8443, log-loss 0.4233).
- **Holdout (300):** ROC-AUC 0.8777, Brier 0.1268; at threshold 0.167,
  152 offers, **+$8,760**, recall 0.925, precision 0.487. Default 0.5:
  49 offers, +$5,550; blanket +$5,400; no offer $0.
- **vs Jev (297):** ROC-AUC 0.8762 vs 0.8071; paired-bootstrap ΔAUC +0.0682
  [0.0303, 0.1055], 99.95% positive; accuracy@0.5 0.8283 vs 0.7710; balanced
  0.7207 vs 0.6618.

## Cost layer (shipped convention)
Every payoff is measured **against making no offer**:
`gain = [[0, −F], [0, sV − F]]`, so the optimal threshold is
`t* = F / (sV)`, not `F / (V(1+s))`. With `F = $30`, `V = $600`,
`s = p_save = 0.30`, `t* = 0.1667` (Elkan's closed form for this matrix).
OOF expected-profit optimum 0.167; realised argmax 0.176 (grid noise);
holdout scored once at 0.167. The 15-scenario sweep spans thresholds
0.0333–0.8333; profit at Elkan ranges −$10 to +$21,630 on the holdout
(near zero at $50/$200/0.30, where only 5 rows clear t* = 0.833).
The no-offer baseline is $0; the lost CLV is the counterfactual, not a row in
the gain table.

`p_save = 0.30` is the **conditional** save rate among at-risk customers who
actually receive an offer, not the ITT campaign effect. Peer-reviewed anchor:
Godinho de Matos, Ferreira & Belo (2018, *Marketing Science* 37(5),
DOI 10.1287/mksc.2018.1099) — likely churners 17.2% → 15.3% (−1.9 pp, ~11%
relative); 34% of listed customers received an offer; the implied conditional
rate is ~0.11 (ITT lower bound) to ~0.32 (effect concentrated in the offered
subset). Industry anchors: Ultra Mobile/Exacaster (2019) 68% → 50% churn
(~0.265 conditional); Verizon 33% offer acceptance; Arbo 38.4% acceptance
(vendor-reported). Simon-Kucher 2026: 47% stated willingness to stay for a
lower price (upper bound, not causal). Holdout profit at Elkan:
0.11 → +$1,032, 0.20 → +$4,260, 0.26 → +$7,158, 0.30 → +$8,730,
0.40 → +$13,740, 0.50 → +$18,090. There is no linear break-even under this
convention: the rule withdraws instead of paying for negative-EV offers.
The full evidence is in `report/save_rate_evidence.md`; the report quotes the
0.11/0.26 pair, never the 0.30 point alone.

## Accuracy ceiling — do not re-litigate
Full-population accuracy ≥ 0.90 is **not attainable honestly** on this dataset:
- A gradient-boosted tree with native categoricals scores below the linear
  model on the same folds (0.8375 vs 0.8480 OOF AUC) → label noise, not model
  capacity.
- 18 feature-identical groups carry conflicting labels; row order vs churn
  0.010; `customerID` prefix −0.017; no leakage channel.
- Honest ≥ 0.90 needs a coverage caveat: 0.9048 on the 70% most-confident
  customers (0.9533 at 50%, 0.9889 at 30%); subgroup: two-year contracts
  0.9895 (n=95), non-month-to-month 0.9433 (n=141). Quote the coverage or
  subgroup, never a bare 0.90.
- A bare 0.90+ can only come from training on evaluation rows.

## Open items
- The save rate is not identifiable from this dataset; only a randomised offer
  experiment on this customer base can identify the conditional rate.
- The fixed holdout has 300 rows; one row is 0.33 percentage points. The OOF
  numbers are the primary evidence.
- The cost matrix is hypothetical; the 15-row sweep is the deliverable, not a
  single optimum.
- The customer-level CLV layer from the old extended track is deliberately not
  shipped; the flat matrix is the brief's requirement.

## Repo state
- `main` is the only branch (Phase 6 merged `unified/single-track` on
  2026-11-04). Tags `legacy/three-track` and `legacy/pre-phase6` preserve the
  old states.
- Committed artifacts: `artifacts/`, `bakeoff_artifacts/`,
  `jev_baseline_artifacts/`; report and deck binaries.
- Gitignored: `reference/`, `.venv/`, `__pycache__/`, `.zcode/`, `data/`.
  `data/` holds only the inspection snapshot that `python telco_data.py`
  writes; no pipeline stage reads it, because every stage calls `clean()` in
  memory. Committing it would create a copy that can drift from the shipped
  cleaning rules without any error.
- `report/slides.html` is the 15-slide HTML deck, synced to the 0.167 layer;
  `report/presentation.pptx` is the 19-slide, 15-minute deck and
  `report/presentation_10min.pptx` the 15-slide, 10-minute deck. Both read
  every number from `artifacts/`; `run_all.py` rebuilds both (`--all`).
