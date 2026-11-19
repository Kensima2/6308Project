# Cost-Sensitive Churn Prediction and Retention Targeting

One reproducible pipeline on the IBM Telco Customer Churn dataset (7,043
customers, 26.5% churn): a calibrated probability model, a service-subscription
interpretation, and one decision threshold derived from a business cost
matrix. There is one track, one fixed holdout and one set of artifacts.

## Deliverables

| File | What it is |
|---|---|
| `report/final_report.pdf` | 15-page paper (6 figures, 11 tables, 5 numbered equations). |
| `report/report.html` | Single source of the paper. |
| `report/presentation.pptx` | 15-minute deck: 19 slides = 15 content + 4 navy section dividers. Reads every number from `artifacts/`. |
| `report/presentation_10min.pptx` | 10-minute deck: 15 slides = 11 content + 4 dividers, no agenda; folds the fit into the model-choice slide, pairs imbalance with calibration, and puts the sweep and the save rate on one slide. |
| `report/speech_15min.md` | Spoken script for the 19-slide deck, 1,939 words, clocked to 15:00. |
| `report/speech_10min.md` | Spoken script for the 15-slide deck, 1,179 words, clocked to 9:26. |
| `report/slides.html` | 15-slide HTML deck, synced to the 0.167 cost layer. |
| `artifacts/` | Metrics, holdout predictions, threshold curve, coefficients, permutation importance, scenario sweep and the six report figures. |
| `bakeoff_artifacts/` | Model bake-off and calibration evidence (JSON + OOF arrays). |
| `jev_baseline_artifacts/` | The zero-shot LLM baseline used for the comparison. |

## Quick start

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python run_all.py
```

`run_all.py` runs the bake-off, the imbalance ablation, the calibration
comparison, the final holdout pipeline, the figures, the PDF and the PPTX in
order. The full chain takes about two minutes; the holdout pipeline alone is
about 35 seconds.

## Pipeline stages

1. **Data.** `telco_data.py` owns cleaning, the fixed holdout, the conflict
   helper and the feature builder. `TotalCharges` is imputed with the mean of
   the 6,733 billed training rows (2,283.0888); all 11 blanks have
   `tenure = 0`, and one of them falls in the holdout, so the reference averages
   6,733 of the 6,743 training rows. The 38 training-side label-conflict rows are
   dropped from training only; the four in the holdout stay in the evaluation set.
2. **Model comparison.** `experiments_bakeoff.py compare` runs HGB, a random
   forest and an elastic-net logistic regression on the same 6,705 OOF rows.
   `ablate --family lr` runs untreated / class-weighted / SMOTE.
3. **Calibration.** `experiments_calibration.py` compares raw, Platt and
   isotonic maps with a second-level 5-fold split, so the calibrator never
   sees the row it scores.
4. **Final decision.** `experiments_holdout.py` fits the shipped LR, calibrates
   it with Platt, tunes the threshold on OOF expected profit, freezes it and
   scores the 300-row holdout once.
5. **Deliverables.** `report/make_unified_figures.py` builds the six figures;
   `report/make_report.py` inlines them into a self-contained PDF;
   `make_presentation.py --all` builds both decks, 19 slides for 15 minutes and
   15 slides (11 content + 4 dividers) for 10.

## Key results

| Stage | Result |
|---|---|
| Model bake-off (OOF) | EN-LR 0.8480 ROC-AUC, 0.7686 balanced, 0.8100 accuracy at its optimum; HGB 0.8375; RF 0.8276. |
| Imbalance ablation | AUC flat: untreated 0.8485, balanced 0.8480, SMOTE 0.8482. Balanced lifts balanced@0.5 0.719 → 0.769 but pushes ECE 0.010 → 0.148. |
| Calibration | Platt: log-loss 0.486 → 0.413, Brier 0.162 → 0.134, ECE 0.148 → 0.013. Full-OOF fit `a = 1.0023`, `b = -1.0182`. |
| Holdout (300) | Threshold 0.167: 152 offers, +$8,760, recall 0.925, precision 0.487. Default 0.5: 49 offers, +$5,550. Blanket: +$5,400. No offer: $0. |
| vs Jev (297) | ROC-AUC 0.8762 vs 0.8071; paired-bootstrap ΔAUC +0.0682 [0.0303, 0.1055]. |
| Save-rate sensitivity | 0.11 → +$1,032; 0.26 → +$7,158; 0.30 → +$8,730. |

## Decision layer and the save rate

The gain matrix is measured **against making no offer**:

```
              no offer    offer
stays             0        -F
churns            0      sV - F
```

with `F = $30`, `V = $600`, `s = p_save = 0.30`. The no-offer baseline is 0,
not `-V`; the lost CLV is the counterfactual, not a line in the table. The
optimal threshold is `t* = F / (sV) = 30 / (0.30 × 600) = 0.1667`, which is
Elkan's closed form for this matrix. The OOF expected-profit curve peaks at
0.167; the realised argmax is 0.176 (grid noise); the holdout is scored once
at 0.167.

`p_save = 0.30` is the **conditional** save rate among at-risk customers who
actually receive an offer, not the ITT campaign effect. The peer-reviewed
anchor is Godinho de Matos, Ferreira & Belo (2018, *Marketing Science* 37(5)):
likely churners 17.2% → 15.3% (ITT, −1.9 pp), with 34% of listed customers
receiving an offer, which implies roughly 0.11–0.32. Industry case studies put
the conditional rate at 0.26 (Ultra Mobile 2019: churn 68% → 50%) and
acceptance at 0.33–0.38 (Verizon 2023; Arbo); a 2026 Simon-Kucher survey
reports 47% stated willingness to stay for a lower price, an upper bound, not
a causal rate. The report and deck quote the 0.11/0.26 pair as well as 0.30.
Detailed evidence: `report/save_rate_evidence.md`.

## Protocol

- **300**: fixed holdout, seed 42, IDs in `jev_baseline_artifacts/sample.json`.
- **297**: the IDs the Jev baseline actually scored.
- **296**: the 297 minus one row with a blank `TotalCharges` (linear baseline).
- **OOF**: 5-fold, n = 6,705, cross-fitted calibration; the primary evidence
  for model, calibration and threshold selection.

The fixed 300-row holdout is scored exactly once, after the threshold is
frozen. No number in the paper is selected on it.

## Artifact map

| Path | Contents |
|---|---|
| `artifacts/metrics.json` | All tables, threshold block, holdout policy, Jev block, save-rate evidence. |
| `artifacts/holdout_predictions.csv` | 300 rows: raw and calibrated probability, predictions at 0.5 / 0.167 / Elkan. |
| `artifacts/threshold_curve_oof.csv` | 500 thresholds: expected and realised OOF profit. |
| `artifacts/coefficients.csv` | 64 standardised coefficients. |
| `artifacts/permutation_importance.csv` | 19 raw columns, 20 repeats, ROC-AUC drop. |
| `artifacts/scenario_sweep.csv` | 15 cost scenarios. |
| `artifacts/figures/` | `fig1`–`fig6`, the six report figures. |
| `bakeoff_artifacts/` | `compare_all_mean`, `ablate_lr_mean`, `calibration_lr` (JSON + `.npz` + PNG). `compare_all_mean` is evidence only — written by `experiments_bakeoff.py compare` and not read by any later stage; `ablate_lr_mean` and `calibration_lr_oof` are inputs to the holdout step. |

## Repository layout

```
telco_data.py                 cleaning, holdout, conflicts, features
experiments_bakeoff.py        three-family comparison + LR ablation
experiments_calibration.py    raw / Platt / isotonic, cross-fitted
experiments_holdout.py        final model, threshold, one-shot holdout
run_all.py                    the whole chain
make_presentation.py          the PPTX decks (19 slides; --short 15)
report/make_unified_figures.py six figures from artifacts/
report/make_report.py         report/report.html -> final_report.pdf
report/report.html            paper source
report/slides.html            15-slide HTML deck
report/save_rate_evidence.md  citations and sensitivity for p_save
```

The old three-track files (Track A `churn_model.py`, Track B torch/cost/decision,
Track C notebook) were removed in the Phase 6 cleanup; the tag
`legacy/three-track` preserves the pre-unification state, and
`legacy/pre-phase6` preserves the snapshot before the cleanup.

## Limitations

- The fixed holdout has 300 rows; one row is 0.33 percentage points.
- The cost matrix is hypothetical; the 15-row sweep is the deliverable, not a
  single optimum.
- The save rate is not identifiable from this dataset (no treatment arm); it
  is assumed, cited and stress-tested.
- Eighteen feature-identical groups carry conflicting labels; a bare 0.90
  accuracy is not attainable honestly.
- The customer-level CLV layer from the extended track is deliberately not
  shipped; the flat cost matrix is the brief's requirement.

## Requirements

Python 3.14 or 3.15, `numpy`, `pandas`, `matplotlib`, `scikit-learn`,
`imbalanced-learn`, `python-pptx`. No torch, no notebook toolchain. The PDF
build uses Microsoft Edge headless; the MathJax figures load from the CDN.
