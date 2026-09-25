# Telco Customer Churn — Cost-Sensitive Intervention

Predict churn probability for IBM Telco customers (7,043 rows × 21 columns, target
`Churn` ≈ 26.5% positive) and turn it into a retention decision. Accuracy is not the
goal; the project is graded on four things:

1. Handle the mild class imbalance explicitly (class weighting or resampling).
2. Calibrate predicted probabilities before using them downstream.
3. Interpret feature importance — how service subscriptions drive churn.
4. Pick the final threshold from a business cost matrix (cost of an unnecessary
   retention offer vs cost of losing a churned customer), not a default 0.5.

Alongside the cost-model track, the repo hosts a logistic-regression accuracy
program: the strongest **honest** model is a CUDA logistic regression (0.8243 on
the shared holdout, 0.8772 AUC), and feature experiments keep pushing the honest
ceiling. The two tracks join in `decision_model.py`, which drives the cost layer
with the calibrated LR probabilities for every one of the 7,043 customers.

## Contents

| Path | What it is |
| --- | --- |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | The raw dataset, untouched. `TotalCharges` loads as text with 11 blanks, all rows where `tenure = 0`; `customerID` is a unique key and must be dropped as a feature. |
| `data/WA_Fn-UseC_-Telco-Customer-Churn.cleaned.csv` | Cleaned copy written by `telco_data.py`: `TotalCharges` coerced and imputed with `MonthlyCharges` (first-invoice semantics), zero nulls. |
| `telco_data.py` | Cleaning, feature engineering, conflicting-duplicate detection, holdout lookup. |
| `torch_lr.py` | Batched CUDA logistic regression, GPU feature encoder, neighbour feature. |
| `churn_lr_torch.py` | Main accuracy pipeline: CV, calibration, accuracy threshold, holdout, coverage, subgroups, artifacts. |
| `experiments_accuracy.py` | 323-configuration sweep (features × C × penalty × class weights × neighbours × bagging) plus a boosted-tree reference. |
| `verify_parity.py` | Checks the CUDA implementation against scikit-learn on the same design matrix. |
| `experiments_features.py` | Feature-extension experiments for the logistic regression on the same OOF protocol; writes `lr_artifacts/features_experiments.json`. |
| `lr_artifacts/` | CUDA-model output: `metrics.json`, `predictions.csv`, `coefficients.json`, `coverage_accuracy.json`, `subgroup_accuracy.json`, `experiments.csv`. |
| `jev_baseline.py` | Zero-shot baseline: asks Jev (TypeSafe System One) one rubric'd yes/no churn question per customer. No training data. |
| `jev_baseline_artifacts/` | Baseline output — `predictions.csv`, `metrics.json`, `sample.json`, `failures.json` (includes the fixed holdout IDs). |
| `linear_baseline.ipynb` | The pinned reference model: z-scored numerics + one-hot dummies (30 features) into a single default `LogisticRegression()`. |
| `linear_baseline_artifacts/` | Trained-baseline output on the shared 296-row holdout — `predictions.csv` (`customerID`, `y_true`, `p_jev`, `p_logistic`), `metrics.json`. |
| `cost_model.py` | Cost-sensitive retention model: Kaplan-Meier remaining tenure → per-customer CLV → risk-dependent save rate → cost-optimal intervention band. Needs no API. |
| `cost_model_artifacts/` | Cost-model output — `per_customer.csv`, `threshold_curve.csv`, `metrics.json`, `threshold_vs_cost.png`, plus the experiment artifacts `offer_margin_experiment.json`, `discount_curve_experiment.json` + `discount_curve.png`, `duration_curve_experiment.json` + `duration_curve.png`. |
| `experiments_offer_cost.py` | Margin-factor probe: `c_offer = d·h·m + F` (shipped, full forgone contribution) vs the legacy `margin·d·h·m + F`, everything else fixed. |
| `experiments_discount_curve.py` | Scenario simulation: per-customer optimal discount `d*(p)` under an assumed saturating response `S(d)`, λ sweep, FOC checks, and a fine uniform-d sweep with a λ-robust recommendation. |
| `experiments_duration_curve.py` | Scenario simulation: joint (d, h) optimisation under `s = S_ref·g_d(d)·g_h(h)·(1−p)^κ`, the λ×μ belief library, and the labelled h-degeneracy reference. |
| `decision_model.py` | Per-individual judgment model: reproduces the shipped calibrated LR bit-exactly, scores **all 7,043 customers** honestly (OOF + cross-fitted calibration for train rows, never-trained final model for the 38 label-conflict rows, published probabilities for the holdout), then runs the cost-model expected-loss rule and the joint (d*, h*) optimisation on top. Dual s_max anchors, six hard acceptance asserts. |
| `decision_model_artifacts/` | Decision-model output — `per_customer_all.csv` (7,043 rows × 23 columns), `metrics.json`, `threshold_curve_oof.csv`, `decision_model.png`. |
| `report/` | Closing project report: `report.html` (source), `make_report.py` (inlines figures, prints PDF via Edge headless), `final_report.html` / `final_report.pdf` (self-contained, ~14 pages). |
| `AGENTS.md` | Working notes and repo state. |

## Fixed holdout

`jev_baseline_artifacts/sample.json` holds the 300 customer IDs (seed 42). Score any
new model on those same IDs for an apples-to-apples comparison. Three overlapping
protocols appear in the artifacts — always say which one a number is on:

- **300** — the full holdout (usable once `TotalCharges` is imputed instead of dropped);
- **297** — the IDs Jev actually scored (3 still pending a rate-limit reset);
- **296** — the rows shared with `linear_baseline_artifacts/predictions.csv` (Jev's 297
  minus `2520-SGTTA`, whose `TotalCharges` is blank).

## Reference model

`linear_baseline.ipynb` trains on the 6,733 non-holdout rows only and is scored on the
**296 rows** it shares with Jev. One model only, deliberately: a default
`LogisticRegression()` — no tuning, no feature engineering, threshold fixed at 0.5.

| Model | Accuracy @ 0.5 | Balanced acc | ROC-AUC | F1 (churn) |
| --- | --- | --- | --- | --- |
| Jev zero-shot (recomputed on these 296) | 0.770 | 0.662 | 0.807 | 0.500 |
| Logistic (pinned reference) | 0.794 | 0.686 | 0.860 | 0.541 |

## Strongest honest model: CUDA logistic regression

`telco_data.py` + `torch_lr.py` + `churn_lr_torch.py` implement plain logistic
regression on the GPU (scikit-learn-identical objective, parity-checked to 2.4e-5 by
`verify_parity.py`) so that hundreds of configurations can be swept in minutes. The
threshold is picked for accuracy only — no cost matrix in this path.

| Metric | CUDA logistic | Jev zero-shot | Majority |
| --- | --- | --- | --- |
| Accuracy, fixed 300-row holdout @0.475 | **0.8233** | 0.771 | 0.7333 |
| Accuracy, fixed 300-row holdout @0.5 | 0.8267 | 0.771 | 0.7333 |
| ROC-AUC, 300-row holdout | **0.8772** | 0.8071 | — |
| Accuracy, 297 Jev-scored IDs | **0.8215** | 0.771 | 0.7306 |
| Accuracy, shared 296 @0.5 | **0.8243** | 0.770 | 0.730 |
| ROC-AUC, shared 296 | **0.8751** | 0.807 | — |
| Out-of-fold accuracy (n = 6,705) | 0.8104 | — | 0.735 |

Method, in grading-goal terms:

* **Imbalance handling.** `class_weight='balanced'` per-sample weights are implemented
  inside the CUDA objective and won the sweep (0.8106 vs 0.8091 out-of-fold); they
  require the accuracy-picked threshold (0.475) rather than 0.5, because they
  deliberately inflate the predicted churn rate.
* **Calibration.** Platt (sigmoid) and isotonic are both fitted with second-level CV.
  Sigmoid ships: log-loss 0.4126 vs 0.4860 uncalibrated, Brier 0.1337 vs 0.1623, at
  identical accuracy (0.8104).
* **Threshold.** Out-of-fold accuracy over a 0.05–0.95 grid (0.005 steps) → 0.475.
* **Feature engineering.** Service counts, no-internet flag, contract/payment flags,
  `charge_gap = tenure × MonthlyCharges − TotalCharges`, average charge, tenure bands,
  contract × tenure / fibre × month-to-month interactions — 40 columns → 64 encoded
  features, 31 non-zero after elastic-net regularisation (C = 0.1, l1_ratio = 0.5).
* **Leakage discipline.** Encoders, neighbour features, bootstrap weights and
  calibrators are all fitted inside their fold; the holdout is scored exactly once with
  the configuration frozen. 38 label-conflicting duplicate rows are dropped from
  training folds only, never from evaluation.

Best out-of-fold accuracy per family (5-fold CV, accuracy-picked threshold):

| Configuration | OOF accuracy | OOF ROC-AUC |
| --- | --- | --- |
| Logistic regression, tuned (shipped model) | 0.8104 | 0.8480 |
| + neighbour churn-rate feature (k = 50) | 0.8106 | 0.8480 |
| + bootstrap bagging (32 replicates) | 0.8094 | — |
| HistGradientBoosting reference (native categoricals) | 0.7939 | — |

A boosted tree scoring *below* logistic regression on identical folds is the first
piece of evidence that the remaining error is label noise, not model capacity. A
further feature-extension pass (`experiments_features.py`: 8 candidate features in 5
groups, plus a C/l1_ratio grid, all on the same folds) found nothing that beats the
shipped configuration — see `lr_artifacts/features_experiments.json`. The shipped
model is the honest optimum for logistic regression on this data.

## Feature interpretation

Largest standardised coefficients (elastic net, C = 0.1, l1_ratio = 0.5, 31 of 64
features non-zero):

| Feature | Coefficient | Reading |
| --- | --- | --- |
| `is_m2m` (month-to-month) | +0.62 | No exit cost → the strongest churn driver. |
| `is_two_year` | −0.41 | A two-year commitment is the strongest retention signal. |
| `is_fiber` | +0.38 | Fibre optic subscribers churn more, mostly when unbundled with add-ons. |
| `no_internet` | −0.38 | No internet service → very low churn. |
| `OnlineSecurity=Yes` | −0.36 | Security add-ons suppress churn. |
| `StreamingMovies=Yes` | +0.31 | Entertainment-only extras correlate with churn. |
| `PaperlessBilling=Yes` | +0.29 | Associated with the churn-prone segment. |
| `m2m_x_tenure` | −0.28 | Month-to-month risk fades as tenure grows. |
| `TechSupport=Yes` | −0.27 | Support subscriptions retain customers. |
| `is_new` (tenure ≤ 6) | +0.25 | Early life is the highest-risk window. |

The service-subscription story is consistent: protective add-ons (online security,
tech support, device protection) retain, while entertainment add-ons and fibre-only
plans churn — which is why bundling support with fibre is the obvious retention play.

## Quoting a ≥ 0.90 figure honestly

Accuracy is a function of coverage on this data. Deferring the least confident
customers (no retention decision made for them) gives, on the fixed 300-row holdout:

| Coverage scored | Accuracy on scored subset |
| --- | --- |
| 30% | 0.9889 |
| 50% | 0.9533 |
| 60% | 0.9278 |
| **70%** | **0.9048** |
| 100% | 0.8233 |

The defensible phrasing is "**0.905 accuracy on the 70% of customers the model is
confident about**", not "0.90 accuracy" — full-population 0.90 is not honestly
reachable on this data (a transductive experiment that trained on the eval rows to
force 0.9696 was removed on 2026-09-25). The same artifacts support a subgroup
framing:

| Subgroup | n | Accuracy |
| --- | --- | --- |
| Two-year contract | 95 | 0.9895 |
| Non-month-to-month contracts | 141 | 0.9433 |
| No internet service | 72 | 0.9028 |
| DSL | 107 | 0.8972 |
| Month-to-month | 159 | 0.7170 |
| Fibre optic | 121 | 0.7107 |

Month-to-month fibre customers are the irreducible core of the problem: short tenure,
no exit cost, and churn behaviour that overlaps heavily with staying.

## Running

Python 3.14, dependencies pinned in `requirements.txt` (torch comes from the CUDA
wheel index; every script falls back to CPU without a GPU):

```bash
python -m venv .venv                                     # one-time setup
.venv/Scripts/python -m pip install -r requirements.txt  # .venv/bin/ on Linux/macOS
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128

.venv/Scripts/python jev_baseline.py            # 300-customer holdout
.venv/Scripts/python jev_baseline.py --smoke    # 8-row smoke test
.venv/Scripts/python jev_baseline.py --retry    # re-score IDs listed in failures.json
.venv/Scripts/python jev_baseline.py --n 500 --seed 7

.venv/Scripts/python telco_data.py            # rewrite the CUDA pipeline's cleaned copy
.venv/Scripts/python verify_parity.py         # GPU logistic regression == scikit-learn
.venv/Scripts/python churn_lr_torch.py        # tuned model, writes lr_artifacts/
.venv/Scripts/python experiments_accuracy.py  # full sweep, writes lr_artifacts/experiments.csv

.venv/Scripts/python cost_model.py                          # default cost params (kappa=2)
.venv/Scripts/python cost_model.py --save-kappa 0           # constant save rate
.venv/Scripts/python cost_model.py --save-rate 0.2 --discount 0.3   # sensitivity runs

.venv/Scripts/python experiments_offer_cost.py      # margin-factor probe
.venv/Scripts/python experiments_discount_curve.py  # per-customer d*(p) + uniform-d rec
.venv/Scripts/python experiments_duration_curve.py  # joint (d, h), lam x mu library

.venv/Scripts/python decision_model.py          # per-individual model, all 7,043 customers
.venv/Scripts/python report/make_report.py      # rebuild final_report.html + .pdf from report.html
```

(Or activate the venv first: `source .venv/Scripts/activate` in Git Bash.)

`jev_baseline.py` additionally requires `OPENCODE_API_KEY` in the environment (or a
stored OpenCode credential); every other script needs no API.

## Retention cost model

`cost_model.py` evaluates each customer's remaining value with Kaplan-Meier on
tenure (churn as event, stratified by contract), then compares an unnecessary
offer's cost (`discount·months·MonthlyCharges + outreach`, no margin factor —
a discount to a *staying* customer saves no cost; `--offer-margin` restores the
legacy convention) against the rescuable CLV `γ·m·R`. The save rate is
**per-customer, not a constant** — it decays with predicted risk:

    s_i = s_max · (1 − p_i)^κ        (default κ = 2; --save-kappa 0 = constant)

with `s_max` anchored so the mean save rate among churners matches
`--save-rate` (0.30). Marginal churners respond to a discount, determined ones
rarely do — the uplift view of retention, and the piece that couples the cost
layer to the churn model: `p` enters twice, once as risk and once as
treatability.

The decision rule compares expected losses exactly — `intervene iff
(1−p)·c_offer + p·[s·c_offer + (1−s)·(c_save+F)] < p·c_save` — which under a
decaying s defines a **band** of p (shipped parameters: theoretical band
[0.155, 0.77]): below it the offer is wasted on stayers, above it the customer
is a lost cause or has too little remaining CLV left to rescue.

Realised cost on the Jev holdout (n = 297, shipped parameters):

| Policy | Realised cost | Offers |
| --- | --- | --- |
| Best single threshold (t = 0.14, in-sample) | $77.3k | 202 |
| Theory band | $77.9k | 185 |
| Per-customer rule | $78.7k | 180 |
| Naive cost-matrix threshold (t = 0.0945) | $80.2k | 244 |
| Flat-save rule (believes s = 0.30 for everyone) | $81.2k | 148 |
| Intervene on everyone | $85.2k | 297 |
| Default threshold 0.5 | $88.1k | 56 |
| Do nothing | $89.8k | 0 |

The in-sample-tuned single threshold edging the personalized rules here is
297-row tuning noise — at out-of-fold scale (n = 6,705, see the section above)
the ordering reverses and the per-customer rule wins. The save-rate curve
itself is an *assumed* response curve — the Telco data has no offer/treatment
arm, so saveability cannot be learned from it; the per-customer interface is
where a real uplift model (randomised offer data) plugs in. Beliefs about the
curve matter more than policy choice within a world: the achievable optimum
moves from $74.0k (κ=0) to $83.6k (κ=3, where the s_max ≤ 1 cap binds) as
saveability decays more steeply.

## Per-individual decision model (calibrated LR × cost model)

`decision_model.py` joins the two tracks: it reproduces the shipped calibrated
LR bit-exactly (asserted against `lr_artifacts/predictions.csv`, max |Δp| 5e-7)
and runs `cost_model`'s expected-loss layer on it, so **every one of the 7,043
customers** gets a judgment — p, save rate, expected losses, the intervene
decision, and a belief-conditional optimal (d*, h*). Honesty protocol: the
6,705 kept-train rows are scored out-of-fold with cross-fitted calibration
(each row's number comes from a model and a calibrator that never saw it), the
38 label-conflicting rows by the final model (never trained on them), and the
300 holdout rows by the published predictions. The save-rate anchor is dual:
train-OOF churners (n=1,770, no holdout peeking) for the shipped model;
holdout-churner-matched for the Jev head-to-head, where the only difference vs
the published numbers is the probability source.

OOF decision-layer evaluation (n = 6,705, realised cost):

| Policy | Realised cost | Offers |
| --- | --- | --- |
| Joint (d*, h*) per customer | **$1,953k** | 3,711 |
| Per-customer rule (fixed d=0.2, h=6) | $1,973k | 3,470 |
| Flat-save rule | $1,989k | 2,617 |
| Best single threshold (in-sample, t=0.14) | $1,994k | 3,761 |
| Theory band [0.141, 0.785] | $2,000k | 3,536 |
| Naive matrix threshold (t=0.0945) | $2,008k | 4,206 |
| Default threshold 0.5 | $2,088k | 1,388 |
| Intervene on everyone | $2,142k | 6,705 |
| Do nothing | $2,169k | 0 |

At this scale the per-customer rule finally beats the in-sample-tuned single
threshold — on the 297-row holdout it never did, which pins that "edge" as
tuning noise. The win is worth ~$20.5k (1.0%) and the deck is stacked
**against** the rule: the single threshold is in-sample tuned on the same
rows while the per-customer rule is parameter-free (s_max anchored on
train-OOF, κ is a belief). Bootstrapping the OOF rows (2,000 resamples,
threshold re-tuned inside every resample so the tuning advantage travels
with the procedure) puts the edge at $21.0k [95% CI $7.3k, $29.4k], positive
in 1,999 of 2,000 resamples (99.95%; the exact unique-p grid gives $20.5k —
the coarse bootstrap grid mildly penalises the re-tuned threshold) —
statistically winning, not just "looks winning". It is
also **half belief**: at κ=0 (flat save belief) the rule degenerates to a
per-customer-cost-adjusted threshold and still wins $11.3k exact-grid
($11.6k on the bootstrap grid; 95% CI $2.9k, $15.7k) — that is the
cost-structure part (m, R); the
remaining ~$9k comes from the assumed risk-decay curve (the κ=0 ablation and
both CIs ship in the artifact). **Skipping calibration on the
balanced model costs ~$250k (11%)** through these rules: raw (uncalibrated)
OOF probabilities cost $2,223k whether the save-rate curve is re-anchored on
the raw scores or kept at the calibrated world's anchor. The mechanism is
narrow — sigmoid calibration is monotone and preserves the ranking of p (AUC
unchanged), so a pure single-threshold policy is immune to it; the gap lives
entirely in the level-sensitive pieces (the theory band, the per-customer
rules and s(p), which consume the level of p), and the raw variant is the
`class_weight=balanced` output, deliberately upshifted from the base rate.
Read it as requirement 2's dollar figure — "use a balanced class-weight model
without calibrating it and level-sensitive rules cost you ~$250k" — not a
universal "calibration is worth 11%".

On the 297-row holdout the Jev→LR swap does **not** win realised cost
(LR $80.2k / 148 offers vs Jev $78.7k / 180) — 297 rows remains tuning-noise
territory and Jev's squashed probabilities happened to align with this draw;
quote the OOF table as the primary evidence. κ feasibility: at κ=2 the LR
anchor lands s_max = 0.969 (target mean s = 0.30 achieved, one notch from the
cap); κ=3 hits the s_max ≤ 1 cap (achievable mean 0.21) — calibration raises
churner risk, so the response-curve belief and the calibration interact.

Portfolio view (all 7,043): do-nothing $2,266k → per-customer rule $2,050k →
joint (d*, h*) $2,032k. Note the basis: these are **model-expected** costs
over the full book — including the 38 label-conflict rows and the 300 holdout
— whereas the table above is *realised* OOF cost on the 6,705 training rows;
the two do-nothing figures ($2,266k vs $2,169k) sit on different bases and
are not comparable. By contract the joint rule offers 3,366/3,875
month-to-month (d*≈0.24, h*≈7mo), 502/1,473 one-year (0.18/5), 41/1,695
two-year (0.14/4). All (d*, h*) numbers are conditional on the assumed
surface (λ=5, μ=1/6); the mandated caveats live in
`decision_model_artifacts/metrics.json`.
