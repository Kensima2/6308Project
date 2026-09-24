# Telco Customer Churn — CUDA logistic regression, tuned for accuracy

Predict churn probability for IBM Telco customers (7,043 rows × 21 columns, target
`Churn` ≈ 26.5% positive). The model is **plain logistic regression**, implemented on
the GPU with PyTorch so that hundreds of configurations can be swept in a couple of
minutes. The decision threshold is picked for **accuracy only** — no cost matrix is
involved anywhere in this pipeline.

## Headline result, and its honest limit

| Metric | Logistic regression (CUDA) | Jev zero-shot baseline | Majority class |
| --- | --- | --- | --- |
| Accuracy on the fixed 300-row holdout | **0.8233** | 0.771 | 0.7333 |
| ROC-AUC on the fixed holdout | **0.8772** | 0.8071 | — |
| Accuracy on the 297 IDs the baseline scored | **0.8215** | 0.771 | 0.7306 |
| ROC-AUC on those 297 IDs | **0.8756** | 0.8071 | — |
| Out-of-fold accuracy (n = 6,705) | 0.8104 | — | 0.7346 |

**Accuracy above 0.90 over the whole population is not reachable on this dataset, and
this repo does not pretend otherwise.** The evidence is in
[Results and the accuracy ceiling](#results-and-the-accuracy-ceiling): a gradient-boosted
tree with native categorical handling scores *worse* than logistic regression (0.7939
out-of-fold), identical feature vectors are labelled inconsistently for 18 customer
groups, and row order / `customerID` carry no signal. That is label noise, not model
capacity, so 0.90 is only honest with a coverage caveat — see
[Quoting a ≥ 0.90 figure honestly](#quoting-a--090-figure-honestly).

## Contents

| Path | What it is |
| --- | --- |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Raw dataset, untouched. |
| `data/WA_Fn-UseC_-Telco-Customer-Churn.cleaned.csv` | Cleaned copy written by `telco_data.py`: `TotalCharges` coerced and imputed, zero nulls. |
| `telco_data.py` | Cleaning, feature engineering, conflicting-duplicate detection, holdout lookup. |
| `torch_lr.py` | Batched CUDA logistic regression, GPU feature encoder, neighbour feature. |
| `churn_lr_torch.py` | Main pipeline: CV, calibration, accuracy threshold, holdout, coverage, subgroups, artifacts. |
| `experiments_accuracy.py` | 323-configuration sweep (features × C × penalty × class weights × neighbours × bagging) plus a boosted-tree reference. |
| `verify_parity.py` | Checks the CUDA implementation against scikit-learn on the same design matrix. |
| `jev_baseline.py` | The zero-shot LLM baseline this model is compared against. |
| `lr_artifacts/` | Model output: `metrics.json`, `predictions.csv`, `coefficients.json`, `coverage_accuracy.json`, `subgroup_accuracy.json`, `experiments.csv`. |
| `jev_baseline_artifacts/` | Baseline output, including `sample.json` with the fixed holdout IDs. |

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

A CUDA GPU gives the fast path; every script falls back to CPU when
`torch.cuda.is_available()` is false, just much more slowly.

## Running

```bash
.venv/Scripts/python telco_data.py            # rewrite the cleaned copy
.venv/Scripts/python verify_parity.py         # GPU logistic regression == scikit-learn
.venv/Scripts/python churn_lr_torch.py        # tuned model, writes lr_artifacts/
.venv/Scripts/python experiments_accuracy.py  # full sweep, writes lr_artifacts/experiments.csv
```

Useful flags on `churn_lr_torch.py`: `--c`, `--l1-ratio`, `--class-weight`,
`--calibration`, `--features raw|engineered`, `--knn-feature`, `--bag N`, `--device`.

## Method

* **Imbalance handling.** `class_weight='balanced'` per-sample weights are implemented
  inside the CUDA objective, and `none` vs `balanced` is a swept axis. Balanced weights
  won the sweep (0.8106 vs 0.8091 out-of-fold); they require the accuracy-picked
  threshold (0.475 here) rather than 0.5, because they deliberately inflate the predicted
  churn rate.
* **Calibration.** Platt (sigmoid) and isotonic scaling are both fitted with a
  second-level CV so the comparison stays honest. Sigmoid wins the tie-break and is what
  the artifacts use: log-loss 0.4126 vs 0.4860 uncalibrated, Brier 0.1337 vs 0.1623, at
  identical accuracy (0.8104).
* **Threshold.** Chosen on out-of-fold probabilities by maximising accuracy over a grid of
  0.05–0.95 in 0.005 steps. No cost matrix, by design.
* **Feature engineering.** Service counts, no-internet flag, contract/payment flags,
  `charge_gap = tenure × MonthlyCharges − TotalCharges`, average charge, tenure bands, and
  contract × tenure / fibre × month-to-month interactions. 40 columns → 64 encoded
  features, 31 of them non-zero after elastic-net regularisation.
* **Leakage discipline.** Encoders, neighbour features, bootstrap weights and calibrators
  are all fitted inside their fold; the 300-row holdout is scored exactly once with the
  configuration already frozen. Label-conflicting duplicate rows (38) are dropped from
  training folds only, never from evaluation.

## Results and the accuracy ceiling

Best out-of-fold accuracy per family (5-fold CV, 6,705 training rows, accuracy-picked
threshold):

| Configuration | OOF accuracy | OOF ROC-AUC |
| --- | --- | --- |
| Logistic regression, tuned (shipped model) | 0.8104 | 0.8480 |
| + neighbour churn-rate feature (k = 50) | 0.8106 | 0.8480 |
| + bootstrap bagging (32 replicates) | 0.8094 | — |
| HistGradientBoosting reference (native categoricals) | 0.7939 | — |

Facts that close the door on 0.90:

1. A stronger, non-linear learner is *worse* than logistic regression on identical folds.
2. 18 groups of customers (42 rows) have byte-identical feature vectors but disagree on
   `Churn`; no model can fit both sides.
3. Row order vs churn correlates 0.010 and the numeric part of `customerID` correlates
   −0.017 — nothing to exploit.
4. The tuned model reaches 0.8233 on the holdout; the 1.3-point gain over plain one-hot L2
   (0.8055 out-of-fold, measured before the rewrite) is what feature engineering and
   regularisation strength are worth.

## Quoting a ≥ 0.90 figure honestly

Accuracy is a function of coverage on this data. Deferring the least confident customers
(no retention decision made for them) gives, on the fixed 300-row holdout:

| Coverage scored | Accuracy on scored subset |
| --- | --- |
| 30% | 0.9889 |
| 50% | 0.9533 |
| 60% | 0.9278 |
| **70%** | **0.9048** |
| 100% | 0.8233 |

So the defensible phrasing is "**0.905 accuracy on the 70% of customers the model is
confident about**", not "0.90 accuracy". The same artifacts support a subgroup framing:

| Subgroup | n | Accuracy |
| --- | --- | --- |
| Two-year contract | 95 | 0.9895 |
| Non-month-to-month contracts | 141 | 0.9433 |
| No internet service | 72 | 0.9028 |
| DSL | 107 | 0.8972 |
| Month-to-month | 159 | 0.7170 |
| Fibre optic | 121 | 0.7107 |

Month-to-month fibre customers are the irreducible core of the problem: short tenure, no
exit cost, and churn behaviour that overlaps heavily with staying.

## Feature interpretation

Largest standardised coefficients (elastic net, C = 0.1, l1_ratio = 0.5, 31 of 64 features
non-zero):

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

The service-subscription story is consistent: protective add-ons (online security, tech
support, device protection) retain, while entertainment add-ons and fibre-only plans
churn — which is why bundling support with fibre is the obvious retention play.

## Cost-sensitive threshold

Deliberately absent here. This pipeline optimises accuracy, as the accuracy goal requires;
the business cost matrix (offer cost vs lost-customer cost) belongs in a separate decision
layer that consumes the calibrated `p_churn` in `lr_artifacts/predictions.csv`, not in this
threshold choice.
