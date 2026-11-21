#!/usr/bin/env python3
"""Phase 4: the shipped LR x Platt model, flat cost matrix, holdout once.

Protocol
--------
* Training pool: 6,705 non-holdout rows (38 training-side label conflicts
  dropped). The 300-row holdout is never used for selection or calibration.
* Base model: elastic-net logistic regression, C=0.1, l1_ratio=0.5,
  class_weight="balanced", 64 encoded engineered features, 5-fold OOF.
* Calibration: Platt scaling fitted on the OOF scores. The threshold is
  picked on the *cross-fitted* calibrated OOF (second-level 5-fold), so the
  calibrator never sees the row it scores.
* Decision: flat gain matrix ($30 offer, $600 churn value, p_save 0.30 =
  the conditional save rate among offered at-risk customers, not the ITT
  campaign effect). Every payoff is measured against making no offer, so
  the Elkan threshold is t* = offer / (p_save * value). The 0.11
  (ITT-relative lower bound) and 0.26 (industry conditional) anchors are in
  the sweep.
* Holdout: scored exactly once, after the threshold is frozen.

    python experiments_holdout.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)

from telco_data import ID, POSITIVE, TARGET, clean, holdout_ids, load_raw
from experiments_bakeoff import (ece, load_shared, lr_columns, lr_frame,
                                 make_lr, oof)
from experiments_calibration import Platt, cross_fitted

OUT = Path("artifacts")
SEED = 42
OFFER, VALUE, P_SAVE = 30.0, 600.0, 0.3
GRID = np.round(np.arange(0.001, 0.501, 0.001), 3)

ANCHOR_LABELS = {0.11: "ITT-relative lower bound (Godinho de Matos 2018)",
                 0.26: "Ultra Mobile conditional (Exacaster 2019)"}

SAVE_RATE_SOURCES = [
    {
        "source": "Godinho de Matos, Ferreira & Belo (2018), Marketing Science 37(5)",
        "doi": "10.1287/mksc.2018.1099",
        "design": "randomized field experiment, major telecom provider",
        "reported": "likely churners 17.2% -> 15.3% (-1.9 pp, ~11% relative); "
                    "34% of listed customers received an offer; the paper's "
                    "break-even is 8.5% of contacted households recovered",
        "conditional_range": [0.11, 0.32],
        "note": "0.11 is the ITT-relative lower bound; 0.32 assumes the whole "
                "effect is concentrated in the 34% offered. 0.30 sits at the "
                "upper end of this peer-reviewed range.",
    },
    {
        "source": "Ultra Mobile / Exacaster (2019) customer-retention case study",
        "design": "vendor case study, high-risk prepaid subscribers",
        "reported": "churn 68% -> 50% (-18 pp, ~26.5% conditional)",
        "conditional_range": [0.265, 0.265],
        "note": "Not peer-reviewed; the closest vendor anchor to 0.30.",
    },
    {
        "source": "Verizon Business Group / The Drum (2023)",
        "design": "vendor case study, inbound save desk",
        "reported": "33% offer acceptance",
        "conditional_range": [0.33, 0.33],
        "note": "Inbound cancellation context; acceptance, not incremental retention.",
    },
    {
        "source": "Arbo.ai regional-telecom churn case study",
        "design": "vendor case study, proactive predictive retention",
        "reported": "retention accept 12% -> 38.4%",
        "conditional_range": [0.384, 0.384],
        "note": "Acceptance rate, vendor-reported.",
    },
    {
        "source": "Simon-Kucher Global Telecom Study 2026 (35 markets, 18,000 consumers)",
        "design": "consumer survey, stated preference",
        "reported": "47% of at-risk customers would stay for a lower price; "
                    "39% for additional services; 34% for loyalty; 4% base "
                    "churn-risk reduction",
        "conditional_range": [0.47, 0.47],
        "note": "Stated preference, not causal; upper bound.",
    },
    {
        "source": "Ascarza, Iyengar & Schleicher (2016), Journal of Marketing Research",
        "doi": "10.1509/jmr.13.0483",
        "design": "randomized field experiment, 65,000 wireless customers",
        "reported": "plan recommendation increased churn 6.4% -> 10.0%",
        "conditional_range": None,
        "note": "Cautionary: a badly targeted retention campaign can backfire.",
    },
    {
        "source": "Ascarza (2018), Journal of Marketing Research, 'Retention Futility'",
        "doi": "10.1509/jmr.16.0163",
        "design": "two field experiments",
        "reported": "high-risk targeting is often ineffective; target response heterogeneity",
        "conditional_range": None,
        "note": "0.30 is an average conditional value; per-customer heterogeneity is large.",
    },
]


def r4(x: float) -> float:
    return round(float(x), 4)


def gain_matrix(offer: float, value: float, p_save: float) -> np.ndarray:
    """Gain per customer, measured against making no offer at all.

    Rows are the true state (stays, churns) and columns the action (no offer,
    offer).  Leaving a churner alone is the baseline, so it scores 0, not
    -value; the lost CLV is the counterfactual, not a line in this table.
    An offer costs `offer` whether or not it works and recovers
    `p_save * value` from a would-be churner.
    """
    return np.array([[0.0, -offer], [0.0, p_save * value - offer]])


def business_gain(y: np.ndarray, pred: np.ndarray,
                  offer: float = OFFER, value: float = VALUE,
                  p_save: float = P_SAVE) -> float:
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return float(np.sum(cm * gain_matrix(offer, value, p_save)))


def elkan_threshold(g: np.ndarray) -> float:
    num = g[0, 0] - g[0, 1]
    den = g[1, 1] - g[1, 0] - g[0, 1] + g[0, 0]
    return float(np.clip(num / den, 0.0, 1.0))


def expected_profit(p: np.ndarray, t: float,
                    offer: float = OFFER, value: float = VALUE,
                    p_save: float = P_SAVE) -> float:
    offered = p >= t
    per_offer = p * (p_save * value - offer) + (1 - p) * (-offer)
    per_skip = 0.0
    return float(np.where(offered, per_offer, per_skip).sum())


def clf_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": r4(accuracy_score(y, pred)),
        "balanced_accuracy": r4(balanced_accuracy_score(y, pred)),
        "precision_churn": r4(precision_score(y, pred, zero_division=0)),
        "recall_churn": r4(recall_score(y, pred, zero_division=0)),
        "f1_churn": r4(f1_score(y, pred, zero_division=0)),
        "confusion_matrix_[tn_fp_fn_tp]": [int(tn), int(fp), int(fn), int(tp)],
    }


def prob_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {"n": int(len(y)), "roc_auc": r4(roc_auc_score(y, p)),
            "brier": r4(brier_score_loss(y, p)),
            "log_loss": r4(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15))),
            "ece": r4(ece(y, p))}


def paired_bootstrap_auc(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray,
                         n: int = 2000, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        deltas.append(roc_auc_score(yy, p_a[idx]) - roc_auc_score(yy, p_b[idx]))
    deltas = np.asarray(deltas)
    return {"n_boot": int(len(deltas)), "mean_delta": r4(deltas.mean()),
            "ci95": [r4(np.percentile(deltas, 2.5)), r4(np.percentile(deltas, 97.5))],
            "share_positive": r4((deltas > 0).mean())}


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        if m.any():
            out.append({"lo": r4(lo), "hi": r4(hi), "n": int(m.sum()),
                        "mean_p": r4(p[m].mean()), "observed": r4(y[m].mean())})
    return out


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    train, y, dropped, cleaning = load_shared("mean")
    x_lr = lr_frame(train)
    cat, num = lr_columns(x_lr)
    print(f"train={len(train)} positives={int(y.sum())} dropped_conflicts={dropped} "
          f"features={x_lr.shape[1]}", flush=True)

    # 1) base model OOF + Platt; reproduce the Phase 2/3 artifacts exactly
    p_oof_raw = oof(lambda: make_lr(cat, num), x_lr, y)
    saved_raw = np.load("bakeoff_artifacts/ablate_lr_mean.npz")["balanced"]
    reproduced_raw = bool(np.allclose(p_oof_raw, saved_raw, atol=1e-10))
    assert reproduced_raw, "OOF raw drift vs Phase 2"
    p_oof_cal = cross_fitted(y, p_oof_raw, "sigmoid")
    saved_cal = np.load("bakeoff_artifacts/calibration_lr_oof.npz")["balanced/sigmoid"]
    reproduced_cal = bool(np.allclose(p_oof_cal, saved_cal, atol=1e-10))
    assert reproduced_cal, "OOF calibration drift vs Phase 3"
    platt = Platt().fit(p_oof_raw, y)
    print(f"OOF reproduced; Platt a={platt.a_:.4f} b={platt.b_:.4f}", flush=True)

    # 2) threshold on cross-fitted calibrated OOF
    g = gain_matrix(OFFER, VALUE, P_SAVE)
    t_elkan = elkan_threshold(g)
    realized = np.array([business_gain(y, (p_oof_cal >= t).astype(int)) for t in GRID])
    expected = np.array([expected_profit(p_oof_cal, t) for t in GRID])
    best = realized.max()
    ties = GRID[realized == best]
    t_realized = float(ties[np.argmin(np.abs(ties - t_elkan))])
    t_expected = float(GRID[np.argmax(expected)])
    t_star = t_expected
    print(f"threshold OOF: shipped {t_star:.3f} (expected ${expected.max():,.0f}), "
          f"realized argmax {t_realized:.3f} (${best:,.0f}), "
          f"Elkan {t_elkan:.4f}", flush=True)

    # 3) final fit on all training rows, then the holdout once
    final = make_lr(cat, num).fit(x_lr, y)
    encoded = int(final.named_steps["prep"].transform(x_lr).shape[1])
    print(f"final fit: engineered={x_lr.shape[1]} encoded={encoded}", flush=True)
    cleaned, _ = clean(load_raw(), impute="mean")
    ids = set(holdout_ids())
    hold = cleaned[cleaned[ID].isin(ids)].reset_index(drop=True)
    assert len(hold) == 300, len(hold)
    x_hold = lr_frame(hold)
    y_hold = hold[TARGET].eq(POSITIVE).astype(int).to_numpy()
    p_hold_raw = final.predict_proba(x_hold)[:, 1]
    p_hold = platt.predict(p_hold_raw)

    preds = {"0.5": (p_hold >= 0.5).astype(int),
             "tuned": (p_hold >= t_star).astype(int),
             "elkan": (p_hold >= t_elkan).astype(int)}
    holdout_report = {f"@{k}": clf_metrics(y_hold, v) for k, v in preds.items()}
    holdout_report["probabilities"] = prob_metrics(y_hold, p_hold)
    profit = {k: business_gain(y_hold, v) for k, v in preds.items()}
    offers = {k: int(v.sum()) for k, v in preds.items()}
    baseline_none = business_gain(y_hold, np.zeros_like(y_hold))
    baseline_all = business_gain(y_hold, np.ones_like(y_hold))
    print(f"holdout AUC {holdout_report['probabilities']['roc_auc']}, "
          f"acc@0.5 {holdout_report['@0.5']['accuracy']}, "
          f"bal@0.5 {holdout_report['@0.5']['balanced_accuracy']}", flush=True)
    print(f"holdout profit: @0.5 ${profit['0.5']:,.0f} / @tuned ${profit['tuned']:,.0f} "
          f"/ @elkan ${profit['elkan']:,.0f}; offers {offers['0.5']}/"
          f"{offers['tuned']}/{offers['elkan']}; intervene-all ${baseline_all:,.0f}, "
          f"none ${baseline_none:,.0f}", flush=True)

    # 4) Jev comparison on the 297 IDs it scored
    jev = pd.read_csv("jev_baseline_artifacts/predictions.csv")
    common = pd.DataFrame({"customerID": hold[ID].to_numpy(), "y": y_hold,
                           "p_ours": p_hold, "pred_ours": preds["tuned"],
                           "pred_ours_05": preds["0.5"],
                           "p_jev": jev.set_index("customerID").reindex(
                               hold[ID].to_numpy())["p_churn"].to_numpy(),
                           "pred_jev": jev.set_index("customerID").reindex(
                               hold[ID].to_numpy())["pred"].to_numpy()})
    common = common.dropna(subset=["p_jev"]).reset_index(drop=True)
    y_c = common["y"].to_numpy()
    vs_jev = {
        "n_common": int(len(common)),
        "ours": {"roc_auc": r4(roc_auc_score(y_c, common["p_ours"])),
                 "accuracy@0.5": r4(accuracy_score(y_c, common["pred_ours_05"])),
                 "balanced@0.5": r4(balanced_accuracy_score(y_c, common["pred_ours_05"])),
                 "accuracy@tuned": r4(accuracy_score(y_c, common["pred_ours"])),
                 "balanced@tuned": r4(balanced_accuracy_score(y_c, common["pred_ours"])),
                 "profit@tuned": round(business_gain(y_c, common["pred_ours"].to_numpy()))},
        "jev": {"roc_auc": r4(roc_auc_score(y_c, common["p_jev"])),
                "accuracy@0.5": r4(accuracy_score(y_c, common["pred_jev"])),
                "balanced@0.5": r4(balanced_accuracy_score(y_c, common["pred_jev"]))},
        "paired_bootstrap_delta_auc": paired_bootstrap_auc(
            y_c, common["p_ours"].to_numpy(), common["p_jev"].to_numpy()),
    }
    print(f"vs Jev n={len(common)}: AUC {vs_jev['ours']['roc_auc']} vs "
          f"{vs_jev['jev']['roc_auc']}, delta "
          f"{vs_jev['paired_bootstrap_delta_auc']['mean_delta']} "
          f"{vs_jev['paired_bootstrap_delta_auc']['ci95']}", flush=True)

    # 5) scenario sweep (cost assumptions are hypothetical)
    sweep = []
    combos = [(o, v, P_SAVE) for o in (10.0, 30.0, 50.0)
              for v in (200.0, 600.0, 1000.0)]
    combos += [(OFFER, VALUE, ps) for ps in (0.1, 0.11, 0.2, 0.26, 0.4, 0.5)]
    for (o, v, ps) in combos:
        gg = gain_matrix(o, v, ps)
        t_e = elkan_threshold(gg)
        row = {"offer_cost": o, "churn_value": v, "p_save": ps,
               "elkan_threshold": r4(t_e),
               "n_offers@elkan": int((p_hold >= t_e).sum()),
               "profit@elkan": round(business_gain(y_hold, (p_hold >= t_e).astype(int), o, v, ps)),
               "profit@0.5": round(business_gain(y_hold, preds["0.5"], o, v, ps)),
               "is_default": (o, v, ps) == (OFFER, VALUE, P_SAVE),
               "label": ANCHOR_LABELS.get(ps, "") if (o, v) == (OFFER, VALUE) else ""}
        if row["is_default"]:
            row["oof_tuned_threshold"] = r4(t_star)
            row["profit@oof_tuned"] = round(business_gain(y_hold, preds["tuned"], o, v, ps))
        sweep.append(row)
    t_range = [r4(min(r["elkan_threshold"] for r in sweep)),
               r4(max(r["elkan_threshold"] for r in sweep))]

    # literature anchors under the default cost matrix, and the linear break-even
    sens = {r["p_save"]: r["profit@elkan"] for r in sweep
            if r["offer_cost"] == OFFER and r["churn_value"] == VALUE}
    lo, hi = sens[0.1], sens[0.2]
    break_even = 0.1 + 0.1 * (-lo) / (hi - lo) if lo < 0 < hi else None
    if break_even is not None:
        print(f"save-rate anchors: 0.11 -> ${sens[0.11]:,.0f}, 0.26 -> ${sens[0.26]:,.0f}, "
              f"break-even p_save ~ {break_even:.3f}", flush=True)

    # 6) interpretation: coefficients + holdout permutation importance
    coef = final.named_steps["lr"].coef_[0]
    names = final.named_steps["prep"].get_feature_names_out()
    coef_rows = sorted(
        [{"feature": str(n), "coefficient": r4(c)} for n, c in zip(names, coef)],
        key=lambda d: -abs(d["coefficient"]))
    rng = np.random.default_rng(SEED)
    base_auc = roc_auc_score(y_hold, p_hold_raw)
    perm_rows = []
    for col in [c for c in hold.columns if c not in (ID, TARGET)]:
        drops = []
        for _ in range(20):
            permuted = hold.copy()
            permuted[col] = rng.permutation(permuted[col].to_numpy())
            p = final.predict_proba(lr_frame(permuted))[:, 1]
            drops.append(base_auc - roc_auc_score(y_hold, p))
        perm_rows.append({"feature": col, "mean_auc_drop": r4(np.mean(drops)),
                          "std": r4(np.std(drops))})
    perm_rows.sort(key=lambda d: -d["mean_auc_drop"])

    bundles = {"contract": ["Contract"], "internet": ["InternetService"],
               "security_support": ["OnlineSecurity", "OnlineBackup",
                                    "DeviceProtection", "TechSupport"],
               "streaming": ["StreamingTV", "StreamingMovies"],
               "payment": ["PaymentMethod"], "charges": ["MonthlyCharges", "TotalCharges"],
               "tenure": ["tenure"], "demographics": ["gender", "SeniorCitizen",
                                                      "Partner", "Dependents"]}
    perm_by = {d["feature"]: d["mean_auc_drop"] for d in perm_rows}
    bundle_rows = [{"bundle": b, "mean_auc_drop": r4(sum(perm_by.get(f, 0.0) for f in fs))}
                   for b, fs in bundles.items()]
    bundle_rows.sort(key=lambda d: -d["mean_auc_drop"])

    service_rates = {}
    full, _ = clean(load_raw(), impute="mean")
    for col in ("Contract", "InternetService", "OnlineSecurity", "TechSupport",
                "PaymentMethod"):
        rates = full.groupby(col, observed=True)[TARGET].apply(
            lambda s: (s == POSITIVE).mean())
        service_rates[col] = {str(k): r4(v) for k, v in rates.items()}

    # 7) artifacts
    curve = pd.DataFrame({"threshold": GRID, "realized_profit": realized,
                          "expected_profit": expected})
    curve.to_csv(OUT / "threshold_curve_oof.csv", index=False)
    pd.DataFrame({
        "customerID": hold[ID].to_numpy(), "y_true": y_hold,
        "p_raw": np.round(p_hold_raw, 6), "p_churn": np.round(p_hold, 6),
        "pred@0.5": preds["0.5"],
        f"pred@tuned({t_star:.3f})": preds["tuned"],
        f"pred@elkan({t_elkan:.4f})": preds["elkan"],
    }).to_csv(OUT / "holdout_predictions.csv", index=False)
    pd.DataFrame(coef_rows).to_csv(OUT / "coefficients.csv", index=False)
    pd.DataFrame(perm_rows).to_csv(OUT / "permutation_importance.csv", index=False)
    pd.DataFrame(sweep).to_csv(OUT / "scenario_sweep.csv", index=False)

    metrics = {
        "meta": {"seed": SEED, "folds": 5, "impute": "mean",
                 "holdout_source": "jev_baseline_artifacts/sample.json (300 IDs)",
                 "training_rows": int(len(train)), "dropped_conflicts": dropped,
                 "features_engineered": int(x_lr.shape[1]), "features_encoded": encoded,
                 "model": "elastic-net LR (C=0.1, l1_ratio=0.5, balanced)",
                 "calibration": "Platt/sigmoid on OOF"},
        "cleaning": cleaning,
        "calibration": {"platt_a": r4(platt.a_), "platt_b": r4(platt.b_),
                        "oof_raw": prob_metrics(y, p_oof_raw),
                        "oof_cross_fitted_sigmoid": prob_metrics(y, p_oof_cal),
                        "reliability_holdout": reliability(y_hold, p_hold)},
        "threshold": {
            "gain_matrix_rows_true_stay_churn_cols_pred_stay_churn": g.tolist(),
            "assumptions": {"offer_cost": OFFER, "churn_value": VALUE, "p_save": P_SAVE},
            "oof_tuned": r4(t_star), "elkan_closed_form": r4(t_elkan),
            "oof_expected_opt": r4(t_expected), "oof_realized_argmax": r4(t_realized),
            "oof_realized_profit_at_tuned": round(realized[np.argmin(np.abs(GRID - t_star))]),
            "oof_expected_profit_at_tuned": round(expected[np.argmin(np.abs(GRID - t_star))]),
            "oof_realized_profit_at_argmax": round(best),
            "elkan_range_across_scenarios": t_range,
        },
        "holdout": {"metrics": holdout_report, "profit": profit, "offers": offers,
                    "baselines": {"intervene_none": round(baseline_none),
                                  "intervene_all": round(baseline_all)}},
        "vs_jev": vs_jev,
        "scenario_sweep": sweep,
        "save_rate_evidence": {
            "definition": "p_save is the conditional probability that an offered "
                          "at-risk (would-churn) customer stays; it is not the ITT "
                          "campaign effect.",
            "base": P_SAVE,
            "break_even_p_save_linear": r4(break_even) if break_even is not None else None,
            "sensitivity_profit_at_elkan": {f"{k:.3f}": v for k, v in sorted(sens.items())},
            "sources": SAVE_RATE_SOURCES,
        },
        "coefficients": coef_rows[:20],
        "permutation_importance": perm_rows,
        "service_bundles": bundle_rows,
        "service_churn_rates": service_rates,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    # 8) acceptance gates (flat cost layer only; the customer layer is dropped)
    gates = [
        ("holdout == 300 fixed IDs", len(hold) == 300),
        ("OOF reproduces Phase 2/3", reproduced_raw and reproduced_cal),
        ("profit@tuned > profit@0.5", profit["tuned"] > profit["0.5"]),
        ("profit@tuned > intervene-all", profit["tuned"] > baseline_all),
        ("profit@tuned > intervene-none", profit["tuned"] > baseline_none),
        ("OOF calibrated ECE < 0.05",
         metrics["calibration"]["oof_cross_fitted_sigmoid"]["ece"] < 0.05),
        ("threshold within 0.05 of Elkan", abs(t_star - t_elkan) < 0.05),
        ("beats Jev AUC (297)", vs_jev["ours"]["roc_auc"] > vs_jev["jev"]["roc_auc"]),
        ("beats Jev balanced (297)", vs_jev["ours"]["balanced@0.5"] > vs_jev["jev"]["balanced@0.5"]),
    ]
    print("\n=== acceptance gates ===")
    for name, ok in gates:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if not all(ok for _, ok in gates):
        raise SystemExit("acceptance gate failed")
    print(f"\nArtifacts in {OUT}/")
    print(f"elapsed {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
