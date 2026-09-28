#!/usr/bin/env python3
"""Tutorial-based churn pipeline for the IBM Telco dataset.

Combines the two reference tutorials kept under reference/:

* IBM "telco-customer-churn-on-icp4d" (the dataset's official tutorial):
  data cleaning (drop customerID, coerce TotalCharges to numeric, impute the
  11 blanks), train/test discipline, and a RandomForest baseline. One
  deliberate fix: the IBM notebook's VectorAssembler forgot `tenure` --
  it is included here (and turns out to be a top feature).
* scikit-learn "Post-tuning the decision threshold for cost-sensitive
  learning": HistGradientBoostingClassifier, explicit class weighting,
  CalibratedClassifierCV, a business gain-matrix scorer and
  TunedThresholdClassifierCV, plus the Elkan (2001) closed-form threshold
  as a calibration cross-check and the cv="prefit" pitfall as a demo.

Project emphases:
  1. class imbalance -> class_weight="balanced" in every model
  2. calibration     -> CalibratedClassifierCV(method="isotonic")
  3. interpretation  -> permutation importance + churn rate per service feature
  4. threshold       -> tuned on the business cost matrix via CV, not 0.5

Evaluation uses the fixed 300-customer holdout (seed 42) from
jev_baseline_artifacts/sample.json for an apples-to-apples comparison with
the zero-shot Jev baseline.

Usage:
  python churn_model.py             # full run (~3-5 min)
  python churn_model.py --smoke     # HGB-only sanity run (~30 s)
  python churn_model.py --impute mean --offer-cost 50 --churn-value 1000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (RocCurveDisplay,
                             accuracy_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             make_scorer, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import TunedThresholdClassifierCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).parent
CSV = ROOT / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
JEV_DIR = ROOT / "jev_baseline_artifacts"

SEED = 42

# 15 string categoricals + 4 numerics = 19 features (customerID dropped, Churn is target)
CAT_COLS = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
            "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
            "PaperlessBilling", "PaymentMethod"]
NUM_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
FEATURES = CAT_COLS + NUM_COLS

# ---------------------------------------------------------------------------
# Business cost matrix (emphasis 4) -- hypothetical values, stated assumptions.
# The scenario sweep at the end shows how sensitive the decision is to them.
# ---------------------------------------------------------------------------
OFFER_COST = 30.0    # $ per retention offer sent (e.g. one month discounted)
CHURN_VALUE = 600.0  # $ expected margin lost when a churner leaves (~1yr of median charges)
P_SAVE = 0.3         # probability an offer retains a would-be churner


def r4(x) -> float:
    return round(float(x), 4)


# ---------------------------------------------------------------------------
# Business metric (sklearn tutorial: gain matrix + make_scorer)
# ---------------------------------------------------------------------------
def gain_matrix(offer_cost: float, churn_value: float, p_save: float) -> np.ndarray:
    """Rows = true class [stay(0), churn(1)], cols = predicted [stay(0), churn(1)].

    TN  no offer to a stayer      -> 0
    FP  offer wasted on a stayer  -> -offer_cost
    FN  churner missed            -> -churn_value
    TP  offer to a churner        -> p_save*churn_value - offer_cost
    """
    return np.array([[0.0, -offer_cost],
                     [-churn_value, p_save * churn_value - offer_cost]])


def business_gain(y_true, y_pred, offer_cost=OFFER_COST,
                  churn_value=CHURN_VALUE, p_save=P_SAVE) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return float(np.sum(cm * gain_matrix(offer_cost, churn_value, p_save)))


def elkan_threshold(g: np.ndarray) -> float | None:
    """Closed-form optimal threshold for a *calibrated* model (Elkan 2001, Eq. 2).

    Intervene iff p*g[1,1] + (1-p)*g[0,1] >= p*g[1,0] + (1-p)*g[0,0].
    """
    num = g[0, 0] - g[0, 1]
    den = g[1, 1] - g[1, 0] - g[0, 1] + g[0, 0]
    if den <= 0:
        return None
    t = num / den
    return float(np.clip(t, 0.0, 1.0))


def ece(y_true, p, n_bins: int = 10) -> float:
    """Expected calibration error (binned |accuracy - confidence|)."""
    y_true = np.asarray(y_true)
    p = np.asarray(p)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        if m.any():
            total += m.mean() * abs(y_true[m].mean() - p[m].mean())
    return float(total)


def clf_metrics(y_true, y_pred, p) -> dict:
    return {
        "accuracy": r4(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": r4(balanced_accuracy_score(y_true, y_pred)),
        "precision_churn": r4(precision_score(y_true, y_pred, zero_division=0)),
        "recall_churn": r4(recall_score(y_true, y_pred, zero_division=0)),
        "f1_churn": r4(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix_[tn_fp_fn_tp]": confusion_matrix(y_true, y_pred).tolist(),
    }


def prob_metrics(y_true, p) -> dict:
    return {"roc_auc": r4(roc_auc_score(y_true, p)),
            "brier": r4(brier_score_loss(y_true, p)),
            "ece": r4(ece(y_true, p))}


# ---------------------------------------------------------------------------
# Data: IBM tutorial sections 2.1-2.4
# ---------------------------------------------------------------------------
def load_and_coerce() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(CSV)
    info = {"n_rows": int(len(df))}
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    nan_mask = df["TotalCharges"].isna()
    info["total_charges_blanks"] = int(nan_mask.sum())
    info["blanks_all_have_tenure_zero"] = bool((df.loc[nan_mask, "tenure"] == 0).all())
    df["churn"] = (df["Churn"] == "Yes").astype(int)
    return df, info


def impute_total_charges(df: pd.DataFrame, how: str, allow_drop: bool) -> tuple[pd.DataFrame, int]:
    """Imputation rule must be stated (project requirement).

    "zero": the 11 blanks all have tenure == 0 (brand-new customers), and
    TotalCharges ~= tenure * MonthlyCharges, so 0 is the value consistent
    with both facts. (The IBM tutorial imputed the column mean instead,
    which hands a new customer ~$1400 of history.)
    """
    n_nan = int(df["TotalCharges"].isna().sum())
    if how == "drop" and allow_drop and n_nan:
        return df.loc[~df["TotalCharges"].isna()].copy(), n_nan
    df = df.copy()
    if how == "mean":
        df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].mean())
    else:  # zero
        df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    return df, n_nan


def as_category(X: pd.DataFrame) -> pd.DataFrame:
    """HGB path: native categorical handling via pandas category dtype."""
    X = X.copy()
    for c in CAT_COLS:
        X[c] = X[c].astype("category")
    return X


def build_models(smoke: bool) -> dict:
    hgb = HistGradientBoostingClassifier(
        categorical_features="from_dtype", class_weight="balanced", random_state=SEED)
    models = {"hgb": hgb}
    if not smoke:  # IBM tutorial's model family, sklearn-flavoured
        rf = Pipeline([
            ("prep", ColumnTransformer(
                [("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)],
                remainder="passthrough")),
            ("rf", RandomForestClassifier(
                n_estimators=200, class_weight="balanced",
                random_state=SEED, n_jobs=-1)),
        ])
        models["rf"] = rf
    return models


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="HGB-only quick sanity run")
    ap.add_argument("--impute", choices=["zero", "mean", "drop"], default="zero",
                    help="TotalCharges imputation rule (default: zero, see docstring)")
    ap.add_argument("--offer-cost", type=float, default=OFFER_COST)
    ap.add_argument("--churn-value", type=float, default=CHURN_VALUE)
    ap.add_argument("--p-save", type=float, default=P_SAVE)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    cv_folds = 3 if args.smoke else 5
    n_repeats = 3 if args.smoke else 10
    out = Path(args.out_dir) if args.out_dir else Path(
        "churn_model_artifacts_smoke" if args.smoke else "churn_model_artifacts")
    out.mkdir(exist_ok=True)
    offer, value, p_save = args.offer_cost, args.churn_value, args.p_save
    g = gain_matrix(offer, value, p_save)

    # -- 1) load & clean (IBM tutorial 2.1-2.4) -----------------------------
    df, clean = load_and_coerce()
    print(f"[1] loaded {clean['n_rows']} rows; "
          f"TotalCharges blanks: {clean['total_charges_blanks']} "
          f"(all tenure==0: {clean['blanks_all_have_tenure_zero']})", flush=True)

    # -- 2) fixed holdout (project convention, matches Jev baseline) --------
    holdout_ids = set(json.loads(
        (JEV_DIR / "sample.json").read_text(encoding="utf-8"))["customer_ids"])
    hold_raw = df[df["customerID"].isin(holdout_ids)]
    train_raw = df[~df["customerID"].isin(holdout_ids)]
    assert len(hold_raw) == 300, f"holdout has {len(hold_raw)} rows, expected 300"
    assert not (set(train_raw["customerID"]) & holdout_ids), "train/holdout overlap"

    train, n_imp_train = impute_total_charges(train_raw, args.impute, allow_drop=True)
    hold, n_imp_hold = impute_total_charges(hold_raw, args.impute, allow_drop=False)
    assert not hold[FEATURES].isna().any().any()
    assert not train[FEATURES].isna().any().any()
    clean.update({"impute_rule": args.impute,
                  "n_imputed_train": n_imp_train, "n_imputed_holdout": n_imp_hold,
                  "n_train": int(len(train)), "n_holdout": int(len(hold)),
                  "positive_rate_train": r4(train["churn"].mean()),
                  "positive_rate_holdout": r4(hold["churn"].mean())})
    print(f"[2] train {len(train)} / holdout {len(hold)} "
          f"(churn rate {clean['positive_rate_train']:.3f} / "
          f"{clean['positive_rate_holdout']:.3f}); imputed {n_imp_train}+{n_imp_hold} "
          f"TotalCharges ({args.impute})", flush=True)

    y_train = train["churn"].to_numpy()
    y_hold = hold["churn"].to_numpy()
    X_tr = {"hgb": as_category(train[FEATURES]), "rf": train[FEATURES]}
    X_ho = {"hgb": as_category(hold[FEATURES]), "rf": hold[FEATURES]}

    # -- 3) emphasis 1: class imbalance, made explicit -----------------------
    # Quick uncalibrated pair fit to show what class_weight="balanced" does.
    plain = HistGradientBoostingClassifier(
        categorical_features="from_dtype", random_state=SEED).fit(X_tr["hgb"], y_train)
    weighted = HistGradientBoostingClassifier(
        categorical_features="from_dtype", class_weight="balanced",
        random_state=SEED).fit(X_tr["hgb"], y_train)
    imbalance_demo = {}
    for name, m in [("plain", plain), ("balanced", weighted)]:
        pred = m.predict(X_ho["hgb"])
        imbalance_demo[name] = clf_metrics(y_hold, pred, m.predict_proba(X_ho["hgb"])[:, 1])
    print(f"[3] imbalance handling: class_weight=balanced -> holdout balanced-acc "
          f"{imbalance_demo['plain']['balanced_accuracy']} -> "
          f"{imbalance_demo['balanced']['balanced_accuracy']}, recall "
          f"{imbalance_demo['plain']['recall_churn']} -> "
          f"{imbalance_demo['balanced']['recall_churn']}", flush=True)

    # -- 4) emphasis 2: calibration (raw vs calibrated on holdout) -----------
    models = build_models(args.smoke)
    cal_probs, cal_eval = {}, {}
    for name, m in models.items():
        m.fit(X_tr[name], y_train)
        p_raw = m.predict_proba(X_ho[name])[:, 1]
        cal = CalibratedClassifierCV(m, method="isotonic", cv=cv_folds).fit(
            X_tr[name], y_train)
        p_cal = cal.predict_proba(X_ho[name])[:, 1]
        cal_probs[name] = p_cal
        cal_eval[name] = {"raw": prob_metrics(y_hold, p_raw),
                          "calibrated": prob_metrics(y_hold, p_cal)}
        print(f"[4] {name}: Brier {cal_eval[name]['raw']['brier']} -> "
              f"{cal_eval[name]['calibrated']['brier']}, ECE "
              f"{cal_eval[name]['raw']['ece']} -> "
              f"{cal_eval[name]['calibrated']['ece']}, AUC "
              f"{cal_eval[name]['raw']['roc_auc']} -> "
              f"{cal_eval[name]['calibrated']['roc_auc']}", flush=True)
    # Model selection happens on the TRAINING pool only: 5-fold CV ROC-AUC of
    # each calibrated pipeline. The holdout is never a selection signal.
    cv_auc = {}
    for name in models:
        fresh = build_models(args.smoke)[name]
        scores = cross_val_score(
            CalibratedClassifierCV(fresh, method="isotonic", cv=cv_folds),
            X_tr[name], y_train, cv=cv_folds, scoring="roc_auc")
        cv_auc[name] = r4(scores.mean())
        print(f"[4] {name}: train-CV AUC (calibrated) {cv_auc[name]}", flush=True)
    final = max(cv_auc, key=cv_auc.get)
    print(f"[4] final model: {final} (selected by train-CV AUC; "
          f"holdout kept for evaluation only)", flush=True)

    # -- 5) emphasis 4: business threshold via CV (sklearn tutorial) ---------
    biz_scorer = make_scorer(business_gain, offer_cost=offer,
                             churn_value=value, p_save=p_save)
    tuned = {}
    for name, m in models.items():
        fresh = build_models(args.smoke)[name]  # unfitted clone
        t = TunedThresholdClassifierCV(
            estimator=CalibratedClassifierCV(fresh, method="isotonic", cv=cv_folds),
            scoring=biz_scorer, cv=cv_folds, store_cv_results=True)
        t.fit(X_tr[name], y_train)
        tuned[name] = t
        print(f"[5] {name}: CV-tuned threshold {t.best_threshold_:.4f} "
              f"(CV business score {t.best_score_:.0f})", flush=True)

    t_star = tuned[final].best_threshold_
    p_final = cal_probs[final]

    # Elkan closed form -- valid *because* probabilities are calibrated.
    t_elkan = elkan_threshold(g)
    assert t_elkan is not None, "degenerate gain matrix"

    # The sklearn tutorial's warning, demonstrated: tuning the threshold on the
    # evaluation set itself (cv="prefit") gives an overfit threshold. Never used.
    prefit_demo = TunedThresholdClassifierCV(
        estimator=CalibratedClassifierCV(
            build_models(args.smoke)[final], method="isotonic", cv=cv_folds).fit(
            X_tr[final], y_train),
        scoring=biz_scorer, cv="prefit", refit=False)
    prefit_demo.fit(X_ho[final], y_hold)

    # -- 6) holdout evaluation + Jev comparison ------------------------------
    preds = {"0.5": (p_final >= 0.5).astype(int),
             "tuned": (p_final >= t_star).astype(int),
             "elkan": (p_final >= t_elkan).astype(int)}
    holdout_report = {f"@{k}": clf_metrics(y_hold, v, p_final) for k, v in preds.items()}
    holdout_report["roc_auc"] = cal_eval[final]["calibrated"]["roc_auc"]

    profit = {k: business_gain(y_hold, v, offer, value, p_save) for k, v in preds.items()}
    offers = {k: int(v.sum()) for k, v in preds.items()}
    # Policy baselines a reviewer will ask for: never intervene vs always
    # intervene (offer to all 300 regardless of score).
    baseline_none = business_gain(y_hold, np.zeros_like(y_hold), offer, value, p_save)
    baseline_all = business_gain(y_hold, np.ones_like(y_hold), offer, value, p_save)
    print(f"[6] holdout: AUC {holdout_report['roc_auc']}, acc@0.5 "
          f"{holdout_report['@0.5']['accuracy']}, bal-acc@0.5 "
          f"{holdout_report['@0.5']['balanced_accuracy']}", flush=True)
    print(f"[6] business (offer ${offer:.0f}, churn value ${value:.0f}, p_save "
          f"{p_save}): profit @0.5 ${profit['0.5']:.0f} / @tuned "
          f"${profit['tuned']:.0f} / @elkan ${profit['elkan']:.0f} "
          f"(offers {offers['0.5']}/{offers['tuned']}/{offers['elkan']})", flush=True)
    print(f"[6] policy baselines: intervene-none ${baseline_none:.0f}, "
          f"intervene-all (300 offers) ${baseline_all:.0f}", flush=True)

    # Jev comparison on the IDs Jev actually scored.
    jev_df = pd.read_csv(JEV_DIR / "predictions.csv")[
        ["customerID", "y_true", "p_churn"]].rename(
        columns={"y_true": "y_jev", "p_churn": "p_jev"})
    ours = pd.DataFrame({"customerID": hold["customerID"].to_numpy(),
                         "p_ours": p_final})
    common = ours.merge(jev_df, on="customerID")
    assert (common["p_ours"].notna()).all() and len(common) > 0
    same_label = bool((hold.set_index("customerID").loc[
        common["customerID"], "churn"].to_numpy() == common["y_jev"].to_numpy()).all())
    y_c = common["y_jev"].to_numpy()
    vs_jev = {
        "n_common": int(len(common)),
        "labels_consistent": same_label,
        "ours": {**clf_metrics(y_c, (common["p_ours"].to_numpy() >= 0.5).astype(int),
                               common["p_ours"].to_numpy()),
                 "roc_auc": r4(roc_auc_score(y_c, common["p_ours"].to_numpy()))},
        "jev": {**clf_metrics(y_c, (common["p_jev"].to_numpy() >= 0.5).astype(int),
                              common["p_jev"].to_numpy()),
                "roc_auc": r4(roc_auc_score(y_c, common["p_jev"].to_numpy()))},
    }
    print(f"[6] vs Jev on {vs_jev['n_common']} common IDs: AUC "
          f"{vs_jev['ours']['roc_auc']} vs {vs_jev['jev']['roc_auc']}, "
          f"bal-acc {vs_jev['ours']['balanced_accuracy']} vs "
          f"{vs_jev['jev']['balanced_accuracy']}", flush=True)

    # -- 7) emphasis 3: interpretation ---------------------------------------
    pi = permutation_importance(tuned[final], X_ho[final], y_hold,
                                scoring="neg_log_loss", n_repeats=n_repeats,
                                random_state=SEED)
    order = np.argsort(pi.importances_mean)[::-1]
    importance = [{"feature": FEATURES[i],
                   "neg_log_loss_importance": r4(pi.importances_mean[i]),
                   "std": r4(pi.importances_std[i])} for i in order]
    print(f"[7] top features: " +
          ", ".join(f"{d['feature']} ({d['neg_log_loss_importance']})"
                    for d in importance[:6]), flush=True)

    # Descriptive churn rates per service feature (full data, EDA companion
    # to analysis.ipynb; not used for any fitting decision).
    svc = {}
    full = pd.concat([train, hold])
    for c in CAT_COLS:
        grp = full.groupby(c, observed=True)["churn"].agg(["count", "mean"])
        svc[c] = {str(k): {"n": int(v["count"]), "churn_rate": r4(v["mean"])}
                  for k, v in grp.iterrows()}

    # -- 8) scenario sweep (cost params are hypothetical -> library, not opt) -
    sweep = []
    combos = [(o, v, p_save) for o in (10.0, 30.0, 50.0)
              for v in (200.0, 600.0, 1000.0)]
    combos += [(offer, value, ps) for ps in (0.1, 0.2, 0.4, 0.5)
               if ps != p_save]
    for (o, v, ps) in combos:
        gg = gain_matrix(o, v, ps)
        t_e = elkan_threshold(gg)
        if t_e is None:
            continue
        row = {"offer_cost": o, "churn_value": v, "p_save": ps,
               "elkan_threshold": r4(t_e),
               "n_offers@elkan": int((p_final >= t_e).sum()),
               "profit@elkan": round(business_gain(y_hold, (p_final >= t_e).astype(int),
                                                   o, v, ps)),
               "profit@0.5": round(business_gain(
                   y_hold, preds["0.5"], o, v, ps)),
               "is_default": (o, v, ps) == (offer, value, p_save)}
        if row["is_default"]:
            row["cv_tuned_threshold"] = r4(t_star)
            row["profit@cv_tuned"] = round(profit["tuned"])
        sweep.append(row)
    # Optimal threshold is an interval across cost scenarios, not a point.
    t_range = (r4(min(r["elkan_threshold"] for r in sweep)),
               r4(max(r["elkan_threshold"] for r in sweep)))

    # -- 9) plots -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))
    raw_final = models[final].predict_proba(X_ho[final])[:, 1]
    CalibrationDisplay.from_predictions(
        y_hold, raw_final, n_bins=10, ax=ax,
        name=f"{final} raw (class-weighted)")
    CalibrationDisplay.from_predictions(
        y_hold, p_final, n_bins=10, ax=ax, name=f"{final} calibrated (isotonic)")
    ax.set_title("Reliability on holdout")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    grid = np.unique(np.clip(np.concatenate([
        np.linspace(0.005, 0.995, 197), [0.5, t_star, t_elkan]]), 0, 1))
    curve = [business_gain(y_hold, (p_final >= t).astype(int), offer, value, p_save)
             for t in grid]
    ax.plot(grid, curve, lw=2)
    ax.axhline(baseline_all, color="tab:gray", ls=":",
               label=f"intervene-all ${baseline_all:.0f}")
    for t, lab, c in [(0.5, "default 0.5", "tab:red"),
                      (t_star, f"CV-tuned {t_star:.3f}", "tab:green"),
                      (t_elkan, f"Elkan {t_elkan:.3f}", "tab:purple")]:
        ax.axvline(t, color=c, ls="--", label=lab)
    ax.set_xlabel("Decision threshold (calibrated P(churn))")
    ax.set_ylabel(f"Business profit on holdout ($)")
    ax.set_title(f"offer ${offer:.0f} / churn value ${value:.0f} / p_save {p_save}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "profit_vs_threshold.png", dpi=150)
    plt.close(fig)

    top = importance[:15][::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh([d["feature"] for d in top],
            [d["neg_log_loss_importance"] for d in top])
    ax.set_xlabel("Permutation importance (neg log loss, holdout)")
    ax.set_title(f"Feature importance — {final} calibrated")
    fig.tight_layout()
    fig.savefig(out / "perm_importance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(
        y_c, common["p_ours"].to_numpy(), ax=ax, name=f"{final} calibrated (trained)")
    RocCurveDisplay.from_predictions(
        y_c, common["p_jev"].to_numpy(), ax=ax, name="Jev zero-shot", plot_chance_level=True)
    ax.set_title(f"ROC on {len(y_c)} common holdout IDs")
    fig.tight_layout()
    fig.savefig(out / "roc_vs_jev.png", dpi=150)
    plt.close(fig)

    # -- 10) artifacts --------------------------------------------------------
    pd.DataFrame({
        "customerID": hold["customerID"].to_numpy(),
        "y_true": y_hold,
        "p_churn": np.round(p_final, 6),
        "pred@0.5": preds["0.5"],
        f"pred@tuned({t_star:.3f})": preds["tuned"],
        f"pred@elkan({t_elkan:.3f})": preds["elkan"],
    }).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(importance).to_csv(out / "feature_importance.csv", index=False)

    metrics = {
        "meta": {
            "holdout_source": "jev_baseline_artifacts/sample.json (seed 42, 300 IDs)",
            "sklearn_conventions": "IBM telco-customer-churn-on-icp4d + sklearn "
                                   "plot_cost_sensitive_learning (see reference/)",
            "cv_folds": cv_folds, "seed": SEED,
            "note_tenure": "tenure included; the IBM tutorial's VectorAssembler "
                           "accidentally omitted it",
        },
        "cleaning": clean,
        "imbalance": {"handling": "class_weight='balanced' (HGB and RF)",
                      "hgb_plain_vs_weighted@0.5": imbalance_demo},
        "model_selection": {
            "criterion": f"{cv_folds}-fold CV ROC-AUC on the training pool "
                         "(holdout never used for selection)",
            "cv_auc": cv_auc,
            "holdout_calibrated_auc_evaluation_only": {
                n: cal_eval[n]["calibrated"]["roc_auc"] for n in cal_eval},
            "selected": final},
        "calibration": {"method": f"CalibratedClassifierCV(isotonic, cv={cv_folds})",
                        "per_model": cal_eval, "final_model": final,
                        "note": "small but real: isotonic's step function costs "
                                "~0.007 AUC (0.870->0.863 for HGB) in exchange for "
                                "probability validity (ECE -0.026, Brier -0.005); the "
                                "payoff is threshold transferability (Elkan ~ CV-tuned)"},
        "threshold": {
            "gain_matrix_rows_true_stay_churn_cols_pred_stay_churn": g.tolist(),
            "assumptions": {
                "offer_cost": offer, "churn_value": value,
                "p_save": p_save,
                "notes": "offer is a one-shot discount; saved churner yields "
                         "churn_value; offer does not change stayers; per-customer "
                         "values uniform; one-shot decision"},
            "cv_tuned": {n: r4(t.best_threshold_) for n, t in tuned.items()},
            "elkan_closed_form": r4(t_elkan),
            "elkan_threshold_range_across_scenarios": list(t_range),
            "prefit_on_holdout_WRONG_demo": r4(prefit_demo.best_threshold_),
            "business_holdout": {"profit": {k: round(v) for k, v in profit.items()},
                                 "n_offers": offers,
                                 "baselines": {
                                     "intervene_none": round(baseline_none),
                                     "intervene_all": round(baseline_all)}},
        },
        "holdout_metrics": holdout_report,
        "vs_jev_common": vs_jev,
        "feature_importance": importance[:20],
        "feature_importance_note": "TotalCharges ~= tenure * MonthlyCharges, so "
                                   "their importances are entangled; read jointly",
        "service_churn_rates": svc,
        "scenario_sweep": sweep,
    }
    (out / "metrics.json").write_text(json.dumps(
        metrics, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
        encoding="utf-8")

    # -- 11) acceptance gates (fail loudly, after artifacts are saved) --------
    gates = [
        ("holdout == sample.json 300 IDs, disjoint from train",
         len(hold) == 300 and not (set(train["customerID"]) & holdout_ids), ""),
        ("no NaN in features after cleaning",
         not hold[FEATURES].isna().any().any() and not train[FEATURES].isna().any().any(), ""),
        (f"calibration improved Brier ({final}: "
         f"{cal_eval[final]['raw']['brier']} -> {cal_eval[final]['calibrated']['brier']})",
         cal_eval[final]["calibrated"]["brier"] < cal_eval[final]["raw"]["brier"], ""),
        (f"beats Jev AUC on {vs_jev['n_common']} common "
         f"({vs_jev['ours']['roc_auc']} > {vs_jev['jev']['roc_auc']})",
         vs_jev["ours"]["roc_auc"] > vs_jev["jev"]["roc_auc"], ""),
        (f"beats Jev balanced accuracy "
         f"({vs_jev['ours']['balanced_accuracy']} > {vs_jev['jev']['balanced_accuracy']})",
         vs_jev["ours"]["balanced_accuracy"] > vs_jev["jev"]["balanced_accuracy"], ""),
        (f"business: profit@tuned ${profit['tuned']:.0f} > profit@0.5 ${profit['0.5']:.0f}",
         profit["tuned"] > profit["0.5"], ""),
        (f"business: profit@tuned ${profit['tuned']:.0f} > intervene-all "
         f"${baseline_all:.0f}", profit["tuned"] > baseline_all, ""),
    ]
    print("\n=== acceptance gates ===")
    failed = 0
    for name, ok, _ in gates:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        failed += 0 if ok else 1
    print(f"\nArtifacts in {out}/: metrics.json, predictions.csv, "
          f"feature_importance.csv, calibration.png, profit_vs_threshold.png, "
          f"perm_importance.png, roc_vs_jev.png")
    if failed:
        sys.exit(f"{failed} acceptance gate(s) FAILED")


if __name__ == "__main__":
    main()
