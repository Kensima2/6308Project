#!/usr/bin/env python3
"""Per-individual retention decision model: calibrated LR x cost model.

The two halves of the project so far lived apart:
  * churn probability -- the shipped tuned CUDA logistic regression
    (churn_lr_torch.py: elastic net C=0.1/l1_ratio=0.5, class-weighted,
    engineered features, sigmoid calibration). This script reproduces it
    bit-exactly (asserted against lr_artifacts/predictions.csv on the
    300-row holdout) and extends honest scoring to EVERY customer:
      oof              6,705 kept-train rows: out-of-fold probabilities,
                       cross-fitted calibrated (each row's number comes from
                       a model AND a calibrator that never saw the row)
      final_conflict   38 label-conflicting rows: never trained on, scored
                       by the final model + the OOF-fit calibrator
      holdout          300 rows: the published probabilities, unchanged
  * retention economics -- cost_model.py's Kaplan-Meier remaining tenure R
    and the exact expected-loss rule, previously driven ONLY by Jev's
    uncalibrated probabilities on 297 rows.

Every customer's judgment:
  intervene      the exact rule at the shipped offer shape (d, h, F):
                 (1-p)*c_offer + p*[s*c_offer + (1-s)*(c_save+F)] < p*c_save
  (d*, h*)       per-customer optimal depth and duration on the joint
                 response surface s(d,h,p) = S_ref*g_d(d)*g_h(h)*(1-p)^kappa
                 (experiments_duration_curve machinery), featured belief
                 lam=5, mu=1/6 -- a SCENARIO conditional on the ASSUMED
                 surface, never an estimated optimum.

s_max anchoring (dual, both reported):
  train-OOF anchor (shipped): mean s among the 6,705 rows' OOF churners =
      --save-rate; no holdout peeking, n~1,780 vs the old 80-row anchor.
  holdout-matched anchor (head-to-head only): the published Jev protocol,
      so the ONLY difference vs cost_model's numbers is the probability
      source.
  NB: calibrated churners carry higher p, so (1-p)^kappa is smaller and the
  s_max<=1 cap can bind (kappa=2, target 0.30): the target mean save rate is
  then unachievable -- see kappa_sweep_lr. The belief and the calibration
  interact; this is reported, not hidden.

Evaluation:
  E1  OOF decision-layer evaluation, n=6,705 (cost_model never had a sample
      beyond 297). Includes the value-of-calibration block: the same
      strategies on RAW out-of-fold probabilities, both under their own
      anchor and under the calibrated world's fixed s_max.
  E2  holdout head-to-head on the 297 Jev-scored IDs: Jev (bit-exact
      reproduction of the published $78,731.88 / 180 offers) vs LR (matched
      anchor) vs LR (train anchor), plus the joint (d*, h*) rows.
  E3  the full-book artifact: per_customer_all.csv (7,043 rows) + portfolio
      totals by contract and probability source.

Acceptance asserts (hard failures, see assert list in main):
  holdout p == lr_artifacts/predictions.csv; Jev world == $78,731.88 / 180
  offers at shipped defaults (plus the duration-curve parity_check); R ==
  cost_model_artifacts/per_customer.csv on the 297 shared IDs; LR config ==
  lr_artifacts/metrics.json (calibration choice re-derived); joint grid
  restricted to {(0.2, 6)} == the fixed-shape rule bit-exactly; 7,043 rows,
  no missing probabilities.

Usage:
  python decision_model.py                  # shipped cost params, lam=5, mu=1/6
  python decision_model.py --save-kappa 1 --save-rate 0.25
Writes decision_model_artifacts/: per_customer_all.csv, metrics.json,
threshold_curve_oof.csv, decision_model.png
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import churn_lr_torch as clt
import cost_model as cm
import experiments_discount_curve as dc
import experiments_duration_curve as edc
import telco_data as td
from torch_lr import resolve_device

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "decision_model_artifacts"
LR_METRICS = ROOT / "lr_artifacts" / "metrics.json"
LR_PREDS = ROOT / "lr_artifacts" / "predictions.csv"
COST_PER_CUSTOMER = ROOT / "cost_model_artifacts" / "per_customer.csv"

FEATURED_LAMBDA = 5.0
FEATURED_MU = 1.0 / 6.0
DEFAULT_PARAMS = {"discount": 0.20, "months": 6, "margin": 0.50, "save_rate": 0.30,
                  "save_kappa": 2.0, "fixed_cost": 10.0, "offer_uses_margin": False}
# churn_lr_torch tuned defaults this model must reproduce, exactly.
SHIPPED_CONFIG = {"c": 0.1, "l1_ratio": 0.5, "class_weight": "balanced",
                  "calibration": "sigmoid", "features": "engineered", "folds": 5,
                  "bag": 1, "knn_k": 0, "dropped_conflicting_train_rows": 38}
LR_CONFIG = {"c": 0.1, "l1_ratio": 0.5, "class_weight": "balanced",
             "max_iter": 4000, "tol": 1e-12, "bag": 1, "knn_k": 0}


def assert_shipped_config() -> dict:
    """The decision model consumes the shipped LR model; hard-fail on drift."""
    shipped = json.loads(LR_METRICS.read_text(encoding="utf-8"))["config"]
    drift = {k: (shipped.get(k), want) for k, want in SHIPPED_CONFIG.items()
             if shipped.get(k) != want}
    assert not drift, f"shipped LR config drifted: {drift}"
    return shipped


def lr_probabilities(device):
    """Calibrated churn probability for every one of the 7,043 customers.

    Reproduces the shipped tuned pipeline (same seed, same folds, same
    calibrator fit), so the 300 holdout numbers are the published ones.
    Returns (prob_frames, parity_info, shipped_config).
    """
    shipped = assert_shipped_config()

    cleaned, _ = td.clean(td.load_raw())
    ids = set(td.holdout_ids())
    is_hold = cleaned[td.ID].isin(ids).to_numpy()
    train_all = cleaned.loc[~is_hold].reset_index(drop=True)
    test = cleaned.loc[is_hold].reset_index(drop=True)

    conflicts = set(td.conflicting_duplicate_ids(cleaned))
    train = train_all[~train_all[td.ID].isin(conflicts)].reset_index(drop=True)
    conflict = train_all[train_all[td.ID].isin(conflicts)].reset_index(drop=True)

    def features(frame: pd.DataFrame) -> pd.DataFrame:
        return td.add_features(frame.drop(columns=[td.ID, td.TARGET]))

    x_train, x_test, x_conflict = features(train), features(test), features(conflict)
    y_train = train[td.TARGET].eq(td.POSITIVE).astype(int).to_numpy()

    oof_raw = clt.oof_probabilities(x_train, y_train, LR_CONFIG, 5, device, 42)
    assert not np.isnan(oof_raw).any(), "OOF probabilities have holes"
    # The shipped calibration choice must still win on this OOF.
    comparison = clt.evaluate_oof(y_train, oof_raw, seed=42)
    chosen = clt.select_calibration(comparison, 0.002)
    assert chosen == "sigmoid", f"auto calibration choice drifted: {chosen}"
    # Train rows get cross-fitted calibration: each row's number comes from a
    # calibrator that never saw the row (the honest analogue of the holdout's
    # calibrator, which is fit on all train OOF and applied to unseen rows).
    oof_cal = comparison["sigmoid"]["predictions"]

    # Final fit on all kept-train rows, exactly like the shipped pipeline.
    encoder = clt.encoder_and_matrix(x_train)[0].fit(x_train)
    model = clt.train_models(x_train, y_train, LR_CONFIG, encoder, device, 42)
    calibrator = clt._fit_calibrator("sigmoid", oof_raw, y_train)
    p_test = calibrator.predict(
        model.predict_proba_mean(encoder.transform(x_test, device, torch.float64)))
    p_conflict = calibrator.predict(
        model.predict_proba_mean(encoder.transform(x_conflict, device, torch.float64)))

    # Acceptance: the holdout numbers ARE the published ones.
    published = pd.read_csv(LR_PREDS)
    chk = published.merge(
        pd.DataFrame({"customerID": test[td.ID].to_numpy(), "p": p_test}),
        on="customerID", validate="one_to_one")
    assert len(chk) == 300, f"holdout merge lost rows: {len(chk)}"
    max_dp = float(np.max(np.abs(chk["p_churn"].to_numpy() - chk["p"].to_numpy())))
    assert max_dp <= 1e-6, f"holdout p drifted from lr_artifacts (max |dp| = {max_dp})"

    frames = [
        pd.DataFrame({"customerID": train[td.ID].to_numpy(), "p_churn": oof_cal,
                      "p_source": "oof", "p_raw_oof": oof_raw}),
        pd.DataFrame({"customerID": conflict[td.ID].to_numpy(), "p_churn": p_conflict,
                      "p_source": "final_conflict",
                      "p_raw_oof": np.full(len(p_conflict), np.nan)}),
        pd.DataFrame({"customerID": test[td.ID].to_numpy(), "p_churn": p_test,
                      "p_source": "holdout", "p_raw_oof": np.full(len(p_test), np.nan)}),
    ]
    parity = {"config_fields_checked": len(SHIPPED_CONFIG),
              "calibration_recheck": chosen,
              "holdout_max_abs_dp": max_dp,
              "n_oof": int(len(train)), "n_conflict": int(len(conflict)),
              "n_holdout": int(len(test))}
    return frames, parity, shipped


def anchored_rule(p, m, R, params, s_max):
    """cm.run_model's exact per-customer rule with an externally fixed s_max.

    Expression order copied from cost_model.run_model so the OOF slice is
    bit-identical to the engine's output (asserted in main).
    """
    margin, d, h = params["margin"], params["discount"], params["months"]
    F, kappa = params["fixed_cost"], params["save_kappa"]
    offer_margin = margin if params.get("offer_uses_margin", False) else 1.0
    c_offer = offer_margin * d * h * m + F
    c_save = margin * m * R
    if kappa > 0:
        s = s_max * (1.0 - p) ** kappa
    else:
        s = np.full(len(p), float(s_max))
    exp_skip = p * c_save
    mask = ((1 - p) * c_offer
            + p * (s * c_offer + (1 - s) * (c_save + F))) < exp_skip
    return c_offer, c_save, s, mask


def flat_rule(p, c_offer, c_save, params):
    """The constant-save-rate variant of the same inequality (run_model copy)."""
    s_flat = float(params["save_rate"])
    return ((1 - p) * c_offer
            + p * (s_flat * c_offer + (1 - s_flat) * (c_save + params["fixed_cost"]))) \
        < p * c_save


def rule_summary(name, mask, p, y, m, c_offer, c_save, s, params):
    """Realised (cm.summarize) + expected cost of one externally computed rule."""
    F = params["fixed_cost"]
    offer_margin = params["margin"] if params.get("offer_uses_margin", False) else 1.0
    disc = offer_margin * params["discount"] * params["months"] * m
    li, ls = cm.cost_branches(y, c_offer, c_save, s, F)
    row = cm.summarize(name, mask, y, c_save, s, F, disc, li, ls)
    exp = np.where(mask,
                   (1 - p) * c_offer + p * (s * c_offer + (1 - s) * (c_save + F)),
                   p * c_save)
    row["expected_cost"] = round(float(exp.sum()), 2)
    return row


def bootstrap_strategy_edge(p, y, c_offer, c_save, s_pc, pc_mask, F,
                            grid_points=501, B=2000, seed=42, chunk=500):
    """Bootstrap CI for (tuned single threshold) minus (per-customer rule)
    realised cost, positive = the per-customer rule wins.

    The comparison is deliberately run the hard way for the rule: the single
    threshold is RE-TUNED inside every resample, so its in-sample tuning
    advantage travels with the procedure, while the per-customer rule is
    parameter-free and only re-aggregated. Multinomial counts make each
    resample one matmul; the threshold grid is a 501-point quantile grid of
    p (dense where the data is dense)."""
    li, ls = cm.cost_branches(y, c_offer, c_save, s_pc, F)
    pc_row = np.where(pc_mask, li, ls)
    grid = np.quantile(p, np.linspace(0.0, 1.0, grid_points))
    T = np.unique(np.concatenate([grid, [0.0, 1.0]]))
    single_rows = np.where(p[:, None] >= T[None, :], li[:, None], ls[:, None])
    pc_point = float(pc_row.sum())
    best_point = float(single_rows.sum(axis=0).min())
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(B)
    for start in range(0, B, chunk):
        b = min(chunk, B - start)
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=b).astype(np.float64)
        best = (counts @ single_rows).min(axis=1)
        diffs[start:start + b] = best - counts @ pc_row
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "B": int(B), "seed": seed, "thresholds_in_grid": int(len(T)),
        "pc_point_cost": round(pc_point, 2),
        "best_single_point_cost": round(best_point, 2),
        "point_diff": round(best_point - pc_point, 2),
        "mean_diff": round(float(diffs.mean()), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "share_positive": round(float((diffs > 0).mean()), 4),
    }


def slice_opt(opt, sel):
    """Slice every ndarray in a joint_optimize result (others pass through)."""
    return {k: (v[sel] if isinstance(v, np.ndarray) else v) for k, v in opt.items()}


def print_strategies(rows, indent="  "):
    print(f"{indent}{'strategy':<30}{'total $':>12}{'$/cust':>9}{'offers':>8}{'E[saves]':>10}")
    for row in sorted(rows, key=lambda r: r["total_cost"]):
        print(f"{indent}{row['strategy']:<30}{row['total_cost']:>12,.0f}"
              f"{row['cost_per_customer']:>9.1f}{row['offers']:>8}"
              f"{row['expected_saves']:>10.1f}")


def make_figure(out: Path, data: dict) -> None:
    """4 panels: OOF threshold curve, s(p) by anchor and source, (d*, h*) plane,
    strategy cost-per-customer bars across worlds."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # (1) OOF threshold-cost curve with the theory band.
    ts, totals = data["oof_sweep"]
    band = data["band"]
    if band[0] is not None:
        ax1.axvspan(band[0], band[1], color="#2ca02c", alpha=0.10,
                    label=f"theory band [{band[0]:.2f},{band[1]:.2f}]")
    ax1.plot(ts, totals / 1000, color="#1f77b4", lw=1.6)
    ax1.axvline(0.5, color="#7f7f7f", ls=":", lw=1.0, label="t=0.5")
    t_opt = data["t_opt"]
    ax1.plot([t_opt], [float(np.interp(t_opt, ts, totals)) / 1000], "o",
             color="#d62728", ms=6, label=f"in-sample min (t={t_opt:.2f})")
    ax1.set_xlabel("churn-probability threshold t (intervene if p >= t)")
    ax1.set_ylabel("realised OOF cost ($1k)")
    ax1.set_title(f"E1: decision layer on OOF probabilities (n={data['n_oof']})")
    ax1.legend(fontsize=8)

    # (2) the save-rate curve under both anchors + every customer.
    pg = np.linspace(0.0, 1.0, 201)
    kappa = data["kappa"]
    ax2.plot(pg, data["S_ref_train"] * (1 - pg) ** kappa, color="#9467bd", lw=1.8,
             label=f"train-OOF anchor (s_max={data['S_ref_train']:.3f})")
    ax2.plot(pg, data["S_ref_matched"] * (1 - pg) ** kappa, color="#9467bd", lw=1.4,
             ls="--", label=f"holdout-matched anchor (s_max={data['S_ref_matched']:.3f})")
    for src, color in (("oof", "#1f77b4"), ("final_conflict", "#ff7f0e"),
                       ("holdout", "#d62728")):
        sel = data["src"] == src
        ax2.scatter(data["p"][sel], data["s"][sel], s=8, alpha=0.45, c=color,
                    label=f"{src} (n={int(sel.sum())})")
    if band[0] is not None:
        ax2.axvspan(band[0], band[1], color="#2ca02c", alpha=0.10)
    ax2.set_xlabel("calibrated churn probability p")
    ax2.set_ylabel("save rate s(p)")
    ax2.set_title(f"Save-rate curve, kappa={kappa:g} "
                  f"(cap binding: {data['cap_binding']})")
    ax2.legend(fontsize=7)

    # (3) the (d*, h*) plane for every offered customer.
    off = data["offer_dh"]
    sc = ax3.scatter(data["d_star"][off], data["h_star"][off], c=data["p"][off],
                     cmap="viridis", s=10, alpha=0.8)
    ray = np.linspace(0.0, dc.D_MAX, 50)
    ax3.plot(ray, (data["lam"] / data["mu"]) * ray, "k--", lw=1.2,
             label=f"split ray h=(lam/mu)d = {data['lam'] / data['mu']:.0f}d")
    ax3.plot([dc.D_REF], [float(edc.H_REF)], "r*", ms=13, label="shipped (0.2, 6)")
    fig.colorbar(sc, ax=ax3, label="calibrated p")
    ax3.set_xlabel("discount depth d*")
    ax3.set_ylabel("duration h* (months)")
    ax3.set_title(f"(d*, h*) per offered customer ({int(off.sum()):,} of 7,043)\n"
                  f"(lam={data['lam']:g}, mu={data['mu']:.3f}) -- ASSUMED surface")
    ax3.legend(fontsize=8)

    # (4) strategy cost per customer across the four worlds.
    strategies = ["do_nothing", "intervene_all", "threshold_0.5",
                  "theoretical_band", "per_customer_rule", "joint_d_h"]
    labels = ["do nothing", "intervene all", "t=0.5", "theory band",
              "per-customer rule", "joint (d*, h*)"]
    ypos = np.arange(len(strategies))
    width = 0.2
    for wi, (wlabel, rows) in enumerate(data["bars"]):
        vals = [rows.get(s, np.nan) for s in strategies]
        ax4.barh(ypos + (wi - 1.5) * width, vals, height=width * 0.9, label=wlabel)
    ax4.set_yticks(ypos, labels)
    ax4.invert_yaxis()
    ax4.set_xlabel("realised cost per customer ($)")
    ax4.set_title("Strategy comparison across worlds (per customer)")
    ax4.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(out / "decision_model.png", dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--discount", type=float, default=0.20)
    ap.add_argument("--months", type=int, default=6)
    ap.add_argument("--margin", type=float, default=0.50)
    ap.add_argument("--save-rate", type=float, default=0.30)
    ap.add_argument("--save-kappa", type=float, default=2.0)
    ap.add_argument("--fixed-cost", type=float, default=10.0)
    ap.add_argument("--offer-margin", action="store_true",
                    help="legacy: apply the margin factor to the offer's discount term")
    ap.add_argument("--featured-lambda", type=float, default=FEATURED_LAMBDA)
    ap.add_argument("--featured-mu", type=float, default=FEATURED_MU)
    ap.add_argument("--bootstrap-b", type=int, default=2000,
                    help="bootstrap resamples for the per-customer vs single-"
                         "threshold edge CI (0 disables)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", default=str(ARTIFACTS))
    args = ap.parse_args()
    if args.save_kappa < 0:
        ap.error("--save-kappa must be >= 0")
    params = {"discount": args.discount, "months": args.months, "margin": args.margin,
              "save_rate": args.save_rate, "save_kappa": args.save_kappa,
              "fixed_cost": args.fixed_cost, "offer_uses_margin": args.offer_margin}
    feat_lam, feat_mu = args.featured_lambda, args.featured_mu
    at_defaults = params == DEFAULT_PARAMS

    started = time.perf_counter()
    device = resolve_device(args.device)

    # ---- [1] probability layer -------------------------------------------
    prob_frames, lr_parity, shipped_cfg = lr_probabilities(device)
    print(f"[1] probability layer: device={device}, oof={lr_parity['n_oof']}, "
          f"conflict={lr_parity['n_conflict']}, holdout={lr_parity['n_holdout']}; "
          f"parity vs lr_artifacts max|dp|={lr_parity['holdout_max_abs_dp']:.2e}; "
          f"calibration re-check: {lr_parity['calibration_recheck']}")

    # ---- [2] cost layer ---------------------------------------------------
    df = pd.read_csv(cm.CSV)
    holdout_ids = set(json.loads(
        cm.HOLDOUT_IDS.read_text(encoding="utf-8"))["customer_ids"])
    lookup = cm.build_remaining_lookup(df[~df["customerID"].isin(holdout_ids)])
    master = df[["customerID", "tenure", "Contract", "MonthlyCharges", "Churn"]].copy()
    master["y_true"] = (master.pop("Churn") == "Yes").astype(int)
    master["R"] = [lookup[c][min(int(t), cm.MAX_T)]
                   for c, t in zip(master["Contract"], master["tenure"])]
    master = master.merge(pd.concat(prob_frames, ignore_index=True),
                          on="customerID", validate="one_to_one")
    assert len(master) == 7043 and master["p_churn"].notna().all(), \
        "row accounting broke (want 7,043 scored customers)"

    ref_pc = pd.read_csv(COST_PER_CUSTOMER)
    rchk = master.merge(ref_pc[["customerID", "R_remaining_months"]], on="customerID")
    assert len(rchk) == 297
    assert np.array_equal(rchk["R"].round(2).to_numpy(),
                          rchk["R_remaining_months"].to_numpy()), \
        "R drifted from cost_model_artifacts/per_customer.csv"
    print(f"[2] cost layer: KM lookup over {len(lookup)} contract groups; "
          f"R parity with cost_model on {len(rchk)} shared IDs -- OK")

    # ---- [3] worlds through the one cm.run_model engine -------------------
    hold_jev, pop = cm.load_data(lookup)

    oof_rows = master[master["p_source"] == "oof"].reset_index(drop=True)
    oof_frame = oof_rows[["customerID", "y_true", "p_churn",
                          "MonthlyCharges", "R"]].copy()
    res_main = cm.run_model(oof_frame, pop, params)      # E1: train anchor

    oof_raw_frame = oof_frame.copy()
    oof_raw_frame["p_churn"] = oof_rows["p_raw_oof"].to_numpy()
    res_raw = cm.run_model(oof_raw_frame, pop, params)   # raw world, own anchor

    res_jev = cm.run_model(hold_jev, pop, params)        # the published Jev world
    if at_defaults:
        by_jev = {r["strategy"]: r for r in res_jev["strategies"]}
        assert by_jev["per_customer_rule"]["total_cost"] == 78731.88 \
            and by_jev["per_customer_rule"]["offers"] == 180, \
            "Jev world no longer reproduces the published $78,731.88 / 180 offers"

    jev_ids = set(hold_jev["customerID"])
    lr297 = master[(master["p_source"] == "holdout")
                   & master["customerID"].isin(jev_ids)].reset_index(drop=True)
    assert len(lr297) == 297
    ychk = lr297[["customerID", "y_true"]].merge(
        hold_jev[["customerID", "y_true"]], on="customerID", suffixes=("", "_jev"))
    assert (ychk["y_true"] == ychk["y_true_jev"]).all(), "y_true disagrees with Jev file"
    hold_lr = lr297[["customerID", "y_true", "p_churn", "MonthlyCharges", "R"]].copy()
    res_lr_m = cm.run_model(hold_lr, pop, params)        # LR, matched anchor

    # ---- arrays and anchors ------------------------------------------------
    p_all = master["p_churn"].to_numpy(float)
    y_all = master["y_true"].to_numpy(int)
    m_all = master["MonthlyCharges"].to_numpy(float)
    R_all = master["R"].to_numpy(float)
    src_all = master["p_source"].to_numpy()
    oof_sel = src_all == "oof"
    p_oof, y_oof = p_all[oof_sel], y_all[oof_sel]
    m_oof, R_oof = m_all[oof_sel], R_all[oof_sel]
    p_raw_oof = master["p_raw_oof"].to_numpy(float)[oof_sel]
    p_297, y_297 = lr297["p_churn"].to_numpy(float), lr297["y_true"].to_numpy(int)
    m_297, R_297 = lr297["MonthlyCharges"].to_numpy(float), lr297["R"].to_numpy(float)
    p_jev = hold_jev["p_churn"].to_numpy(float)
    y_jev = (hold_jev["y_true"] == 1).to_numpy()
    m_jev = hold_jev["MonthlyCharges"].to_numpy(float)
    R_jev = hold_jev["R"].to_numpy(float)

    # dc.anchor_s_ref is the unrounded twin of cm.save_rate_model's s_max, so
    # the joint surface and the fixed-shape rule share one curve per world.
    S_ref_train = dc.anchor_s_ref(p_oof, y_oof, params["save_rate"], params["save_kappa"])
    S_ref_matched = dc.anchor_s_ref(p_297, y_297, params["save_rate"], params["save_kappa"])
    S_ref_jev = dc.anchor_s_ref(p_jev, y_jev, params["save_rate"], params["save_kappa"])
    assert round(S_ref_train, 4) == res_main["save_model"]["s_max"]
    assert round(S_ref_matched, 4) == res_lr_m["save_model"]["s_max"]
    print(f"[3] anchors: train-OOF s_max={S_ref_train:.4f} "
          f"(cap={res_main['save_model']['cap_binding']}, "
          f"mean s|churners={res_main['save_model']['mean_s_churners']}), "
          f"holdout-matched s_max={S_ref_matched:.4f}, "
          f"Jev s_max={S_ref_jev:.4f}")

    # ---- the full-book rule + engine parity --------------------------------
    F = params["fixed_cost"]
    c_offer_all, c_save_all, s_all, mask_all = anchored_rule(
        p_all, m_all, R_all, params, S_ref_train)
    flat_all = flat_rule(p_all, c_offer_all, c_save_all, params)
    per = res_main["per_customer"]
    assert np.array_equal(c_offer_all[oof_sel], per["c_offer"])
    assert np.array_equal(c_save_all[oof_sel], per["c_save"])
    assert np.array_equal(s_all[oof_sel], per["s"])
    assert np.array_equal(mask_all[oof_sel], per["intervene"])
    assert np.array_equal(flat_all[oof_sel], per["intervene_flat"]), \
        "anchored_rule drifted from the run_model engine"

    # Jev-world joint parity (duration-curve regression, pinned at defaults).
    c_save_jev = params["margin"] * m_jev * R_jev
    parity_jev = edc.parity_check(
        hold_jev, pop, y_jev, p_jev, m_jev, c_save_jev,
        dict(dc.BASE) if at_defaults else params,
        S_ref_jev, feat_lam, feat_mu)

    # Main-model joint parity: grid restricted to {(0.2, 6)} == fixed rule.
    c_save_oof = c_save_all[oof_sel]
    opt_ref = edc.joint_optimize(p_oof, m_oof, c_save_oof, params, S_ref_train,
                                 feat_lam, feat_mu,
                                 D=np.array([dc.D_REF]), H=np.array([float(edc.H_REF)]))
    assert np.array_equal(opt_ref["s_star"], per["s"])
    assert np.array_equal(opt_ref["c_star"], per["c_offer"])
    assert np.array_equal(opt_ref["offer"], per["intervene"]), \
        "restricted grid {(0.2, 6)} drifted from the fixed-shape rule"
    print(f"[4] parity: Jev world reproduces ${parity_jev['reproduced_total_cost']:,.2f}"
          f" / {parity_jev['reproduced_offers']} offers; restricted joint grid "
          f"reproduces the main rule bit-exactly -- OK")

    # ---- (d*, h*) per customer, all 7,043 -----------------------------------
    opt_all = edc.joint_optimize(p_all, m_all, c_save_all, params, S_ref_train,
                                 feat_lam, feat_mu)
    joint_e1 = edc.policy_summary("joint_d_h_oof", slice_opt(opt_all, oof_sel),
                                  y_oof, m_oof, c_save_oof, params)

    # Raw world (value of calibration): own anchor and fixed-belief variants.
    S_ref_raw = dc.anchor_s_ref(p_raw_oof, y_oof, params["save_rate"],
                                params["save_kappa"])
    c_offer_raw, c_save_raw, s_raw_own, mask_raw_own = anchored_rule(
        p_raw_oof, m_oof, R_oof, params, S_ref_raw)
    raw_own = rule_summary("raw_own_anchor", mask_raw_own, p_raw_oof, y_oof,
                           m_oof, c_offer_raw, c_save_raw, s_raw_own, params)
    opt_raw = edc.joint_optimize(p_raw_oof, m_oof, c_save_raw, params, S_ref_raw,
                                 feat_lam, feat_mu)
    joint_raw = edc.policy_summary("joint_d_h_raw", opt_raw, y_oof, m_oof,
                                   c_save_raw, params)
    _, _, s_raw_fix, mask_raw_fix = anchored_rule(
        p_raw_oof, m_oof, R_oof, params, S_ref_train)
    raw_fixed = rule_summary("raw_fixed_belief", mask_raw_fix, p_raw_oof, y_oof,
                             m_oof, c_offer_raw, c_save_raw, s_raw_fix, params)

    # Holdout joint rows under the matched anchor (Jev vs LR).
    c_save_297m = params["margin"] * m_297 * R_297
    opt_jev = edc.joint_optimize(p_jev, m_jev, c_save_jev, params, S_ref_jev,
                                 feat_lam, feat_mu)
    joint_jev = edc.policy_summary("joint_d_h_jev", opt_jev, y_jev, m_jev,
                                   c_save_jev, params)
    opt_297 = edc.joint_optimize(p_297, m_297, c_save_297m, params, S_ref_matched,
                                 feat_lam, feat_mu)
    joint_297 = edc.policy_summary("joint_d_h_lr_matched", opt_297, y_297, m_297,
                                   c_save_297m, params)

    # Train-anchored LR on the same 297 (anchor sensitivity).
    c_offer_297t, c_save_297t, s_297t, mask_297t = anchored_rule(
        p_297, m_297, R_297, params, S_ref_train)
    lr_train297 = rule_summary("lr_train_anchored_297", mask_297t, p_297, y_297,
                               m_297, c_offer_297t, c_save_297t, s_297t, params)
    anchor_agreement = float((mask_297t == res_lr_m["per_customer"]["intervene"]).mean())

    # ---- E1: kappa feasibility sweep on the LR anchor -----------------------
    kappa_sweep_lr = []
    for k in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        r = cm.run_model(oof_frame, pop, {**params, "save_kappa": k})
        byk = {row["strategy"]: row for row in r["strategies"]}
        kappa_sweep_lr.append({
            "kappa": k,
            "s_max": r["save_model"]["s_max"],
            "mean_s_churners": r["save_model"]["mean_s_churners"],
            "cap_binding": r["save_model"]["cap_binding"],
            "theoretical_band": r["thresholds"]["theoretical_band"],
            "offers_per_customer_rule": byk["per_customer_rule"]["offers"],
            "cost_per_customer_rule": byk["per_customer_rule"]["total_cost"],
            "cost_optimal_single": byk["cost_optimal_single"]["total_cost"],
            "offers_optimal_single": byk["cost_optimal_single"]["offers"],
            "cost_do_nothing": byk["do_nothing"]["total_cost"]})

    # Bootstrap CI for the headline ranking, both worlds. kappa=2 per-customer
    # rows come from the engine itself; the kappa=0 rule IS the flat-save rule.
    edge_bootstrap = None
    if args.bootstrap_b > 0:
        by_main_ = {row["strategy"]: row for row in res_main["strategies"]}
        boot_k2 = bootstrap_strategy_edge(
            p_oof, y_oof, c_offer_all[oof_sel], c_save_all[oof_sel],
            per["s"], per["intervene"], F, B=args.bootstrap_b)
        s_flat_vec = np.full(len(y_oof), float(params["save_rate"]))
        boot_k0 = bootstrap_strategy_edge(
            p_oof, y_oof, c_offer_all[oof_sel], c_save_all[oof_sel],
            s_flat_vec, flat_all[oof_sel], F, B=args.bootstrap_b)
        # The point costs must reconcile with the engine's own numbers.
        assert abs(boot_k2["pc_point_cost"]
                   - by_main_["per_customer_rule"]["total_cost"]) < 0.01, \
            "bootstrap per-customer point cost disagrees with run_model"
        assert boot_k2["best_single_point_cost"] \
            >= by_main_["cost_optimal_single"]["total_cost"] - 0.01, \
            "quantile grid beat the unique-p grid -- impossible"
        assert boot_k2["best_single_point_cost"] \
            <= 1.005 * by_main_["cost_optimal_single"]["total_cost"], \
            "quantile-grid single-threshold optimum fell outside the plateau"
        edge_bootstrap = {
            "kappa2_world": boot_k2,
            "kappa0_world": boot_k0,
            "note": "positive diff = per-customer rule wins. The single "
                    "threshold is re-tuned INSIDE every resample (its "
                    "in-sample tuning advantage travels with the procedure); "
                    "the per-customer rule is parameter-free. kappa=0 is the "
                    "flat-save world: structure only (m, R)."}

    # ---- E3: full-book artifact + portfolio ---------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        thr_all = np.clip(c_offer_all / (s_all * c_save_all), 0.0, 1.0)
    L_off_exp_all = ((1 - p_all) * c_offer_all
                     + p_all * (s_all * c_offer_all
                                + (1 - s_all) * (c_save_all + F)))
    L_skip_exp_all = p_all * c_save_all
    d_star, h_star = opt_all["d"], opt_all["h"]
    per_customer_all = pd.DataFrame({
        "customerID": master["customerID"],
        "p_source": src_all,
        "p_churn": p_all.round(6),
        "p_raw_oof": master["p_raw_oof"].round(6),
        "y_true": y_all,
        "Contract": master["Contract"],
        "tenure": master["tenure"],
        "MonthlyCharges": master["MonthlyCharges"],
        "R_remaining_months": master["R"].round(2),
        "s": s_all.round(4),
        "c_offer": c_offer_all.round(2),
        "c_save": c_save_all.round(2),
        "exp_loss_offer": L_off_exp_all.round(2),
        "exp_loss_skip": L_skip_exp_all.round(2),
        "break_even_p_one_sided": thr_all.round(4),
        "intervene": mask_all,
        "intervene_flat": flat_all,
        "d_star": d_star.round(2),
        "h_star": h_star.astype(int),
        "dose_dh": (d_star * h_star).round(2),
        "s_at_offer": opt_all["s_star"].round(4),
        "L_offer_star": opt_all["L_star"].round(2),
        "offer_dh": opt_all["offer"],
    })

    exp_costs = {
        "do_nothing": round(float(L_skip_exp_all.sum()), 2),
        "intervene_all": round(float(L_off_exp_all.sum()), 2),
        "per_customer_rule_fixed": round(float(
            np.where(mask_all, L_off_exp_all, L_skip_exp_all).sum()), 2),
        "joint_d_h": round(float(np.where(
            opt_all["offer"], opt_all["L_star"], opt_all["L_skip"]).sum()), 2),
    }
    by_contract = []
    for cname, idx in master.groupby("Contract").indices.items():
        sel = np.asarray(idx)
        off = opt_all["offer"][sel]
        row = {"contract": cname, "n": int(len(sel)),
               "churners": int(y_all[sel].sum()),
               "offers_fixed_rule": int(mask_all[sel].sum()),
               "offers_dh_rule": int(off.sum()),
               "expected_cost_fixed_rule": round(float(np.where(
                   mask_all[sel], L_off_exp_all[sel], L_skip_exp_all[sel]).sum()), 2),
               "expected_cost_dh_rule": round(float(np.where(
                   off, opt_all["L_star"][sel], opt_all["L_skip"][sel]).sum()), 2)}
        if off.any():
            row["d_star_median_offered"] = round(float(np.median(d_star[sel][off])), 3)
            row["h_star_median_offered"] = round(float(np.median(h_star[sel][off])), 1)
            row["dose_median_offered"] = round(float(
                np.median((d_star * h_star)[sel][off])), 2)
        else:
            row["d_star_median_offered"] = None
            row["h_star_median_offered"] = None
            row["dose_median_offered"] = None
        by_contract.append(row)
    by_source = [{"p_source": src, "n": int((src_all == src).sum()),
                  "offers_fixed_rule": int(mask_all[src_all == src].sum()),
                  "offers_dh_rule": int(opt_all["offer"][src_all == src].sum())}
                 for src in ("oof", "final_conflict", "holdout")]

    diag_all = edc.world_diagnostics(opt_all, p_all, R_all, m_all, feat_lam, feat_mu)
    p_bins = edc.p_bin_table(opt_all, p_all)

    # ---- console report ------------------------------------------------------
    by_main = {r["strategy"]: r for r in res_main["strategies"]}
    print(f"\n[5] E1 -- OOF decision-layer evaluation (n={len(y_oof)}, "
          f"churners={int(y_oof.sum())}):")
    print_strategies(res_main["strategies"] + [joint_e1])
    print(f"    expected costs: per-customer rule "
          f"${rule_summary('pc', per['intervene'], p_oof, y_oof, m_oof, per['c_offer'], per['c_save'], per['s'], params)['expected_cost']:,.0f}, "
          f"joint (d*, h*) ${joint_e1['expected_cost']:,.0f}, "
          f"do-nothing ${float((y_oof * c_save_oof).sum()):,.0f}")
    k0 = next(r for r in kappa_sweep_lr if r["kappa"] == 0.0)
    k0_edge = round(k0["cost_optimal_single"] - k0["cost_per_customer_rule"], 2)
    print(f"    structure-vs-belief: at kappa=0 (flat save belief) the rule "
          f"degenerates to a per-customer-cost-adjusted threshold and still "
          f"beats the best single threshold by ${k0_edge:,.0f} "
          f"(${k0['cost_per_customer_rule']:,.0f} vs "
          f"${k0['cost_optimal_single']:,.0f}) -- the rest of the kappa=2 gap "
          f"is the assumed risk-decay belief. Note the deck is stacked "
          f"AGAINST the rule: the single threshold is in-sample tuned, the "
          f"per-customer rule is parameter-free.")
    if edge_bootstrap is not None:
        b2, b0 = edge_bootstrap["kappa2_world"], edge_bootstrap["kappa0_world"]
        print(f"    bootstrap (B={b2['B']}, seed={b2['seed']}, threshold "
              f"re-tuned per resample):")
        print(f"      kappa=2 edge ${b2['point_diff']:,.0f} "
              f"[95% CI {b2['ci95'][0]:,.0f}, {b2['ci95'][1]:,.0f}], "
              f"positive in {round(b2['share_positive'] * b2['B'])}/{b2['B']} "
              f"({b2['share_positive']:.2%}) of resamples")
        print(f"      kappa=0 edge ${b0['point_diff']:,.0f} "
              f"[95% CI {b0['ci95'][0]:,.0f}, {b0['ci95'][1]:,.0f}], "
              f"positive in {round(b0['share_positive'] * b0['B'])}/{b0['B']} "
              f"({b0['share_positive']:.2%}) of resamples")

    print("\n[6] value of calibration (same OOF rows, raw probabilities):")
    for row in (raw_own, raw_fixed):
        print(f"    {row['strategy']:<30}{row['total_cost']:>12,.0f}"
              f"{row['cost_per_customer']:>9.1f}{row['offers']:>8}"
              f"{row['expected_saves']:>10.1f}")
    print(f"    calibrated per-customer rule for reference: "
          f"{by_main['per_customer_rule']['total_cost']:,.0f} "
          f"({by_main['per_customer_rule']['offers']} offers)")

    print(f"\n[7] E2 -- holdout head-to-head (n=297, Jev-scored IDs):")
    print("    Jev (published numbers, reproduced):")
    print_strategies(res_jev["strategies"] + [joint_jev], indent="      ")
    print("    LR calibrated, matched anchor (only p differs from Jev):")
    print_strategies(res_lr_m["strategies"] + [joint_297], indent="      ")
    print(f"    LR train-anchored on the same 297: "
          f"${lr_train297['total_cost']:,.0f} / {lr_train297['offers']} offers "
          f"(decision agreement with matched anchor {anchor_agreement:.1%})")

    print(f"\n[8] (d*, h*) over the full book (ASSUMED surface, "
          f"lam={feat_lam:g}, mu={feat_mu:.3f}):")
    print(f"    offers: fixed rule {int(mask_all.sum())}, joint rule "
          f"{int(opt_all['offer'].sum())} "
          f"({diag_all['interior']} interior); split ray h={feat_lam / feat_mu:.0f}d, "
          f"median |h*-ratio*d*| = {diag_all['split_dev_median_months']} mo")
    print(f"    {'contract':<16}{'n':>6}{'offers':>8}{'d* med':>8}{'h* med':>8}"
          f"{'dose med':>9}")
    for row in by_contract:
        dm = row["d_star_median_offered"]
        hm = row["h_star_median_offered"]
        xm = row["dose_median_offered"]
        print(f"    {row['contract']:<16}{row['n']:>6}{row['offers_dh_rule']:>8}"
              f"{(f'{dm:.2f}' if dm is not None else '-'):>8}"
              f"{(f'{hm:.0f}' if hm is not None else '-'):>8}"
              f"{(f'{xm:.1f}' if xm is not None else '-'):>9}")

    print(f"\n[9] portfolio expected cost, all 7,043 (MODEL EXPECTATION, incl. "
          f"38 conflict + 300 holdout rows -- different basis from E1's "
          f"realised OOF totals, not comparable): " + ", ".join(
        f"{k}=${v:,.0f}" for k, v in exp_costs.items()))

    # ---- artifacts -----------------------------------------------------------
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_customer_all.to_csv(out / "per_customer_all.csv", index=False)
    ts_oof, totals_oof = res_main["sweep"]
    pd.DataFrame({"threshold": ts_oof,
                  "total_cost": totals_oof.round(2)}).to_csv(
        out / "threshold_curve_oof.csv", index=False)

    k0 = next(r for r in kappa_sweep_lr if r["kappa"] == 0.0)
    k0_edge = round(k0["cost_optimal_single"] - k0["cost_per_customer_rule"], 2)
    if edge_bootstrap is not None:
        b2, b0 = edge_bootstrap["kappa2_world"], edge_bootstrap["kappa0_world"]
        boot_txt = (f"Bootstrap over OOF rows (B={b2['B']}, seed={b2['seed']}, "
                    f"threshold re-tuned inside every resample so the tuning "
                    f"advantage travels with the procedure): kappa=2 edge "
                    f"${b2['point_diff']:,.0f} [95% CI {b2['ci95'][0]:,.0f}, "
                    f"{b2['ci95'][1]:,.0f}], positive in "
                    f"{round(b2['share_positive'] * b2['B'])}/{b2['B']} "
                    f"({b2['share_positive']:.2%}) of resamples; kappa=0 edge "
                    f"${b0['point_diff']:,.0f} [95% CI "
                    f"{b0['ci95'][0]:,.0f}, {b0['ci95'][1]:,.0f}], positive in "
                    f"{round(b0['share_positive'] * b0['B'])}/{b0['B']} "
                    f"({b0['share_positive']:.2%}). Point estimates sit on "
                    f"the bootstrap's coarser 501-point grid; exact-grid "
                    f"edges are in kappa_sweep_lr.")
    else:
        boot_txt = "Bootstrap disabled (--bootstrap-b 0); no CI reported."
    metrics = {
        "model": "per-individual decision model: calibrated LR x cost_model",
        "params": {**params, "featured_lambda": feat_lam, "featured_mu": feat_mu,
                   "d_ref": dc.D_REF, "h_ref": edc.H_REF,
                   "d_grid": [float(dc.GRID[0]), float(dc.GRID[-1])],
                   "h_grid": [float(edc.GRID_H[0]), float(edc.GRID_H[-1])]},
        "probability_layer": {
            "shipped_config": shipped_cfg,
            "device": str(device),
            "parity": lr_parity,
            "n_by_source": {r["p_source"]: r["n"] for r in by_source},
        },
        "anchors": {
            "train_oof": {"S_ref": round(S_ref_train, 6),
                          "save_model": res_main["save_model"]},
            "holdout_matched_lr": {"S_ref": round(S_ref_matched, 6),
                                   "save_model": res_lr_m["save_model"]},
            "jev_holdout": {"S_ref": round(S_ref_jev, 6),
                            "save_model": res_jev["save_model"]},
        },
        "acceptance": {
            "holdout_p_max_abs_dp": lr_parity["holdout_max_abs_dp"],
            "rows_scored": int(len(master)),
            "R_parity_297": True,
            "anchored_rule_engine_parity": True,
            "restricted_grid_parity": True,
            "jev_world_reproduction": parity_jev,
        },
        "e1_oof": {
            "n": int(len(y_oof)), "churners": int(y_oof.sum()),
            "strategies": res_main["strategies"] + [joint_e1],
            "thresholds": res_main["thresholds"],
            "edge_bootstrap": edge_bootstrap,
            "expected_costs": {
                "per_customer_rule": rule_summary(
                    "pc", per["intervene"], p_oof, y_oof, m_oof,
                    per["c_offer"], per["c_save"], per["s"], params)["expected_cost"],
                "joint_d_h": joint_e1["expected_cost"],
                "do_nothing": round(float((y_oof * c_save_oof).sum()), 2)},
        },
        "calibration_value": {
            "note": "raw OOF probabilities through the same decision layer; "
                    "own_anchor = belief-consistent raw world, fixed_belief = "
                    "the calibrated world's s_max with raw p in s(p) and the rule",
            "raw_own_anchor": raw_own,
            "raw_fixed_belief": raw_fixed,
            "raw_own_joint": joint_raw,
            "calibrated_per_customer_rule": by_main["per_customer_rule"],
        },
        "e2_holdout": {
            "n": 297,
            "jev": {"strategies": res_jev["strategies"] + [joint_jev],
                    "thresholds": res_jev["thresholds"]},
            "lr_matched_anchor": {"strategies": res_lr_m["strategies"] + [joint_297],
                                  "thresholds": res_lr_m["thresholds"]},
            "lr_train_anchored_297": lr_train297,
            "anchor_decision_agreement": round(anchor_agreement, 4),
        },
        "kappa_sweep_lr": kappa_sweep_lr,
        "e3_portfolio": {
            "expected_costs_all_7043": exp_costs,
            "by_contract": by_contract,
            "by_source": by_source,
        },
        "joint_dh_diagnostics": {
            "all_7043": diag_all,
            "by_p_bin": p_bins,
        },
        "caveats": [
            "The save-rate surface s(d,h,p) = S_ref*g_d(d)*g_h(h)*(1-p)^kappa "
            "is ASSUMED: the Telco data has no offer/treatment arm, so "
            "saveability cannot be learned from it. Every offer decision, "
            "depth and duration here is conditional on that surface; a "
            "randomised retention A/B is what would identify it.",
            "Dual anchor: the shipped model anchors s_max on the 6,705 "
            "training rows' out-of-fold churners (no holdout peeking); the "
            "Jev head-to-head additionally reports a holdout-churner-anchored "
            "LR variant so the only difference vs the published Jev numbers "
            "is the probability source. Both are reported, never mixed.",
            "Calibration and the belief interact: calibrated churners carry "
            "higher p, so (1-p)^kappa is smaller and the s_max<=1 cap can "
            "bind (kappa=2, target 0.30) -- the target mean save rate is "
            "then unachievable. kappa_sweep_lr maps feasibility; this is a "
            "property of the belief, not a defect of the model.",
            "Training-row probabilities are out-of-fold and cross-fitted "
            "calibrated (each row scored and calibrated without being seen); "
            "strategy totals on those rows are OOF evaluations. The "
            "single-threshold strategies tuned on the same rows are "
            "in-sample and labelled as such.",
            "Holdout totals (n=297) follow the published protocol and sit in "
            "297-row tuning-noise territory; the OOF table (n=6,705) is the "
            "primary evidence.",
            "Branch semantics are untouched: a 'save' credits the full "
            "remaining tenure R regardless of offer shape, and contract "
            "re-commitment is not modelled -- h raises offer cost but not "
            "saved value. The branch-semantics surgery is a separate open "
            "item and is deliberately NOT done here.",
            "Multiplicative separability of the depth and duration factors "
            "is an untested zero-interaction assumption; the universal split "
            "h*/d* = lam/mu IS this assumption (see "
            "experiments_duration_curve.py).",
            "(d*, h*) columns are conditional on the featured belief "
            "(lam, mu, kappa, anchor) -- read them as 'under the assumed "
            "response surface', never as estimated optima; the belief "
            "library lives in the duration-curve experiment.",
            "The value-of-calibration number is NARROW, not a universal "
            "'calibration is worth 11%'. Monotone calibration preserves the "
            "RANKING of p (the tiny AUC movement in the OOF comparison, "
            "0.8480 -> 0.8478, is the CROSS-FITTING -- each fold gets its "
            "own calibrator, so the global map is not one monotone "
            "transformation -- not a ranking change), so a pure "
            "single-threshold rule "
            "is immune to it -- its tuned optimum just re-indexes the same "
            "ranking. The ~$250k gap is entirely a LEVEL effect: the theory "
            "band, the per-customer rules and s(p) = s_max*(1-p)^kappa "
            "consume the level of p, and the raw variant is the "
            "class_weight=balanced output, which is deliberately upshifted "
            "from the base rate. Read it as 'using a balanced class-weight "
            "model WITHOUT calibrating it costs ~$250k through level-"
            "sensitive rules' -- the dollar form of the calibration "
            "requirement, not a calibration-vs-anything comparison.",
            "The 'per-customer rule beats the best single threshold' ranking "
            "is HALF belief -- and the deck is stacked AGAINST the rule: the "
            "single threshold is in-sample TUNED on the same realised "
            "outcomes (an advantage the parameter-free rule does not have; "
            "s_max is anchored on train-OOF and kappa is a belief), and the "
            "per-customer rule still wins. The kappa=0 row of kappa_sweep_lr "
            "is the ablation: there the rule degenerates to a per-customer-"
            f"cost-adjusted threshold and the structure-only edge is "
            f"${k0_edge:,.0f} on OOF; the risk-decay belief carries the rest "
            f"of the kappa=2 gap. " + boot_txt,
            "Cost parameters are hypothetical; rerun with the CLI flags to "
            "change them.",
        ],
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                      encoding="utf-8")

    make_figure(out, {
        "oof_sweep": res_main["sweep"],
        "band": res_main["thresholds"]["theoretical_band"],
        "t_opt": res_main["thresholds"]["empirical_optimal_single"],
        "n_oof": int(len(y_oof)),
        "kappa": params["save_kappa"],
        "S_ref_train": S_ref_train, "S_ref_matched": S_ref_matched,
        "cap_binding": res_main["save_model"]["cap_binding"],
        "src": src_all, "p": p_all, "s": s_all,
        "d_star": d_star, "h_star": h_star, "offer_dh": opt_all["offer"],
        "lam": feat_lam, "mu": feat_mu,
        "bars": [
            ("Jev 297", {r["strategy"]: r["cost_per_customer"]
                         for r in res_jev["strategies"]} | {"joint_d_h": joint_jev["cost_per_customer"]}),
            ("LR 297 matched", {r["strategy"]: r["cost_per_customer"]
                                for r in res_lr_m["strategies"]} | {"joint_d_h": joint_297["cost_per_customer"]}),
            ("LR OOF 6,705 (calibrated)", {r["strategy"]: r["cost_per_customer"]
                                           for r in res_main["strategies"]} | {"joint_d_h": joint_e1["cost_per_customer"]}),
            ("LR OOF 6,705 (raw)", {r["strategy"]: r["cost_per_customer"]
                                    for r in res_raw["strategies"]} | {"joint_d_h": joint_raw["cost_per_customer"]}),
        ],
    })

    print(f"\nArtifacts in {out}/: per_customer_all.csv, metrics.json, "
          f"threshold_curve_oof.csv, decision_model.png")
    print(f"({time.perf_counter() - started:.1f}s, device={device})")


if __name__ == "__main__":
    main()
