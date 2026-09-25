#!/usr/bin/env python3
"""Cost-sensitive retention model for Telco churn (Project 9).

Turns churn probabilities into intervene/don't decisions under a hypothetical
business cost model, and picks the classification threshold that minimises
expected cost instead of defaulting to 0.5. Evaluated on the fixed Jev
holdout (jev_baseline_artifacts/predictions.csv); the survival curve and the
cost parameters are estimated on the non-holdout rows only, so the holdout
stays clean for future trained models.

Per-customer quantities (all money in contribution dollars):
  m        MonthlyCharges
  R        expected remaining tenure (months) -- Kaplan-Meier on tenure with
           Churn as the event, stratified by Contract, truncated at 72m
  gamma    contribution margin on revenue
  c_offer  = d*h*m + F            cost of an unnecessary retention offer
           (d = discount fraction, h = discounted months, F = fixed outreach)
           Discounting a *staying* customer forgoes revenue but saves no cost,
           so the profit cost is the full d*h*m -- no margin factor (unlike
           c_save, where churning also avoids the cost). --offer-margin
           restores the legacy margin*d*h*m term.
  c_save   = gamma*m*R            remaining CLV lost if the customer churns
  s_i      save rate: P(offer retains customer i | they would churn)

Save-rate model -- the link to the churn model. s is NOT a constant:
  s_i = s_max * (1 - p_i)**kappa          (kappa = 0: constant save rate)
Saveability decays with predicted risk: marginal churners (low p) respond to
a discount, determined ones (high p) rarely do. s_max is set so the mean save
rate among holdout churners matches --save-rate, capped at 1 (when the cap
binds the achievable mean is lower and is reported). This is an ASSUMED
response curve: the Telco data has no offer/treatment arm, so s cannot be
learned from it -- a real uplift model needs randomised offer data. The
per-customer interface is where such a model plugs in.

Branch losses:
  no offer, stays              -> 0
  no offer, churns             -> c_save
  offer, stayer (FP)           -> c_offer
  offer, churner, saved        -> c_offer
  offer, churner, not saved    -> c_save + F   (discount assumed unused)

Decision rule (exact expected-loss comparison at the customer's own p):
  (1-p)*c_offer + p*[s_i*c_offer + (1-s_i)*(c_save+F)]  <  p*c_save
The familiar closed form "intervene iff p > c_offer/(s_i*c_save)" is the
one-sided approximation that drops the FP-cost correction and the unsaved
outreach term; it is reported as a per-customer diagnostic only. With
kappa > 0, s_i depends on p_i, so the exact rule defines an INTERVAL of p:
too low and the offer is wasted on customers who were staying anyway, too
high and the churner is a lost cause the discount cannot save. The
theoretical band applies the same inequality with c_offer, c_save replaced
by population means.

Usage:
  python cost_model.py                     # d=0.2, h=6, gamma=0.5, F=10,
                                           # target mean s|churn 0.30, kappa=2
  python cost_model.py --save-kappa 0      # constant save rate (old model)
  python cost_model.py --save-rate 0.2 --save-kappa 1 --discount 0.3
Writes per-customer costs, threshold curve, metrics.json and a figure to
cost_model_artifacts/.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
CSV = ROOT / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
JEV_PREDS = ROOT / "jev_baseline_artifacts" / "predictions.csv"
HOLDOUT_IDS = ROOT / "jev_baseline_artifacts" / "sample.json"
MAX_T = 72  # dataset tenure cap; the survival tail is truncated here


def km_ge(tenure, churn):
    """Kaplan-Meier S[u] = P(lifetime >= u) on the integer grid 0..MAX_T+1.

    Event time is the churner's tenure (lifetime = tenure in months);
    non-churners are censored at their observed tenure.
    """
    tenure = np.asarray(tenure, dtype=int)
    churn = np.asarray(churn, dtype=bool)
    S = np.ones(MAX_T + 2)
    for u in range(MAX_T + 1):
        n = int((tenure >= u).sum())
        d = int(((tenure == u) & churn).sum())
        if n and d:
            S[u + 1:] *= 1.0 - d / n
    return S


def remaining_months(S, t):
    """E[lifetime - t | still active with tenure t], truncated at MAX_T.

    Being active with tenure t means the churn month is > t, i.e. lifetime
    >= t+1, so we condition on S[t+1].
    """
    i = min(int(t), MAX_T) + 1
    return float(S[i:].sum() / S[i]) if S[i] > 0 else 1.0


def build_remaining_lookup(pop):
    """R(t) per contract type, as {contract: array indexed by tenure 0..72}."""
    lookup = {}
    for contract, g in pop.groupby("Contract"):
        S = km_ge(g["tenure"], g["Churn"] == "Yes")
        lookup[contract] = np.array([remaining_months(S, t) for t in range(MAX_T + 1)])
    return lookup


def load_data(lookup):
    df = pd.read_csv(CSV)
    holdout_ids = set(json.loads(HOLDOUT_IDS.read_text(encoding="utf-8"))["customer_ids"])
    hold = pd.read_csv(JEV_PREDS).merge(
        df[["customerID", "tenure", "Contract", "MonthlyCharges"]],
        on="customerID", how="left", validate="one_to_one")
    pop = df[~df["customerID"].isin(holdout_ids)].copy()
    for frame in (hold, pop):
        frame["R"] = [lookup[c][min(int(t), MAX_T)]
                      for c, t in zip(frame["Contract"], frame["tenure"])]
    return hold, pop


def save_rate_model(p, y, target_avg, kappa):
    """Per-customer save rates s_i = s_max * (1 - p_i)**kappa.

    kappa = 0 reproduces the constant model s_i = target_avg. For kappa > 0,
    s_max is set so the average save rate among actual churners matches
    target_avg, capped at 1 (when the cap binds, the achievable average is
    lower and is reported). Anchoring on churners keeps total save capacity
    comparable across kappa; note it peeks at holdout labels, which is
    acceptable for a curve that is hypothetical anyway.
    """
    p = np.asarray(p, dtype=float)
    churner = np.asarray(y) == 1
    if kappa <= 0:
        s = np.full(len(p), float(target_avg))
        info = {"model": "constant", "kappa": 0.0, "s_max": float(target_avg),
                "target_mean_s_churners": float(target_avg),
                "mean_s_churners": float(target_avg),
                "cap_binding": False,
                "s_at_p": {f"p={q}": round(float(target_avg), 4)
                           for q in (0.2, 0.5, 0.8)}}
        return s, info
    w = (1.0 - p) ** kappa
    anchor = float(w[churner].mean())
    s_max = min(float(target_avg) / anchor, 1.0)
    s = s_max * w
    info = {
        "model": "risk-decay", "kappa": float(kappa), "s_max": round(s_max, 4),
        "target_mean_s_churners": float(target_avg),
        "mean_s_churners": round(float(s[churner].mean()), 4),
        "cap_binding": bool(float(target_avg) / anchor > 1.0),
        "s_at_p": {f"p={q}": round(float(s_max * (1.0 - q) ** kappa), 4)
                   for q in (0.2, 0.5, 0.8)},
    }
    return s, info


def cost_branches(y, c_offer, c_save, save_rate, fixed):
    """Expected loss per customer for intervene vs not, given the true label.

    save_rate may be a scalar or a per-customer array.
    """
    loss_intervene = np.where(
        y == 1,
        save_rate * c_offer + (1 - save_rate) * (c_save + fixed),
        c_offer)
    loss_skip = y * c_save
    return loss_intervene, loss_skip


def summarize(name, mask, y, c_save, s, fixed, disc, loss_intervene, loss_skip):
    """Total expected cost of one strategy plus a cost breakdown."""
    cost = np.where(mask, loss_intervene, loss_skip)
    churner = y == 1
    offered = mask & churner
    return {
        "strategy": name,
        "total_cost": round(float(cost.sum()), 2),
        "cost_per_customer": round(float(cost.mean()), 2),
        "offers": int(mask.sum()),
        "expected_saves": round(float(s[offered].sum()), 1),
        "clv_lost_missed_churners": round(float(loss_skip[(~mask) & churner].sum()), 2),
        "clv_lost_unsaveable": round(float(((1 - s) * c_save)[offered].sum()), 2),
        "discount_cost": round(float((disc * (mask & ~churner)).sum()
                                     + (s * disc * offered).sum()), 2),
        "outreach_cost": round(float(fixed * mask.sum()), 2),
    }


def run_model(hold, pop, params):
    """All strategies, the threshold sweep and per-customer thresholds."""
    y = (hold["y_true"] == 1).to_numpy()
    p = hold["p_churn"].to_numpy(dtype=float)
    m = hold["MonthlyCharges"].to_numpy(dtype=float)
    R = hold["R"].to_numpy(dtype=float)
    margin, d, h = params["margin"], params["discount"], params["months"]
    F = params["fixed_cost"]
    kappa = params["save_kappa"]

    s, s_info = save_rate_model(p, y, params["save_rate"], kappa)
    # c_offer carries NO margin factor by default: a discount to a staying
    # customer forgoes revenue but saves no cost, so the loss is the full d*h*m.
    # c_save keeps margin*m*R because churning also avoids the cost.
    # --offer-margin (params["offer_uses_margin"]) restores the legacy term for
    # the 2026-09-25 comparison in experiments_offer_cost.py.
    offer_margin = margin if params.get("offer_uses_margin", False) else 1.0
    c_offer = offer_margin * d * h * m + F
    c_save = margin * m * R
    disc = offer_margin * d * h * m
    # One-sided break-even p = c_offer/(s*c_save), diagnostic only.
    with np.errstate(divide="ignore", invalid="ignore"):
        thr_i = np.clip(c_offer / (s * c_save), 0.0, 1.0)
    loss_intervene, loss_skip = cost_branches(y, c_offer, c_save, s, F)

    # Exact per-customer rule: expected intervene loss at the customer's
    # own p vs expected skip loss.
    exp_skip = p * c_save
    pc_mask = ((1 - p) * c_offer
               + p * (s * c_offer + (1 - s) * (c_save + F))) < exp_skip

    # The old policy: one constant save rate for everyone, same exact rule.
    s_flat = float(params["save_rate"])
    flat_mask = ((1 - p) * c_offer
                 + p * (s_flat * c_offer + (1 - s_flat) * (c_save + F))) < exp_skip

    # Aggregate quantities from non-holdout population means (no peeking).
    m_pop = pop["MonthlyCharges"].to_numpy(dtype=float)
    R_pop = pop["R"].to_numpy(dtype=float)
    c_offer_pop = offer_margin * d * h * m_pop + F
    c_save_pop = margin * m_pop * R_pop
    thr_naive = float(c_offer_pop.mean() / (c_offer_pop.mean() + c_save_pop.mean()))

    # Theoretical intervene band: the exact inequality with c_offer, c_save
    # replaced by population means and s by the fitted curve, solved on a p
    # grid (no holdout peeking). kappa = 0 degenerates to a one-sided
    # threshold.
    grid = np.linspace(0.0, 1.0, 1001)
    s_grid = s_info["s_max"] * (1.0 - grid) ** kappa
    A_bar, B_bar = float(c_offer_pop.mean()), float(c_save_pop.mean())
    ok = ((1 - grid) * A_bar
          + grid * (s_grid * A_bar + (1 - s_grid) * (B_bar + F))) < grid * B_bar
    band = [float(grid[ok].min()), float(grid[ok].max())] if ok.any() else [None, None]

    # Single-threshold sweep on realised outcomes (in-sample illustration).
    ts = np.unique(np.concatenate([p, [0.0, float(p.max()) + 0.01]]))
    totals = np.array([np.where(p >= t, loss_intervene, loss_skip).sum() for t in ts])
    i_opt = int(np.argmin(totals))
    plateau = ts[totals <= totals[i_opt] * 1.005]

    band_mask = ((p >= band[0]) & (p <= band[1])) if band[0] is not None \
        else np.zeros(len(y), bool)
    pc_p = p[pc_mask]

    strategies = [
        summarize("do_nothing", np.zeros(len(y), bool), y, c_save, s, F, disc,
                  loss_intervene, loss_skip),
        summarize("intervene_all", np.ones(len(y), bool), y, c_save, s, F, disc,
                  loss_intervene, loss_skip),
        summarize("threshold_0.5", p >= 0.5, y, c_save, s, F, disc,
                  loss_intervene, loss_skip),
        summarize("naive_matrix_threshold", p >= thr_naive, y, c_save, s, F, disc,
                  loss_intervene, loss_skip),
        summarize("theoretical_band", band_mask, y, c_save, s, F, disc,
                  loss_intervene, loss_skip),
        summarize("cost_optimal_single", p >= ts[i_opt], y, c_save, s, F, disc,
                  loss_intervene, loss_skip),
        summarize("per_customer_rule", pc_mask, y, c_save, s, F, disc,
                  loss_intervene, loss_skip),
        summarize("flat_save_per_customer", flat_mask, y, c_save, s, F, disc,
                  loss_intervene, loss_skip),
    ]

    return {
        "save_model": s_info,
        "strategies": strategies,
        "thresholds": {
            "naive_matrix": round(thr_naive, 4),
            "theoretical_band": [round(b, 4) if b is not None else None for b in band],
            "empirical_optimal_single": round(float(ts[i_opt]), 4),
            "empirical_plateau": [round(float(plateau[0]), 4), round(float(plateau[-1]), 4)],
            "per_customer_rule_offered_p_range": ([round(float(pc_p.min()), 4),
                                                   round(float(pc_p.max()), 4)]
                                                  if pc_p.size else None),
            "one_sided_break_even_p": {
                "min": round(float(thr_i.min()), 4),
                "median": round(float(np.median(thr_i)), 4),
                "max": round(float(thr_i.max()), 4),
            },
        },
        "sweep": (ts, totals),
        "per_customer": {"thr": thr_i, "c_offer": c_offer, "c_save": c_save,
                         "s": s, "p": p, "y": y, "intervene": pc_mask,
                         "intervene_flat": flat_mask},
    }


def reliability_bins(y, p, edges=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (p >= lo) & (p < hi + 1e-9)
        if sel.any():
            rows.append({"p_range": f"[{lo:.1f},{hi:.1f}]", "n": int(sel.sum()),
                         "mean_predicted": round(float(p[sel].mean()), 4),
                         "observed_churn_rate": round(float(y[sel].mean()), 4)})
    return rows


def make_figure(out, res, params):
    ts, totals = res["sweep"]
    thr = res["thresholds"]
    per = res["per_customer"]
    s_info = res["save_model"]
    kappa = params["save_kappa"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.2))

    band = thr["theoretical_band"]
    if band[0] is not None:
        ax1.axvspan(band[0], band[1], color="#2ca02c", alpha=0.10,
                    label=f"theory band [{band[0]:.2f}, {band[1]:.2f}]")
    ax1.plot(ts, totals / 1000, color="#1f77b4", lw=1.8)

    def curve_at(t):
        return float(np.interp(t, ts, totals)) / 1000

    for t, label, color in [(0.5, "default 0.5", "#7f7f7f"),
                            (thr["empirical_optimal_single"], "empirical min", "#d62728")]:
        ax1.plot([t], [curve_at(t)], "o", color=color, label=f"{label} (t={t:.2f})")
    ax1.set_xlabel("churn-probability threshold t (intervene if p >= t)")
    ax1.set_ylabel("realised cost on holdout ($1k)")
    ax1.set_title(f"Realised cost vs threshold  (d={params['discount']})")
    ax1.legend(fontsize=8)

    # Save-rate response curve: the link between predicted risk and s.
    pg = np.linspace(0.0, 1.0, 201)
    sg = s_info["s_max"] * (1.0 - pg) ** kappa
    ax2.plot(pg, sg, color="#9467bd", lw=1.8,
             label=f"s(p) = {s_info['s_max']:.2f}*(1-p)^{kappa:g}")
    ax2.scatter(per["p"], per["s"], s=10, alpha=0.6,
                c=np.where(per["y"] == 1, "#d62728", "#7f7f7f"),
                label="holdout (red = churner)")
    if band[0] is not None:
        ax2.axvspan(band[0], band[1], color="#2ca02c", alpha=0.10)
    ax2.set_xlabel("predicted churn probability p")
    ax2.set_ylabel("save rate s(p)")
    ax2.set_title(f"Save-rate model  (mean s | churners = {s_info['mean_s_churners']})")
    ax2.legend(fontsize=8)

    ax3.hist(per["p"], bins=np.linspace(0, 1, 21), alpha=0.45,
             label="Jev p(churn)", color="#1f77b4")
    ax3.hist(per["thr"], bins=np.linspace(0, 1, 21), alpha=0.45,
             label="one-sided break-even p (diagnostic)", color="#d62728")
    ax3.set_xlabel("probability")
    ax3.set_title("Predicted churn vs break-even probabilities")
    ax3.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "threshold_vs_cost.png", dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--discount", type=float, default=0.20,
                    help="retention discount fraction (default 0.20)")
    ap.add_argument("--months", type=int, default=6,
                    help="months the discount runs (default 6)")
    ap.add_argument("--margin", type=float, default=0.50,
                    help="contribution margin on revenue (default 0.50)")
    ap.add_argument("--save-rate", type=float, default=0.30,
                    help="target mean save rate among churners, "
                         "P(offer retains a would-be churner) (default 0.30)")
    ap.add_argument("--save-kappa", type=float, default=2.0,
                    help="risk-decay exponent: s_i = s_max*(1-p_i)^kappa; "
                         "0 = constant save rate (default 2.0)")
    ap.add_argument("--fixed-cost", type=float, default=10.0,
                    help="fixed outreach cost per offer in $ (default 10)")
    ap.add_argument("--offer-margin", action="store_true",
                    help="legacy: apply the margin factor to the offer's discount "
                         "term (margin*d*h*m); default off = full d*h*m")
    ap.add_argument("--out-dir", default="cost_model_artifacts")
    args = ap.parse_args()
    if args.save_kappa < 0:
        ap.error("--save-kappa must be >= 0")
    params = {"discount": args.discount, "months": args.months, "margin": args.margin,
              "save_rate": args.save_rate, "save_kappa": args.save_kappa,
              "fixed_cost": args.fixed_cost, "offer_uses_margin": args.offer_margin}

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)

    df = pd.read_csv(CSV)
    holdout_ids = set(json.loads(HOLDOUT_IDS.read_text(encoding="utf-8"))["customer_ids"])
    lookup = build_remaining_lookup(df[~df["customerID"].isin(holdout_ids)])
    hold, pop = load_data(lookup)

    res = run_model(hold, pop, params)
    y = (hold["y_true"] == 1).to_numpy()
    p = hold["p_churn"].to_numpy(dtype=float)

    # Per-customer artifact.
    per = res["per_customer"]
    pd.DataFrame({
        "customerID": hold["customerID"],
        "Contract": hold["Contract"],
        "tenure": hold["tenure"],
        "MonthlyCharges": hold["MonthlyCharges"],
        "R_remaining_months": hold["R"].round(2),
        "c_offer": per["c_offer"].round(2),
        "c_save": per["c_save"].round(2),
        "save_rate": per["s"].round(4),
        "break_even_p_one_sided": per["thr"].round(4),
        "p_churn": p,
        "y_true": y,
        "intervene": per["intervene"],
        "intervene_if_flat_save_belief": per["intervene_flat"],
    }).to_csv(out / "per_customer.csv", index=False)

    ts, totals = res["sweep"]
    pd.DataFrame({"threshold": ts, "total_cost": totals.round(2)}).to_csv(
        out / "threshold_curve.csv", index=False)

    # How the profitable band and the policies move with the decay exponent.
    kappa_sweep = []
    for k in (0.0, 1.0, 2.0, 3.0):
        r = run_model(hold, pop, {**params, "save_kappa": k})
        by = {row["strategy"]: row for row in r["strategies"]}
        kappa_sweep.append({
            "kappa": k,
            "mean_s_churners": r["save_model"]["mean_s_churners"],
            "cap_binding": r["save_model"]["cap_binding"],
            "theoretical_band": r["thresholds"]["theoretical_band"],
            "optimal_single_threshold": r["thresholds"]["empirical_optimal_single"],
            "cost_optimal_single": by["cost_optimal_single"]["total_cost"],
            "cost_per_customer_rule": by["per_customer_rule"]["total_cost"],
            "cost_flat_save_per_customer": by["flat_save_per_customer"]["total_cost"],
            "cost_do_nothing": by["do_nothing"]["total_cost"],
        })

    # Sensitivity over the two most uncertain cost parameters.
    grid = []
    for sv in (0.15, 0.30, 0.45):
        for d in (0.10, 0.20, 0.30):
            r = run_model(hold, pop, {**params, "save_rate": sv, "discount": d})
            by = {row["strategy"]: row for row in r["strategies"]}
            grid.append({
                "save_rate_target": sv, "discount": d,
                "mean_s_churners": r["save_model"]["mean_s_churners"],
                "optimal_single_threshold": r["thresholds"]["empirical_optimal_single"],
                "cost_theoretical_band": by["theoretical_band"]["total_cost"],
                "cost_optimal_single": by["cost_optimal_single"]["total_cost"],
                "cost_per_customer_rule": by["per_customer_rule"]["total_cost"],
                "cost_flat_save_per_customer": by["flat_save_per_customer"]["total_cost"],
                "cost_threshold_0.5": by["threshold_0.5"]["total_cost"],
                "cost_do_nothing": by["do_nothing"]["total_cost"],
            })

    km_summary = {c: {"n": int((pop["Contract"] == c).sum()),
                      "E_remaining_months_at_tenure0": round(float(r[0]), 1)}
                  for c, r in sorted(lookup.items())}

    metrics = {
        "params": params,
        "save_model": res["save_model"],
        "holdout": {"n": int(len(y)), "churners": int(y.sum()),
                    "churn_rate": round(float(y.mean()), 4)},
        "km_remaining_tenure_by_contract": km_summary,
        "jev_reliability_bins": reliability_bins(y, p),
        "thresholds": res["thresholds"],
        "strategies": sorted(res["strategies"], key=lambda r: r["total_cost"]),
        "kappa_sweep": kappa_sweep,
        "sensitivity": grid,
        "caveats": [
            "Cost parameters are hypothetical; rerun with --save-rate/--discount to change them.",
            "The save-rate curve s(p) = s_max*(1-p)^kappa is an ASSUMED response curve. "
            "The Telco data has no offer/treatment arm, so saveability cannot be learned "
            "from it -- a real uplift model needs randomised offer data. The per-customer "
            "save-rate interface is where such a model would plug in.",
            "s_max is anchored so the mean save rate among holdout churners matches "
            "--save-rate (capped at 1); the anchor peeks at holdout labels.",
            "Save rates are assumed non-negative: sleeping-dog effects (outreach "
            "triggering churn) are not modelled.",
            "The empirical optimal threshold is selected in-sample on the 297 scored "
            "holdout rows; the theoretical band (population means) does not peek.",
            "Jev probabilities are not calibrated (see reliability bins); since s(p) "
            "consumes p, calibration now matters twice -- a calibrated churn model "
            "should sharpen the band edges.",
            "R is truncated at the 72-month dataset tenure cap, so CLV of long-tenure, "
            "contract-locked customers is a conservative floor.",
        ],
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    make_figure(out, res, params)

    print(f"Params: {params}")
    print(f"Save-rate model: {json.dumps(res['save_model'])}")
    print(f"KM E[remaining months] at tenure 0: "
          + ", ".join(f"{c}={v['E_remaining_months_at_tenure0']}" for c, v in km_summary.items()))
    print(f"\n{'strategy':<26}{'total $':>10}{'$/cust':>9}{'offers':>8}{'E[saves]':>10}")
    for row in sorted(res["strategies"], key=lambda r: r["total_cost"]):
        print(f"{row['strategy']:<26}{row['total_cost']:>10,.0f}{row['cost_per_customer']:>9.1f}"
              f"{row['offers']:>8}{row['expected_saves']:>10.1f}")
    print(f"\nThresholds: {json.dumps(res['thresholds'])}")
    print(f"\n{'kappa':>6}{'mean s|churn':>14}{'theory band':>16}{'best t':>8}"
          f"{'$ single':>10}{'$ per-cust':>12}{'$ flat belief':>14}")
    for row in kappa_sweep:
        b = row["theoretical_band"]
        band_s = f"[{b[0]:.2f},{b[1]:.2f}]" if b[0] is not None else "-"
        print(f"{row['kappa']:>6g}{row['mean_s_churners']:>14.3f}{band_s:>16}"
              f"{row['optimal_single_threshold']:>8.2f}{row['cost_optimal_single']:>10,.0f}"
              f"{row['cost_per_customer_rule']:>12,.0f}"
              f"{row['cost_flat_save_per_customer']:>14,.0f}")
    print(f"\nArtifacts in {out}/: per_customer.csv, threshold_curve.csv, "
          f"metrics.json, threshold_vs_cost.png")


if __name__ == "__main__":
    main()
