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
  c_offer  = gamma*d*h*m + F      cost of an unnecessary retention offer
           (d = discount fraction, h = discounted months, F = fixed outreach)
  c_save   = gamma*m*R            remaining CLV lost if the customer churns
  s        save rate: P(offer retains a would-be churner)

Branch losses:
  no offer, stays              -> 0
  no offer, churns             -> c_save
  offer, stayer (FP)           -> c_offer
  offer, churner, saved        -> c_offer
  offer, churner, not saved    -> c_save + F   (discount assumed unused)

E[loss|intervene] - E[loss|don't] = c_offer - p*s*c_save, hence
  intervene iff p > c_offer / (s * c_save)          (per-customer threshold)
A single aggregate threshold replaces c_offer, c_save by population means.

Usage:
  python cost_model.py                     # d=0.2, h=6, gamma=0.5, s=0.3, F=10
  python cost_model.py --save-rate 0.2 --discount 0.3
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


def cost_branches(y, c_offer, c_save, save_rate, fixed):
    """Expected loss per customer for intervene vs not, given the true label."""
    loss_intervene = np.where(
        y == 1,
        save_rate * c_offer + (1 - save_rate) * (c_save + fixed),
        c_offer)
    loss_skip = y * c_save
    return loss_intervene, loss_skip


def summarize(name, mask, y, m, R, params, loss_intervene, loss_skip, disc):
    """Total expected cost of one strategy plus a cost breakdown."""
    cost = np.where(mask, loss_intervene, loss_skip)
    churner = y == 1
    return {
        "strategy": name,
        "total_cost": round(float(cost.sum()), 2),
        "cost_per_customer": round(float(cost.mean()), 2),
        "offers": int(mask.sum()),
        "expected_saves": round(float(params["save_rate"] * (mask & churner).sum()), 1),
        "clv_lost_missed_churners": round(float((loss_skip[(~mask) & churner]).sum()), 2),
        "clv_lost_unsaveable": round(
            float(((1 - params["save_rate"]) * (params["margin"] * m * R))[mask & churner].sum()), 2),
        "discount_cost": round(float(
            (disc * (mask & ~churner)).sum()
            + params["save_rate"] * (disc * (mask & churner)).sum()), 2),
        "outreach_cost": round(float(params["fixed_cost"] * mask.sum()), 2),
    }


def run_model(hold, pop, params):
    """All strategies, the threshold sweep and per-customer thresholds."""
    y = (hold["y_true"] == 1).to_numpy()
    p = hold["p_churn"].to_numpy(dtype=float)
    m = hold["MonthlyCharges"].to_numpy(dtype=float)
    R = hold["R"].to_numpy(dtype=float)
    margin, d, h = params["margin"], params["discount"], params["months"]
    s, F = params["save_rate"], params["fixed_cost"]

    c_offer = margin * d * h * m + F
    c_save = margin * m * R
    disc = margin * d * h * m
    thr_i = np.clip(c_offer / (s * c_save), 0.0, 1.0)
    loss_intervene, loss_skip = cost_branches(y, c_offer, c_save, s, F)

    # Aggregate thresholds from non-holdout population means (no peeking).
    m_pop = pop["MonthlyCharges"].to_numpy(dtype=float)
    R_pop = pop["R"].to_numpy(dtype=float)
    c_offer_pop = margin * d * h * m_pop + F
    c_save_pop = margin * m_pop * R_pop
    thr_theory = float(c_offer_pop.mean() / (s * c_save_pop.mean()))
    thr_naive = float(c_offer_pop.mean() / (c_offer_pop.mean() + c_save_pop.mean()))

    # Single-threshold sweep on realised outcomes (in-sample illustration).
    ts = np.unique(np.concatenate([p, [0.0, float(p.max()) + 0.01]]))
    totals = np.array([np.where(p >= t, loss_intervene, loss_skip).sum() for t in ts])
    i_opt = int(np.argmin(totals))
    plateau = ts[totals <= totals[i_opt] * 1.005]

    strategies = [
        summarize("do_nothing", np.zeros(len(y), bool), y, m, R, params,
                  loss_intervene, loss_skip, disc),
        summarize("intervene_all", np.ones(len(y), bool), y, m, R, params,
                  loss_intervene, loss_skip, disc),
        summarize("threshold_0.5", p >= 0.5, y, m, R, params,
                  loss_intervene, loss_skip, disc),
        summarize("naive_matrix_threshold", p >= thr_naive, y, m, R, params,
                  loss_intervene, loss_skip, disc),
        summarize("theoretical_single", p >= thr_theory, y, m, R, params,
                  loss_intervene, loss_skip, disc),
        summarize("cost_optimal_single", p >= ts[i_opt], y, m, R, params,
                  loss_intervene, loss_skip, disc),
        summarize("per_customer_rule", p > thr_i, y, m, R, params,
                  loss_intervene, loss_skip, disc),
    ]

    return {
        "strategies": strategies,
        "thresholds": {
            "naive_matrix": round(thr_naive, 4),
            "theoretical_single": round(thr_theory, 4),
            "empirical_optimal_single": round(float(ts[i_opt]), 4),
            "empirical_plateau": [round(float(plateau[0]), 4), round(float(plateau[-1]), 4)],
            "per_customer": {
                "min": round(float(thr_i.min()), 4),
                "median": round(float(np.median(thr_i)), 4),
                "max": round(float(thr_i.max()), 4),
            },
        },
        "sweep": (ts, totals),
        "per_customer": {"thr": thr_i, "c_offer": c_offer, "c_save": c_save,
                         "p": p, "y": y},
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(ts, totals / 1000, color="#1f77b4", lw=1.8)

    def curve_at(t):
        return float(np.interp(t, ts, totals)) / 1000

    for t, label, color in [(0.5, "default 0.5", "#7f7f7f"),
                            (thr["theoretical_single"], "theoretical", "#2ca02c"),
                            (thr["empirical_optimal_single"], "empirical min", "#d62728")]:
        ax1.plot([t], [curve_at(t)], "o", color=color, label=f"{label} (t={t:.2f})")
    ax1.set_xlabel("churn-probability threshold t (intervene if p >= t)")
    ax1.set_ylabel("expected cost on holdout ($1k)")
    ax1.set_title(f"Expected cost vs threshold  "
                  f"(s={params['save_rate']}, d={params['discount']})")
    ax1.legend(fontsize=8)

    ax2.hist(per["p"], bins=np.linspace(0, 1, 21), alpha=0.45,
             label="Jev p(churn)", color="#1f77b4")
    ax2.hist(per["thr"], bins=np.linspace(0, 1, 21), alpha=0.45,
             label="per-customer cost threshold", color="#d62728")
    ax2.set_xlabel("probability")
    ax2.set_title("Predicted churn vs cost-optimal thresholds")
    ax2.legend(fontsize=8)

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
                    help="P(offer retains a would-be churner) (default 0.30)")
    ap.add_argument("--fixed-cost", type=float, default=10.0,
                    help="fixed outreach cost per offer in $ (default 10)")
    ap.add_argument("--out-dir", default="cost_model_artifacts")
    args = ap.parse_args()
    params = {"discount": args.discount, "months": args.months, "margin": args.margin,
              "save_rate": args.save_rate, "fixed_cost": args.fixed_cost}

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
        "threshold": per["thr"].round(4),
        "p_churn": p,
        "y_true": y,
        "intervene": p > per["thr"],
    }).to_csv(out / "per_customer.csv", index=False)

    ts, totals = res["sweep"]
    pd.DataFrame({"threshold": ts, "total_cost": totals.round(2)}).to_csv(
        out / "threshold_curve.csv", index=False)

    # Sensitivity over the two most uncertain parameters.
    grid = []
    for s in (0.15, 0.30, 0.45):
        for d in (0.10, 0.20, 0.30):
            r = run_model(hold, pop, {**params, "save_rate": s, "discount": d})
            by = {row["strategy"]: row for row in r["strategies"]}
            grid.append({
                "save_rate": s, "discount": d,
                "optimal_single_threshold": r["thresholds"]["empirical_optimal_single"],
                "cost_theoretical_single": by["theoretical_single"]["total_cost"],
                "cost_optimal_single": by["cost_optimal_single"]["total_cost"],
                "cost_per_customer_rule": by["per_customer_rule"]["total_cost"],
                "cost_threshold_0.5": by["threshold_0.5"]["total_cost"],
                "cost_do_nothing": by["do_nothing"]["total_cost"],
            })

    km_summary = {c: {"n": int((pop["Contract"] == c).sum()),
                      "E_remaining_months_at_tenure0": round(float(r[0]), 1)}
                  for c, r in sorted(lookup.items())}

    metrics = {
        "params": params,
        "holdout": {"n": int(len(y)), "churners": int(y.sum()),
                    "churn_rate": round(float(y.mean()), 4)},
        "km_remaining_tenure_by_contract": km_summary,
        "jev_reliability_bins": reliability_bins(y, p),
        "thresholds": res["thresholds"],
        "strategies": sorted(res["strategies"], key=lambda r: r["total_cost"]),
        "sensitivity": grid,
        "caveats": [
            "Cost parameters are hypothetical; rerun with --save-rate/--discount to change them.",
            "The empirical optimal threshold is selected in-sample on the 297 scored "
            "holdout rows; the theoretical threshold (population means) does not peek.",
            "Jev probabilities are not calibrated (see reliability bins); a calibrated "
            "model should shift the theoretical and empirical thresholds closer together.",
            "R is truncated at the 72-month dataset tenure cap, so CLV of long-tenure, "
            "contract-locked customers is a conservative floor.",
        ],
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    make_figure(out, res, params)

    print(f"Params: {params}")
    print(f"KM E[remaining months] at tenure 0: "
          + ", ".join(f"{c}={v['E_remaining_months_at_tenure0']}" for c, v in km_summary.items()))
    print(f"\n{'strategy':<26}{'total $':>10}{'$/cust':>9}{'offers':>8}{'E[saves]':>10}")
    for row in sorted(res["strategies"], key=lambda r: r["total_cost"]):
        print(f"{row['strategy']:<26}{row['total_cost']:>10,.0f}{row['cost_per_customer']:>9.1f}"
              f"{row['offers']:>8}{row['expected_saves']:>10.1f}")
    print(f"\nThresholds: {json.dumps(res['thresholds'])}")
    print(f"\nArtifacts in {out}/: per_customer.csv, threshold_curve.csv, "
          f"metrics.json, threshold_vs_cost.png")


if __name__ == "__main__":
    main()
