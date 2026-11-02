#!/usr/bin/env python3
"""Per-customer discount curves on top of the retention cost model.

`cost_model.py` prices every retention offer with one global discount d
(default 0.20).  This experiment lets the discount vary per customer and picks
d*(p) -- the depth that minimises each customer's expected offer loss -- but
only after making the save rate respond to the discount.  With a d-invariant
save rate the optimiser would push every d to 0 (a discount that buys nothing
is pure cost), so the response surface comes first.

Response surface (ASSUMED -- the Telco data has no offer/treatment arm, so
this is a SCENARIO SIMULATION: neither lambda nor the functional form is
estimated from data, and every number below is conditional on them):

    s(d, p) = S(d) * (1 - p)**kappa
    S(d)    = S_ref * (1 - exp(-lam*d)) / (1 - exp(-lam*d_ref)),  d_ref = 0.2

S_ref is anchored exactly like cost_model's s_max (mean s among holdout
churners at d = d_ref equals --save-rate), so at d = d_ref the curve
reproduces cost_model's s(p) bit for bit.  The parity regression pins this
down: with the grid restricted to {0.2} the per-customer costs must reproduce
cost_model's per_customer_rule ($78,731.88, 180 offers at the shipped
defaults) exactly.  lam (--discount-elasticity) sets how fast the response
saturates: lam -> 0 is the linear limit (no saturation, degenerate corner
solutions), large lam saturates soon after d_ref.  lam is the belief that
drives every conclusion, so the required sweep {2, 5, 10} ships with the
results (plus the lam = 0 linear reference).

Per-customer optimisation (numpy grid, d in [0, 0.5] step 0.01; no scipy):
    c(d)       = d*h*m + F       offer cost, NO margin (full forgone revenue,
                                 the shipped convention; c_save keeps margin)
    L_offer(d) = (1-p)*c(d) + p*[s(d,p)*c(d) + (1-s(d,p))*(c_save+F)]
    L_skip     = p*c_save
    d*(p)      = argmin_d L_offer(d);   offer iff min_d L_offer(d) < L_skip
d = 0 on the grid is "outreach with no discount", exactly F worse than
skipping, so an offered customer always carries d* > 0.  Interior optima
satisfy the marginal condition
    s'(d*) * [p*(c_save - d**h*m)] = h*m * [(1-p) + p*s(d*)],
checked numerically (sign test + bisection on the continuous FOC).  F drops
out of that condition and m cancels, so interior discount depth depends only
on (p, R): customer value enters through remaining tenure, not the bill.

Comparison set: per-customer d*(p) vs fixed d in {0.05, 0.1, 0.2, 0.3, 0.4}
(same expected-loss decision rule at each fixed d), with realised cost (true
labels) and model-expected cost both reported -- d*(p) is optimal in
expectation by construction; realised totals can flip on 297 rows of holdout
noise.  Only the d = 0.2 column is lambda-independent (the parity anchor);
every other fixed d moves with lam through S(d).

The script also answers "given the featured lambda, what ONE uniform discount
should we set?": a fine sweep (d = 0.05..0.50 step 0.01) of the same
offer-iff-L_offer(d) < L_skip policy, reporting the expected-cost optimum,
its flat plateau (within $250), the implied mean save rate at that depth, and
how the optimum moves with lambda around the featured value.

Usage:
  python experiments_discount_curve.py                    # featured lam = 5
  python experiments_discount_curve.py --discount-elasticity 2
Writes cost_model_artifacts/discount_curve_experiment.json and discount_curve.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cost_model as cm

D_REF = 0.20          # anchor point: the shipped global discount
D_MAX = 0.50          # grid upper bound for the per-customer discount
GRID = np.arange(0, 51) / 100.0         # 0 .. 0.50 step 0.01 (0.20 is GRID[20])
SWEEP_LAMBDAS = (2.0, 5.0, 10.0)        # required lambda sweep
LINEAR_REF = 0.0                        # lam -> 0: linear, degenerate reference
FIXED_DS = (0.05, 0.10, 0.20, 0.30, 0.40)
UNIFORM_D_LAMBDAS = (0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 10.0)  # locals around 5
PLATEAU_BAND = 250.0    # $ band defining the decision-equivalent d plateau
CONTRACT_COLORS = {"Month-to-month": "#d62728", "One year": "#ff7f0e",
                   "Two year": "#2ca02c"}

BASE = {"months": 6, "margin": 0.50, "save_rate": 0.30,
        "save_kappa": 2.0, "fixed_cost": 10.0}


def build():
    """Same data path as cost_model.py: KM on non-holdout rows, Jev holdout."""
    df = pd.read_csv(cm.CSV)
    holdout_ids = set(json.loads(cm.HOLDOUT_IDS.read_text(encoding="utf-8"))["customer_ids"])
    lookup = cm.build_remaining_lookup(df[~df["customerID"].isin(holdout_ids)])
    return cm.load_data(lookup)


def anchor_s_ref(p, y, target, kappa):
    """S_ref = cost_model's s_max: mean s among holdout churners at d_ref = target.

    Same formula, same inputs as cm.save_rate_model, so the float is identical
    (the rounded value in the info dict is NOT used -- it would break parity).
    The anchor peeks at holdout labels; that is kept deliberately for parity
    with cost_model and flagged in the artifacts.
    """
    if kappa <= 0:
        return float(target)
    w = (1.0 - p) ** kappa
    return min(float(target) / float(w[y == 1].mean()), 1.0)


def S_of_d(d, S_ref, lam):
    """Discount-response scale S(d); lam <= 0 is the linear no-saturation limit.

    The ratio is computed before multiplying S_ref so that d = d_ref yields
    exactly S_ref (bit-parity with cost_model's curve at the anchor point).
    """
    d = np.asarray(d, dtype=float)
    if lam <= 0.0:
        return S_ref * (d / D_REF)
    num = 1.0 - np.exp(-lam * d)
    den = 1.0 - np.exp(-lam * D_REF)
    return S_ref * (num / den)


def s_of(d, p, kappa, S_ref, lam):
    """s(d, p) for d (G,) and p (n,) -> (n, G), capped at 1 (a save rate)."""
    S = S_of_d(d, S_ref, lam)
    return np.minimum(S[None, :] * ((1.0 - p) ** kappa)[:, None], 1.0)


def s_prime_of(d, p, kappa, S_ref, lam):
    """d s / d d on the UNCAPPED curve (the cap region has zero slope)."""
    d = np.asarray(d, dtype=float)
    w = (1.0 - p) ** kappa
    if lam <= 0.0:
        return (S_ref / D_REF) * w * np.ones_like(d)
    return S_ref * lam * np.exp(-lam * d) / (1.0 - np.exp(-lam * D_REF)) * w


def dL_dd(d, p, m, c_save, params, S_ref, lam):
    """Gradient of L_offer in d; zero at an interior optimum (marginal condition)."""
    h, _, kappa = params["months"], params["fixed_cost"], params["save_kappa"]
    d = np.asarray(d, dtype=float)
    s = np.minimum(S_of_d(d, S_ref, lam) * (1.0 - p) ** kappa, 1.0)
    sp = np.where(s >= 1.0, 0.0, s_prime_of(d, p, kappa, S_ref, lam))
    return h * m * ((1.0 - p) + p * s) + p * sp * (d * h * m - c_save)


def optimize(p, m, c_save, params, S_ref, lam, grid=GRID):
    """Per-customer grid argmin of L_offer(d) plus the offer/skip decision.

    Written so the d = d_ref column is bit-identical to cost_model's
    per-customer rule: same expression order for c_offer, s and L, same
    strict '<' against p*c_save.
    """
    h, F, kappa = params["months"], params["fixed_cost"], params["save_kappa"]
    c = grid[None, :] * h * m[:, None] + F               # (n, G) offer cost
    s = s_of(grid, p, kappa, S_ref, lam)                 # (n, G)
    L = ((1.0 - p)[:, None] * c
         + p[:, None] * (s * c + (1.0 - s) * (c_save + F)[:, None]))
    L_skip = p * c_save
    j = np.argmin(L, axis=1)
    rows = np.arange(len(p))
    return {"grid": grid, "c": c, "s": s, "L": L, "L_skip": L_skip, "j": j,
            "d": grid[j], "L_star": L[rows, j], "s_star": s[rows, j],
            "c_star": c[rows, j], "offer": L[rows, j] < L_skip}


def parity_check(hold, pop, y, p, m, c_save, params, S_ref, lam):
    """Grid = {d_ref} must reproduce cost_model's per_customer_rule exactly."""
    cm_params = {"discount": D_REF, "months": params["months"],
                 "margin": params["margin"], "save_rate": params["save_rate"],
                 "save_kappa": params["save_kappa"],
                 "fixed_cost": params["fixed_cost"], "offer_uses_margin": False}
    ref = cm.run_model(hold, pop, cm_params)
    by = {r["strategy"]: r for r in ref["strategies"]}
    want = by["per_customer_rule"]

    opt = optimize(p, m, c_save, params, S_ref, lam, grid=np.array([D_REF]))
    assert np.array_equal(opt["s_star"], ref["per_customer"]["s"]), \
        "s(d_ref) does not match cost_model's save rates bit for bit"
    assert np.array_equal(opt["c_star"], ref["per_customer"]["c_offer"]), \
        "c_offer(d_ref) does not match cost_model bit for bit"
    assert np.array_equal(opt["offer"], ref["per_customer"]["intervene"]), \
        "offer mask differs from cost_model's per-customer rule"
    h, F = params["months"], params["fixed_cost"]
    disc = D_REF * h * m
    li, ls = cm.cost_branches(y, opt["c_star"], c_save, opt["s_star"], F)
    mine = cm.summarize("parity", opt["offer"], y, c_save, opt["s_star"], F,
                        disc, li, ls)
    assert mine["total_cost"] == want["total_cost"], \
        f"parity total {mine['total_cost']} != cost_model {want['total_cost']}"
    assert mine["offers"] == want["offers"], \
        f"parity offers {mine['offers']} != cost_model {want['offers']}"
    if params == BASE:
        assert mine["total_cost"] == 78731.88 and mine["offers"] == 180, \
            "shipped-default parity drifted from the pinned $78,731.88 / 180 offers"
    return {"grid": [D_REF], "S_ref": round(S_ref, 6),
            "cost_model_per_customer_rule": want["total_cost"],
            "reproduced_total_cost": mine["total_cost"],
            "cost_model_offers": want["offers"],
            "reproduced_offers": mine["offers"],
            "bit_exact_save_rates": True, "bit_exact_c_offer": True,
            "bit_exact_offer_mask": True,
            "pinned_defaults_check": ("$78,731.88 / 180 offers"
                                      if params == BASE else "n/a (non-default params)")}


def run_scenario(p, y, m, R, contract, c_save, params, S_ref, lam):
    """One lambda world: per-customer d*(p), the fixed-d comparison, diagnostics."""
    h, F, kappa = params["months"], params["fixed_cost"], params["save_kappa"]
    opt = optimize(p, m, c_save, params, S_ref, lam)

    # -- per-customer d*(p) policy -----------------------------------------
    d_star, offer = opt["d"], opt["offer"]
    disc_star = d_star * h * m
    li, ls = cm.cost_branches(y, opt["c_star"], c_save, opt["s_star"], F)
    per = cm.summarize("per_customer_d", offer, y, c_save, opt["s_star"], F,
                       disc_star, li, ls)
    per["expected_cost"] = round(float(np.where(offer, opt["L_star"],
                                                opt["L_skip"]).sum()), 2)
    per["discount_spend_nominal"] = round(float(disc_star[offer].sum()), 2)
    per["mean_d_offered"] = (round(float(d_star[offer].mean()), 4)
                             if offer.any() else 0.0)
    per["median_d_offered"] = (round(float(np.median(d_star[offer])), 4)
                               if offer.any() else 0.0)

    interior = (offer & (d_star > 0.005) & (d_star < D_MAX - 0.005)
                & (opt["s_star"] < 1.0 - 1e-9))
    diag = {"offers": int(offer.sum()),
            "interior": int(interior.sum()),
            "at_d_max": int((offer & (d_star >= D_MAX - 1e-9)).sum()),
            "at_cap_s_equals_1": int((offer & (opt["s_star"] >= 1.0 - 1e-9)).sum()),
            "share_interior": round(float(interior.sum() / max(int(offer.sum()), 1)), 4)}

    # -- marginal-condition check on interior solutions ---------------------
    foc = {"n_checked": 0, "sign_pass": 0, "bisect_match_within_grid_step": 0,
           "max_abs_diff_root_vs_grid": None}
    if interior.any():
        idx = np.where(interior)[0]
        ds = d_star[idx]
        lo = dL_dd(np.maximum(ds - 0.005, 1e-6), p[idx], m[idx], c_save[idx],
                   params, S_ref, lam)
        hi = dL_dd(ds + 0.005, p[idx], m[idx], c_save[idx], params, S_ref, lam)
        sign_ok = (lo <= 0.0) & (hi >= 0.0)
        a = np.full(len(idx), 1e-4)
        b = np.full(len(idx), D_MAX - 1e-4)
        for _ in range(80):
            mid = 0.5 * (a + b)
            fm = dL_dd(mid, p[idx], m[idx], c_save[idx], params, S_ref, lam)
            neg = fm < 0.0
            a = np.where(neg, mid, a)
            b = np.where(neg, b, mid)
        diff = np.abs(0.5 * (a + b) - ds)
        foc = {"n_checked": int(len(idx)),
               "sign_pass": int(sign_ok.sum()),
               "bisect_match_within_grid_step": int((diff <= 0.01 + 1e-9).sum()),
               "max_abs_diff_root_vs_grid": round(float(diff.max()), 5)}

    # -- d*(p) shape: hump over p, value effect over contract ---------------
    bins = []
    for lo_e in np.arange(0.0, 1.0, 0.1):
        sel = (p >= lo_e) & (p < lo_e + 0.1 + 1e-9)
        if not sel.any():
            continue
        off = sel & offer
        bins.append({"p_bin": f"[{lo_e:.1f},{lo_e + 0.1:.1f})",
                     "n": int(sel.sum()), "offered": int(off.sum()),
                     "mean_d_star": (round(float(d_star[off].mean()), 4)
                                     if off.any() else None)})

    by_contract = []
    for cname in sorted(set(contract.tolist())):
        sel = (contract == cname) & offer
        if not sel.any():
            continue
        by_contract.append({"contract": cname, "offered": int(sel.sum()),
                            "mean_d_star": round(float(d_star[sel].mean()), 4),
                            "mean_R_months": round(float(R[sel].mean()), 1),
                            "mean_c_save": round(float(c_save[sel].mean()), 0)})

    # FOC says interior d* depends on (p, R) only -- m and F cancel.
    corr_R = corr_m = None
    if interior.sum() >= 3:
        ii = np.where(interior)[0]
        if d_star[ii].std() > 0 and R[ii].std() > 0:
            corr_R = round(float(np.corrcoef(d_star[ii], R[ii])[0, 1]), 4)
        if d_star[ii].std() > 0 and m[ii].std() > 0:
            corr_m = round(float(np.corrcoef(d_star[ii], m[ii])[0, 1]), 4)

    # -- fixed-discount comparison (same decision rule at each d) -----------
    fixed = {}
    for d in FIXED_DS:
        c_off = d * h * m + F
        s_d = np.minimum(S_of_d(d, S_ref, lam) * (1.0 - p) ** kappa, 1.0)
        L_d = ((1.0 - p) * c_off
               + p * (s_d * c_off + (1.0 - s_d) * (c_save + F)))
        mask = L_d < opt["L_skip"]
        disc = d * h * m
        li_d, ls_d = cm.cost_branches(y, c_off, c_save, s_d, F)
        row = cm.summarize(f"fixed_d={d:g}", mask, y, c_save, s_d, F, disc,
                           li_d, ls_d)
        row["d"] = d
        row["expected_cost"] = round(float(np.where(mask, L_d,
                                                    opt["L_skip"]).sum()), 2)
        row["discount_spend_nominal"] = round(float(disc[mask].sum()), 2)
        fixed[f"{d:.2f}"] = row

    return {
        "lambda": lam,
        "S_at": {f"{d:.2f}": round(float(S_of_d(d, S_ref, lam)), 4)
                 for d in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)},
        "per_customer_d": per,
        "diagnostics": diag,
        "foc_check": foc,
        "d_star_by_p_bin": bins,
        "d_star_by_contract": by_contract,
        "corr_d_star_R_interior": corr_R,
        "corr_d_star_m_interior": corr_m,
        "fixed_d": fixed,
        "vs_fixed_0.2": {
            "realised_delta": round(per["total_cost"]
                                    - fixed["0.20"]["total_cost"], 2),
            "expected_delta": round(per["expected_cost"]
                                    - fixed["0.20"]["expected_cost"], 2)},
        "_arrays": {"d": d_star, "offer": offer, "interior": interior},
    }


def uniform_d_sweep(p, y, m, c_save, params, S_ref, lam, band=PLATEAU_BAND):
    """Fine sweep of ONE global discount under the assumed surface.

    Policy at each d is cost_model's rule: offer iff L_offer(d) < L_skip.  The
    expected curve is the decision criterion; the realised curve is in-sample
    on the 297-row holdout (true labels, miscalibrated p) and is reported for
    transparency, not for optimisation.  `mean_s_churners` shows what save-rate
    belief each depth implies (the anchor pins it at --save-rate for d = 0.20).
    """
    h, F, kappa = params["months"], params["fixed_cost"], params["save_kappa"]
    ds = np.round(np.arange(5, 51) / 100.0, 2)              # 0.05 .. 0.50
    rows = []
    for d in ds:
        c_off = d * h * m + F
        s_d = np.minimum(S_of_d(d, S_ref, lam) * (1.0 - p) ** kappa, 1.0)
        L_d = ((1.0 - p) * c_off
               + p * (s_d * c_off + (1.0 - s_d) * (c_save + F)))
        mask = L_d < p * c_save
        li_d, ls_d = cm.cost_branches(y, c_off, c_save, s_d, F)
        rows.append({"d": float(d),
                     "offers": int(mask.sum()),
                     "expected_cost": round(float(np.where(mask, L_d, p * c_save).sum()), 2),
                     "realised_cost": round(float(np.where(mask, li_d, ls_d).sum()), 2),
                     "expected_saves": round(float(s_d[mask & (y == 1)].sum()), 1),
                     "discount_spend": round(float((d * h * m)[mask].sum()), 2),
                     "mean_s_churners": round(float(s_d[y == 1].mean()), 4)})
    exp_arr = np.array([r["expected_cost"] for r in rows])
    real_arr = np.array([r["realised_cost"] for r in rows])
    d_arr = np.array([r["d"] for r in rows])
    i_e, i_r = int(exp_arr.argmin()), int(real_arr.argmin())
    plat = d_arr[exp_arr <= exp_arr[i_e] + band]
    return {"lambda": lam, "band_usd": band, "grid": rows,
            "argmin_expected": rows[i_e],
            "argmin_realised_in_sample": rows[i_r],
            "plateau_within_band": [float(plat.min()), float(plat.max())]}


def make_figure(out, scenarios, feat_lam, p, contract, S_ref, do_nothing_cost,
                rec):
    feat = next(sc for sc in scenarios if abs(sc["lambda"] - feat_lam) < 1e-12)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.5))

    # (1) d*(p): featured scatter + binned means per sweep lambda.
    d_star, offer = feat["_arrays"]["d"], feat["_arrays"]["offer"]
    for cname, color in CONTRACT_COLORS.items():
        sel = offer & (contract == cname)
        if sel.any():
            ax1.scatter(p[sel], d_star[sel], s=15, alpha=0.65, color=color,
                        label=f"{cname} (offered)")
    rest = ~offer
    ax1.scatter(p[rest], np.zeros(int(rest.sum())), s=8, alpha=0.3,
                color="#7f7f7f", label="no offer (d*=0)")
    edges = np.arange(0.0, 1.0001, 0.05)
    for sc in scenarios:
        if sc["lambda"] <= 0:
            continue
        arr = sc["_arrays"]
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (p >= lo) & (p < hi) & arr["offer"]
            if sel.sum() >= 3:
                xs.append(float(p[sel].mean()))
                ys.append(float(arr["d"][sel].mean()))
        if xs:
            ax1.plot(xs, ys, lw=1.6, alpha=0.9,
                     label=f"binned mean d* (lam={sc['lambda']:g})")
    ax1.axhline(D_REF, color="black", ls=":", lw=1,
                label=f"shipped global d={D_REF}")
    ax1.set_xlabel("predicted churn probability p (Jev, uncalibrated)")
    ax1.set_ylabel("optimal discount d*(p)")
    ax1.set_ylim(-0.03, D_MAX + 0.03)
    ax1.set_title(f"Per-customer optimal discount  (featured lam={feat_lam:g})")
    ax1.legend(fontsize=7, loc="upper left")

    # (2) the ASSUMED response surface.
    dd = np.linspace(0.0, D_MAX, 300)
    for sc in scenarios:
        lam = sc["lambda"]
        if lam <= 0:
            ax2.plot(dd, S_of_d(dd, S_ref, lam), ls="--", color="#7f7f7f",
                     lw=1.2, label="lam=0 (linear, degenerate)")
        else:
            ax2.plot(dd, S_of_d(dd, S_ref, lam), lw=1.8, label=f"lam={lam:g}")
    ax2.axhline(1.0, color="#d62728", ls=":", lw=1)
    ax2.plot([D_REF], [S_ref], "ko", ms=5)
    ax2.annotate(f"d_ref={D_REF}: S=S_ref={S_ref:.3f}\n(= cost_model s_max)",
                 (D_REF, S_ref), textcoords="offset points", xytext=(8, -24),
                 fontsize=7)
    ax2.set_xlabel("discount d")
    ax2.set_ylabel("response scale S(d)")
    ax2.set_title("ASSUMED discount response (s = min(S(1-p)^k, 1))")
    ax2.legend(fontsize=8)

    # (3) fine uniform-d curve at the featured lambda vs per-customer d* stars.
    xs = [r["d"] for r in rec["grid"]]
    ax3.plot(xs, [r["realised_cost"] for r in rec["grid"]], "-",
             color="#1f77b4", lw=1.4,
             label=f"uniform d, realised (lam={feat_lam:g})")
    ax3.plot(xs, [r["expected_cost"] for r in rec["grid"]], "--",
             color="#1f77b4", lw=1.2, alpha=0.85,
             label=f"uniform d, expected (lam={feat_lam:g})")
    ax3.axvline(rec["argmin_expected"]["d"], color="#1f77b4", ls=":", lw=1.2,
                label=f"expected argmin d={rec['argmin_expected']['d']:.2f}")
    ax3.axhline(do_nothing_cost, color="#7f7f7f", ls="--", lw=1,
                label=f"do nothing (${do_nothing_cost / 1000:.1f}k)")
    for sc in scenarios:
        if sc["lambda"] <= 0:
            continue
        row = sc["per_customer_d"]
        ax3.plot([row["mean_d_offered"]], [row["total_cost"]], "*",
                 ms=13, label=f"d*(p) lam={sc['lambda']:g} "
                              f"(${row['total_cost'] / 1000:.1f}k)")
    ax3.axvline(D_REF, color="black", ls=":", lw=1)
    ax3.set_xlabel("discount depth (mean offered d for the d* stars)")
    ax3.set_ylabel("cost on holdout ($)")
    ax3.set_title("Uniform d vs per-customer d*(p)")
    ax3.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(out / "discount_curve.png", dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--discount-elasticity", type=float, default=5.0,
                    help="lambda: how fast the save response saturates in d "
                         "(default 5; 0 = linear no-saturation reference)")
    ap.add_argument("--save-kappa", type=float, default=2.0)
    ap.add_argument("--save-rate", type=float, default=0.30)
    ap.add_argument("--months", type=int, default=6)
    ap.add_argument("--margin", type=float, default=0.50)
    ap.add_argument("--fixed-cost", type=float, default=10.0)
    ap.add_argument("--out-dir", default="cost_model_artifacts")
    args = ap.parse_args()
    if args.save_kappa < 0:
        ap.error("--save-kappa must be >= 0")
    params = {"months": args.months, "margin": args.margin,
              "save_rate": args.save_rate, "save_kappa": args.save_kappa,
              "fixed_cost": args.fixed_cost}

    hold, pop = build()
    y = (hold["y_true"] == 1).to_numpy()
    p = hold["p_churn"].to_numpy(dtype=float)
    m = hold["MonthlyCharges"].to_numpy(dtype=float)
    R = hold["R"].to_numpy(dtype=float)
    contract = hold["Contract"].to_numpy()
    c_save = params["margin"] * m * R

    S_ref = anchor_s_ref(p, y, params["save_rate"], params["save_kappa"])
    _, s_info = cm.save_rate_model(p, y, params["save_rate"], params["save_kappa"])
    assert abs(S_ref - s_info["s_max"]) < 1e-4, "S_ref anchor drifted from cost_model"

    parity = parity_check(hold, pop, y, p, m, c_save, params, S_ref,
                          args.discount_elasticity)
    print(f"PARITY: grid={{0.2}} reproduces per_customer_rule "
          f"${parity['reproduced_total_cost']:,.2f} / "
          f"{parity['reproduced_offers']} offers "
          f"(bit-exact save rates, c_offer, offer mask) -- OK")

    do_nothing_cost = round(float((y * c_save).sum()), 2)

    lambdas = [LINEAR_REF] + list(SWEEP_LAMBDAS)
    if not any(abs(args.discount_elasticity - lam) < 1e-12 for lam in lambdas):
        lambdas.append(args.discount_elasticity)
    scenarios = [run_scenario(p, y, m, R, contract, c_save, params, S_ref, lam)
                 for lam in lambdas]
    feat = next(sc for sc in scenarios
                if abs(sc["lambda"] - args.discount_elasticity) < 1e-12)
    if params == BASE:
        assert feat["fixed_d"]["0.20"]["total_cost"] == parity["reproduced_total_cost"]
        assert feat["fixed_d"]["0.20"]["offers"] == parity["reproduced_offers"]

    # What ONE uniform discount should we set under the featured lambda?
    rec = uniform_d_sweep(p, y, m, c_save, params, S_ref, args.discount_elasticity)
    row20 = next(r for r in rec["grid"] if abs(r["d"] - D_REF) < 1e-9)
    assert row20["realised_cost"] == feat["fixed_d"]["0.20"]["total_cost"], \
        "fine-sweep d=0.20 row disagrees with the coarse fixed-d row"
    assert row20["expected_cost"] == feat["fixed_d"]["0.20"]["expected_cost"], \
        "fine-sweep d=0.20 row disagrees with the coarse fixed-d row"
    lam_table = []
    for lam in UNIFORM_D_LAMBDAS:
        sw = uniform_d_sweep(p, y, m, c_save, params, S_ref, lam)
        lam_table.append({"lambda": lam,
                          "argmin_expected_d": sw["argmin_expected"]["d"],
                          "argmin_expected_cost": sw["argmin_expected"]["expected_cost"],
                          "plateau_within_band": sw["plateau_within_band"]})
    locals_ = [row for row in lam_table if 4.0 <= row["lambda"] <= 7.0]
    lo = max(row["plateau_within_band"][0] for row in locals_)
    hi = min(row["plateau_within_band"][1] for row in locals_)
    robust = ({"plateau_intersection_lambda_4_to_7": [lo, hi],
               "pick": round((lo + hi) / 2, 2)} if lo <= hi
              else {"plateau_intersection_lambda_4_to_7": None, "pick": None})

    print(f"\nAnchor: S_ref = {S_ref:.4f}  (mean s | holdout churners at "
          f"d={D_REF} equals --save-rate {args.save_rate}; identical to "
          f"cost_model's s_max, cap {'BINDS' if S_ref >= 1.0 else 'not binding'})")
    print(f"Response scale S(d) by lambda (s = min(S*(1-p)^kappa, 1), "
          f"kappa={args.save_kappa:g}):")
    print(f"{'lam':>5}" + "".join(f"{f'S({d:.2f})':>10}" for d in
                                  (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)))
    for sc in scenarios:
        print(f"{sc['lambda']:>5g}"
              + "".join(f"{sc['S_at'][f'{d:.2f}']:>10.3f}"
                        for d in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)))

    print(f"\nPer-customer d*(p) vs fixed d=0.2 (lambda sweep; realised = true "
          f"labels, expected = model view):")
    print(f"{'lam':>5}{'offers':>8}{'mean d*':>9}{'interior%':>11}"
          f"{'realised $':>12}{'expected $':>12}{'d-spend $':>11}"
          f"{'d-real':>9}{'d-expec':>9}")
    for sc in scenarios:
        per, diag = sc["per_customer_d"], sc["diagnostics"]
        print(f"{sc['lambda']:>5g}{per['offers']:>8}{per['mean_d_offered']:>9.3f}"
              f"{100 * diag['share_interior']:>10.1f}%{per['total_cost']:>12,.0f}"
              f"{per['expected_cost']:>12,.0f}{per['discount_spend_nominal']:>11,.0f}"
              f"{sc['vs_fixed_0.2']['realised_delta']:>+9,.0f}"
              f"{sc['vs_fixed_0.2']['expected_delta']:>+9,.0f}")

    print(f"\nFixed-d comparison at featured lam={args.discount_elasticity:g} "
          f"(decision rule unchanged: offer iff L_offer(d) < L_skip):")
    print(f"{'policy':>8}{'offers':>8}{'realised $':>12}{'expected $':>12}"
          f"{'E[saves]':>10}{'d-spend $':>11}")
    for d in FIXED_DS:
        row = feat["fixed_d"][f"{d:.2f}"]
        print(f"{d:>8.2f}{row['offers']:>8}{row['total_cost']:>12,.0f}"
              f"{row['expected_cost']:>12,.0f}{row['expected_saves']:>10.1f}"
              f"{row['discount_spend_nominal']:>11,.0f}")
    per = feat["per_customer_d"]
    print(f"{'d*(p)':>8}{per['offers']:>8}{per['total_cost']:>12,.0f}"
          f"{per['expected_cost']:>12,.0f}{per['expected_saves']:>10.1f}"
          f"{per['discount_spend_nominal']:>11,.0f}")
    print(f"{'none':>8}{0:>8}{do_nothing_cost:>12,.0f}{do_nothing_cost:>12,.0f}"
          f"{0.0:>10.1f}{0.0:>11,.0f}")

    print(f"\nFine uniform-d sweep at lam={args.discount_elasticity:g} "
          f"(what ONE discount to set; policy: offer iff L_offer(d) < L_skip):")
    print(f"{'d':>6}{'offers':>8}{'expected':>11}{'realised':>11}"
          f"{'E[saves]':>10}{'d-spend':>10}{'s|churn':>9}")
    for i, r in enumerate(rec["grid"]):
        if i % 5 == 0 or r is rec["argmin_expected"]:
            tag = "  <- expected argmin" if r is rec["argmin_expected"] else ""
            print(f"{r['d']:>6.2f}{r['offers']:>8}{r['expected_cost']:>11,.0f}"
                  f"{r['realised_cost']:>11,.0f}{r['expected_saves']:>10.1f}"
                  f"{r['discount_spend']:>10,.0f}{r['mean_s_churners']:>9.3f}{tag}")
    ae, ar = rec["argmin_expected"], rec["argmin_realised_in_sample"]
    gain = row20["expected_cost"] - ae["expected_cost"]
    print(f"argmin expected d={ae['d']:.2f} (${ae['expected_cost']:,.0f}; "
          f"${gain:,.0f} below the shipped d=0.20); realised argmin "
          f"d={ar['d']:.2f} (in-sample on 297 rows, not a decision criterion)")
    print(f"decision-equivalent plateau (within ${PLATEAU_BAND:,.0f}): "
          f"d in [{rec['plateau_within_band'][0]:.2f}, "
          f"{rec['plateau_within_band'][1]:.2f}]")
    print("lambda-sensitivity of the argmin: "
          + ", ".join(f"lam={r['lambda']:g}->d={r['argmin_expected_d']:.2f}"
                      for r in lam_table))
    if robust["pick"] is not None:
        print(f"robust pick inside every lam-in-[4,7] plateau: "
              f"d={robust['pick']:.2f} (intersection [{lo:.2f}, {hi:.2f}])")

    print(f"\nd*(p) by predicted-risk bin (lam={args.discount_elasticity:g}) "
          f"-- the hump check:")
    print(f"{'p bin':>12}{'n':>5}{'offered':>9}{'mean d*':>9}")
    for row in feat["d_star_by_p_bin"]:
        md = row["mean_d_star"]
        print(f"{row['p_bin']:>12}{row['n']:>5}{row['offered']:>9}"
              f"{(f'{md:.3f}' if md is not None else '-'):>9}")

    print(f"\nd* by contract among offered (lam={args.discount_elasticity:g}) "
          f"-- value enters via R:")
    print(f"{'contract':>16}{'n':>5}{'mean d*':>9}{'mean R':>8}{'mean c_save':>13}")
    for row in feat["d_star_by_contract"]:
        print(f"{row['contract']:>16}{row['offered']:>5}{row['mean_d_star']:>9.3f}"
              f"{row['mean_R_months']:>8.1f}{row['mean_c_save']:>13,.0f}")

    arr = feat["_arrays"]
    mid = (p >= 0.15) & (p < 0.6) & arr["offer"]
    print(f"\nInterior check (lam={args.discount_elasticity:g}): "
          f"{int((mid & arr['interior']).sum())}/{int(mid.sum())} offered "
          f"mid-p (0.15<=p<0.6) customers have interior d* "
          f"(0 < d* < {D_MAX}, s < 1)")
    f = feat["foc_check"]
    if f["n_checked"]:
        print(f"FOC check: sign test {f['sign_pass']}/{f['n_checked']}, "
              f"bisection root within one grid step "
              f"{f['bisect_match_within_grid_step']}/{f['n_checked']} "
              f"(max |root - grid d*| = {f['max_abs_diff_root_vs_grid']})")
    if feat["corr_d_star_R_interior"] is not None:
        print(f"corr(d*, R | interior) = {feat['corr_d_star_R_interior']}, "
              f"corr(d*, m | interior) = {feat['corr_d_star_m_interior']} "
              f"-- FOC predicts depth rides on R, not m")

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    payload = {
        "note": "Scenario simulation: the response surface s(d,p) and lambda are "
                "ASSUMED (no treatment arm in the Telco data). Read every d* as "
                "'optimal under the assumed surface', never as an estimate.",
        "params": {**params, "d_ref": D_REF, "d_max": D_MAX, "grid_step": 0.01,
                   "featured_lambda": args.discount_elasticity,
                   "fixed_d_comparison": list(FIXED_DS)},
        "parity_regression": parity,
        "anchor": {"S_ref": round(S_ref, 6),
                   "definition": "mean s among holdout churners at d_ref equals "
                                 "save_rate; identical to cost_model's s_max",
                   "cap_binding": bool(S_ref >= 1.0),
                   "caveat": "the anchor peeks at holdout labels (kept for "
                             "bit-parity with cost_model)"},
        "do_nothing_realised_cost": do_nothing_cost,
        "scenarios": [{k: v for k, v in sc.items() if not k.startswith("_")}
                      for sc in scenarios],
        "uniform_d_recommendation": {
            "featured_lambda": args.discount_elasticity,
            "shipped_d": D_REF,
            **rec,
            "expected_gain_of_argmin_over_shipped": round(gain, 2),
            "implied_mean_s_churners_at_argmin": ae["mean_s_churners"],
            "lambda_sensitivity": lam_table,
            **robust,
            "verdict": (
                f"Under the committed lam={args.discount_elasticity:g} belief the "
                f"expected-cost optimum is d={ae['d']:.2f} (${gain:,.0f} below the "
                f"shipped 0.20), but every d in "
                f"[{rec['plateau_within_band'][0]:.2f}, "
                f"{rec['plateau_within_band'][1]:.2f}] is within "
                f"${PLATEAU_BAND:,.0f} -- decision-equivalent. The realised argmin "
                f"(d={ar['d']:.2f}) disagrees; it is in-sample on 297 rows and is not "
                f"a decision criterion. "
                + (f"Robust to lam in [4,7]: d={robust['pick']:.2f} sits inside "
                   f"every plateau. " if robust["pick"] is not None else "")
                + f"The d knob is worth <$300 on this holdout; measuring lam/s and "
                f"calibrating p dominate."),
        },
        "caveats": [
            "Scenario simulation: s(d,p) = S(d)*(1-p)^kappa with "
            "S(d) = S_ref*(1-exp(-lam*d))/(1-exp(-lam*0.2)) is ASSUMED. Neither "
            "lam nor the shape is estimated from data -- conclusions are "
            "conditional on lam (hence the required sweep) and on the form.",
            "S_ref is anchored on holdout churners (peeks at holdout labels) to "
            "stay bit-compatible with cost_model's s_max; moving the anchor to "
            "training/OOF rows is a separate, unbundled improvement.",
            "s is capped at 1; where the cap binds there is no marginal "
            "response, so d* stops at the cap (diagnostics.at_cap_s_equals_1).",
            "Realised totals use true holdout labels (in-sample illustration on "
            "297 rows); expected totals are the decision-theoretic view. The "
            "per-customer d* policy is optimal in expectation by construction -- "
            "realised deltas can flip on holdout noise.",
            "Fixed-d columns other than 0.20 depend on lam through S(d); only "
            "d=0.20 is the lambda-independent parity anchor.",
            "Jev probabilities are uncalibrated; s(d,p) consumes p, so "
            "miscalibration propagates into both the offer decision and the "
            "discount depth.",
            "The interior optimum is independent of m and F (they cancel in the "
            "marginal condition): discount depth is driven by p and remaining "
            "tenure R -- customer value enters through R.",
        ],
    }
    (out / "discount_curve_experiment.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")
    make_figure(out, scenarios, args.discount_elasticity, p, contract, S_ref,
                do_nothing_cost, rec)
    print(f"\nArtifacts: {out}/discount_curve_experiment.json, "
          f"{out}/discount_curve.png")
    print("All numbers are scenario simulation under the assumed response "
          "surface -- conclusions are driven by the assumed lambda.")


if __name__ == "__main__":
    main()
