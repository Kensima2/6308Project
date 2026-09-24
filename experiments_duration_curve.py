#!/usr/bin/env python3
"""Duration enters the retention response surface (scenario simulation).

`experiments_discount_curve.py` made the save rate respond to discount depth d
but not duration h: S(d) has no h, so a 1-month and a 24-month discount save
at the same rate while costing d*h*m.  Handing h to the optimiser therefore
collapses every offer to h = 1 -- same effect, 1/h of the giveaway (measured
below: 100% of offers at h = 1 and a fictitious ~$16k expected saving).  Same
disease as before: a lever must enter the response surface before it can be
optimised.

Fix: give duration its own saturating factor with its own elasticity mu,

    s(d, h, p) = S_ref * g_d(d) * g_h(h) * (1 - p)**kappa
    g_d(d)     = (1 - exp(-lam*d)) / (1 - exp(-lam*0.2))     (unchanged)
    g_h(h)     = (1 - exp(-mu*h))  / (1 - exp(-mu*6))

Anchored at (d_ref, h_ref) = (0.2, 6): g_d(0.2) = g_h(6) = 1, so s(0.2, 6, p)
is bit-identical to cost_model's curve and the parity regression survives
(joint grid = {(0.2, 6)} reproduces per_customer_rule $78,731.88 / 180 offers
exactly).

Structure this buys (verified numerically): the joint FOCs imply the
equi-marginal split condition d*dlog(g_d)/dd = h*dlog(g_h)/dh, and since
u/(exp(u)-1) is strictly decreasing it closes to  lam*d* = mu*h*  -- the
depth/duration SPLIT is customer-independent (a belief about lam:mu), while
the DOSE x = d**h* is the personal part (driven by (p, R); m and F cancel in
the joint FOCs, as they did for d alone).

What this is and is NOT -- the framing the caveats enforce:
  * It IS the fix for the h-degeneracy: the optimiser no longer convulses on
    h; joint (d*, h*) solutions are interior.
  * It is NOT "the answer for how long".  Two mandated caveats:
    (1) multiplicative separability is an UNTESTED zero-interaction
        assumption (d2 log s / dd dh = 0): duration's effect is a fixed
        multiplier independent of depth.  Real offer responses likely
        interact (a token discount over many months may be worthless; depth
        may need duration to work).  It is more load-bearing than the
        (1-p)^kappa separability because it determines the entire
        depth-duration tradeoff -- the universal split IS this assumption.
    (2) branch semantics are untouched: a "save" still credits the full
        remaining tenure R regardless of offer shape -- a 1-month save and a
        24-month save are worth the same c_save, and contract re-commitment
        (h months locked, which would make h raise the SAVED branch's value,
        not just its cost) is not modelled.  That branch structure, not this
        response surface, is what would make "how long" a real question.
  * The product form is NOT a generalisation of the dose model s ~ G(d*h):
    the two classes intersect only at power-law responses (Pexider's
    equation), so choosing between them is a substantive modelling decision.
    Under the dose model only the total dose is identified and the (d, h)
    split is pure convention.
  * Belief parameters now number four (S_ref target, kappa, lam, mu); the
    split rides on lam:mu, the dose on (p, R).  Each degeneracy fix has
    added one unmeasurable parameter, so the honest deliverable is the
    lam x mu scenario library below, never an "optimal configuration".

Usage: python experiments_duration_curve.py
Writes cost_model_artifacts/duration_curve_experiment.json and duration_curve.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cost_model as cm
import experiments_discount_curve as dc

H_REF = 6                                  # anchor duration (shipped --months)
H_MAX = 24                                 # grid upper bound, months
GRID_D = dc.GRID                           # 0 .. 0.50 step 0.01
GRID_H = np.arange(1, H_MAX + 1, dtype=float)   # 1 .. 24 integer months
LAMBDAS = (2.0, 5.0, 10.0)                 # depth elasticity (as before)
MUS = (0.05, 1.0 / 6.0, 0.5, 1.0)          # duration elasticity sweep
FEATURED = (5.0, 1.0 / 6.0)                # symmetric saturation: lam*d_ref = mu*h_ref = 1
BASE = dict(dc.BASE)                       # cost params stay at the shipped defaults


def g_h(h, mu):
    """Duration response factor; mu <= 0 is the linear no-saturation limit.

    Ratio computed before use, so h = H_REF yields exactly 1 (bit-parity at
    the anchor point).
    """
    h = np.asarray(h, dtype=float)
    if mu <= 0.0:
        return h / H_REF
    num = 1.0 - np.exp(-mu * h)
    den = 1.0 - np.exp(-mu * H_REF)
    return num / den


def s_surface(D, H, p, kappa, S_ref, lam, mu):
    """s(d, h, p) on grids D (Gd,), H (Gh,) -> (n, Gd, Gh), capped at 1."""
    gd = dc.S_of_d(D, 1.0, lam)
    gh = g_h(H, mu)
    w = ((1.0 - p) ** kappa)[:, None, None]
    return np.minimum(S_ref * gd[None, :, None] * gh[None, None, :] * w, 1.0)


def _grid_policy(s3, c3, p, c_save, F, D, H):
    """Per-customer grid argmin of L_offer + the offer/skip decision."""
    L = ((1.0 - p)[:, None, None] * c3
         + p[:, None, None] * (s3 * c3 + (1.0 - s3) * (c_save + F)[:, None, None]))
    L_skip = p * c_save
    n = len(p)
    Lf = L.reshape(n, -1)
    j = Lf.argmin(axis=1)
    rows = np.arange(n)
    di, hi = np.unravel_index(j, (len(D), len(H)))
    return {"d": D[di], "h": H[hi], "L_star": Lf[rows, j],
            "s_star": s3.reshape(n, -1)[rows, j],
            "c_star": c3.reshape(n, -1)[rows, j],
            "offer": Lf[rows, j] < L_skip, "L_skip": L_skip}


def _cost_grid(m, F, D, H):
    return D[None, :, None] * H[None, None, :] * m[:, None, None] + F


def joint_optimize(p, m, c_save, params, S_ref, lam, mu, D=GRID_D, H=GRID_H):
    F, kappa = params["fixed_cost"], params["save_kappa"]
    return _grid_policy(s_surface(D, H, p, kappa, S_ref, lam, mu),
                        _cost_grid(m, F, D, H), p, c_save, F, D, H)


def degenerate_optimize(p, m, c_save, params, S_ref, lam):
    """The CURRENT surface (s ignores h) with h handed to the optimiser.

    This is the pathology the fix removes, kept as a labelled reference: it
    is not a world, it is a bug being quantified.
    """
    F, kappa = params["fixed_cost"], params["save_kappa"]
    s2 = np.minimum(dc.S_of_d(GRID_D, S_ref, lam)[None, :]
                    * ((1.0 - p) ** kappa)[:, None], 1.0)
    s3 = np.tile(s2[:, :, None], (1, 1, len(GRID_H)))
    return _grid_policy(s3, _cost_grid(m, F, GRID_D, GRID_H), p, c_save, F,
                        GRID_D, GRID_H)


def policy_summary(name, opt, y, m, c_save, params):
    """Realised (cm.summarize) + expected cost of one (d, h) policy."""
    F = params["fixed_cost"]
    disc = opt["d"] * opt["h"] * m
    li, ls = cm.cost_branches(y, opt["c_star"], c_save, opt["s_star"], F)
    row = cm.summarize(name, opt["offer"], y, c_save, opt["s_star"], F, disc,
                       li, ls)
    row["expected_cost"] = round(float(np.where(opt["offer"], opt["L_star"],
                                                opt["L_skip"]).sum()), 2)
    row["discount_spend_nominal"] = round(float(disc[opt["offer"]].sum()), 2)
    off = opt["offer"]
    for key in ("d", "h"):
        row[f"{key}_median_offered"] = (round(float(np.median(opt[key][off])), 4)
                                        if off.any() else None)
    row["dose_median_offered"] = (round(float(np.median((opt["d"] * opt["h"])[off])), 4)
                                  if off.any() else None)
    return row


def parity_check(hold, pop, y, p, m, c_save, params, S_ref, lam, mu):
    """Joint grid = {(d_ref, h_ref)} must reproduce per_customer_rule exactly."""
    cm_params = {**params, "discount": dc.D_REF, "offer_uses_margin": False}
    ref = cm.run_model(hold, pop, cm_params)
    by = {r["strategy"]: r for r in ref["strategies"]}
    want = by["per_customer_rule"]
    opt = joint_optimize(p, m, c_save, params, S_ref, lam, mu,
                         D=np.array([dc.D_REF]), H=np.array([float(H_REF)]))
    assert np.array_equal(opt["s_star"], ref["per_customer"]["s"]), \
        "s(0.2, 6) is not bit-identical to cost_model's save rates"
    assert np.array_equal(opt["c_star"], ref["per_customer"]["c_offer"]), \
        "c_offer(0.2, 6) is not bit-identical to cost_model"
    assert np.array_equal(opt["offer"], ref["per_customer"]["intervene"]), \
        "offer mask differs from cost_model's per-customer rule"
    F = params["fixed_cost"]
    disc = opt["d"] * opt["h"] * m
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
    return {"grid": [dc.D_REF, H_REF], "S_ref": round(S_ref, 6),
            "cost_model_per_customer_rule": want["total_cost"],
            "reproduced_total_cost": mine["total_cost"],
            "cost_model_offers": want["offers"],
            "reproduced_offers": mine["offers"],
            "bit_exact_save_rates": True, "bit_exact_c_offer": True,
            "bit_exact_offer_mask": True,
            "fixed_ref_expected_cost": round(float(
                np.where(opt["offer"], opt["L_star"], opt["L_skip"]).sum()), 2)}


def cross_check_fixed_h6(p, m, c_save, params, S_ref, lam):
    """The h = H_REF slice of this model must equal the discount-curve run."""
    mine = joint_optimize(p, m, c_save, params, S_ref, lam, 1.0,
                          H=np.array([float(H_REF)]))
    old = dc.optimize(p, m, c_save, params, S_ref, lam)
    assert np.array_equal(mine["offer"], old["offer"]), \
        "fixed-h=6 offer mask drifted vs experiments_discount_curve"
    assert np.array_equal(mine["L_star"], old["L_star"]), \
        "fixed-h=6 expected losses drifted vs experiments_discount_curve"
    return mine


def world_diagnostics(opt, p, R, m, lam, mu):
    """Interior/corner census, split-universality check, dose correlations."""
    d, h, s, off = opt["d"], opt["h"], opt["s_star"], opt["offer"]
    interior = (off & (d > 0.005) & (d < dc.D_MAX - 0.005)
                & (h > 1.5) & (h < H_MAX - 0.5) & (s < 1.0 - 1e-9))
    ratio = lam / mu
    dev = (np.abs(h[interior] - ratio * d[interior]) if interior.any()
           else np.array([]))
    dose = d * h
    ii = np.where(interior)[0]
    corr_R = corr_m = None
    if len(ii) >= 3 and dose[ii].std() > 0:
        if R[ii].std() > 0:
            corr_R = round(float(np.corrcoef(dose[ii], R[ii])[0, 1]), 4)
        if m[ii].std() > 0:
            corr_m = round(float(np.corrcoef(dose[ii], m[ii])[0, 1]), 4)
    return {"offers": int(off.sum()), "interior": int(interior.sum()),
            "at_d_max": int((off & (d >= dc.D_MAX - 1e-9)).sum()),
            "at_h_max": int((off & (h >= H_MAX - 1e-9)).sum()),
            "at_cap_s_equals_1": int((off & (s >= 1.0 - 1e-9)).sum()),
            "split_ratio_lambda_over_mu": round(ratio, 2),
            "split_dev_median_months": (round(float(np.median(dev)), 2)
                                        if dev.size else None),
            "split_share_within_half_month": (round(float((dev <= 0.5 + 1e-9).mean()), 4)
                                              if dev.size else None),
            "corr_dose_R_interior": corr_R, "corr_dose_m_interior": corr_m}


def p_bin_table(opt, p):
    d, h, off = opt["d"], opt["h"], opt["offer"]
    dose = d * h
    rows = []
    for lo in np.arange(0.0, 1.0, 0.1):
        sel = (p >= lo) & (p < lo + 0.1 + 1e-9)
        if not sel.any():
            continue
        o = sel & off
        rows.append({"p_bin": f"[{lo:.1f},{lo + 0.1:.1f})",
                     "n": int(sel.sum()), "offered": int(o.sum()),
                     "d_med": round(float(np.median(d[o])), 3) if o.any() else None,
                     "h_med": round(float(np.median(h[o])), 1) if o.any() else None,
                     "dose_med": round(float(np.median(dose[o])), 2) if o.any() else None})
    return rows


def make_figure(out, feat_opt, feat_lam, feat_mu, library, deg_row, p):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # (1) featured (d*, h*) plane: points should hug the split ray.
    d, h, off = feat_opt["d"], feat_opt["h"], feat_opt["offer"]
    sc = ax1.scatter(d[off], h[off], c=p[off], cmap="viridis", s=18, alpha=0.85)
    ray = np.linspace(0.0, dc.D_MAX, 50)
    ax1.plot(ray, (feat_lam / feat_mu) * ray, "k--", lw=1.2,
             label=f"split ray h=(lam/mu)d = {feat_lam / feat_mu:.0f}d")
    ax1.plot([dc.D_REF], [H_REF], "r*", ms=14,
             label="shipped (0.2, 6) = anchor")
    fig.colorbar(sc, ax=ax1, label="predicted churn p")
    ax1.set_xlabel("discount depth d*")
    ax1.set_ylabel("duration h* (months)")
    ax1.set_title(f"Joint optimum, featured (lam={feat_lam:g}, mu={feat_mu:.3f})")
    ax1.legend(fontsize=7, loc="lower right")

    # (2) the ASSUMED duration factor.
    hh = np.linspace(1, H_MAX, 300)
    for mu in MUS:
        ax2.plot(hh, g_h(hh, mu), lw=1.8, label=f"mu={mu:.3f}")
    ax2.axhline(1.0, color="#d62728", ls=":", lw=1)
    ax2.plot([H_REF], [1.0], "ko", ms=5)
    ax2.annotate("h_ref=6: g_h=1 (anchor)", (H_REF, 1.0),
                 textcoords="offset points", xytext=(8, 6), fontsize=7)
    ax2.set_xlabel("duration h (months)")
    ax2.set_ylabel("g_h(h)")
    ax2.set_title("ASSUMED duration response")
    ax2.legend(fontsize=8)

    # (3) the belief library: expected cost of the joint optimum per (lam, mu).
    mat = np.full((len(LAMBDAS), len(MUS)), np.nan)
    hmed = np.full_like(mat, np.nan)
    for row in library:
        i, k = LAMBDAS.index(row["lambda"]), MUS.index(row["mu"])
        mat[i, k] = row["expected_cost"]
        hmed[i, k] = row["h_median_offered"]
    im = ax3.imshow(mat / 1000, cmap="Blues_r", aspect="auto")
    for i in range(len(LAMBDAS)):
        for k in range(len(MUS)):
            ax3.text(k, i, f"${mat[i, k] / 1000:.1f}k\nh*={hmed[i, k]:.0f}mo",
                     ha="center", va="center", fontsize=8)
    ax3.set_xticks(range(len(MUS)), [f"{mu:.3f}" for mu in MUS])
    ax3.set_yticks(range(len(LAMBDAS)), [f"{lam:g}" for lam in LAMBDAS])
    ax3.set_xlabel("duration elasticity mu")
    ax3.set_ylabel("depth elasticity lam")
    ax3.set_title(f"Belief library: expected cost of (d*, h*)\n"
                  f"(h-free surface: ${deg_row['expected_cost'] / 1000:.1f}k = the bug this fixes)")

    fig.tight_layout()
    fig.savefig(out / "duration_curve.png", dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--featured-lambda", type=float, default=FEATURED[0])
    ap.add_argument("--featured-mu", type=float, default=FEATURED[1])
    ap.add_argument("--out-dir", default="cost_model_artifacts")
    args = ap.parse_args()
    params = BASE
    feat_lam, feat_mu = args.featured_lambda, args.featured_mu

    hold, pop = dc.build()
    y = (hold["y_true"] == 1).to_numpy()
    p = hold["p_churn"].to_numpy(dtype=float)
    m = hold["MonthlyCharges"].to_numpy(dtype=float)
    R = hold["R"].to_numpy(dtype=float)
    contract = hold["Contract"].to_numpy()
    c_save = params["margin"] * m * R
    S_ref = dc.anchor_s_ref(p, y, params["save_rate"], params["save_kappa"])

    parity = parity_check(hold, pop, y, p, m, c_save, params, S_ref,
                          feat_lam, feat_mu)
    print(f"PARITY: joint grid={{(0.2, 6)}} reproduces per_customer_rule "
          f"${parity['reproduced_total_cost']:,.2f} / "
          f"{parity['reproduced_offers']} offers (bit-exact s, c_offer, mask) -- OK")

    # The pathology, quantified (reference only).
    deg = degenerate_optimize(p, m, c_save, params, S_ref, feat_lam)
    deg_row = policy_summary("degenerate_h_free_surface", deg, y, m, c_save, params)
    print(f"\nDegenerate reference (current surface, h optimised): "
          f"{deg_row['offers']} offers, h* median {deg_row['h_median_offered']:.0f} mo, "
          f"expected ${deg_row['expected_cost']:,.0f} -- a fictitious "
          f"${parity['fixed_ref_expected_cost'] - deg_row['expected_cost']:,.0f} "
          f"vs the anchored world; this is why g_h must exist.")

    # Featured world: policies + diagnostics.
    opt = joint_optimize(p, m, c_save, params, S_ref, feat_lam, feat_mu)
    opt6 = cross_check_fixed_h6(p, m, c_save, params, S_ref, feat_lam)
    joint = policy_summary("joint_d_h", opt, y, m, c_save, params)
    at_h6 = policy_summary("d_at_h6", opt6, y, m, c_save, params)
    do_nothing = round(float((y * c_save).sum()), 2)
    diag = world_diagnostics(opt, p, R, m, feat_lam, feat_mu)
    print(f"\nFeatured world (lam={feat_lam:g}, mu={feat_mu:.3f}, symmetric "
          f"saturation lam*d_ref = mu*h_ref = 1):")
    print(f"{'policy':>16}{'offers':>8}{'expected':>11}{'realised':>11}"
          f"{'d* med':>8}{'h* med':>8}{'dose med':>9}")
    for name, row in (("joint (d*, h*)", joint), ("d* at h=6", at_h6)):
        print(f"{name:>16}{row['offers']:>8}{row['expected_cost']:>11,.0f}"
              f"{row['total_cost']:>11,.0f}{row['d_median_offered']:>8.2f}"
              f"{row['h_median_offered']:>8.1f}{row['dose_median_offered']:>9.2f}")
    print(f"{'fixed (0.2, 6)':>16}{parity['reproduced_offers']:>8}"
          f"{parity['fixed_ref_expected_cost']:>11,.0f}"
          f"{parity['reproduced_total_cost']:>11,.0f}{0.2:>8.2f}{6.0:>8.1f}{1.2:>9.2f}")
    print(f"{'do nothing':>16}{0:>8}{do_nothing:>11,.0f}{do_nothing:>11,.0f}"
          f"{'-':>8}{'-':>8}{'-':>9}")
    print(f"split check: ratio lam/mu={diag['split_ratio_lambda_over_mu']:.0f}, "
          f"median |h* - ratio*d*| = {diag['split_dev_median_months']} mo "
          f"(one h-grid step), share within 0.5 mo = "
          f"{diag['split_share_within_half_month']:.0%} over {diag['interior']} "
          f"interior offers")
    print(f"dose correlations among interior: corr(dose, R) = "
          f"{diag['corr_dose_R_interior']}, corr(dose, m) = "
          f"{diag['corr_dose_m_interior']} (composition; m, F cancel in the FOCs)")
    print(f"\n  p bin      n  offered  d* med  h* med  dose med")
    for row in p_bin_table(opt, p):
        dm, hm, xm = row["d_med"], row["h_med"], row["dose_med"]
        print(f"{row['p_bin']:>9}{row['n']:>5}{row['offered']:>9}"
              f"{(f'{dm:.2f}' if dm is not None else '-'):>8}"
              f"{(f'{hm:.0f}' if hm is not None else '-'):>8}"
              f"{(f'{xm:.2f}' if xm is not None else '-'):>9}")

    # The lambda x mu scenario library.
    library = []
    for lam in LAMBDAS:
        o6 = cross_check_fixed_h6(p, m, c_save, params, S_ref, lam)
        h6_row = policy_summary(f"d_at_h6_lam{lam:g}", o6, y, m, c_save, params)
        for mu in MUS:
            o = joint_optimize(p, m, c_save, params, S_ref, lam, mu)
            row = policy_summary(f"joint_lam{lam:g}_mu{mu:.3f}", o, y, m,
                                 c_save, params)
            dg = world_diagnostics(o, p, R, m, lam, mu)
            row.update({"lambda": lam, "mu": mu,
                        "interior": dg["interior"],
                        "split_dev_median_months": dg["split_dev_median_months"],
                        "corr_dose_R_interior": dg["corr_dose_R_interior"],
                        "expected_cost_d_at_h6": h6_row["expected_cost"],
                        "expected_cost_fixed_ref": parity["fixed_ref_expected_cost"]})
            library.append(row)

    print(f"\nlam x mu scenario library -- expected cost of the joint optimum "
          f"(h* median in months):")
    header = f"{'lam':>5}" + "".join(f"{f'mu={mu:.3f}':>16}" for mu in MUS)
    print(header)
    for lam in LAMBDAS:
        cells = ""
        for mu in MUS:
            row = next(r for r in library if r["lambda"] == lam and r["mu"] == mu)
            cell = (f"${row['expected_cost'] / 1000:.1f}k "
                    f"(h={row['h_median_offered']:.0f})")
            cells += f"{cell:>16}"
        print(f"{lam:>5g}{cells}")
    exps = [r["expected_cost"] for r in library]
    policy_gain = parity["fixed_ref_expected_cost"] - joint["expected_cost"]
    print(f"achievable optimum ranges ${min(exps):,.0f}-${max(exps):,.0f} across the "
          f"12 beliefs (spread ${max(exps) - min(exps):,.0f}). At the featured belief, "
          f"freeing (d, h) is worth ${policy_gain:,.0f} over the shipped (0.2, 6) and "
          f"only ${at_h6['expected_cost'] - joint['expected_cost']:,.0f} beyond d* at "
          f"h=6 -- the belief is worth "
          f"{(max(exps) - min(exps)) / max(policy_gain, 1):.0f}x the policy freedom")

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    by_contract = []
    off = opt["offer"]
    for cname in sorted(set(contract.tolist())):
        sel = (contract == cname) & off
        if not sel.any():
            continue
        by_contract.append({"contract": cname, "offered": int(sel.sum()),
                            "d_med": round(float(np.median(opt["d"][sel])), 3),
                            "h_med": round(float(np.median(opt["h"][sel])), 1),
                            "dose_med": round(float(np.median((opt["d"] * opt["h"])[sel])), 2),
                            "mean_R": round(float(R[sel].mean()), 1)})
    payload = {
        "note": "Scenario simulation. This experiment fixes the h-degeneracy "
                "(the optimiser no longer collapses duration) -- it is NOT "
                "'the answer for how long': the branch semantics (save value "
                "independent of offer shape, no re-commitment lock) are the "
                "bigger unfinished question.",
        "params": {**params, "d_ref": dc.D_REF, "h_ref": H_REF,
                   "d_max": dc.D_MAX, "h_max": H_MAX,
                   "featured_lambda": feat_lam, "featured_mu": feat_mu,
                   "lambdas": list(LAMBDAS), "mus": list(MUS)},
        "parity_regression": parity,
        "anchor": {"S_ref": round(S_ref, 6),
                   "definition": "unchanged holdout-churner anchor at "
                                 "(d_ref, h_ref); peeks at holdout labels "
                                 "(kept for bit-parity with cost_model)"},
        "degenerate_reference": deg_row,
        "featured": {"lambda": feat_lam, "mu": feat_mu,
                     "policies": {"joint_d_h": joint, "d_at_h6": at_h6,
                                  "fixed_ref": {"offers": parity["reproduced_offers"],
                                                "expected_cost": parity["fixed_ref_expected_cost"],
                                                "realised_cost": parity["reproduced_total_cost"]},
                                  "do_nothing": do_nothing},
                     "diagnostics": diag, "by_p_bin": p_bin_table(opt, p),
                     "by_contract": by_contract},
        "library": library,
        "caveats": [
            "Multiplicative separability is an UNTESTED zero-interaction "
            "assumption (d2 log s / dd dh = 0): duration's effect is a fixed "
            "multiplier independent of depth. Real offer responses likely "
            "interact (token discount over many months may be worthless; "
            "depth may need duration to work). It is more load-bearing than "
            "the (1-p)^kappa separability because it determines the entire "
            "depth-duration tradeoff -- the universal split h*/d* = lam/mu "
            "IS this assumption.",
            "Branch semantics are NOT fixed: a 'save' still credits the full "
            "remaining tenure R regardless of offer shape -- a 1-month save "
            "and a 24-month save are worth the same c_save. Contract "
            "re-commitment (h months locked, raising the SAVED branch's "
            "value) is not modelled. This experiment makes 'can we save' "
            "sensible in h; 'what a save is worth' is still offer-shape-"
            "independent and is the bigger structural question.",
            "The product form is NOT a generalisation of the dose model "
            "s ~ G(d*h): the classes intersect only at power-law responses "
            "(Pexider's equation). Choosing between them is a substantive "
            "modelling decision; under the dose model only the total dose "
            "is identified and the (d, h) split is pure convention.",
            "Belief parameters now number four (S_ref target, kappa, lam, "
            "mu); the split rides on lam:mu, the dose on (p, R). Each "
            "degeneracy fix has added one unmeasurable parameter -- the "
            "honest deliverable is this lam x mu library, not an optimal "
            "configuration. A depth x duration factorial A/B test (with a "
            "dose-matched arm) is what would identify lam and mu.",
            "Realised totals use true holdout labels (in-sample on 297 "
            "rows); expected totals are the decision-theoretic view.",
            "Jev probabilities are uncalibrated; s(d, h, p) consumes p, so "
            "miscalibration propagates into the offer decision, the depth "
            "and the duration.",
            "h is capped at 24 months on the grid; mu -> 0 degenerates to "
            "the long-shallow corner (mirroring lam -> 0 for depth).",
        ],
    }
    (out / "duration_curve_experiment.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")
    make_figure(out, opt, feat_lam, feat_mu, library, deg_row, p)
    print(f"\nArtifacts: {out}/duration_curve_experiment.json, "
          f"{out}/duration_curve.png")
    print("Scenario simulation under an ASSUMED separable surface: the "
          "appetizer, not the answer for h -- the branch structure is the "
          "main course.")


if __name__ == "__main__":
    main()
