#!/usr/bin/env python3
"""Generate all figures and equation SVGs for report/paper.html.

Reads the dataset, churn_model_artifacts/ (metrics.json, predictions.csv) and
the Jev baseline predictions; writes PNG figures + SVG equations to
report/figures/. Run after a full churn_model.py run.

Equations are rendered with matplotlib mathtext as SVG paths (svg.fonttype=
"path"), so the HTML->PDF conversion needs no network fonts or JS.
"""
from pathlib import Path

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_curve

from churn_model import (CAT_COLS, FEATURES, JEV_DIR, SEED, as_category,
                         business_gain, elkan_threshold, gain_matrix,
                         impute_total_charges, load_and_coerce)

ROOT = Path(__file__).parent
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
    "legend.fontsize": 9, "figure.dpi": 150, "savefig.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "path",
})
STAY, CHURN = "#1f77b4", "#d62728"

# ---------------------------------------------------------------- data ----
df, _ = load_and_coerce()
holdout_ids = set(json.loads(
    (JEV_DIR / "sample.json").read_text(encoding="utf-8"))["customer_ids"])
hold = impute_total_charges(df[df["customerID"].isin(holdout_ids)],
                            "zero", allow_drop=False)[0]
train = impute_total_charges(df[~df["customerID"].isin(holdout_ids)],
                             "zero", allow_drop=True)[0]
full = pd.concat([train, hold])

metrics = json.loads(
    (ROOT / "churn_model_artifacts" / "metrics.json").read_text(encoding="utf-8"))
pred = pd.read_csv(ROOT / "churn_model_artifacts" / "predictions.csv")
jev = pd.read_csv(JEV_DIR / "predictions.csv")
imp = pd.read_csv(ROOT / "churn_model_artifacts" / "feature_importance.csv")

y_hold = pred["y_true"].to_numpy()
p_cal = pred["p_churn"].to_numpy()
OFFER, VALUE, PS = 30.0, 600.0, 0.3
T_TUNED = metrics["threshold"]["cv_tuned"]["hgb"]
T_ELKAN = metrics["threshold"]["elkan_closed_form"]

# ---------------------------------------------------- fig 1: class balance
counts = full["churn"].value_counts()
fig, ax = plt.subplots(figsize=(4.2, 2.9))
bars = ax.bar(["Retained (No)", "Churned (Yes)"],
              [counts[0], counts[1]], color=[STAY, CHURN], width=0.55)
for b, n in zip(bars, [counts[0], counts[1]]):
    ax.text(b.get_x() + b.get_width() / 2, n + 60,
            f"{n:,} ({n / len(full):.1%})", ha="center", fontsize=9)
ax.set_ylabel("Customers")
ax.set_ylim(0, counts.max() * 1.18)
ax.set_title(f"Target distribution (n = {len(full):,}, churn rate "
             f"{full['churn'].mean():.1%})")
fig.tight_layout()
fig.savefig(OUT / "fig1_class_balance.png")
plt.close(fig)

# ------------------------------------------- fig 2: churn by service feature
panels = [("Contract", ["Month-to-month", "One year", "Two year"]),
          ("InternetService", ["DSL", "Fiber optic", "No"]),
          ("OnlineSecurity", ["Yes", "No", "No internet service"]),
          ("TechSupport", ["Yes", "No", "No internet service"])]
fig, axs = plt.subplots(2, 2, figsize=(8.6, 5.6))
for ax, (col, order) in zip(axs.ravel(), panels):
    grp = full.groupby(col, observed=True)["churn"].agg(["count", "mean"])
    vals = [grp.loc[k, "mean"] for k in order]
    ns = [int(grp.loc[k, "count"]) for k in order]
    ax.bar(range(len(order)), vals, color="#4c72b0", width=0.6)
    for i, (v, n) in enumerate(zip(vals, ns)):
        ax.text(i, v + 0.012, f"{v:.1%}\n(n={n:,})", ha="center", fontsize=8)
    ax.axhline(full["churn"].mean(), ls="--", lw=1, color="gray",
               label=f"overall {full['churn'].mean():.1%}")
    ax.set_xticks(range(len(order)), order, fontsize=8.5)
    ax.set_ylim(0, 0.52)
    ax.set_ylabel("Churn rate")
    ax.set_title(col)
    ax.legend(frameon=False, loc="upper right")
fig.suptitle("Churn rate by service subscription", y=1.0)
fig.tight_layout()
fig.savefig(OUT / "fig2_churn_by_service.png")
plt.close(fig)

# ------------------------------------- fig 3: numeric features + redundancy
fig, axs = plt.subplots(2, 2, figsize=(8.6, 5.8))
for ax, col in zip(axs.ravel()[:3], ["tenure", "MonthlyCharges", "TotalCharges"]):
    for val, color, lab in [(0, STAY, "retained"), (1, CHURN, "churned")]:
        ax.hist(full.loc[full["churn"] == val, col], bins=30, density=True,
                alpha=0.55, color=color, label=lab)
    ax.set_xlabel(col)
    ax.set_ylabel("density")
    ax.set_title(f"{col} distribution by churn outcome")
    ax.legend(frameon=False)
ax = axs.ravel()[3]
prod = full["tenure"] * full["MonthlyCharges"]
ax.scatter(prod, full["TotalCharges"], c=np.where(full["churn"] == 1, CHURN, STAY),
           s=2, alpha=0.2, lw=0)
lim = [0, max(prod.max(), full["TotalCharges"].max()) * 1.02]
ax.plot(lim, lim, color="k", lw=0.8, ls="--")
ax.set_xlim(lim), ax.set_ylim(lim)
ax.set_xlabel("tenure x MonthlyCharges")
ax.set_ylabel("TotalCharges")
ax.set_title("TotalCharges vs tenure x MonthlyCharges")
fig.tight_layout()
fig.savefig(OUT / "fig3_numeric.png")
plt.close(fig)

# ------------------------------------------ fig 4: calibration (raw vs cal)
X_tr, X_ho = as_category(train[FEATURES]), as_category(hold[FEATURES])
raw = HistGradientBoostingClassifier(
    categorical_features="from_dtype", class_weight="balanced",
    random_state=SEED).fit(X_tr, train["churn"])
p_raw = raw.predict_proba(X_ho)[:, 1]

fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.6))
ax = axs[0]
ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")  # once, not per-series
for p, name, color in [(p_raw, "raw (class-weighted)", "#7f7f7f"),
                       (p_cal, "isotonic-calibrated", CHURN)]:
    edges = np.linspace(0, 1, 11)
    centers, accs, confs = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.sum() >= 5:
            centers.append((lo + hi) / 2)
            accs.append(y_hold[m].mean())
            confs.append(p[m].mean())
    ax.plot(confs, accs, "o-", color=color, ms=4, label=name)
ax.set_xlabel("Predicted probability (bin mean)")
ax.set_ylabel("Observed churn rate (bin)")
ax.set_title("Reliability diagram (holdout)")
ax.legend(frameon=False, loc="upper left")
ax = axs[1]
ax.hist(p_raw, bins=30, alpha=0.55, color="#7f7f7f", label="raw")
ax.hist(p_cal, bins=30, alpha=0.55, color=CHURN, label="calibrated")
ax.set_xlabel("Predicted churn probability")
ax.set_ylabel("customers")
ax.set_title("Score distributions (holdout)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig5_calibration.png")
plt.close(fig)

# ------------------------------------------------- fig 5: ROC vs Jev (297)
common = pred.merge(jev[["customerID", "p_churn"]].rename(
    columns={"p_churn": "p_jev"}), on="customerID")
fig, ax = plt.subplots(figsize=(4.8, 4.0))
for p, name, color in [(common["p_churn"].to_numpy(),
                        "HGB calibrated (ours)", CHURN),
                       (common["p_jev"].to_numpy(),
                        "Jev zero-shot LLM", STAY)]:
    fpr, tpr, _ = roc_curve(common["y_true"].to_numpy(), p)
    auc_v = metrics["vs_jev_common"]["ours" if "ours" in name else "jev"]["roc_auc"]
    ax.plot(fpr, tpr, color=color, lw=1.8,
            label=f"{name}, AUC = {auc_v:.3f}")
ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="chance")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title(f"ROC on {len(common)} common holdout IDs")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "fig4_roc.png")
plt.close(fig)

# ----------------------------------------------- fig 6: permutation import.
imp_sorted = imp.sort_values("neg_log_loss_importance")
fig, ax = plt.subplots(figsize=(6.8, 5.2))
ax.barh(imp_sorted["feature"], imp_sorted["neg_log_loss_importance"],
        xerr=imp_sorted["std"], color="#4c72b0", height=0.62,
        error_kw=dict(lw=0.8, ecolor="#555"))
ax.set_xlabel("Permutation importance (loss increase, neg log loss)")
ax.set_title("Feature importance on holdout (R = 10 repeats)")
fig.tight_layout()
fig.savefig(OUT / "fig6_importance.png")
plt.close(fig)

# ------------------------------------------- fig 7: profit vs threshold
grid = np.unique(np.concatenate([np.linspace(0.005, 0.995, 197),
                                 [0.5, T_TUNED, T_ELKAN]]))
curve = [business_gain(y_hold, (p_cal >= t).astype(int), OFFER, VALUE, PS)
         for t in grid]
base_all = business_gain(y_hold, np.ones_like(y_hold), OFFER, VALUE, PS)
base_none = business_gain(y_hold, np.zeros_like(y_hold), OFFER, VALUE, PS)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(grid, curve, lw=2, color="#222", label=r"$\pi(t)$")
ax.axhline(base_all, color="gray", ls=":",
           label=f"intervene-all: ${base_all:,.0f}")
for t, lab, c in [(0.5, "default 0.5", STAY),
                  (T_TUNED, f"CV-tuned {T_TUNED:.4f}", "#2ca02c"),
                  (T_ELKAN, f"Elkan {T_ELKAN:.4f}", "#9467bd")]:
    v = business_gain(y_hold, (p_cal >= t).astype(int), OFFER, VALUE, PS)
    ax.axvline(t, color=c, ls="--", lw=1.2, label=f"{lab}: ${v:,.0f}")
# intervene-none is the t->1 limit of the curve itself: mark it, don't float text
ax.plot([1.0], [base_none], "x", color="gray", ms=8, mew=2,
        label=f"intervene-none: ${base_none:,.0f} (t -> 1)")
ax.set_xlim(-0.02, 1.05)
ax.set_xlabel("Decision threshold on calibrated P(churn)")
ax.set_ylabel("Business profit on holdout ($)")
ax.set_title(f"Profit vs threshold (c = {OFFER:.0f}, v = {VALUE:.0f}, "
             f"p_s = {PS})")
ax.legend(frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "fig7_profit.png")
plt.close(fig)

# --------------------------------------------- fig 8: scenario sensitivity
sweep = metrics["scenario_sweep"]
g30 = {(r["offer_cost"], r["churn_value"]): r for r in sweep if r["p_save"] == PS}
offers_ax = [10, 30, 50]
values_ax = [200, 600, 1000]
thr = np.array([[g30[(o, v)]["elkan_threshold"] for v in values_ax]
                for o in offers_ax])
prof = np.array([[g30[(o, v)]["profit@elkan"] for v in values_ax]
                 for o in offers_ax])
ps_rows = sorted([r for r in sweep if r["offer_cost"] == OFFER
                  and r["churn_value"] == VALUE], key=lambda r: r["p_save"])
ps = [r["p_save"] for r in ps_rows]
ps_thr = [r["elkan_threshold"] for r in ps_rows]
ps_prof = [r["profit@elkan"] for r in ps_rows]

fig, axs = plt.subplots(2, 2, figsize=(8.6, 6.4))
for ax, M, title, fmt, cmap in [
        (axs[0][0], thr, "Elkan threshold t* (p_s = 0.3)", "{:.3f}", "viridis"),
        (axs[0][1], prof, "Holdout profit at t*, USD (p_s = 0.3)", "{:+,.0f}", "RdYlGn")]:
    im = ax.imshow(M, cmap=cmap, aspect="auto")
    ax.set_xticks(range(3), [f"${v:.0f}" for v in values_ax])
    ax.set_yticks(range(3), [f"${o:.0f}" for o in offers_ax])
    ax.set_xlabel("churn value v")
    ax.set_ylabel("offer cost c")
    cmap_obj = plt.get_cmap(cmap)
    norm = plt.Normalize(M.min(), M.max())
    for i in range(3):
        for j in range(3):
            rgba = cmap_obj(norm(M[i, j]))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center",
                    fontsize=9, color="white" if lum < 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
ax = axs[1][0]
ax.plot(ps, ps_thr, "o-", color="#9467bd")
for x, y_ in zip(ps, ps_thr):
    ax.annotate(f"{y_:.3f}", (x, y_), textcoords="offset points",
                xytext=(4, 5), fontsize=8)
ax.set_xlabel("save probability $p_s$")
ax.set_ylabel("Elkan threshold t*")
ax.set_title("Threshold vs retention efficacy\n(c = 30, v = 600)")
ax = axs[1][1]
ax.plot(ps, ps_prof, "o-", color="#2ca02c")
ax.axhline(0, color="k", lw=0.8, ls="--")
for x, y_ in zip(ps, ps_prof):
    ax.annotate(f"${y_:+,.0f}", (x, y_), textcoords="offset points",
                xytext=(4, 5), fontsize=8)
ax.set_xlabel("save probability $p_s$")
ax.set_ylabel("holdout profit ($)")
ax.set_title("Profit vs retention efficacy\n(c = 30, v = 600)")
fig.tight_layout()
fig.savefig(OUT / "fig8_sensitivity.png")
plt.close(fig)

# ------------------------------------------------------- equation SVGs ----
EQUATIONS = {
    "eq_decision.svg": (
        r"$\mathrm{intervene} \;\Leftrightarrow\; \hat{p}\, g_{\mathrm{TP}} "
        r"+ (1-\hat{p})\, g_{\mathrm{FP}} \;\geq\; \hat{p}\, g_{\mathrm{FN}} "
        r"+ (1-\hat{p})\, g_{\mathrm{TN}}$"),
    "eq_elkan.svg": (
        r"$t^{*} \;=\; \frac{g_{\mathrm{TN}} - g_{\mathrm{FP}}}"
        r"{g_{\mathrm{TP}} - g_{\mathrm{FN}} - g_{\mathrm{FP}} + g_{\mathrm{TN}}}$"),
    "eq_elkan_inst.svg": r"$t^{*} \;=\; \frac{c}{v\,(1 + p_{s})}$",
    "eq_classweight.svg": r"$w_j \;=\; \frac{n}{K \cdot n_j}$",
    "eq_isotonic.svg": (
        r"$f^{*} \;=\; \mathrm{argmin}_{f} \; \sum_{i=1}^{n} "
        r"\left( y_i - f(s_i) \right)^{2}$"),
    "eq_brier.svg": (
        r"$\mathrm{Brier} \;=\; \frac{1}{N} \sum_{i=1}^{N} "
        r"\left( \hat{p}_i - y_i \right)^{2}$"),
    "eq_ece.svg": (
        r"$\mathrm{ECE} \;=\; \sum_{b=1}^{B} \frac{n_b}{N} "
        r"\left| \mathrm{acc}(b) - \mathrm{conf}(b) \right|$"),
    "eq_tunedobj.svg": (
        r"$t^{*} \;=\; \mathrm{argmax}_{t} \; \frac{1}{K} "
        r"\sum_{k=1}^{K} \pi^{(k)}(t)$"),
    "eq_profit.svg": (
        r"$\pi(t) \;=\; \sum_{i:\, \hat{p}_i \geq t} \left[ y_i (p_{s} v - c) "
        r"- (1 - y_i)\, c \right] \; - \; \sum_{i:\, \hat{p}_i < t} y_i\, v$"),
    "eq_permimp.svg": (
        r"$\mathrm{PI}_{j} \;=\; s(f, \mathcal{D}) \;-\; \frac{1}{R} "
        r"\sum_{r=1}^{R} s\left(f, \mathcal{D}_{r,j}\right)$"),
    "eq_auc.svg": (
        r"$\mathrm{AUC} \;=\; \frac{\sum_{i \in \mathcal{P}} r_i \;-\; "
        r"M(M+1)/2}{M\, N}$"),
}
for fname, tex in EQUATIONS.items():
    try:
        fig = plt.figure(figsize=(0.5, 0.5))
        fig.text(0.5, 0.5, tex, fontsize=13, ha="center", va="center")
        fig.savefig(OUT / fname, bbox_inches="tight", pad_inches=0.06,
                    transparent=True)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        print(f"EQUATION RENDER FAILED {fname}: {exc}")

# --------------------------------------------------- table number dumps ---
print("\n=== numbers for paper tables ===")
print("imbalance:", json.dumps(metrics["imbalance"]["hgb_plain_vs_weighted@0.5"]))
print("selection:", json.dumps(metrics["model_selection"]))
print("calibration:", json.dumps(metrics["calibration"]["per_model"]))
ops = {"intervene-none": (np.zeros_like(y_hold)),
       "intervene-all": (np.ones_like(y_hold)),
       "default 0.5": (p_cal >= 0.5).astype(int),
       f"Elkan {T_ELKAN:.4f}": (p_cal >= T_ELKAN).astype(int),
       f"CV-tuned {T_TUNED:.4f}": (p_cal >= T_TUNED).astype(int)}
for k, yh in ops.items():
    tp = int(((yh == 1) & (y_hold == 1)).sum())
    fp = int(((yh == 1) & (y_hold == 0)).sum())
    fn = int(((yh == 0) & (y_hold == 1)).sum())
    print(f"op {k}: offers={int(yh.sum())} TP={tp} FP={fp} FN={fn} "
          f"recall={tp / (tp + fn):.3f} "
          f"profit=${business_gain(y_hold, yh, OFFER, VALUE, PS):,.0f}")
print("vs_jev ours:", json.dumps(metrics["vs_jev_common"]["ours"]))
print("vs_jev jev:", json.dumps(metrics["vs_jev_common"]["jev"]))
print("threshold range:", metrics["threshold"]["elkan_threshold_range_across_scenarios"])
print("prefit demo:", metrics["threshold"]["prefit_on_holdout_WRONG_demo"])
print("holdout @0.5:", json.dumps(metrics["holdout_metrics"]["@0.5"]))
print("holdout @tuned:", json.dumps(metrics["holdout_metrics"]["@tuned"]))
print("\nFigures + equations written to", OUT)
