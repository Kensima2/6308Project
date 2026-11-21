#!/usr/bin/env python3
"""Phase 5 figures for the unified report.

Reads only the committed artifacts (`artifacts/`, `bakeoff_artifacts/`,
`jev_baseline_artifacts/`) and writes six PNGs to `artifacts/figures/`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
OUT = ART / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, RED, GREEN, GRAY = "#1f5fa8", "#c0392b", "#2e7d32", "#777777"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "figure.dpi": 170, "savefig.dpi": 170,
                     "axes.spines.top": False, "axes.spines.right": False})


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        if m.any():
            xs.append(float(p[m].mean()))
            ys.append(float(y[m].mean()))
            ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def pretty(name: str) -> str:
    if name.startswith("cat__"):
        feature, _, level = name[5:].partition("_")
        return f"{feature}={level}"
    return name.replace("num__", "").replace("_", " ")


def fig_churn_by_service(metrics: dict) -> None:
    rates = metrics["service_churn_rates"]
    panels = [
        ("Contract", ["Month-to-month", "One year", "Two year"]),
        ("InternetService", ["Fiber optic", "DSL", "No"]),
        ("OnlineSecurity", ["No", "Yes", "No internet service"]),
        ("TechSupport", ["No", "Yes", "No internet service"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.4))
    for ax, (col, order) in zip(axes.ravel(), panels):
        vals = [rates[col].get(k, np.nan) for k in order]
        colors = [RED if v == max(vals) else BLUE for v in vals]
        bars = ax.bar(range(len(order)), vals, color=colors, width=0.62)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([k.replace(" ", "\n", 1) for k in order], fontsize=8)
        ax.set_ylim(0, max(vals) * 1.22)
        ax.set_ylabel("churn rate")
        ax.set_title(col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.03,
                    f"{v:.1%}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Churn rate by service configuration (all 7,043 customers)", y=0.98)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_churn_by_service.png", bbox_inches="tight")
    plt.close(fig)


def fig_calibration(metrics: dict) -> None:
    oof = np.load(ROOT / "bakeoff_artifacts" / "calibration_lr_oof.npz")
    y_oof = oof["y"]
    hold = pd.read_csv(ART / "holdout_predictions.csv")
    y_hold, p_hold = hold.y_true.to_numpy(), hold.p_churn.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    ece_oof_raw = metrics["calibration"]["oof_raw"]["ece"]
    ece_oof_sig = metrics["calibration"]["oof_cross_fitted_sigmoid"]["ece"]
    ece_hold = metrics["holdout"]["metrics"]["probabilities"]["ece"]
    for ax, (title, y, series) in zip(axes, [
        ("OOF (n=6,705)", y_oof, [
            (f"raw (ECE {ece_oof_raw:.3f})", oof["balanced/raw"], GRAY),
            (f"sigmoid (ECE {ece_oof_sig:.3f})", oof["balanced/sigmoid"], BLUE),
        ]),
        ("Holdout (n=300)", y_hold, [
            (f"calibrated (ECE {ece_hold:.3f})", p_hold, BLUE),
        ]),
    ]):
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
        for label, p, color in series:
            xs, ys, _ = reliability(y, p)
            ax.plot(xs, ys, "o-", ms=3.5, lw=1.2, color=color, label=label)
        ax.set_title(title)
        ax.set_xlabel("mean predicted probability")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("observed churn rate")
    fig.suptitle("Reliability: class weighting is a logit shift, Platt removes it", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_calibration.png", bbox_inches="tight")
    plt.close(fig)


def fig_threshold(metrics: dict) -> None:
    t_star = metrics["threshold"]["oof_tuned"]
    t_elkan = metrics["threshold"]["elkan_closed_form"]
    c = pd.read_csv(ART / "threshold_curve_oof.csv")
    c = c[c.threshold <= 0.45].copy()
    lo = min(c.realized_profit.min(), c.expected_profit.min()) / 1000
    hi = max(c.realized_profit.max(), c.expected_profit.max()) / 1000
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(c.threshold, c.expected_profit / 1000, lw=1.6, color=BLUE,
            label="expected profit (model)")
    ax.step(c.threshold, c.realized_profit / 1000, where="post", lw=1.0,
            color=GRAY, label="realised profit (OOF)")
    ax.axvline(t_star, color=GREEN, ls="--", lw=1.2,
               label=f"shipped {t_star:.3f}")
    ax.axvline(t_elkan, color=RED, ls=":", lw=1.2,
               label=f"Elkan {t_elkan:.4f}")
    ax.set_xlim(0, 0.45)
    ax.set_ylim(lo - 4, hi + 7)
    ax.set_xlabel("decision threshold on calibrated P(churn)")
    ax.set_ylabel("OOF profit ($k)")
    ax.set_title("The cost matrix puts the optimum well below 0.5")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax.text(0.02, lo + 2, "0.5 is off the chart", fontsize=8, color=GRAY)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_threshold.png", bbox_inches="tight")
    plt.close(fig)


def fig_importance() -> None:
    perm = pd.read_csv(ART / "permutation_importance.csv").head(10).iloc[::-1]
    coef = pd.read_csv(ART / "coefficients.csv")
    coef = coef.reindex(coef.coefficient.abs().sort_values(ascending=False).index).head(10).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    axes[0].barh([pretty(f) for f in perm.feature], perm.mean_auc_drop,
                 xerr=perm["std"], color=BLUE, height=0.62,
                 error_kw={"elinewidth": 0.8, "capsize": 2})
    axes[0].set_xlabel("mean ROC-AUC drop (20 permutations)")
    axes[0].set_title("Permutation importance (300-row holdout)")
    colors = [RED if v > 0 else BLUE for v in coef.coefficient]
    axes[1].barh([pretty(f) for f in coef.feature], coef.coefficient,
                 color=colors, height=0.62)
    axes[1].axvline(0, color="black", lw=0.6)
    axes[1].set_xlabel("standardised coefficient")
    axes[1].set_title("Elastic-net coefficients")
    for ax in axes:
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_importance.png", bbox_inches="tight")
    plt.close(fig)


def fig_roc() -> None:
    ours = pd.read_csv(ART / "holdout_predictions.csv")
    jev = pd.read_csv(ROOT / "jev_baseline_artifacts" / "predictions.csv")
    m = ours.merge(jev[["customerID", "p_churn", "pred"]], on="customerID",
                   suffixes=("", "_jev"))
    y = m.y_true.to_numpy()
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for label, p, color in [("ours (calibrated LR)", m.p_churn.to_numpy(), BLUE),
                            ("Jev zero-shot", m.p_churn_jev.to_numpy(), GRAY)]:
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, lw=1.8, color=color,
                label=f"{label}  AUC {roc_auc_score(y, p):.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.7)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(f"ROC on the {len(m)} common holdout IDs")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_roc_vs_jev.png", bbox_inches="tight")
    plt.close(fig)


def fig_policy(metrics: dict) -> None:
    h = metrics["holdout"]
    t_star = metrics["threshold"]["oof_tuned"]
    t_elkan = metrics["threshold"]["elkan_closed_form"]
    labels = ["intervene\nnone", "default\n0.5", f"shipped\n{t_star:.3f}",
              f"Elkan\n{t_elkan:.4f}", "intervene\nall"]
    vals = [h["baselines"]["intervene_none"], h["profit"]["0.5"], h["profit"]["tuned"],
            h["profit"]["elkan"], h["baselines"]["intervene_all"]]
    colors = [GRAY, RED, GREEN, GREEN, GRAY]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    bars = ax.bar(range(len(labels)), np.array(vals) / 1000, color=colors, width=0.62)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("holdout profit ($k)")
    ax.set_title("Same model, same 300 customers: the threshold decides the money",
                 pad=14)
    top = max(vals) / 1000
    ax.set_ylim(min(0, min(vals) / 1000) - 0.4, top * 1.18)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v / 1000 + top * 0.03,
                f"${v/1000:,.1f}k" if v else "\\$0", ha="center", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_policy_profit.png", bbox_inches="tight")
    plt.close(fig)


def fig_equations() -> None:
    """Transparent equation PNGs for the HTML deck (the PPTX one is inline)."""
    tex = (r"$\min_{w,b}\;\frac{1}{n}\sum_i \ell(y_i,\sigma(x_i^{T}w+b))"
           r"+\frac{1}{2C}\left[(1-\rho)||w||_2^2+2\rho|w|_1\right]$")
    fig = plt.figure(figsize=(10, 1.0))
    fig.text(0.5, 0.5, tex, fontsize=22, ha="center", va="center",
             color="#16324f")
    fig.savefig(OUT / "eq_enet.png", dpi=300, bbox_inches="tight",
                transparent=True)
    plt.close(fig)


def main() -> None:
    metrics = json.loads((ART / "metrics.json").read_text())
    fig_churn_by_service(metrics)
    fig_calibration(metrics)
    fig_threshold(metrics)
    fig_importance()
    fig_roc()
    fig_policy(metrics)
    fig_equations()
    for p in sorted(OUT.glob("*.png")):
        print(f"{p.name}: {p.stat().st_size/1024:.1f} KB")


if __name__ == "__main__":
    main()
