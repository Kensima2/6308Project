#!/usr/bin/env python3
"""Phase 3: cross-fitted calibration bake-off for the two LR arms.

Inputs are the Phase 2 OOF probabilities (already out-of-fold). Calibration is
cross-fitted a second time: a 5-fold split of the OOF rows fits the calibrator
on four folds and predicts the held-out one, so no evaluation row is used to
fit the map it is scored with.

    python experiments_calibration.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             brier_score_loss, log_loss, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

from experiments_bakeoff import best_accuracy_threshold, ece

SEED = 42
FOLDS = 5
SRC = Path("bakeoff_artifacts/ablate_lr_mean.npz")
OUT = Path("bakeoff_artifacts")


class Platt:
    """Logistic (Platt) scaling, same Newton fit as Track B's _Platt."""

    def __init__(self) -> None:
        self.a_, self.b_ = 1.0, 0.0

    def fit(self, p: np.ndarray, y: np.ndarray, iterations: int = 200) -> "Platt":
        z = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
        design = np.column_stack([z, np.ones_like(z)])
        w = np.array([1.0, 0.0])
        for _ in range(iterations):
            q = 1.0 / (1.0 + np.exp(-design @ w))
            grad = design.T @ (q - y)
            hessian = (design * (q * (1 - q))[:, None]).T @ design + 1e-9 * np.eye(2)
            w -= np.linalg.solve(hessian, grad)
        self.a_, self.b_ = float(w[0]), float(w[1])
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        z = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
        return 1.0 / (1.0 + np.exp(-(self.a_ * z + self.b_)))


def fit_calibrator(method: str, p: np.ndarray, y: np.ndarray):
    if method == "sigmoid":
        return Platt().fit(p, y)
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)


def cross_fitted(y: np.ndarray, p: np.ndarray, method: str,
                 folds: int = FOLDS, seed: int = SEED) -> np.ndarray:
    out = np.empty_like(p)
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for tr, va in splitter.split(p.reshape(-1, 1), y):
        out[va] = fit_calibrator(method, p[tr], y[tr]).predict(p[va])
    return out


def score(y: np.ndarray, p: np.ndarray) -> dict:
    t, acc_t = best_accuracy_threshold(y, p)
    pred = (p > 0.5).astype(int)
    return {
        "n": int(len(y)),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "accuracy@0.5": round(float(accuracy_score(y, pred)), 4),
        "balanced@0.5": round(float(balanced_accuracy_score(y, pred)), 4),
        "log_loss": round(float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15))), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "ece": round(float(ece(y, p)), 4),
        "mean_p": round(float(p.mean()), 4),
        "t*": t,
        "accuracy@t*": round(acc_t, 4),
    }


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        if m.any():
            xs.append(float(p[m].mean()))
            ys.append(float(y[m].mean()))
            ns.append(int(m.sum()))
    return xs, ys, ns


def main() -> None:
    data = np.load(SRC)
    y = data["y"]
    arms = {"untreated": data["untreated"], "balanced": data["balanced"]}
    methods = ("raw", "sigmoid", "isotonic")
    base_rate = float(y.mean())
    print(f"n={len(y)} base_rate={base_rate:.4f}")
    print(f"{'arm/method':<20} {'AUC':>7} {'acc@.5':>7} {'bal@.5':>7} "
          f"{'logloss':>8} {'Brier':>7} {'ECE':>7} {'mean_p':>7} {'t*':>6} {'acc@t*':>7}")
    print("-" * 96)

    results, calibrated = {}, {}
    for arm, p_raw in arms.items():
        for method in methods:
            p = p_raw if method == "raw" else cross_fitted(y, p_raw, method)
            key = f"{arm}/{method}"
            calibrated[key] = p
            results[key] = score(y, p)
            r = results[key]
            print(f"{key:<20} {r['roc_auc']:>7.4f} {r['accuracy@0.5']:>7.4f} "
                  f"{r['balanced@0.5']:>7.4f} {r['log_loss']:>8.4f} {r['brier']:>7.4f} "
                  f"{r['ece']:>7.4f} {r['mean_p']:>7.4f} {r['t*']:>6.3f} {r['accuracy@t*']:>7.4f}")

    # full-OOF Platt parameters reveal how far each arm is from calibrated
    platt = {}
    for arm, p_raw in arms.items():
        m = Platt().fit(p_raw, y)
        platt[arm] = {"a": round(m.a_, 4), "b": round(m.b_, 4)}

    payload = {"n": int(len(y)), "base_rate": round(base_rate, 4),
               "folds": FOLDS, "seed": SEED, "source": str(SRC),
               "platt_full_oof": platt, "results": results}
    (OUT / "calibration_lr.json").write_text(json.dumps(payload, indent=2) + "\n")
    np.savez_compressed(OUT / "calibration_lr_oof.npz", y=y, **calibrated)

    # reliability figure: one panel per arm
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    colors = {"raw": "#888888", "sigmoid": "#1f77b4", "isotonic": "#d62728"}
    for ax, arm in zip(axes, arms):
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
        for method in methods:
            p = calibrated[f"{arm}/{method}"]
            xs, ys, _ = reliability(y, p)
            ax.plot(xs, ys, "o-", ms=3.5, lw=1.2, color=colors[method], label=method)
        ax.set_title(f"{arm} (base rate {base_rate:.3f})")
        ax.set_xlabel("mean predicted probability")
        ax.set_ylabel("observed churn rate")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "calibration_lr.png", dpi=160)
    plt.close(fig)
    print(f"wrote {OUT/'calibration_lr.json'}, .npz and .png")
    print("Platt full-OOF:", platt)


if __name__ == "__main__":
    main()
