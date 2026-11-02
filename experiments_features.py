#!/usr/bin/env python3
"""Feature-extension experiments for the CUDA logistic-regression pipeline.

Goal: push the *honest* OOF accuracy of the tuned logistic regression
(config: engineered features, elastic net C=0.1, l1_ratio=0.5, balanced weights)
beyond the shipped 0.8104 by adding candidate features on top of
`telco_data.add_features`. Protocol is identical to `churn_lr_torch.py`:
same 6,705 training rows (holdout + label-conflicting duplicates excluded),
same StratifiedKFold(5, seed=42) folds, encoders fitted per fold, threshold and
calibration chosen on out-of-fold predictions only. The holdout is never touched
here, so variants are compared paired on identical folds.

Candidate features (all label-blind):
  num_addons         count of the 6 paid add-on services
  protection_count   count of the 4 protective add-ons
  fiber_no_support   fibre optic with zero protective add-ons
  streaming_only     has streaming, zero protective add-ons
  monthly_per_service  MonthlyCharges / num_services (price pressure)
  charge_gap_ratio   charge_gap / (tenure x MonthlyCharges + 1) (normalised price-change signal)
  family_anchor      Partner and Dependents both Yes
  senior_x_m2m       SeniorCitizen x month-to-month

Usage:  python experiments_features.py            # variant comparison
        python experiments_features.py --grid     # + C/l1_ratio grid on the best variant
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from churn_lr_torch import ARTIFACTS, evaluate_oof, oof_probabilities
from telco_data import (ID, SERVICES, TARGET, add_features, clean,
                        conflicting_duplicate_ids, holdout_ids, load_raw)
from torch_lr import resolve_device

BASELINE_OOF_ACC = 0.8104  # shipped model, same folds


def extra_features(x: pd.DataFrame) -> pd.DataFrame:
    """Candidate columns appended to `add_features` output. Nothing reads Churn."""
    x = x.copy()
    protection = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
    x["num_addons"] = (x[SERVICES] == "Yes").sum(axis=1)
    x["protection_count"] = (x[protection] == "Yes").sum(axis=1)
    x["fiber_no_support"] = ((x["is_fiber"] == 1)
                             & (x["protection_count"] == 0)).astype(int)
    x["streaming_only"] = (((x["StreamingTV"] == "Yes") | (x["StreamingMovies"] == "Yes"))
                           & (x["protection_count"] == 0)).astype(int)
    x["monthly_per_service"] = x["MonthlyCharges"] / x["num_services"].clip(lower=1)
    x["charge_gap_ratio"] = x["charge_gap"] / (x["MonthlyCharges"] * x["tenure"] + 1.0)
    x["family_anchor"] = ((x["Partner"] == "Yes")
                          & (x["Dependents"] == "Yes")).astype(int)
    x["senior_x_m2m"] = x["SeniorCitizen"] * x["is_m2m"]
    return x


GROUPS = {
    "V0_baseline (add_features only)": [],
    "V1_addon_dose": ["num_addons", "protection_count"],
    "V2_unprotected_fiber": ["fiber_no_support", "streaming_only"],
    "V3_price_pressure": ["monthly_per_service", "charge_gap_ratio"],
    "V4_demographics": ["family_anchor", "senior_x_m2m"],
    "V5_all_extras": ["num_addons", "protection_count", "fiber_no_support",
                      "streaming_only", "monthly_per_service", "charge_gap_ratio",
                      "family_anchor", "senior_x_m2m"],
}
CONFIG = {"c": 0.1, "l1_ratio": 0.5, "class_weight": "balanced",
          "max_iter": 4000, "tol": 1e-12, "bag": 1, "knn_k": 0}


def summary(y: np.ndarray, evals: dict, n_features: int) -> dict:
    return {"n_features": n_features,
            "oof_raw_accuracy": evals["raw"]["accuracy"],
            "oof_sigmoid_accuracy": evals["sigmoid"]["accuracy"],
            "oof_sigmoid_threshold": evals["sigmoid"]["threshold"],
            "oof_roc_auc": evals["raw"]["roc_auc"],
            "oof_log_loss_sigmoid": evals["sigmoid"]["log_loss"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", action="store_true",
                        help="after the variant comparison, sweep C/l1_ratio on the best variant")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default=str(ARTIFACTS / "features_experiments.json"))
    args = parser.parse_args()
    device = resolve_device(args.device)
    started = time.perf_counter()

    cleaned, _ = clean(load_raw())
    ids = set(holdout_ids())
    train = cleaned.loc[~cleaned[ID].isin(ids)]
    train = train[~train[ID].isin(conflicting_duplicate_ids(cleaned))].reset_index(drop=True)
    y = train[TARGET].eq("Yes").astype(int).to_numpy()
    print(f"train rows {len(train)} (holdout + conflicts excluded), device {device}")

    base = add_features(train.drop(columns=[ID, TARGET]))
    results: dict = {"protocol": {"folds": 5, "seed": 42, "config": CONFIG,
                                  "baseline_oof_accuracy": BASELINE_OOF_ACC},
                     "variants": {}}

    best_name, best_acc = None, -1.0
    for name, extras in GROUPS.items():
        frame = base.join(extra_features(base)[extras]) if extras else base
        oof = oof_probabilities(frame, y, CONFIG, 5, device, seed=42)
        evals = evaluate_oof(y, oof)
        results["variants"][name] = summary(y, evals, len(frame.columns))
        acc = results["variants"][name]["oof_sigmoid_accuracy"]
        results["variants"][name]["delta_vs_baseline"] = round(acc - BASELINE_OOF_ACC, 4)
        print(f"{name:<34} raw={evals['raw']['accuracy']:.4f} "
              f"sigmoid={evals['sigmoid']['accuracy']:.4f} "
              f"auc={evals['raw']['roc_auc']:.4f} (delta {acc - BASELINE_OOF_ACC:+.4f})")
        if acc > best_acc:
            best_name, best_acc = name, acc

    if args.grid:
        results["grid"] = {}
        frame = base.join(extra_features(base)[GROUPS[best_name]]) if GROUPS[best_name] else base
        print(f"\ngrid on {best_name}:")
        for c in (0.05, 0.1, 0.2, 0.3):
            for l1r in (0.3, 0.5, 0.7):
                cfg = {**CONFIG, "c": c, "l1_ratio": l1r}
                oof = oof_probabilities(frame, y, cfg, 5, device, seed=42)
                evals = evaluate_oof(y, oof)
                key = f"C={c},l1={l1r}"
                results["grid"][key] = {
                    "oof_raw_accuracy": evals["raw"]["accuracy"],
                    "oof_sigmoid_accuracy": evals["sigmoid"]["accuracy"],
                    "oof_roc_auc": evals["raw"]["roc_auc"]}
                print(f"  {key:<14} raw={evals['raw']['accuracy']:.4f} "
                      f"sigmoid={evals['sigmoid']['accuracy']:.4f} "
                      f"auc={evals['raw']['roc_auc']:.4f}")

    results["best_variant"] = best_name
    results["seconds"] = round(time.perf_counter() - started, 1)
    out = Path(args.out)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {out}  ({results['seconds']}s)")


if __name__ == "__main__":
    main()
