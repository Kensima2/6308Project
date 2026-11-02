#!/usr/bin/env python3
"""Sweep logistic-regression variants for churn accuracy and log every result (GPU).

Each stage reuses the batched CUDA optimiser in torch_lr.py, so dozens of
configurations are fitted simultaneously instead of one at a time.

  stage 1  features {raw, engineered} x C grid x l1_ratio {0, 0.5, 1} x class weighting
  stage 2  neighbour-churn feature (built per fold from training labels only), k grid
  stage 3  bootstrap-bagged logistic regression at the best configuration so far
  stage 4  gradient-boosted reference model, to measure the non-linear headroom

Everything is scored by out-of-fold accuracy on the 6,743 rows outside the fixed
300-row holdout, with the threshold chosen by accuracy (never a cost model).
Stage 4 is a reference point, not a candidate: if a boosted tree cannot beat plain
logistic regression, the remaining error is label noise rather than model capacity.

Usage:
  python experiments_accuracy.py            # full sweep -> lr_artifacts/experiments.csv
  python experiments_accuracy.py --quick    # narrower C grid, skip stages 3-4
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from churn_lr_torch import (ARTIFACTS, THRESHOLD_GRID, best_accuracy_threshold,
                            cross_fitted_calibration, encoder_and_matrix)
from telco_data import (CLEAN_CSV, ID, POSITIVE, TARGET, add_features,
                        conflicting_duplicate_ids, holdout_ids)
from torch_lr import BatchedLogisticRegression, knn_churn_feature, resolve_device

COLUMNS = ["stage", "features", "knn_k", "bag", "class_weight", "l1_ratio", "C", "calibration",
           "n_features", "oof_best_threshold", "oof_best_accuracy", "oof_accuracy_at_0.5",
           "oof_roc_auc", "oof_brier", "oof_log_loss", "seconds"]


def training_frame(csv: str = str(CLEAN_CSV)) -> tuple[dict[str, pd.DataFrame], np.ndarray,
                                                       dict[str, pd.DataFrame], np.ndarray]:
    """Feature frames and labels for train (holdout excluded, conflicts dropped) and holdout."""
    cleaned = pd.read_csv(csv)
    holdout = set(holdout_ids())
    conflicts = set(conflicting_duplicate_ids(cleaned))
    train = cleaned[~cleaned[ID].isin(holdout)]
    train = train[~train[ID].isin(conflicts)].reset_index(drop=True)
    test = cleaned[cleaned[ID].isin(holdout)].reset_index(drop=True)

    def build(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
        base = frame.drop(columns=[ID, TARGET])
        return {"raw": base, "engineered": add_features(base)}

    train_frames, test_frames = build(train), build(test)
    return (train_frames, train[TARGET].eq(POSITIVE).astype(int).to_numpy(),
            test_frames, test[TARGET].eq(POSITIVE).astype(int).to_numpy())


def _bag_weights(bags: int, n: int, seed: int) -> np.ndarray:
    """Bootstrap counts per replicate; a single row of ones when not bagging."""
    if bags == 1:
        return np.ones((1, n))
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=bags).astype(float)


def oof_for_jobs(frames: dict[str, pd.DataFrame], y: np.ndarray, jobs: list[dict], folds: int,
                 device: torch.device, seed: int = 42) -> np.ndarray:
    """Out-of-fold probabilities for every job, shape (n_samples, n_jobs).

    Jobs are grouped by (feature set, neighbour k) and every model inside a group is
    fitted in a single batched CUDA call per fold. Encoders, neighbour features and
    the fold split itself are all rebuilt per fold, so nothing leaks across folds.
    """
    oof = np.full((len(y), len(jobs)), np.nan)
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    groups = sorted({(job["features"], job.get("knn_k", 0)) for job in jobs})
    for fold, (train_idx, test_idx) in enumerate(splitter.split(y, y)):
        y_fold = y[train_idx]
        for features, knn_k in groups:
            source = frames[features]
            train_frame = source.iloc[train_idx].reset_index(drop=True)
            test_frame = source.iloc[test_idx].reset_index(drop=True)
            encoder = encoder_and_matrix(train_frame)[0].fit(train_frame)
            if knn_k:
                reference = encoder.transform(train_frame, device, torch.float32)
                train_frame = train_frame.copy()
                test_frame = test_frame.copy()
                train_frame["knn_churn"] = knn_churn_feature(
                    reference, y_fold, reference, k=knn_k, exclude_self=True, device=device)
                test_frame["knn_churn"] = knn_churn_feature(
                    reference, y_fold, encoder.transform(test_frame, device, torch.float32),
                    k=knn_k, device=device)
                encoder = encoder_and_matrix(train_frame)[0].fit(train_frame)

            indices = [i for i, job in enumerate(jobs)
                       if job["features"] == features and job.get("knn_k", 0) == knn_k]
            # Expand each job into its bag replicates: the library takes one entry per
            # *model*, so bagging is just more rows in the same batched fit.
            cs, l1_ratios, weight_rows, owners = [], [], [], []
            for i in indices:
                w = _bag_weights(jobs[i].get("bag", 1), len(y_fold), seed + fold + i)
                if jobs[i].get("class_weight") == "balanced":
                    class_counts = np.bincount(y_fold, minlength=2)
                    w = w * (len(y_fold) / (2.0 * np.maximum(class_counts, 1)))[y_fold][None, :]
                for row in w:
                    cs.append(jobs[i]["c"])
                    l1_ratios.append(jobs[i].get("l1_ratio", 0.0))
                    weight_rows.append(row)
                    owners.append(i)

            model = BatchedLogisticRegression(
                cs=cs, l1_ratios=l1_ratios, class_weight=[None] * len(cs),
                sample_weight=np.vstack(weight_rows),
                max_iter=4000, tol=1e-12, device=device, dtype=torch.float64).fit(
                encoder.transform(train_frame, device, torch.float64), y_fold)

            proba = model.predict_proba(encoder.transform(test_frame, device, torch.float64))
            for i in indices:
                columns = [j for j, owner in enumerate(owners) if owner == i]
                oof[test_idx, i] = proba[:, columns].mean(axis=1)
    return oof


def score_jobs(oof: np.ndarray, y: np.ndarray, jobs: list[dict], seconds: float,
               seed: int = 42) -> list[dict]:
    """Accuracy-picked threshold per job, with cross-fitted calibration options."""
    rows = []
    for i, job in enumerate(jobs):
        for calibration in ("none", "sigmoid", "isotonic"):
            p = oof[:, i] if calibration == "none" else cross_fitted_calibration(
                y, oof[:, i], calibration, seed=seed)
            threshold, best = best_accuracy_threshold(y, p, THRESHOLD_GRID)
            rows.append({
                **{k: job.get(k) for k in ["features", "knn_k", "bag", "class_weight",
                                           "l1_ratio", "n_features"]},
                "C": job["c"], "calibration": calibration,
                "oof_best_threshold": threshold,
                "oof_best_accuracy": round(best, 4),
                "oof_accuracy_at_0.5": round(float(accuracy_score(y, p > 0.5)), 4),
                "oof_roc_auc": round(float(roc_auc_score(y, p)), 4),
                "oof_brier": round(float(brier_score_loss(y, p)), 4),
                "oof_log_loss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 4),
                "seconds": round(seconds / len(jobs), 1),
            })
    return rows


def reference_gbm(frame: pd.DataFrame, y: np.ndarray, label: str) -> dict:
    """Gradient boosting with native categoricals: the non-linear headroom check."""
    data = frame.copy()
    for column in data.columns:
        if not pd.api.types.is_numeric_dtype(data[column]):
            data[column] = data[column].astype("category")
    model = HistGradientBoostingClassifier(categorical_features="from_dtype", max_iter=400,
                                           learning_rate=0.06, random_state=0)
    oof = cross_val_predict(model, data, y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                            method="predict_proba", n_jobs=-1)[:, 1]
    threshold, best = best_accuracy_threshold(y, oof, THRESHOLD_GRID)
    return {"stage": 4, "features": f"{label} (HistGradientBoosting reference, not a logistic model)",
            "knn_k": None, "bag": None, "class_weight": None, "l1_ratio": None, "C": None,
            "calibration": None, "n_features": int(data.shape[1]),
            "oof_best_threshold": threshold, "oof_best_accuracy": round(best, 4),
            "oof_accuracy_at_0.5": round(float(accuracy_score(y, oof > 0.5)), 4),
            "oof_roc_auc": round(float(roc_auc_score(y, oof)), 4),
            "oof_brier": round(float(brier_score_loss(y, oof)), 4),
            "oof_log_loss": round(float(log_loss(y, np.clip(oof, 1e-6, 1 - 1e-6))), 4),
            "seconds": None}


def jsonable(value):
    """numpy scalars -> python scalars, NaN -> None, so results serialise cleanly."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ARTIFACTS / "experiments.csv"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--quick", action="store_true", help="narrower grid, skip stages 3-4")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = resolve_device(args.device)
    c_values = [0.03, 0.3, 3.0] if args.quick else [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    train_frames, y_train, test_frames, y_test = training_frame()
    sizes = {name: frame.shape[1] for name, frame in train_frames.items()}
    print(f"device {device} | train {len(y_train)} | holdout {len(y_test)} | features {sizes}\n")

    rows: list[dict] = []

    # ---- stage 1: feature set x C x penalty mix x class weighting
    jobs = [{"features": name, "c": c, "l1_ratio": ratio, "class_weight": weight,
             "bag": 1, "knn_k": 0, "n_features": sizes[name]}
            for name in ("raw", "engineered")
            for c in c_values
            for ratio in (0.0, 0.5, 1.0)
            for weight in (None, "balanced")]
    start = time.perf_counter()
    oof = oof_for_jobs(train_frames, y_train, jobs, args.folds, device, args.seed)
    elapsed = time.perf_counter() - start
    stage1 = score_jobs(oof, y_train, jobs, elapsed, args.seed)
    for row in stage1:
        row["stage"] = 1
    rows += stage1
    best1 = max(stage1, key=lambda r: r["oof_best_accuracy"])
    print(f"stage 1: {len(jobs)} configs / {args.folds} folds in {elapsed:.1f}s | "
          f"best {best1['oof_best_accuracy']:.4f} ({best1['features']}, C={best1['C']}, "
          f"l1={best1['l1_ratio']}, cw={best1['class_weight']}, cal={best1['calibration']})")

    top = sorted([r for r in stage1 if r["features"] == best1["features"]
                  and r["calibration"] == best1["calibration"]],
                 key=lambda r: -r["oof_best_accuracy"])[:3]
    pairs = [{"features": r["features"], "c": r["C"], "l1_ratio": r["l1_ratio"],
              "class_weight": r["class_weight"], "n_features": r["n_features"] + 1} for r in top]

    # ---- stage 2: neighbour-churn feature
    knn_jobs = [{**pair, "bag": 1, "knn_k": k} for pair in pairs for k in (10, 25, 50)]
    start = time.perf_counter()
    oof_knn = oof_for_jobs(train_frames, y_train, knn_jobs, args.folds, device, args.seed)
    elapsed = time.perf_counter() - start
    stage2 = score_jobs(oof_knn, y_train, knn_jobs, elapsed, args.seed)
    for row in stage2:
        row["stage"] = 2
    rows += stage2
    best2 = max(stage2, key=lambda r: r["oof_best_accuracy"])
    print(f"stage 2: neighbour feature best {best2['oof_best_accuracy']:.4f} (k={best2['knn_k']}, "
          f"C={best2['C']}, l1={best2['l1_ratio']}, cw={best2['class_weight']}, "
          f"cal={best2['calibration']}) in {elapsed:.1f}s")

    if not args.quick:
        # ---- stage 3: bagged logistic regression at the best configuration so far
        best_pair = max(best1, best2, key=lambda r: r["oof_best_accuracy"])
        bag_jobs = [{"features": best_pair["features"], "c": best_pair["C"],
                     "l1_ratio": best_pair["l1_ratio"], "class_weight": best_pair["class_weight"],
                     "knn_k": best_pair["knn_k"] or 0, "bag": bags,
                     "n_features": best_pair["n_features"]}
                    for bags in (8, 32)]
        start = time.perf_counter()
        oof_bag = oof_for_jobs(train_frames, y_train, bag_jobs, args.folds, device, args.seed)
        elapsed = time.perf_counter() - start
        stage3 = score_jobs(oof_bag, y_train, bag_jobs, elapsed, args.seed)
        for row in stage3:
            row["stage"] = 3
        rows += stage3
        best3 = max(stage3, key=lambda r: r["oof_best_accuracy"])
        print(f"stage 3: bagged best {best3['oof_best_accuracy']:.4f} (bag={best3['bag']}, "
              f"cal={best3['calibration']}) in {elapsed:.1f}s")

        # ---- stage 4: non-linear reference models
        rows.append(reference_gbm(train_frames["raw"], y_train, "raw"))
        rows.append(reference_gbm(train_frames["engineered"], y_train, "engineered"))
        print(f"stage 4: gradient-boosted reference best "
              f"{max(r['oof_best_accuracy'] for r in rows if r['stage'] == 4):.4f}")

    table = pd.DataFrame(rows)[COLUMNS].sort_values("oof_best_accuracy", ascending=False)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    logistic = table[table["stage"] < 4]
    reference = table[table["stage"] == 4]
    best = logistic.iloc[0]
    (out.parent / "experiments_summary.json").write_text(json.dumps({
        "n_train": int(len(y_train)), "device": str(device),
        "configs_evaluated": int(len(table)),
        "best_logistic": {k: jsonable(best[k]) for k in COLUMNS},
        "gbm_reference_best": round(float(reference["oof_best_accuracy"].max()), 4)
        if len(reference) else None,
        "ceiling_note": ("Boosted reference models run on the same folds. When they fail to beat "
                         "logistic regression the remaining error is label noise, not model capacity."),
    }, indent=2), encoding="utf-8")

    print("\nTop configurations by out-of-fold accuracy:")
    print(table.head(12).to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
