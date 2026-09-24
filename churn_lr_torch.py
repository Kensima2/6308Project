#!/usr/bin/env python3
"""GPU logistic-regression pipeline for Telco churn, tuned for accuracy.

The model is still plain logistic regression; only the implementation moved to
CUDA (see torch_lr.py) so a wide hyper-parameter sweep is cheap. There is
deliberately **no cost-sensitive threshold anywhere**: the decision threshold is
the one that maximises out-of-fold accuracy. Probabilities are calibrated anyway
because the project needs well-behaved scores downstream.

Protocol
--------
* Tuning happens on the 6,705 rows outside the fixed 300-row holdout (the IDs the
  Jev baseline used), with 5-fold stratified CV. The 38 label-conflicting duplicate
  rows are removed first, from the training side only.
* Thresholds and calibrators are chosen on out-of-fold predictions; the holdout is
  scored once, at the end, with everything already frozen.
* Optional `--knn-feature` adds the mean churn rate of each row's k nearest
  training neighbours. It reads only training labels and is rebuilt inside every
  fold, so it stays leak-free.

Usage:
  python churn_lr_torch.py                    # tuned defaults, writes lr_artifacts/
  python churn_lr_torch.py --features raw --c 1.0 --l1-ratio 0
  python churn_lr_torch.py --bag 32 --knn-feature --knn-k 50
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

from telco_data import (CLEAN_CSV, ID, POSITIVE, ROOT, TARGET, add_features, clean,
                        conflicting_duplicate_ids, holdout_ids, load_raw)
from torch_lr import (BatchedLogisticRegression, TorchFeatureEncoder,
                      knn_churn_feature, resolve_device)

ARTIFACTS = ROOT / "lr_artifacts"
JEV_METRICS = ROOT / "jev_baseline_artifacts" / "metrics.json"
THRESHOLD_GRID = np.round(np.arange(0.05, 0.955, 0.005), 3)


# --------------------------------------------------------------------------- metrics
def best_accuracy_threshold(y: np.ndarray, p: np.ndarray,
                            grid: np.ndarray = THRESHOLD_GRID) -> tuple[float, float]:
    """Threshold maximising accuracy; ties resolve to the one nearest 0.5."""
    acc = np.array([accuracy_score(y, p > t) for t in grid])
    best = acc.max()
    ties = np.flatnonzero(acc == best)
    return float(grid[ties[np.argmin(np.abs(grid[ties] - 0.5))]]), float(best)


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "log_loss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 4),
        "precision_churn": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall_churn": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1_churn": round(float(f1_score(y, pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def coverage_curve(y: np.ndarray, p: np.ndarray, threshold: float,
                   steps: np.ndarray = np.arange(0.1, 1.01, 0.05)) -> list[dict]:
    """Accuracy among the most confident share of customers (abstention view)."""
    confidence = np.abs(p - threshold)
    order = np.argsort(-confidence, kind="stable")
    return [{"coverage": round(float(step), 2),
             "n_scored": int(max(1, round(step * len(y)))),
             "accuracy": round(float(accuracy_score(
                 y[order[:max(1, round(step * len(y)))]],
                 p[order[:max(1, round(step * len(y)))]] > threshold)), 4),
             "abstained": int(len(y) - max(1, round(step * len(y))))}
            for step in steps]


def coverage_for_accuracy(curve: list[dict], target: float = 0.90) -> dict | None:
    """Largest share of customers that can be scored while still hitting `target`.

    The remainder are abstained on (no retention decision), which is the only honest
    way to quote a >= 0.90 accuracy figure for this dataset.
    """
    hits = [row for row in curve if row["accuracy"] >= target]
    return max(hits, key=lambda r: r["coverage"]) if hits else None


def subgroups(test: pd.DataFrame, y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    """Accuracy by contract, tenure band, internet service, plus an 'easy' segment."""
    pred = (p > threshold).astype(int)
    groups = {
        "Contract": test["Contract"].astype(str),
        "InternetService": test["InternetService"].astype(str),
        "tenure_band": pd.cut(test["tenure"], [-1, 6, 24, 48, np.inf],
                              labels=["0-6", "7-24", "25-48", "49+"]).astype(str),
        "month_to_month": (test["Contract"] == "Month-to-month").astype(str),
    }
    out = {name: {g: {"n": int(mask.sum()),
                      "accuracy": round(float(accuracy_score(y[mask], pred[mask])), 4)}
                  for g, mask in ((g, (values == g).to_numpy()) for g in sorted(values.unique()))
                  if mask.any()}
           for name, values in groups.items()}
    easy = ((test["Contract"] == "Two year") | (test["tenure"] >= 24)).to_numpy()
    out["easy_segment (two-year or tenure>=24)"] = {
        "n": int(easy.sum()), "churn_rate": round(float(y[easy].mean()), 4),
        "accuracy": round(float(accuracy_score(y[easy], pred[easy])), 4)}
    return out


# --------------------------------------------------------------------------- calibration
def cross_fitted_calibration(y: np.ndarray, p: np.ndarray, method: str,
                             folds: int = 5, seed: int = 42) -> np.ndarray:
    """Calibrate with a second-level CV so the OOF comparisons stay honest."""
    out = np.empty_like(p)
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for train_idx, test_idx in splitter.split(p.reshape(-1, 1), y):
        out[test_idx] = _fit_calibrator(method, p[train_idx], y[train_idx]).predict(p[test_idx])
    return out


class _Platt:
    """Logistic (Platt) scaling fitted by Newton steps on one input column."""

    def __init__(self) -> None:
        self.a_, self.b_ = 1.0, 0.0

    def fit(self, p: np.ndarray, y: np.ndarray, iterations: int = 200) -> "_Platt":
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


def _fit_calibrator(method: str, p: np.ndarray, y: np.ndarray):
    if method == "sigmoid":
        return _Platt().fit(p, y)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
    return _IsoPredictor(iso)


class _IsoPredictor:
    def __init__(self, model: IsotonicRegression) -> None:
        self.model = model

    def predict(self, p: np.ndarray) -> np.ndarray:
        return self.model.predict(p)


def select_calibration(comparison: dict, tolerance: float) -> str:
    """Pick the calibration mode: accuracy first, then the best-calibrated variant.

    Any mode within `tolerance` of the top out-of-fold accuracy is treated as a tie,
    and ties go to the lowest log-loss so the probabilities handed downstream are
    actually calibrated. Without the tie-break, raw scores win on the flimsiest of
    margins and leave an arbitrary threshold like 0.71 in the report.
    """
    keys = {"none": "raw", "sigmoid": "sigmoid", "isotonic": "isotonic"}
    best_accuracy = max(comparison[key]["accuracy"] for key in keys.values())
    eligible = [mode for mode, key in keys.items()
                if comparison[key]["accuracy"] >= best_accuracy - tolerance]
    return min(eligible, key=lambda mode: comparison[keys[mode]]["log_loss"])


# --------------------------------------------------------------------------- CV helper
def encoder_and_matrix(frame: pd.DataFrame) -> tuple[TorchFeatureEncoder, list[str], list[str]]:
    categorical = [c for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]
    numeric = [c for c in frame.columns if c not in categorical]
    return TorchFeatureEncoder(categorical, numeric), categorical, numeric


def train_models(train_frame: pd.DataFrame, y_train: np.ndarray, config: dict,
                 encoder: TorchFeatureEncoder, device: torch.device,
                 seed: int = 42, sample_weight: np.ndarray | None = None):
    """Fit the configured model(s) on the given training rows."""
    count = config.get("bag", 1)
    cs = [config["c"]] * count
    l1_ratios = [config["l1_ratio"]] * count
    class_weight = [config["class_weight"]] * count
    model = BatchedLogisticRegression(cs=cs, l1_ratios=l1_ratios, class_weight=class_weight,
                                      sample_weight=sample_weight, max_iter=config["max_iter"],
                                      tol=config["tol"], device=device,
                                      dtype=torch.float64)
    return model.fit(encoder.transform(train_frame, device, torch.float64), y_train)


def oof_probabilities(frame: pd.DataFrame, y: np.ndarray, config: dict, folds: int,
                      device: torch.device, seed: int = 42) -> np.ndarray:
    """Out-of-fold probabilities. Encoders, neighbours and weights are all per-fold."""
    oof = np.full(len(y), np.nan)
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(frame, y)):
        train_frame = frame.iloc[train_idx].reset_index(drop=True)
        test_frame = frame.iloc[test_idx].reset_index(drop=True)
        y_fold = y[train_idx]
        encoder = encoder_and_matrix(train_frame)[0].fit(train_frame)
        if config.get("knn_k"):
            reference = encoder.transform(train_frame, device, torch.float32)
            query = encoder.transform(test_frame, device, torch.float32)
            train_frame["knn_churn"] = knn_churn_feature(
                reference, y_fold, reference, k=config["knn_k"], exclude_self=True, device=device)
            test_frame["knn_churn"] = knn_churn_feature(
                reference, y_fold, query, k=config["knn_k"], device=device)
            encoder = encoder_and_matrix(train_frame)[0].fit(train_frame)
        weights = _bag_weights(len(y_fold), config.get("bag", 1), seed + fold) \
            if config.get("bag", 1) > 1 else None
        model = train_models(train_frame, y_fold, config, encoder, device, seed, weights)
        oof[test_idx] = model.predict_proba_mean(encoder.transform(test_frame, device, torch.float64))
    return oof


def _bag_weights(n: int, bags: int, seed: int) -> np.ndarray:
    """Bootstrap counts, one resample per bag; the batched fit trains them together."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=bags).astype(np.float64)


def evaluate_oof(y: np.ndarray, p_raw: np.ndarray, seed: int = 42) -> dict:
    """Accuracy-picked threshold plus cross-fitted calibration comparison."""
    results = {"raw": {"threshold": None, "accuracy": None}}
    for method in ("raw", "sigmoid", "isotonic"):
        p = p_raw if method == "raw" else cross_fitted_calibration(y, p_raw, method, seed=seed)
        threshold, best = best_accuracy_threshold(y, p)
        results[method] = {"threshold": threshold, "accuracy": round(best, 4),
                           "accuracy_at_0.5": round(float(accuracy_score(y, p > 0.5)), 4),
                           "roc_auc": round(float(roc_auc_score(y, p)), 4),
                           "log_loss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 4),
                           "brier": round(float(brier_score_loss(y, p)), 4),
                           "predictions": p}
    return results


def jev_comparison(ids: pd.Series, y_true: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    """Apples-to-apples numbers on the IDs the Jev baseline actually scored."""
    path = ROOT / "jev_baseline_artifacts" / "predictions.csv"
    if not path.exists():
        return {}
    jev = pd.read_csv(path)
    reference = json.loads(JEV_METRICS.read_text(encoding="utf-8")) if JEV_METRICS.exists() else {}
    shared = pd.DataFrame({"customerID": ids.to_numpy(), "y": y_true, "p": p,
                           "pred": (p > threshold).astype(int)}).merge(
        jev[["customerID", "p_churn", "pred"]].rename(
            columns={"p_churn": "jev_p", "pred": "jev_pred"}), on="customerID")
    y_shared = shared["y"].to_numpy()
    return {
        "n_shared_ids": int(len(shared)),
        "jev_baseline_n": reference.get("n"),
        "jev_accuracy@0.5": reference.get("accuracy@0.5"),
        "jev_roc_auc": reference.get("roc_auc"),
        "logreg_accuracy_on_shared_ids": round(float(accuracy_score(y_shared, shared["pred"])), 4),
        "jev_accuracy_on_shared_ids": round(float(accuracy_score(y_shared, shared["jev_pred"])), 4),
        "logreg_roc_auc_on_shared_ids": round(float(roc_auc_score(y_shared, shared["p"])), 4),
        "jev_roc_auc_on_shared_ids": round(float(roc_auc_score(y_shared, shared["jev_p"])), 4),
        "logreg_majority_baseline": round(float(max(y_shared.mean(), 1 - y_shared.mean())), 4),
    }


def coefficients(encoder: TorchFeatureEncoder, model: BatchedLogisticRegression) -> list[dict]:
    """Mean standardised coefficient across bags, largest |value| first."""
    mean = model.coef_.mean(axis=0)
    names = encoder.feature_names()
    order = np.argsort(-np.abs(mean))
    return [{"feature": names[i], "coefficient": round(float(mean[i]), 4),
             "nonzero_bags": int((np.abs(model.coef_[:, i]) > 1e-8).sum()),
             "bags": int(model.coef_.shape[0])} for i in order]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=str(CLEAN_CSV))
    parser.add_argument("--out", default=str(ARTIFACTS))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--c", type=float, default=0.1)
    parser.add_argument("--l1-ratio", type=float, default=0.5)
    parser.add_argument("--class-weight", default="balanced", choices=["none", "balanced"])
    parser.add_argument("--calibration", default="auto",
                        choices=["auto", "none", "sigmoid", "isotonic"])
    parser.add_argument("--calibration-tolerance", type=float, default=0.002,
                        help="OOF accuracy considered tied when choosing a calibration mode")
    parser.add_argument("--features", default="engineered", choices=["raw", "engineered"])
    parser.add_argument("--knn-feature", action="store_true",
                        help="add the k-nearest-training-neighbour churn rate (per fold)")
    parser.add_argument("--knn-k", type=int, default=25)
    parser.add_argument("--bag", type=int, default=1, help="bootstrap replicates to average")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=4000)
    parser.add_argument("--tol", type=float, default=1e-12)
    parser.add_argument("--keep-conflicts", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = resolve_device(args.device)
    started = time.perf_counter()
    cleaned, cleaning_stats = clean(load_raw())
    cleaned.to_csv(args.csv, index=False)

    ids = set(holdout_ids())
    is_holdout = cleaned[ID].isin(ids).to_numpy()
    train = cleaned.loc[~is_holdout].reset_index(drop=True)
    test = cleaned.loc[is_holdout].reset_index(drop=True)

    conflicts = set(conflicting_duplicate_ids(cleaned))
    dropped = 0 if args.keep_conflicts else len(conflicts - set(test[ID]))
    if dropped:
        train = train[~train[ID].isin(conflicts)].reset_index(drop=True)

    def features(frame: pd.DataFrame) -> pd.DataFrame:
        """Model features only: the ID and the target never reach the encoder."""
        base = frame.drop(columns=[ID, TARGET])
        return add_features(base) if args.features == "engineered" else base

    config = {"c": args.c, "l1_ratio": args.l1_ratio, "class_weight": args.class_weight,
              "max_iter": args.max_iter, "tol": args.tol, "bag": args.bag,
              "knn_k": args.knn_k if args.knn_feature else 0}
    x_train, x_test = features(train), features(test)
    leaked = {ID, TARGET, POSITIVE} & set(x_train.columns)
    if leaked:
        raise SystemExit(f"leakage guard: {sorted(leaked)} present in the feature frame")
    y_train = train[TARGET].eq(POSITIVE).astype(int).to_numpy()
    y_test = test[TARGET].eq(POSITIVE).astype(int).to_numpy()

    oof = oof_probabilities(x_train, y_train, config, args.folds, device, args.seed)
    comparison = evaluate_oof(y_train, oof, seed=args.seed)
    calibration = (select_calibration(comparison, args.calibration_tolerance)
                   if args.calibration == "auto" else args.calibration)
    threshold = comparison["raw" if calibration == "none" else calibration]["threshold"]

    # Final fit on all training rows; the holdout is used exactly once.
    encoder = encoder_and_matrix(x_train)[0].fit(x_train)
    if config["knn_k"]:
        reference = encoder.transform(x_train, device, torch.float32)
        x_train["knn_churn"] = knn_churn_feature(reference, y_train, reference,
                                                 k=config["knn_k"], exclude_self=True, device=device)
        x_test["knn_churn"] = knn_churn_feature(
            reference, y_train, encoder.transform(x_test, device, torch.float32),
            k=config["knn_k"], device=device)
        encoder = encoder_and_matrix(x_train)[0].fit(x_train)
    weights = _bag_weights(len(y_train), args.bag, args.seed) if args.bag > 1 else None
    model = train_models(x_train, y_train, config, encoder, device, args.seed, weights)

    p_test_raw = model.predict_proba_mean(encoder.transform(x_test, device, torch.float64))
    p_test = p_test_raw
    if calibration in ("sigmoid", "isotonic"):
        calibrator = _fit_calibrator(calibration, oof, y_train)
        p_test = calibrator.predict(p_test_raw)

    curve = coverage_curve(y_test, p_test, threshold)
    feature_names = encoder.feature_names()
    result = {
        "config": {**{k: v for k, v in config.items()}, "calibration": calibration,
                   "features": args.features, "folds": args.folds,
                   "threshold_mode": "accuracy (no cost model)",
                   "device": str(device), "dtype": "float64",
                   "dropped_conflicting_train_rows": dropped,
                   "n_features": len(feature_names)},
        "cleaning": cleaning_stats,
        "train": {"n": int(len(x_train)), "oof": {
            name: {k: v for k, v in stats.items() if k != "predictions"}
            for name, stats in comparison.items()}},
        "training_time_seconds": round(time.perf_counter() - started, 1),
        "holdout": metrics(y_test, p_test, threshold),
        "holdout_raw_probabilities": metrics(y_test, p_test_raw, threshold),
        "holdout_at_0.5": metrics(y_test, p_test, 0.5),
        "holdout_majority_baseline": round(float(max(y_test.mean(), 1 - y_test.mean())), 4),
        "coverage_for_0.90_accuracy": coverage_for_accuracy(curve),
        "jev_comparison": jev_comparison(test[ID], y_test, p_test, threshold),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"customerID": test[ID], "y_true": y_test, "p_churn": p_test.round(6),
                  "pred": (p_test > threshold).astype(int)}).to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out_dir / "coefficients.json").write_text(
        json.dumps(coefficients(encoder, model), indent=2), encoding="utf-8")
    (out_dir / "coverage_accuracy.json").write_text(json.dumps(curve, indent=2), encoding="utf-8")
    (out_dir / "subgroup_accuracy.json").write_text(
        json.dumps(subgroups(test, y_test, p_test, threshold), indent=2), encoding="utf-8")

    print(json.dumps({
        "device": str(device), "config": result["config"],
        "oof": {name: {k: v for k, v in stats.items() if k != "predictions"}
                for name, stats in comparison.items()},
        "holdout": result["holdout"], "holdout_at_0.5": result["holdout_at_0.5"],
        "holdout_majority_baseline": result["holdout_majority_baseline"],
        "coverage_for_0.90_accuracy": result["coverage_for_0.90_accuracy"],
        "jev_comparison": result["jev_comparison"],
    }, indent=2))
    print(f"\nartifacts -> {out_dir}   ({result['training_time_seconds']}s)")


if __name__ == "__main__":
    main()
