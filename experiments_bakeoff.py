#!/usr/bin/env python3
"""Phase 2: three-family bake-off on the shared OOF protocol.

Every model sees the same rows: the 6,743 non-holdout customers minus the 38
training-side label-conflicting duplicates (Track B's protocol). The fixed
300-row holdout is never touched; selection is OOF-only.

    python experiments_bakeoff.py compare
    python experiments_bakeoff.py ablate --family lr
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             brier_score_loss, log_loss, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from telco_data import (ID, POSITIVE, TARGET, add_features, clean,
                        conflicting_duplicate_ids, holdout_ids, load_raw)

SEED = 42
FOLDS = 5
THRESHOLD_GRID = np.round(np.arange(0.05, 0.955, 0.005), 3)
OUT = Path("bakeoff_artifacts")

CAT_COLS = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
            "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
            "PaperlessBilling", "PaymentMethod"]
NUM_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def r4(x: float) -> float:
    return round(float(x), 4)


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def best_accuracy_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    acc = np.array([accuracy_score(y, p > t) for t in THRESHOLD_GRID])
    best = acc.max()
    ties = np.flatnonzero(acc == best)
    return float(THRESHOLD_GRID[ties[np.argmin(np.abs(THRESHOLD_GRID[ties] - 0.5))]]), float(best)


def score(y: np.ndarray, p: np.ndarray) -> dict:
    t, acc_t = best_accuracy_threshold(y, p)
    pred = (p > 0.5).astype(int)
    return {
        "n": int(len(y)),
        "roc_auc": r4(roc_auc_score(y, p)),
        "accuracy@0.5": r4(accuracy_score(y, pred)),
        "balanced@0.5": r4(balanced_accuracy_score(y, pred)),
        "log_loss": r4(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15))),
        "brier": r4(brier_score_loss(y, p)),
        "ece": r4(ece(y, p)),
        "t*": t,
        "accuracy@t*": r4(acc_t),
    }


def as_category(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in CAT_COLS:
        X[c] = X[c].astype("category")
    return X


def lr_frame(raw: pd.DataFrame) -> pd.DataFrame:
    return add_features(raw.drop(columns=[ID, TARGET]))


def lr_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    return cat, num


def lr_prep(cat: list[str], num: list[str], dense: bool = False) -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first",
                              sparse_output=not dense), cat),
        ("num", StandardScaler(), num),
    ])


def encoded_width(cat: list[str], num: list[str], X: pd.DataFrame) -> int:
    return int(lr_prep(cat, num, dense=True).fit_transform(X).shape[1])


def make_hgb(class_weight: str | None = "balanced", one_hot: bool = False,
             smote: bool = False):
    if not one_hot:
        return HistGradientBoostingClassifier(
            categorical_features="from_dtype", class_weight=class_weight,
            random_state=SEED)
    prep = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS)],
        remainder="passthrough")
    hgb = HistGradientBoostingClassifier(class_weight=class_weight, random_state=SEED)
    if not smote:
        return Pipeline([("prep", prep), ("hgb", hgb)])
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    return ImbPipeline([
        ("prep", prep),
        ("smote", SMOTE(sampling_strategy=0.5, random_state=SEED, k_neighbors=5)),
        ("hgb", hgb),
    ])


def make_rf(class_weight: str | None = "balanced", smote: bool = False):
    prep = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=not smote), CAT_COLS)],
        remainder="passthrough")
    rf = RandomForestClassifier(n_estimators=200, class_weight=class_weight,
                                random_state=SEED, n_jobs=-1)
    if not smote:
        return Pipeline([("prep", prep), ("rf", rf)])
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    return ImbPipeline([
        ("prep", prep),
        ("smote", SMOTE(sampling_strategy=0.5, random_state=SEED, k_neighbors=5)),
        ("rf", rf),
    ])


def make_lr(cat: list[str], num: list[str], class_weight: str | None = "balanced",
            smote: bool = False):
    clf = LogisticRegression(C=0.1, l1_ratio=0.5, solver="saga",
                             class_weight=class_weight, max_iter=4000, tol=1e-12,
                             random_state=SEED)
    if not smote:
        return Pipeline([("prep", lr_prep(cat, num)), ("lr", clf)])
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    return ImbPipeline([
        ("prep", lr_prep(cat, num, dense=True)),
        ("smote", SMOTE(sampling_strategy=0.5, random_state=SEED, k_neighbors=5)),
        ("lr", clf),
    ])


def oof(factory, X, y: np.ndarray, folds: int = FOLDS, seed: int = SEED) -> np.ndarray:
    out = np.zeros(len(y))
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for tr, va in splitter.split(X, y):
        model = factory()
        model.fit(X.iloc[tr], y[tr])
        out[va] = model.predict_proba(X.iloc[va])[:, 1]
    return out


def load_shared(impute: str):
    cleaned, stats = clean(load_raw(), impute=impute)
    ids = set(holdout_ids())
    is_holdout = cleaned[ID].isin(ids).to_numpy()
    train = cleaned.loc[~is_holdout].reset_index(drop=True)
    conflicts = set(conflicting_duplicate_ids(cleaned))
    dropped = len(conflicts - set(cleaned.loc[is_holdout, ID]))
    train = train[~train[ID].isin(conflicts)].reset_index(drop=True)
    y = train[TARGET].eq(POSITIVE).astype(int).to_numpy()
    return train, y, dropped, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["compare", "ablate"])
    ap.add_argument("--family", choices=["hgb", "rf", "lr"], default="lr")
    ap.add_argument("--impute", choices=["mean", "zero", "monthly"], default="mean")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    train, y, dropped, stats = load_shared(args.impute)
    print(f"rows={len(train)} positives={y.sum()} dropped_conflicts={dropped} "
          f"impute={args.impute} ref={stats.get('totalcharges_impute_reference')}", flush=True)

    x_raw = train.drop(columns=[ID, TARGET])
    x_hgb = as_category(x_raw)
    x_lr = lr_frame(train)
    cat_lr, num_lr = lr_columns(x_lr)
    print(f"LR encoded width={encoded_width(cat_lr, num_lr, x_lr)}", flush=True)

    if args.mode == "compare":
        factories = {
            "hgb": (lambda: make_hgb(), x_hgb),
            "rf": (lambda: make_rf(), x_raw),
            "lr": (lambda: make_lr(cat_lr, num_lr), x_lr),
        }
        width = encoded_width(cat_lr, num_lr, x_lr)
    elif args.family == "lr":
        factories = {
            "untreated": (lambda: make_lr(cat_lr, num_lr, class_weight=None), x_lr),
            "balanced": (lambda: make_lr(cat_lr, num_lr), x_lr),
            "smote": (lambda: make_lr(cat_lr, num_lr, class_weight=None, smote=True), x_lr),
        }
        width = None
    elif args.family == "rf":
        factories = {
            "untreated": (lambda: make_rf(class_weight=None), x_raw),
            "balanced": (lambda: make_rf(), x_raw),
            "smote": (lambda: make_rf(class_weight=None, smote=True), x_raw),
        }
        width = None
    else:
        factories = {
            "untreated": (lambda: make_hgb(class_weight=None, one_hot=True), x_raw),
            "balanced": (lambda: make_hgb(one_hot=True), x_raw),
            "smote": (lambda: make_hgb(class_weight=None, one_hot=True, smote=True), x_raw),
        }
        width = None

    results = {}
    oofs = {}
    for name, (factory, X) in factories.items():
        t0 = time.perf_counter()
        p = oof(factory, X, y)
        oofs[name] = p
        results[name] = score(y, p)
        results[name]["seconds"] = round(time.perf_counter() - t0, 1)
        print(f"{name}: {results[name]}", flush=True)

    payload = {"mode": args.mode, "family": args.family if args.mode == "ablate" else None,
               "impute": args.impute, "dropped_conflicts": dropped,
               "n_oof": int(len(y)), "folds": FOLDS, "seed": SEED,
               "encoded_width_lr": width, "results": results,
               "elapsed_s": round(time.perf_counter() - started, 1)}
    dest = out / f"{args.mode}_{args.family if args.mode == 'ablate' else 'all'}_{args.impute}.json"
    np.savez_compressed(dest.with_suffix(".npz"), y=y, **oofs)
    dest.write_text(json.dumps(payload, indent=2))
    print(f"wrote {dest} (+ .npz)")


if __name__ == "__main__":
    main()
