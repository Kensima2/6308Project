#!/usr/bin/env python3
"""Parity check: the CUDA logistic regression must reproduce scikit-learn's.

Both models are fitted to the *same* design matrix, so any difference is the
optimiser, not the features. Prints max |coefficient difference|, prediction
agreement, and accuracy for L2, balanced class weights and L1.

Exit code is non-zero if parity fails, so this doubles as a regression test.

Usage:
  python verify_parity.py
  python verify_parity.py --device cuda:0
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from telco_data import CLEAN_CSV, ID, POSITIVE, TARGET
from torch_lr import BatchedLogisticRegression, balanced_weights, resolve_device

COEF_TOL = 2e-3
OBJ_TOL = 1e-5
AGREEMENT_TOL = 0.999


def objective_value(x: np.ndarray, y: np.ndarray, w: np.ndarray, b: float,
                    c: float, l1_ratio: float) -> float:
    signed = np.where(y == 1, 1.0, -1.0) * (x @ w + b)
    data = np.logaddexp(0.0, -signed).sum()
    penalty = 0.5 * (1 - l1_ratio) * (w ** 2).sum() + l1_ratio * np.abs(w).sum()
    return float(c * data + penalty)


def design_matrix(csv: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    df = pd.read_csv(csv)
    y = df[TARGET].eq(POSITIVE).astype(int).to_numpy()
    x = df.drop(columns=[ID, TARGET])
    categorical = [c for c in x.columns if not pd.api.types.is_numeric_dtype(x[c])]
    numeric = [c for c in x.columns if c not in categorical]
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), categorical),
        ("num", StandardScaler(), numeric),
    ])
    return prep.fit_transform(x).astype(np.float64), y, list(prep.get_feature_names_out())


def compare(name: str, x: np.ndarray, y: np.ndarray, *, c: float, l1_ratio: float,
            class_weight: str | None, device: str, seed: int = 0) -> bool:
    """Fit both implementations on the same design matrix and compare.

    For the smooth L2 objective the optima are unique, so coefficients must match to
    a tight tolerance. Once the L1 term is in, the optimum can be a flat ridge and
    coefficient vectors legitimately differ while the objective is identical, so the
    L1 case is checked on objective value plus prediction agreement instead.
    """
    max_iter = 20000 if l1_ratio > 0 else 4000
    reference = LogisticRegression(C=c, l1_ratio=l1_ratio, class_weight=class_weight,
                                   solver="saga" if l1_ratio > 0 else "lbfgs",
                                   max_iter=max_iter, tol=1e-13, random_state=seed).fit(x, y)
    sample_weight = balanced_weights(y) if class_weight == "balanced" else None
    candidate = BatchedLogisticRegression(
        cs=[c], l1_ratios=[l1_ratio], class_weight=[None],
        sample_weight=sample_weight, max_iter=max_iter, tol=1e-14, device=device,
        dtype=torch.float64,
    ).fit(x, y)

    coef_gap = float(np.abs(reference.coef_[0] - candidate.coef_[0]).max())
    objective_gap = abs(objective_value(x, y, reference.coef_[0], reference.intercept_[0], c, l1_ratio)
                        - objective_value(x, y, candidate.coef_[0], candidate.intercept_[0], c, l1_ratio))
    p_ref = reference.predict_proba(x)[:, 1]
    p_torch = candidate.predict_proba(x)[:, 0]
    agreement = float(np.mean((p_ref > 0.5) == (p_torch > 0.5)))
    relative_gap = objective_gap / max(abs(objective_value(
        x, y, reference.coef_[0], reference.intercept_[0], c, l1_ratio)), 1.0)
    ok = agreement >= AGREEMENT_TOL and relative_gap <= OBJ_TOL and coef_gap <= max(COEF_TOL, 2e-2 * (l1_ratio > 0))
    print(f"[{'ok ' if ok else 'FAIL'}] {name:28s} max|dcoef|={coef_gap:.2e} "
          f"rel|dobj|={relative_gap:.2e} pred-agreement={agreement:.4f}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=str(CLEAN_CSV))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"device: {device}")
    x, y, names = design_matrix(args.csv)
    print(f"design matrix: {x.shape[0]} rows x {x.shape[1]} columns\n")

    checks = [
        compare("L2 C=1.0", x, y, c=1.0, l1_ratio=0.0, class_weight=None, device=args.device),
        compare("L2 C=0.1", x, y, c=0.1, l1_ratio=0.0, class_weight=None, device=args.device),
        compare("L2 C=1.0 balanced", x, y, c=1.0, l1_ratio=0.0, class_weight="balanced", device=args.device),
        compare("elastic net C=1.0 r=0.5", x, y, c=1.0, l1_ratio=0.5, class_weight=None, device=args.device),
    ]
    if all(checks):
        print("\nparity ok")
        return
    print("\nparity FAILED", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
