#!/usr/bin/env python3
"""CUDA logistic regression for the Telco churn task.

Everything numeric happens on the GPU: one-hot / standardisation encoding, the
logistic-regression fit, bagged variants and neighbour features. The estimator is a
*batched* logistic regression — K configurations (or K bootstrap replicates) are
optimised in one fused tensor program — which is what makes a wide hyper-parameter
sweep cheap enough to actually run.

The objective is the textbook one, identical to scikit-learn's::

    min_w  0.5 * (1 - l1_ratio) * ||w||^2 + l1_ratio * ||w||_1
           + C * sum_i s_i * softplus(-y_i (x_i . w + b))

so a plain `C`, `l1_ratio=0` fit reproduces scikit-learn's numbers (see
verify_parity.py). `s_i` is the per-sample weight, which is where class weighting
lives: `s_i = n / (2 * n_class)` for `class_weight="balanced"`.

Solvers:
  * `lbfgs` — full-batch quasi-Newton, used for the smooth (L2) objective.
  * `prox`  — FISTA proximal gradient, needed once the L1 term makes it non-smooth.

Requires torch with CUDA; falls back to CPU if CUDA is unavailable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

DEFAULT_ITER = 600
DEFAULT_TOL = 1e-9


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def as_tensor(data, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if isinstance(data, torch.Tensor):
        return data.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(data), device=device, dtype=dtype)


def balanced_weights(y: np.ndarray) -> np.ndarray:
    """Per-sample weights equal to `class_weight='balanced'`."""
    y = np.asarray(y).astype(int)
    counts = np.bincount(y, minlength=2)
    per_class = len(y) / (2.0 * np.maximum(counts, 1))
    return per_class[y]


class TorchFeatureEncoder:
    """One-hot (first level dropped) + z-scored numerics, on the device.

    Fitted on training rows only, so fold-wise CV stays leak-free. Categories that
    were unseen at fit time encode to an all-zero block, like
    `OneHotEncoder(handle_unknown="ignore", drop="first")`.
    """

    def __init__(self, categorical: list[str], numeric: list[str], drop_first: bool = True):
        self.categorical = list(categorical)
        self.numeric = list(numeric)
        self.drop_first = drop_first
        self.categories_: dict[str, list] = {}
        self.mu_: dict[str, float] = {}
        self.sigma_: dict[str, float] = {}
        self.n_features_out_: int = 0

    def fit(self, frame: pd.DataFrame) -> "TorchFeatureEncoder":
        for column in self.categorical:
            levels = sorted(frame[column].astype(str).unique().tolist())
            self.categories_[column] = levels[1:] if self.drop_first else levels
        for column in self.numeric:
            values = frame[column].astype(float)
            self.mu_[column] = float(values.mean())
            self.sigma_[column] = float(values.std(ddof=0)) or 1.0
        self.n_features_out_ = len(self.categorical_columns()) + len(self.numeric)
        return self

    def categorical_columns(self) -> list[tuple[str, list]]:
        return [(c, self.categories_[c]) for c in self.categorical if self.categories_[c]]

    def feature_names(self) -> list[str]:
        names = [f"{c}={level}" for c, levels in self.categorical_columns() for level in levels]
        return names + list(self.numeric)

    def transform(self, frame: pd.DataFrame, device: torch.device | str = "auto",
                  dtype: torch.dtype = torch.float32) -> torch.Tensor:
        device = resolve_device(device) if isinstance(device, str) else device
        blocks = []
        for column, levels in self.categorical_columns():
            codes = torch.as_tensor(
                pd.Categorical(frame[column].astype(str), categories=levels).codes,
                dtype=torch.long, device=device)
            block = torch.zeros((len(frame), len(levels)), dtype=dtype, device=device)
            valid = codes >= 0
            block[valid] = F.one_hot(codes[valid], num_classes=len(levels)).to(dtype)
            blocks.append(block)
        if self.numeric:
            numeric = np.column_stack([
                (frame[c].astype(float).to_numpy() - self.mu_[c]) / self.sigma_[c]
                for c in self.numeric
            ])
            blocks.append(as_tensor(numeric, device, dtype))
        return torch.cat(blocks, dim=1).to(device)


@dataclass
class BatchedLogisticRegression:
    """K logistic regressions fitted together on the GPU.

    Parameters
    ----------
    cs : list of float
        Inverse regularisation strength per model (scikit-learn's `C`).
    l1_ratios : list of float
        0 = L2, 1 = L1, in between = elastic net, per model.
    class_weight : list of {None, "balanced"}
        Per-model imbalance handling.
    sample_weight : np.ndarray | None
        Extra per-sample weights, shape (n,) or (K, n). Bootstrap counts for bagging
        go here.
    """

    cs: list[float]
    l1_ratios: list[float] | None = None
    class_weight: list[str | None] | None = None
    sample_weight: np.ndarray | None = None
    solver: str = "auto"
    max_iter: int = DEFAULT_ITER
    tol: float = DEFAULT_TOL
    device: str | torch.device = "auto"
    dtype: torch.dtype = torch.float32

    coef_: np.ndarray = field(default=None, init=False, repr=False)
    intercept_: np.ndarray = field(default=None, init=False, repr=False)
    n_iter_: np.ndarray = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.cs = [float(c) for c in self.cs]
        self.k = len(self.cs)
        if self.l1_ratios is None:
            self.l1_ratios = [0.0] * self.k
        if self.class_weight is None:
            self.class_weight = [None] * self.k
        if not (len(self.l1_ratios) == len(self.class_weight) == self.k):
            raise ValueError("cs, l1_ratios and class_weight must have the same length")

    def _weights(self, y: np.ndarray, n: int) -> torch.Tensor:
        base = np.ones((self.k, n), dtype=np.float64)
        for j, mode in enumerate(self.class_weight):
            if mode == "balanced":
                base[j] = balanced_weights(y)
            elif mode not in (None, "none"):
                raise ValueError(f"unknown class_weight {mode!r}")
        if self.sample_weight is not None:
            extra = np.asarray(self.sample_weight, dtype=np.float64)
            if extra.ndim == 2 and extra.shape[0] != self.k:
                raise ValueError(f"sample_weight has {extra.shape[0]} rows but there are "
                                 f"{self.k} models; pass one weight row per model")
            base = base * (extra[None, :] if extra.ndim == 1 else extra)
        return as_tensor(base, self.device, self.dtype)

    def fit(self, X, y: np.ndarray) -> "BatchedLogisticRegression":
        device = resolve_device(self.device) if isinstance(self.device, str) else self.device
        self.device = device
        x = as_tensor(X, device, self.dtype)
        n, d = x.shape
        y_pm = as_tensor(np.where(np.asarray(y).astype(int) == 1, 1.0, -1.0), device, self.dtype)
        weights = self._weights(y, n)                                   # (K, n)
        cs = as_tensor(self.cs, device, self.dtype)[:, None]            # (K, 1)
        l1 = as_tensor(self.l1_ratios, device, self.dtype)[:, None]

        param = torch.zeros((self.k, d + 1), device=device, dtype=self.dtype, requires_grad=True)
        with torch.no_grad():
            param[:, -1] = np.log(max(np.mean(y), 1e-6) / max(1 - np.mean(y), 1e-6))

        def smooth_objective(p: torch.Tensor) -> torch.Tensor:
            """scikit-learn's objective: C * sum(s_i * softplus(-y_i z_i)) + penalty."""
            z = p[:, :d] @ x.T + p[:, -1:]                               # (K, n)
            data = (F.softplus(-y_pm[None, :] * z) * weights).sum(dim=1)  # (K,)
            penalty = 0.5 * (1 - l1.squeeze(1)) * (p[:, :d] ** 2).sum(dim=1)
            return (cs.squeeze(1) * data + penalty).sum()

        if self.solver not in ("auto", "lbfgs", "prox"):
            raise ValueError(f"unknown solver {self.solver!r}")
        if self.solver == "auto":
            self.solver = "prox" if any(r > 0 for r in self.l1_ratios) else "lbfgs"

        if self.solver == "lbfgs":
            self.n_iter_ = self._fit_lbfgs(param, smooth_objective)
        else:
            self.n_iter_ = self._fit_prox(param, smooth_objective, x, weights)

        with torch.no_grad():
            self.coef_ = param[:, :d].detach().cpu().numpy().astype(np.float64)
            self.intercept_ = param[:, -1].detach().cpu().numpy().astype(np.float64)
        return self

    def _fit_lbfgs(self, param: torch.Tensor, objective) -> np.ndarray:
        """Full-batch quasi-Newton; exact for the smooth (L2) objective."""
        optimizer = torch.optim.LBFGS([param], max_iter=self.max_iter, tolerance_grad=self.tol,
                                      tolerance_change=self.tol, line_search_fn="strong_wolfe")
        calls = 0

        def closure():
            nonlocal calls
            optimizer.zero_grad()
            loss = objective(param)
            loss.backward()
            calls += 1
            return loss

        optimizer.step(closure)
        return np.array([calls] * self.k)

    def _fit_prox(self, param: torch.Tensor, smooth_objective, x, weights) -> np.ndarray:
        """FISTA with per-model steps; the non-smooth L1 term is soft-thresholded.

        The step is 1 / (C * L + (1 - l1_ratio)) with L the Lipschitz constant of the
        data term, bounded by 0.25 * max eigenvalue of XᵀX * max sample weight.
        """
        with torch.no_grad():
            gram = x.T @ x
            smoothness = (0.25 * float(torch.linalg.eigvalsh(gram.double()).max())
                          * float(weights.max()))
        cs = as_tensor(self.cs, self.device, self.dtype)[:, None]
        l1_col = as_tensor(self.l1_ratios, self.device, self.dtype)[:, None]
        step = 1.0 / (cs * smoothness + (1 - l1_col))

        y_current = param.detach().clone()
        t = 1.0
        iterations = 0
        for _ in range(self.max_iter):
            iterations += 1
            y_current = y_current.detach().requires_grad_(True)
            (grad,) = torch.autograd.grad(smooth_objective(y_current), y_current)
            with torch.no_grad():
                candidate = y_current - step * grad
                # prox of the L1 term only: the L2 quadratic is part of the smooth objective
                weights_new = torch.sign(candidate[:, :-1]) * torch.clamp(
                    candidate[:, :-1].abs() - step * l1_col, min=0.0)
                new = torch.cat([weights_new, candidate[:, -1:]], dim=1)
                delta = float((new - param).abs().max())
                param.copy_(new)
                t_next = (1 + (1 + 4 * t * t) ** 0.5) / 2
                y_current = new + ((t - 1) / t_next) * (new - y_current.detach())
                t = t_next
            if delta < self.tol:
                break
        return np.array([iterations] * self.k)

    def decision_function(self, X) -> np.ndarray:
        x = as_tensor(X, self.device, self.dtype)
        with torch.no_grad():
            z = x @ as_tensor(self.coef_, self.device, self.dtype).T + as_tensor(
                self.intercept_, self.device, self.dtype)
        return z.cpu().numpy().astype(np.float64)

    def predict_proba(self, X) -> np.ndarray:
        """Per-model probabilities, shape (n_samples, K)."""
        z = self.decision_function(X)
        return 1.0 / (1.0 + np.exp(-z))

    def predict_proba_mean(self, X) -> np.ndarray:
        """Probability averaged over the K models (bagged prediction), shape (n,)."""
        return self.predict_proba(X).mean(axis=1)


def knn_churn_feature(train_x, train_y: np.ndarray, query_x, k: int = 25,
                      exclude_self: bool = False, device: str | torch.device = "auto",
                      chunk: int = 2048) -> np.ndarray:
    """Mean churn rate of each query row's k nearest *training* neighbours.

    A cheap, label-aware local summary that a linear model cannot build on its own.
    It only ever reads training labels, so building it per fold keeps CV honest;
    `exclude_self` must be True when the queries are the training rows themselves.
    """
    device = resolve_device(device) if isinstance(device, str) else device
    tx = as_tensor(train_x, device, torch.float32)
    y = as_tensor(np.asarray(train_y, dtype=np.float32), device, torch.float32)
    need = k + 1 if exclude_self else k
    out = np.empty(len(query_x), dtype=np.float32)
    qx = as_tensor(query_x, device, torch.float32)
    for start in range(0, len(query_x), chunk):
        block = qx[start:start + chunk]
        dist = torch.cdist(block, tx)
        idx = dist.topk(need, largest=False).indices
        if exclude_self:
            idx = idx[:, 1:]
        out[start:start + chunk] = y[idx].mean(dim=1).cpu().numpy()
    return out
