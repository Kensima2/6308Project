#!/usr/bin/env python3
"""Jev (TypeSafe System One) zero-training baseline for Telco churn.

Samples a stratified holdout from the dataset, asks the Jev decision endpoint
one rubric'd yes/no question per customer ("will this customer churn?"), and
scores the returned probability against true labels. Sample IDs are saved so
future trained models can be evaluated on the identical holdout.

Usage:
  python jev_baseline.py                # 300-customer holdout
  python jev_baseline.py --smoke        # 8-row smoke test
  python jev_baseline.py --n 500 --seed 7
  python jev_baseline.py --retry        # re-score IDs from failures.json (rate-limit cooldown)
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

CSV = Path(__file__).parent / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ENDPOINT = "https://opencode.ai/zen/v1/systemone"
MODEL = "jev-1.13-free"

# Rubric signals are the standard churn drivers for this dataset; they prime
# the judge without seeing any training data (zero-shot baseline).
QUESTIONS = {
    "churn": {
        "type": "noul",
        "instructions": ("Will this telecom customer cancel their service (churn) "
                         "in the near future? Judge from the profile alone."),
        "criteria": {
            "true": {
                "what": "profile typical of telecom churners",
                "signals": ["month-to-month contract",
                            "short tenure (under 12 months)",
                            "pays by electronic check",
                            "fiber optic internet without online security or tech support",
                            "high monthly charges",
                            "paperless billing"],
            },
            "false": {
                "what": "profile typical of retained customers",
                "signals": ["one-year or two-year contract",
                            "long tenure (24+ months)",
                            "automatic payment (bank transfer or credit card)",
                            "subscribed to online security, tech support or device protection",
                            "has partner and/or dependents"],
            },
        },
    }
}

FEATURES = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
            "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
            "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
            "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
            "MonthlyCharges", "TotalCharges"]


def resolve_key() -> str:
    env = os.environ.get("OPENCODE_API_KEY")
    if env and env.strip():
        return env.strip()
    auth = Path.home() / ".local" / "share" / "opencode" / "auth.json"
    try:
        data = json.loads(auth.read_text(encoding="utf-8"))
        key = data.get("opencode-go", {}).get("key")
        if key and key.strip():
            return key.strip()
    except Exception:
        pass
    sys.exit("No key: set OPENCODE_API_KEY or store an OpenCode credential.")


def build_state(row: pd.Series) -> str:
    lines = ["Telecom customer profile:"]
    for f in FEATURES:
        v = row[f]
        if f == "SeniorCitizen":
            v = "Yes" if str(v) == "1" else "No"
        elif f == "TotalCharges" and pd.isna(v):
            v = "unknown (new customer)"
        lines.append(f"- {f}: {v}")
    return "\n".join(lines)


def call_jev(state: str, max_attempts: int = 4, backoff_base: float = 2.0) -> dict:
    """One System One call; returns {'p': float, 'usage': {...}} or raises."""
    body = json.dumps({"model": MODEL, "state": state, "questions": QUESTIONS}).encode()
    last_err = None
    for attempt in range(max_attempts):
        req = urllib.request.Request(ENDPOINT, data=body, headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {resolve_key()}",
            "User-Agent": "churn-baseline/1.0",
        })
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read())
            return {"p": float(payload["answers"]["churn"]["noul"]),
                    "usage": payload.get("usage", {})}
        except urllib.error.HTTPError as exc:
            err = exc.read().decode(errors="replace")[:200]
            last_err = f"HTTP {exc.code}: {err}"
            if exc.code not in (429, 500, 502, 503, 504):
                break  # auth/client errors will not heal
        except Exception as exc:  # noqa: BLE001 - network layer, retry
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(backoff_base * 2 ** attempt)
    raise RuntimeError(last_err)


def build_sample(n: int, seed: int) -> pd.DataFrame:
    df = pd.read_csv(CSV)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    sample, _ = train_test_split(df, train_size=n, stratify=df["Churn"],
                                 random_state=seed)
    return sample


def score_and_write(sample: pd.DataFrame, results: dict, out: Path,
                    seed: int, failures: list) -> dict:
    """Recompute metrics from results and rewrite all artifacts."""
    scored = sample[sample["customerID"].isin(results)].copy()
    scored["p_churn"] = scored["customerID"].map(lambda c: results[c]["p"])
    y = (scored["Churn"] == "Yes").astype(int).to_numpy()
    p = scored["p_churn"].to_numpy()
    pred = (p >= 0.5).astype(int)

    pd.DataFrame({"customerID": scored["customerID"], "y_true": y, "p_churn": p,
                  "pred": pred,
                  "in_tokens": [results[c].get("usage", {}).get("input_tokens", 0) for c in scored["customerID"]],
                  "out_tokens": [results[c].get("usage", {}).get("output_tokens", 0) for c in scored["customerID"]],
                  }).to_csv(out / "predictions.csv", index=False)

    (out / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    metrics = {
        "n": int(len(y)), "seed": seed, "model": MODEL,
        "positive_rate": round(float(y.mean()), 4),
        "majority_baseline_accuracy": round(float(max(y.mean(), 1 - y.mean())), 4),
        "accuracy@0.5": round(float(accuracy_score(y, pred)), 4),
        "balanced_accuracy@0.5": round(float(balanced_accuracy_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "confusion_matrix@0.5": confusion_matrix(y, pred).tolist(),
        "precision_churn@0.5": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall_churn@0.5": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1_churn@0.5": round(float(f1_score(y, pred, zero_division=0)), 4),
        "bands": band_table(y, p),
        "usage_totals": metrics_usage(results),
        "failed_calls": len(failures),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def metrics_usage(results: dict) -> dict:
    totals = {"input_tokens": 0, "output_tokens": 0}
    for r in results.values():
        u = r.get("usage", {})
        totals["input_tokens"] += u.get("input_tokens", 0)
        totals["output_tokens"] += u.get("output_tokens", 0)
    return totals


def band_table(y_true: np.ndarray, p: np.ndarray) -> list[dict]:
    rows = []
    for lo, hi, label in [(0.0, 0.5, "p<0.5 -> predict stay"),
                          (0.5, 0.6, "0.5<=p<0.6 -> predict churn"),
                          (0.6, 0.95, "0.6<=p<0.95 -> predict churn"),
                          (0.95, 1.0001, "p>=0.95 -> predict churn")]:
        m = (p >= lo) & (p < hi)
        if not m.any():
            continue
        y = y_true[m]
        acc = float((y == 1).mean()) if lo >= 0.5 else float((y == 0).mean())
        rows.append({"band": label, "n": int(m.sum()),
                     "actual_churn_rate": round(float(y.mean()), 4),
                     "accuracy_in_band": round(acc, 4),
                     "mean_p": round(float(p[m].mean()), 4)})
    return rows


def run_all(sample: pd.DataFrame, workers: int) -> tuple[dict, list]:
    results, failures = {}, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(call_jev, build_state(row)): row["customerID"]
                for _, row in sample.iterrows()}
        for i, fut in enumerate(as_completed(futs), 1):
            cid = futs[fut]
            try:
                results[cid] = fut.result()
            except Exception as exc:  # noqa: BLE001 - record and continue
                failures.append({"customer_id": cid, "error": str(exc)})
            if i % 50 == 0:
                print(f"  {i}/{len(sample)} done", flush=True)
    return results, failures


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=300, help="holdout size (default 300)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="8-row smoke test")
    ap.add_argument("--retry", action="store_true",
                    help="re-score IDs from failures.json only, then rewrite artifacts")
    ap.add_argument("--out-dir", default="jev_baseline_artifacts")
    args = ap.parse_args()
    if args.smoke:
        args.n = 8

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)

    if args.retry:
        prev_failures = json.loads((out / "failures.json").read_text(encoding="utf-8"))
        targets = [f["customer_id"] for f in prev_failures]
        sample = build_sample(args.n, args.seed)
        prev = pd.read_csv(out / "predictions.csv")
        results = {}
        for r in prev.itertuples():
            usage = ({"input_tokens": int(r.in_tokens), "output_tokens": int(r.out_tokens)}
                     if hasattr(r, "in_tokens") else {})
            results[r.customerID] = {"p": float(r.p_churn), "usage": usage}
        print(f"Retrying {len(targets)} failed calls (single fast attempt each)...", flush=True)
        still = []
        by_id = sample.set_index("customerID")
        for cid in targets:
            print(f"  probing {cid}...", flush=True)
            try:
                row = by_id.loc[cid]
                results[cid] = call_jev(build_state(row), max_attempts=1)
                print(f"  ok: {cid}", flush=True)
            except Exception as exc:  # noqa: BLE001
                still.append({"customer_id": cid, "error": str(exc)})
                print(f"  still failing: {cid}: {exc}", file=sys.stderr, flush=True)
        metrics = score_and_write(sample, results, out, args.seed, still)
    else:
        sample = build_sample(args.n, args.seed)
        (out / "sample.json").write_text(json.dumps(
            {"n": len(sample), "seed": args.seed,
             "customer_ids": sample["customerID"].tolist()}, indent=2), encoding="utf-8")
        print(f"Calling Jev on {len(sample)} customers ({args.workers} workers)...", flush=True)
        results, failures = run_all(sample, args.workers)
        if failures:
            print(f"{len(failures)} calls failed after retries", file=sys.stderr)
        metrics = score_and_write(sample, results, out, args.seed, failures)

    print(json.dumps(metrics, indent=2))
    print(f"\nArtifacts in {out}/: predictions.csv, metrics.json, sample.json, failures.json")


if __name__ == "__main__":
    main()
