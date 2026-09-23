#!/usr/bin/env python3
"""Few-shot (in-context) Jev baseline for Telco churn -- no hand-written rubric.

The zero-shot baseline in jev_baseline.py primes Jev with a rubric of churn
signals written by us. This variant removes that prior: it pastes N labelled raw
rows into the prompt and asks Jev to judge held-out customers by analogy to
those examples alone.

Examples are drawn from rows OUTSIDE the fixed holdout, so the holdout stays
pristine. Test customers are drawn from the fixed holdout, and predictions.csv
from the zero-shot run is printed alongside for a like-for-like comparison.

Usage:
  python jev_fewshot.py --dry-run          # print prompt size, make no calls
  python jev_fewshot.py                    # 300 examples, 10 test customers
  python jev_fewshot.py --examples 100 --test 10 --per-class 5
  python jev_fewshot.py --backend commandcode
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

HERE = Path(__file__).parent
CSV = HERE / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASELINE = HERE / "jev_baseline_artifacts"

FEATURES = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
            "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
            "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
            "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
            "MonthlyCharges", "TotalCharges"]

BACKENDS = {
    "zen": ("https://opencode.ai/zen/v1/systemone", "jev-1.13-free"),
    "commandcode": ("https://api.commandcode.ai/provider/v1/systemone", "typesafe/jev"),
}

# The only "prior" is a pointer at the labelled examples -- no domain signals.
QUESTIONS = {
    "churn": {
        "type": "noul",
        "instructions": ("The last row is a new telecom customer with the churn "
                         "label withheld. Will this customer cancel their service "
                         "(churn)? Infer the pattern from the labelled examples above."),
        "criteria": {
            "true": {"what": "profile matches the labelled churn=Yes customers above"},
            "false": {"what": "profile matches the labelled churn=No customers above"},
        },
    }
}


def resolve_key(backend: str) -> str:
    if backend == "commandcode":
        env = os.environ.get("COMMANDCODE_API")
        if env and env.strip():
            return env.strip()
        sys.exit("No key: set COMMANDCODE_API for the commandcode backend.")
    env = os.environ.get("OPENCODE_API_KEY")
    if env and env.strip():
        return env.strip()
    auth = Path.home() / ".local" / "share" / "opencode" / "auth.json"
    try:
        key = json.loads(auth.read_text(encoding="utf-8")).get("opencode-go", {}).get("key")
        if key and key.strip():
            return key.strip()
    except Exception:
        pass
    sys.exit("No key: set OPENCODE_API_KEY or store an OpenCode credential.")


def row_line(row: pd.Series) -> str:
    out = []
    for f in FEATURES:
        v = row[f]
        if f == "SeniorCitizen":
            v = "Yes" if str(v) == "1" else "No"
        elif f == "TotalCharges" and pd.isna(v):
            v = "NA"
        out.append(str(v))
    return "|".join(out)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def build_examples(df: pd.DataFrame, holdout: set, n: int, seed: int) -> pd.DataFrame:
    pool = df[~df["customerID"].isin(holdout)]
    if n >= len(pool):
        return pool
    return pool.sample(n=n, random_state=seed)


def pick_test(pred: pd.DataFrame, per_class: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    ids = []
    for label in (1, 0):
        pool = pred.loc[pred["y_true"] == label, "customerID"].tolist()
        ids += rng.choice(pool, size=min(per_class, len(pool)), replace=False).tolist()
    return ids


def build_state(examples: pd.DataFrame, target: pd.Series) -> str:
    head = ("Labelled telecom customers. Column order: " + ",".join(FEATURES) + "\n"
            "Each row ends with the churn label:\n")
    body = "\n".join(f"{row_line(r)}|{r['Churn']}" for _, r in examples.iterrows())
    tail = ("\n\nNew customer, churn label withheld:\n"
            f"{row_line(target)}|?")
    return head + body + tail


def call_jev(state: str, backend: str, max_attempts: int = 4,
             backoff_base: float = 2.0) -> dict:
    url, model = BACKENDS[backend]
    body = json.dumps({"model": model, "state": state, "questions": QUESTIONS}).encode()
    last_err = None
    for attempt in range(max_attempts):
        req = urllib.request.Request(url, data=body, headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {resolve_key(backend)}",
            "User-Agent": "churn-fewshot/1.0",
        })
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                payload = json.loads(resp.read())
            return {"p": float(payload["answers"]["churn"]["noul"]),
                    "usage": payload.get("usage", {})}
        except urllib.error.HTTPError as exc:
            err = exc.read().decode(errors="replace")[:200]
            last_err = f"HTTP {exc.code}: {err}"
            if exc.code not in (429, 500, 502, 503, 504):
                break
        except Exception as exc:  # noqa: BLE001 - network layer, retry
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(backoff_base * 2 ** attempt)
    raise RuntimeError(last_err)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--examples", type=int, default=300, help="labelled rows in prompt")
    ap.add_argument("--per-class", type=int, default=5, help="test customers per class")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--backend", choices=list(BACKENDS), default="zen")
    ap.add_argument("--dry-run", action="store_true", help="size the prompt, make no calls")
    args = ap.parse_args()

    df = load_data()
    holdout = set(json.loads((BASELINE / "sample.json").read_text(encoding="utf-8"))["customer_ids"])
    pred = pd.read_csv(BASELINE / "predictions.csv")
    by_id = df.set_index("customerID")

    examples = build_examples(df, holdout, args.examples, args.seed)
    test_ids = pick_test(pred, args.per_class, args.seed)

    probe = build_state(examples, by_id.loc[test_ids[0]])
    print(f"examples={len(examples)}  test={len(test_ids)}  backend={args.backend}")
    print(f"prompt chars={len(probe)}  ~tokens={len(probe) / 4:.0f} "
          f"(Jev degrades above ~28k, hard cap 32k)")
    if args.dry_run:
        print("\n--- sample prompt (first 700 chars) ---")
        print(probe[:700])
        return

    baseline_p = pred.set_index("customerID")["p_churn"].to_dict()
    results, failures = {}, []
    for cid in test_ids:
        state = build_state(examples, by_id.loc[cid])
        try:
            results[cid] = call_jev(state, args.backend)
            print(f"  {cid}  fewshot_p={results[cid]['p']:.2f}", flush=True)
        except Exception as exc:  # noqa: BLE001 - record and continue
            failures.append({"customer_id": cid, "error": str(exc)})
            print(f"  {cid}  FAILED: {exc}", file=sys.stderr, flush=True)

    scored = pred[pred["customerID"].isin(results)].copy()
    scored["p_fewshot"] = scored["customerID"].map(lambda c: results[c]["p"])
    y = scored["y_true"].to_numpy()
    p = scored["p_fewshot"].to_numpy()
    metrics = {
        "n": int(len(y)),
        "examples": int(len(examples)),
        "backend": args.backend,
        "accuracy@0.5": round(float(accuracy_score(y, (p >= 0.5).astype(int))), 4),
        "balanced_accuracy@0.5": round(float(balanced_accuracy_score(y, (p >= 0.5).astype(int))), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "baseline_acc@0.5": round(float(accuracy_score(y, (scored["p_churn"] >= 0.5).astype(int))), 4),
        "baseline_roc_auc": round(float(roc_auc_score(y, scored["p_churn"])), 4),
        "failed_calls": len(failures),
    }

    out = HERE / "jev_fewshot_artifacts"
    out.mkdir(exist_ok=True)
    scored.sort_values("customerID").to_csv(out / "predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")

    print("\n" + scored.sort_values("customerID").to_string(index=False))
    print("\n" + json.dumps(metrics, indent=2))
    print(f"\nArtifacts in {out}/")


if __name__ == "__main__":
    main()
