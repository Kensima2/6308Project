#!/usr/bin/env python3
"""Load, clean and split the IBM Telco customer-churn CSV.

The raw file is never modified. `clean()` returns a cleaned frame in memory and
every pipeline stage calls it directly, so no intermediate CSV can drift out of
step with the cleaning rules. `python telco_data.py` writes a local snapshot to
`data/` for inspection only; nothing in the pipeline reads it back.

Cleaning decisions (all reported in the stats dict):
  * `TotalCharges` is text in the raw file with 11 blanks, every one of them a
    `tenure == 0` customer who has not been billed yet. Coerce to numeric and
    impute the mean of the billed training rows by default (the IBM tutorial
    convention); `impute="zero"` and `impute="monthly"` are kept as
    sensitivity options.
  * `SeniorCitizen` stays 0/1; it is the only categorical-looking column that is
    already numeric.
  * 18 groups of customers (42 rows) share an identical feature vector but
    disagree on `Churn`. They are reported and, by default, excluded from
    *training* only — the evaluation rows are never touched.
  * `customerID` is kept in the frame for joins but is not a feature.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
# Local inspection snapshot only: `python telco_data.py` writes it and nothing
# reads it back. The pipeline always calls clean() in memory, so this file can
# never shadow the shipped cleaning rules. Gitignored; not a committed artifact.
CLEAN_CSV = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.cleaned.csv"
SAMPLE_JSON = ROOT / "jev_baseline_artifacts" / "sample.json"

ID = "customerID"
TARGET = "Churn"
POSITIVE = "Yes"

SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies"]


def load_raw(path: Path | str = RAW_CSV) -> pd.DataFrame:
    """Read the committed raw CSV, untouched."""
    return pd.read_csv(path)


IMPUTE_RULES = ("mean", "zero", "monthly")


def clean(df: pd.DataFrame, impute: str = "mean") -> tuple[pd.DataFrame, dict]:
    """Return (cleaned frame, cleaning stats). Input frame is not modified.

    `impute` is the TotalCharges rule for the 11 blank rows: "mean" (shipped;
    the mean of the billed training rows), "zero", or "monthly" (first invoice
    = one month of charges).
    """
    if impute not in IMPUTE_RULES:
        raise ValueError(f"impute must be one of {IMPUTE_RULES}, got {impute!r}")
    out = df.copy()
    stats: dict = {"raw_rows": int(len(out)), "raw_cols": int(out.shape[1])}

    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    blanks = out["TotalCharges"].isna()
    stats["totalcharges_blank_rows"] = int(blanks.sum())
    stats["totalcharges_blank_with_tenure_zero"] = int((blanks & (out["tenure"] == 0)).sum())
    stats["totalcharges_impute_rule"] = impute
    stats["totalcharges_imputed_rows"] = int(blanks.sum())
    if impute == "monthly":
        out.loc[blanks, "TotalCharges"] = out.loc[blanks, "MonthlyCharges"]
    elif impute == "mean":
        reference = _impute_mean_reference(out, blanks)
        out.loc[blanks, "TotalCharges"] = reference
        stats["totalcharges_impute_reference"] = round(reference, 4)
    else:  # zero
        out.loc[blanks, "TotalCharges"] = 0.0

    stats["rows_after_clean"] = int(len(out))
    stats["null_cells_after_clean"] = int(out.isna().sum().sum())
    stats["positive_rate"] = round(float((out[TARGET] == POSITIVE).mean()), 4)

    stats["duplicate_feature_rows"] = int(feature_frame(out).duplicated(keep=False).sum())
    mask, key = _conflicts(out)
    stats["conflicting_duplicate_rows"] = int(mask.sum())
    stats["conflicting_duplicate_groups"] = int(key[mask].nunique())
    return out, stats


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Columns a model may look at: everything except the id and the target."""
    return df.drop(columns=[ID, TARGET])


def _conflicts(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(mask of rows in mixed-label duplicate groups, their group keys)."""
    key = feature_frame(df).astype(str).agg("|".join, axis=1)
    mixed = df[TARGET].astype(str).groupby(key).transform("nunique").gt(1)
    return mixed, key


def conflicting_duplicate_ids(df: pd.DataFrame) -> list[str]:
    """IDs belonging to feature-identical groups that disagree on `Churn`.

    A feature vector that maps to two different labels is unlearnable noise, so
    these rows are dropped from training (`drop_conflicts=True`). Evaluation
    frames are never filtered with this.
    """
    mask, _ = _conflicts(df)
    return sorted(df.loc[mask, ID].tolist())


def holdout_ids(path: Path | str = SAMPLE_JSON) -> list[str]:
    """The 300 seed-42 IDs the Jev baseline was scored on."""
    return json.loads(Path(path).read_text(encoding="utf-8"))["customer_ids"]


def _impute_mean_reference(df: pd.DataFrame, blanks: pd.Series) -> float:
    """Mean TotalCharges of the billed training rows.

    The 300-row holdout is fixed and known, so the reference excludes it: the
    shipped imputation never reads an evaluation row. Frames that do not
    contain the holdout fall back to their own billed rows.
    """
    try:
        in_holdout = df[ID].isin(holdout_ids())
    except (FileNotFoundError, KeyError):
        in_holdout = pd.Series(False, index=df.index)
    train_billed = ~in_holdout & ~blanks
    if not train_billed.any():
        train_billed = ~blanks
    return float(df.loc[train_billed, "TotalCharges"].mean())


def holdout_mask(df: pd.DataFrame) -> pd.Series:
    """Boolean mask selecting the fixed holdout rows of `df`."""
    return df[ID].isin(holdout_ids()).to_numpy()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineered columns. Every source column is kept and nothing reads the label."""
    x = df.copy()
    tenure = x["tenure"]
    months_billed = x["MonthlyCharges"] * tenure

    x["num_services"] = ((x[SERVICES] == "Yes").sum(axis=1)
                         + (x["PhoneService"] == "Yes").astype(int)
                         + (x["MultipleLines"] == "Yes").astype(int))
    x["no_internet"] = (x["InternetService"] == "No").astype(int)
    x["is_m2m"] = (x["Contract"] == "Month-to-month").astype(int)
    x["is_two_year"] = (x["Contract"] == "Two year").astype(int)
    x["is_fiber"] = (x["InternetService"] == "Fiber optic").astype(int)
    x["is_echeck"] = (x["PaymentMethod"] == "Electronic check").astype(int)
    x["autopay"] = x["PaymentMethod"].str.contains("automatic").astype(int)
    x["bundle_support"] = ((x["OnlineSecurity"] == "Yes") & (x["TechSupport"] == "Yes")).astype(int)

    # TotalCharges ~= tenure * MonthlyCharges, so the gap is the only new information
    # there: a non-zero gap means the price changed during the account's life.
    x["charge_gap"] = months_billed - x["TotalCharges"]
    x["avg_charge"] = x["TotalCharges"] / tenure.replace(0, np.nan)
    x["avg_charge"] = x["avg_charge"].fillna(x["MonthlyCharges"])
    x["charge_ratio"] = x["MonthlyCharges"] / x["avg_charge"]

    x["tenure_years"] = tenure / 12.0
    x["is_new"] = (tenure <= 6).astype(int)
    x["long_tenure"] = (tenure >= 24).astype(int)

    # Interactions: month-to-month has no exit cost, so its slope on tenure is the
    # strongest contract signal a purely additive model cannot fit on its own.
    x["m2m_x_tenure"] = x["is_m2m"] * tenure
    x["two_year_x_tenure"] = x["is_two_year"] * tenure
    x["fiber_x_m2m"] = x["is_fiber"] * x["is_m2m"]
    x["echeck_x_m2m"] = x["is_echeck"] * x["is_m2m"]
    x["monthly_x_services"] = x["MonthlyCharges"] * x["num_services"]
    x["services_per_year"] = x["num_services"] / (x["tenure_years"] + 1.0)
    x["contract_tenure_band"] = x["Contract"] + " | " + pd.cut(
        tenure, [-1, 6, 12, 24, 48, np.inf], labels=["0-6", "7-12", "13-24", "25-48", "49+"]
    ).astype(str)
    return x


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(CLEAN_CSV),
                        help="inspection snapshot destination (gitignored; the "
                             "pipeline reads clean() in memory, never this file)")
    parser.add_argument("--impute", choices=IMPUTE_RULES, default="mean",
                        help="TotalCharges imputation rule (default: mean)")
    args = parser.parse_args()

    raw = load_raw()
    cleaned, stats = clean(raw, impute=args.impute)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(out, index=False)

    ids = set(holdout_ids())
    train = cleaned[~cleaned[ID].isin(ids)]
    stats["holdout_rows"] = int(cleaned[ID].isin(ids).sum())
    stats["train_rows"] = int(len(train))
    print(json.dumps(stats, indent=2))
    print(f"\nwrote {out}  ({len(cleaned)} rows x {cleaned.shape[1]} cols)")


if __name__ == "__main__":
    main()
