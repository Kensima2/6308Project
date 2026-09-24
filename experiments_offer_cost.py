#!/usr/bin/env python3
"""Does c_offer need the margin factor?  Side-by-side run.

Shipped discount term:  c_offer = d*h*m + F  -- the discount's forgone revenue in
full, because a price cut to a *staying* customer saves no cost, so the whole
d*h*m comes out of contribution.  The legacy alternative is
c_offer = margin*d*h*m + F (the discount counted at margin weight, which
understates it by the margin factor).

Everything else is held fixed (same holdout, c_save = margin*m*R in both, same
save-rate curve), so any difference in threshold / band / total cost is
attributable to the margin factor alone.  Reads the same Jev holdout as
cost_model.py.

Usage: python experiments_offer_cost.py
Writes cost_model_artifacts/offer_margin_experiment.json
"""
import json
from pathlib import Path

import cost_model as cm

BASE = {"discount": 0.20, "months": 6, "margin": 0.50, "save_rate": 0.30,
        "save_kappa": 2.0, "fixed_cost": 10.0}

VARIANTS = [("no_margin (shipped)", False), ("with_margin (legacy)", True)]


def build():
    df = cm.pd.read_csv(cm.CSV)
    holdout_ids = set(json.loads(cm.HOLDOUT_IDS.read_text(encoding="utf-8"))["customer_ids"])
    lookup = cm.build_remaining_lookup(df[~df["customerID"].isin(holdout_ids)])
    return cm.load_data(lookup)


def snapshot(hold, pop, uses_margin):
    res = cm.run_model(hold, pop, {**BASE, "offer_uses_margin": uses_margin})
    by = {r["strategy"]: r for r in res["strategies"]}
    thr = res["thresholds"]
    return {
        "c_offer_mean": round(float(res["per_customer"]["c_offer"].mean()), 2),
        "c_save_mean": round(float(res["per_customer"]["c_save"].mean()), 2),
        "naive_matrix_threshold": thr["naive_matrix"],
        "theory_band": thr["theoretical_band"],
        "optimal_single_threshold": thr["empirical_optimal_single"],
        "per_customer_offered_p_range": thr["per_customer_rule_offered_p_range"],
        "cost_optimal_single": by["cost_optimal_single"]["total_cost"],
        "cost_per_customer_rule": by["per_customer_rule"]["total_cost"],
        "offers_per_customer_rule": by["per_customer_rule"]["offers"],
        "saves_per_customer_rule": by["per_customer_rule"]["expected_saves"],
        "cost_threshold_0.5": by["threshold_0.5"]["total_cost"],
        "cost_intervene_all": by["intervene_all"]["total_cost"],
        "cost_do_nothing": by["do_nothing"]["total_cost"],
    }


def main():
    hold, pop = build()
    snaps = {label: snapshot(hold, pop, uses) for label, uses in VARIANTS}
    shipped, legacy = snaps["no_margin (shipped)"], snaps["with_margin (legacy)"]

    print(f"holdout: n={len(hold)}, churners={int((hold['y_true'] == 1).sum())}")
    print(f"{'metric':<34}{'no margin (shipped)':>22}{'with margin (legacy)':>22}")
    for k in ["c_offer_mean", "c_save_mean", "naive_matrix_threshold",
              "optimal_single_threshold", "cost_optimal_single",
              "cost_per_customer_rule", "offers_per_customer_rule",
              "saves_per_customer_rule", "cost_threshold_0.5",
              "cost_intervene_all", "cost_do_nothing"]:
        print(f"{k:<34}{shipped[k]:>22}{legacy[k]:>22}")
    print(f"{'theory_band':<34}{str(shipped['theory_band']):>22}"
          f"{str(legacy['theory_band']):>22}")
    print(f"{'per_customer_p_range':<34}{str(shipped['per_customer_offered_p_range']):>22}"
          f"{str(legacy['per_customer_offered_p_range']):>22}")

    print("\nDelta (legacy_margin - shipped):")
    for k in ["cost_optimal_single", "cost_per_customer_rule", "offers_per_customer_rule"]:
        print(f"  {k:<32}{legacy[k] - shipped[k]:>+12.2f}")

    out = Path(__file__).parent / "cost_model_artifacts" / "offer_margin_experiment.json"
    out.write_text(json.dumps({"params": BASE, "variants": snaps}, indent=2), encoding="utf-8")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
