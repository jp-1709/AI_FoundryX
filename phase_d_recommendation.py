"""
Phase D: ERPNext Integration  (blueprint §9, Steps 12-14)
============================================================
Step 12: Create an "AI Charge Recommendation" entry from a Phase C run,
         visible in ERPNext (Draft status) — DONE via create_recommendation().
Step 13: Operator reviews in the Frappe desk UI — Accept/Modify/Reject.
         This is native Frappe form behaviour once the doctype exists (the
         'status' Select field + standard permissions); nothing custom to
         build here beyond the doctype itself, which is already created.
Step 14: After the heat completes, capture actual_energy_kwh, compute
         prediction_error, close the loop — DONE via close_feedback_loop().

NOT built in this pass (flagged, not silently done):
    §10.1's live webhook (`before_save` hook firing create_recommendation()
    automatically whenever an operator opens a new Pouring draft) requires a
    custom Frappe app (`bench new-app`, hooks.py, `bench migrate`) — a real
    change to the live bench's installed apps and possibly a service
    restart. That's a materially bigger, less reversible action than
    creating a custom doctype (which is just data, removable from the UI),
    so it needs an explicit go-ahead rather than being done as part of this
    pass. create_recommendation() below is the manual/scripted equivalent —
    run it whenever planning the next heat for a grade.

Confidence reporting: predicted_confidence_note is now computed live from
models/phase_b_metrics.csv for the SPECIFIC grade/target combination actually
used (build_confidence_note() below), instead of a single static hand-typed
R² string applying to every grade regardless of what was actually trained —
plus a sentence naming which charge-mix bounds tier(s) fired (percentile /
shrinkage / ceq / category_prior; see phase_c_optimizer.py). The cost fields
remain the trustworthy part, grounded in Bin.valuation_rate.
"""

from __future__ import annotations

import json
import logging
from datetime import date

import pandas as pd
import requests

from config import Config
from phase_c_optimizer import solve as solve_lp

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                     datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger(__name__)

BASE_DIR = Config.BASE_DIR
URL = Config.FRAPPE_URL
HEADERS = {**Config.HEADERS, "Content-Type": "application/json"}


def build_confidence_note(grade: str, result: pd.DataFrame) -> str:
    """Computed live from this grade's actual Phase B metrics and the
    charge-mix bounds tier(s) that fired for this specific recommendation —
    replaces the old static, hand-typed LOW_CONFIDENCE_NOTE."""
    metrics_path = Config.MODELS_DIR / "phase_b_metrics.csv"
    tiers = sorted(result["bounds_tier"].unique().tolist()) if "bounds_tier" in result.columns else ["unknown"]
    tier_part = f"Charge-mix bounds source: {', '.join(tiers)}."

    if not metrics_path.exists():
        return (f"No Phase B models have been trained yet ({metrics_path.name} not found) — "
                f"predicted_energy_kwh/duration/yield fields are not populated. {tier_part}")

    try:
        metrics = pd.read_csv(metrics_path)
    except pd.errors.EmptyDataError:
        metrics = pd.DataFrame()
    if "is_best" not in metrics.columns:
        return f"No Phase B metrics available yet (empty metrics file). {tier_part}"
    best = metrics[metrics["is_best"] == True]
    grade_rows = best[best["subset"] == f"Grade_{grade}"]
    if grade_rows.empty:
        grade_rows = best[best["subset"] == "Global (All Grades)"]
        scope = "global model (no grade-specific model — insufficient grade-level data)"
    else:
        scope = f"grade-specific model (Grade_{grade})"

    if grade_rows.empty:
        model_part = "No Phase B metrics available for this grade or the global model."
    else:
        r2_summary = ", ".join(f"{row.target}: R²={row.r2:.2f}" for row in grade_rows.itertuples())
        model_part = f"Model confidence ({scope}): {r2_summary}."

    return f"{model_part} {tier_part}"


def create_recommendation(grade: str, target_mass_kg: float, furnace: str | None = None,
                           predicted_energy_kwh: float | None = None,
                           predicted_duration_min: float | None = None,
                           predicted_yield_pct: float | None = None,
                           model_version: str = "phase_c_optimizer LP v1") -> str:
    """
    Step 12. Runs the Phase C LP for (grade, target_mass_kg), writes a real
    'AI Charge Recommendation' record (status=Draft) into ERPNext, and
    returns its name. Predictions (if supplied — e.g. from phase_c_synthetic's
    scoring) are stored in the low-confidence section, clearly labelled.
    """
    result = solve_lp(grade, target_mass_kg)

    items = []
    for _, row in result.iterrows():
        if row["recommended_kg"] <= 0:
            continue
        items.append({
            "raw_material_code": row["item_code"],
            "is_alloy": 1 if row["is_alloy"] else 0,
            "recommended_qty_kg": row["recommended_kg"],
            "unit_rate": row["cost_per_kg"],
            "line_cost": row["line_cost"],
            "historical_pct_range": row["historical_pct_range"],
        })

    doc = {
        "doctype": "AI Charge Recommendation",
        "recommendation_date": str(date.today()),
        "grade": grade,
        "target_mass_kg": target_mass_kg,
        "status": "Draft",
        "model_version": model_version,
        "predicted_confidence_note": build_confidence_note(grade, result),
        "estimated_scrap_cost": result.attrs["total_cost"],
        "estimated_total_cost": result.attrs["total_cost"],
        "recommended_charge_items": items,
    }
    if furnace:
        doc["furnace"] = furnace
    if predicted_energy_kwh is not None:
        doc["predicted_energy_kwh"] = predicted_energy_kwh
    if predicted_duration_min is not None:
        doc["predicted_melt_time_min"] = predicted_duration_min
    if predicted_yield_pct is not None:
        doc["predicted_yield_pct"] = predicted_yield_pct

    r = requests.post(f"{URL}/api/resource/AI Charge Recommendation", headers=HEADERS,
                       data=json.dumps(doc), timeout=30)
    if r.status_code not in (200, 201):
        raise RuntimeError(f"Failed to create recommendation: {r.status_code} {r.text[:500]}")
    name = r.json()["data"]["name"]
    log.info("Created %s: grade=%s mass=%.0fkg cost=Rs%.2f, %d line items",
              name, grade, target_mass_kg, result.attrs["total_cost"], len(items))
    return name


def close_feedback_loop(recommendation_name: str, pouring_name: str) -> dict:
    """
    Step 14. Pulls the completed Pouring's actual energy, links it to the
    recommendation, computes prediction_error_kwh, and sets status=Completed.
    """
    r = requests.get(f"{URL}/api/resource/Pouring/{pouring_name}", headers=HEADERS, timeout=20)
    if r.status_code != 200:
        raise RuntimeError(f"Could not fetch Pouring {pouring_name}: {r.status_code}")
    pouring = r.json()["data"]
    actual_energy = pouring.get("total_power_consumed") or pouring.get("power_consumed")
    if actual_energy is None:
        raise RuntimeError(f"Pouring {pouring_name} has no recorded energy consumption yet.")

    r2 = requests.get(f"{URL}/api/resource/AI Charge Recommendation/{recommendation_name}",
                       headers=HEADERS, timeout=20)
    rec = r2.json()["data"]
    predicted = rec.get("predicted_energy_kwh")
    error = (actual_energy - predicted) if predicted is not None else None

    update = {"linked_pouring": pouring_name, "actual_energy_kwh": actual_energy, "status": "Completed"}
    if error is not None:
        update["prediction_error_kwh"] = error

    r3 = requests.put(f"{URL}/api/resource/AI Charge Recommendation/{recommendation_name}",
                       headers=HEADERS, data=json.dumps(update), timeout=30)
    if r3.status_code != 200:
        raise RuntimeError(f"Failed to update recommendation: {r3.status_code} {r3.text[:500]}")

    log.info("Closed feedback loop for %s <- %s: actual=%.1f kWh, predicted=%s, error=%s",
              recommendation_name, pouring_name, actual_energy,
              f"{predicted:.1f}" if predicted is not None else "n/a",
              f"{error:+.1f} kWh" if error is not None else "n/a")
    return update


if __name__ == "__main__":
    import argparse
    Config.validate()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("create")
    p1.add_argument("--grade", required=True)
    p1.add_argument("--mass", type=float, default=540.0)
    p1.add_argument("--energy", type=float, default=None)
    p1.add_argument("--duration", type=float, default=None)
    p1.add_argument("--yield_pct", type=float, default=None)

    p2 = sub.add_parser("close")
    p2.add_argument("--recommendation", required=True)
    p2.add_argument("--pouring", required=True)

    args = ap.parse_args()
    if args.cmd == "create":
        name = create_recommendation(args.grade, args.mass, predicted_energy_kwh=args.energy,
                                       predicted_duration_min=args.duration, predicted_yield_pct=args.yield_pct)
        print(f"Created: {name}")
    elif args.cmd == "close":
        result = close_feedback_loop(args.recommendation, args.pouring)
        print(json.dumps(result, indent=2))
