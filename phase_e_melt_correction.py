"""
Phase E: Melt Correction Recommender
=======================================
Given a Melting record whose latest spectro readings are out of the grade's
spec range, recommends the minimum-cost material addition to bring EVERY
out-of-range element back into spec — targeting the NEAREST in-spec bound,
not the range midpoint, per the explicit cost-minimization goal: less
correction material added = less cost, and "just barely in spec" is the
cheapest way to be compliant.

This is formulated as an LP (same family as phase_c_optimizer.py):

    minimize   sum(cost_j * m_j)                for corrective materials j
    subject to lo_i <= (M*x_i + sum_j(m_j*A_ij)) / (M + sum_j m_j) <= hi_i
               for every spectro element i on the Melting record
               m_j >= 0

Solved by binary-searching added mass per material isn't necessary — the
concentration constraint is nonlinear in m_j (mass appears in numerator AND
denominator), so this is solved as a small NLP via scipy.optimize.minimize
with SLSQP (linprog can't handle the nonlinear denominator directly).

HONEST LIMITATION, stated up front:
    The pool of "known composition" corrective materials is only the 11
    alloy/pig-iron items backfilled with standard-spec chemistry earlier
    this session (see data_extractor.py). For an EXCESS element (needs
    dilution), the metallurgically normal move is "add more cheap bulk
    scrap" (MS Scrap, CI Boring) — but those materials' real composition is
    still unknown (the same gap flagged all session), so they CANNOT be
    offered as dilution candidates here. The LP will instead pick whichever
    known-composition material is cheapest and low enough in that element,
    which may not match what a metallurgist would actually reach for. This
    prints as an explicit warning whenever it happens, rather than silently
    recommending something a real melter wouldn't use.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv
from scipy.optimize import minimize

from phase_c_optimizer import fetch_item_costs, fetch_stock, fetch_grade_materials

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                     datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
load_dotenv(dotenv_path=BASE_DIR / ".env")
URL = os.getenv("FRAPPE_URL")
KEY = os.getenv("FRAPPE_API_KEY")
SEC = os.getenv("FRAPPE_API_SECRET")
HEADERS = {"Authorization": f"token {KEY}:{SEC}", "Content-Type": "application/json"}

# The 11 items backfilled with standard-spec composition this session
# (see data_extractor.py's fetch_item_chemical_compositions / the
# STANDARD_COMPOSITIONS dict used to populate custom_*_pct fields).
KNOWN_COMPOSITION_ITEMS = [
    "RW-2425-0002", "MLT-2425-0012", "MLT-2425-0013", "MLT-2425-0018", "MLT-2425-0007",
    "MLT-2425-0001", "RW-2425-0003", "MLT-2425-0016", "ALS-2526-0031", "ALS-2425-0016",
    "CUNS-2425-0754",
]
# Must match exactly the 11 custom_*_pct fields actually created this session
# (data_extractor.py's STANDARD_COMPOSITIONS backfill) — "Cu%" (copper) has no
# corresponding custom field and is deliberately left out here, not a typo.
ELEMENT_MAP = {"C%": "carbon", "Si%": "silicon", "Mn%": "manganese", "P%": "phosphorus",
               "S%": "sulfur", "Cr%": "chromium", "Ni%": "nickel", "Mg%": "magnesium",
               "Ba%": "barium", "Ca%": "calcium", "Al%": "aluminium"}


def fetch_item_composition(item_codes: list[str]) -> dict[str, dict[str, float]]:
    r = requests.get(f"{URL}/api/resource/Item", headers=HEADERS,
                      params={"filters": json.dumps([["name", "in", item_codes]]),
                              "fields": json.dumps(["name"] + [f"custom_{e}_pct" for e in ELEMENT_MAP.values()]
                                                    + ["custom_chemistry_data_source"]),
                              "limit_page_length": 100}, timeout=20)
    out = {}
    for d in r.json().get("data", []):
        if d.get("custom_chemistry_data_source") not in ("Standard Spec", "Lab Certified"):
            continue
        out[d["name"]] = {e: d.get(f"custom_{e}_pct") or 0.0 for e in ELEMENT_MAP.values()}
    return out


def recommend_correction(melting_name: str) -> dict:
    r = requests.get(f"{URL}/api/resource/Melting/{melting_name}", headers=HEADERS, timeout=20)
    melt = r.json()["data"]
    if melt.get("correction_status") != "Correction Needed":
        log.info("%s: correction_status='%s' — nothing to do.", melting_name, melt.get("correction_status"))
        return {"status": melt.get("correction_status"), "recommendations": []}

    M = melt["total_consumed_weight"]
    out_of_spec = []
    all_tested = []   # every element with a reading on file — ALL of these must stay
                       # in-range after the fix, not just the one currently failing,
                       # otherwise a correction can fix one element by breaking another
                       # (confirmed this happens in practice: see module docstring / session notes —
                       # a Ferro Silicon fix for excess carbon was found to spike Si% from
                       # 2.0% to 7.84%, itself blowing through its own 1.8-2.2% spec, before
                       # this constraint existed).
    for row in melt["spectro_readings"]:
        if row.get("latest_reading") and row.get("standard_range"):
            parts = row["standard_range"].replace("%", "").split("-")
            lo, hi = float(parts[0]), float(parts[1])
            elem_key = ELEMENT_MAP.get(row["spectro_type"])
            entry = {"spectro_type": row["spectro_type"], "elem_key": elem_key,
                      "current": row["latest_reading"], "lo": lo, "hi": hi}
            all_tested.append(entry)
            if not row.get("in_spec"):
                out_of_spec.append({
                    **entry,
                    "target": hi if row["latest_reading"] > hi else lo,  # nearest bound
                    "issue": "Excess (needs dilution)" if row["latest_reading"] > hi else "Deficient (needs alloy addition)",
                })

    if not out_of_spec:
        return {"status": "All In Spec", "recommendations": []}

    log.info("%s: %d element(s) out of spec: %s", melting_name, len(out_of_spec),
              [o["spectro_type"] for o in out_of_spec])

    # Restrict candidates to materials this specific grade actually uses
    # (Grade Master's own grade_items_details + grade_alloys) — otherwise
    # nothing stops the LP from reaching for e.g. Magnesium (an SG/ductile-iron
    # treatment agent) on a grey-iron grade like FG-200 that never lists it as
    # an eligible alloy at all. Confirmed this happens without this filter.
    grade = melt.get("grade")
    eligible_codes = set(KNOWN_COMPOSITION_ITEMS)
    if grade:
        charge_items, alloy_items = fetch_grade_materials(grade)
        grade_codes = {c for c, _ in charge_items} | {c for c, _ in alloy_items}
        eligible_codes &= grade_codes
        if not eligible_codes:
            log.warning("No overlap between known-composition items and grade %s's own material list — "
                        "falling back to the full known-composition pool (less grade-accurate).", grade)
            eligible_codes = set(KNOWN_COMPOSITION_ITEMS)

    comp = fetch_item_composition(list(eligible_codes))
    costs = fetch_item_costs(list(comp.keys()))
    stock = fetch_stock(list(comp.keys()))
    materials = [c for c in comp if not np.isnan(costs.get(c, (np.nan,))[0])]

    if not materials:
        log.warning("No known-composition materials with valid cost — cannot compute a correction.")
        return {"status": "Correction Needed", "recommendations": [], "error": "no priced known-composition materials"}

    # Warn if, for any excess element, every candidate material is ITSELF
    # above the target — i.e. no real dilution option exists in our known set.
    for o in out_of_spec:
        if o["issue"].startswith("Excess"):
            diluters = [m for m in materials if comp[m].get(o["elem_key"], 0) < o["target"]]
            if not diluters:
                log.warning("No known-composition material is low enough in %s to dilute — "
                            "the real answer here is 'add more base scrap', whose composition is "
                            "unknown. Recommendation below may not be metallurgically ideal.", o["spectro_type"])

    n = len(materials)
    cost_arr = np.array([costs[m][0] for m in materials])

    def resulting_conc(m_added, elem_key, current):
        total_added = m_added.sum()
        added_elem_mass = sum(m_added[j] * comp[materials[j]].get(elem_key, 0.0) / 100.0 for j in range(n))
        current_elem_mass = M * current / 100.0
        new_mass = M + total_added
        if new_mass <= 0:
            return current
        return 100.0 * (current_elem_mass + added_elem_mass) / new_mass

    # Soft-constrained formulation, not hard constraints: minimize cost PLUS a
    # heavy penalty for any element left outside [lo, hi]. A hard-constrained
    # LP simply refuses to answer when nothing in the known-material pool can
    # satisfy every element simultaneously (confirmed this happens on real
    # data — a heat needing both Si and P diluted, where every known material
    # is itself too high in one or both) — which is honest, but useless to an
    # operator who still has to charge something. This formulation always
    # converges to its best achievable answer, and separately reports whether
    # that answer actually reaches spec (`fully_corrected`) or only reduces
    # the violation (`still_out_of_spec` per element) — so "best we can do"
    # is never silently presented as "problem solved".
    PENALTY_PER_PCT_OUT_OF_SPEC = 1_000_000.0  # dominate any real cost difference

    def violation(m_added):
        total = 0.0
        for o in all_tested:
            conc = resulting_conc(m_added, o["elem_key"], o["current"])
            if conc < o["lo"]:
                total += o["lo"] - conc
            elif conc > o["hi"]:
                total += conc - o["hi"]
        return total

    def objective(m_added):
        return float(np.dot(cost_arr, m_added)) + PENALTY_PER_PCT_OUT_OF_SPEC * violation(m_added)

    constraints = []  # bounds-only below; the range requirement is now a penalty term, not a hard constraint

    # Only genuine base/charge materials are safe to add in bulk for dilution.
    # Everything else in KNOWN_COMPOSITION_ITEMS is a trace alloy/treatment
    # agent (ferroalloys, Magnesium for SG treatment, inoculants, carbon
    # raisers) — real single-heat usage is single-digit-to-teens of kg (see
    # phase_c_optimizer's historical_pct_bounds max_kg values). Without this
    # cap the LP will happily prescribe e.g. 42kg of Magnesium as a "cheap
    # carbon diluent" purely because the mass-balance math allows it — a real
    # melter would never bulk-dose Mg like that. This is a placeholder ceiling
    # (ALLOY_MAX_KG), not grade/data-derived per material yet; tighten it with
    # real historical per-grade max usage if this goes into real use.
    BULK_DILUENT_ITEMS = {"MLT-2425-0001", "RW-2425-0003"}  # Pig Iron HiSi, Pig Iron S/G — real base charge materials
    ALLOY_MAX_KG = 20.0
    bounds = [
        (0, stock.get(materials[j], 1e6)) if materials[j] in BULK_DILUENT_ITEMS
        else (0, min(ALLOY_MAX_KG, stock.get(materials[j], ALLOY_MAX_KG)))
        for j in range(n)
    ]
    x0 = np.zeros(n)
    # Multi-start: SLSQP can land in a poor local optimum from an all-zero
    # start when the objective has a steep penalty term. Try a few starting
    # points (zero, and each bulk diluent alone at a mid-range dose) and keep
    # the best (lowest objective value) result.
    starts = [x0]
    for j, m in enumerate(materials):
        if m in BULK_DILUENT_ITEMS:
            x_try = np.zeros(n)
            x_try[j] = min(bounds[j][1], M * 0.3)
            starts.append(x_try)

    best_res = None
    for start in starts:
        res = minimize(objective, start, method="SLSQP", bounds=bounds,
                        options={"maxiter": 300, "ftol": 1e-8})
        if best_res is None or (res.fun is not None and res.fun < best_res.fun):
            best_res = res
    res = best_res

    recommendations = []
    total_cost = 0.0
    for j, m in enumerate(materials):
        if res.x[j] > 0.01:
            line_cost = res.x[j] * cost_arr[j]
            total_cost += line_cost
            recommendations.append({
                "material": m, "qty_kg": round(float(res.x[j]), 3),
                "cost_per_kg": cost_arr[j], "line_cost": round(line_cost, 2),
            })

    remaining_violation = violation(res.x)
    fully_corrected = remaining_violation < 0.01
    for o in out_of_spec:
        final = resulting_conc(res.x, o["elem_key"], o["current"])
        o["final_predicted"] = round(final, 3)
        o["reaches_spec"] = bool(o["lo"] <= final <= o["hi"])

    if not recommendations:
        log.warning("Optimizer found no beneficial addition at all (even a partial improvement) — "
                     "the known-composition material pool has nothing relevant to offer here.")
    elif fully_corrected:
        log.info("Best-effort correction reaches full spec compliance on all tracked elements.")
    else:
        log.warning("Best-effort correction found (remaining out-of-spec total=%.3f pct-points) but does "
                    "NOT fully reach spec on every element with the known-composition material pool — "
                    "see per-element 'reaches_spec' flags. This is the closest achievable answer, not a fix.",
                    remaining_violation)

    return {"status": "Correction Needed", "fully_corrected": fully_corrected,
            "out_of_spec": out_of_spec, "recommendations": recommendations, "total_cost": round(total_cost, 2)}


def write_back(melting_name: str, result: dict):
    """Writes the computed recommendations into the Melting record's child table.
    Always writes SOMETHING for a Correction Needed status — even when the
    optimizer finds no beneficial addition at all — so the table is never
    silently empty with no explanation of why."""
    if result.get("status") != "Correction Needed":
        return

    fully = result.get("fully_corrected")
    child_rows = []
    for o in result.get("out_of_spec", []):
        note = (
            "Reaches spec." if o.get("reaches_spec") else
            f"Best effort only — predicted {o.get('final_predicted')}%, still outside {o['lo']}-{o['hi']}%."
        )
        if not result.get("recommendations"):
            child_rows.append({
                "element": o["spectro_type"], "current_reading": o["current"],
                "target_bound_hit": o["target"], "issue": o["issue"],
                "predicted_after_correction": o.get("final_predicted"),
                "reaches_spec": 1 if o.get("reaches_spec") else 0,
                "note": "No beneficial material found in the known-composition pool for this element.",
            })
            continue
        # attribute cost proportionally isn't exact for multi-element corrections;
        # report the whole recommended basket against each affected element for transparency
        for rec in result["recommendations"]:
            child_rows.append({
                "element": o["spectro_type"], "current_reading": o["current"],
                "target_bound_hit": o["target"], "issue": o["issue"],
                "recommended_material": rec["material"], "recommended_qty_kg": rec["qty_kg"],
                "added_cost": rec["line_cost"],
                "predicted_after_correction": o.get("final_predicted"),
                "reaches_spec": 1 if o.get("reaches_spec") else 0,
                "note": note,
            })

    update = {"correction_recommendations": child_rows, "total_correction_cost": result.get("total_cost", 0)}
    r = requests.put(f"{URL}/api/resource/Melting/{melting_name}", headers=HEADERS, data=json.dumps(update), timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"Failed to write back: {r.status_code} {r.text[:400]}")
    log.info("Wrote %d correction rows (fully_corrected=%s), total cost Rs%.2f, back to %s",
              len(child_rows), fully, result.get("total_cost", 0), melting_name)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--melting", required=True)
    args = ap.parse_args()
    result = recommend_correction(args.melting)
    print(json.dumps(result, indent=2, default=str))
    if result.get("status") == "Correction Needed":
        write_back(args.melting, result)
