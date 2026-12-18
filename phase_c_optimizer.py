"""
Phase C: Charge-Mix Cost Optimizer  (v1 — cost + weightage, chemistry DEFERRED)
================================================================================
Steel Melting Foundry — AI Optimization System

Scope of this version, deliberately limited to what today's data can support
honestly:

    INCLUDED
      - Minimize material cost for a target batch mass, for a given grade.
      - Weightage bounds per material are DATA-DRIVEN: the 5th-95th percentile
        of actual historical usage (as a fraction of charge weight) across
        real Pouring records for that grade — NOT the Element Composition
        doctype's item_percentage (that field was verified this session to be
        stale/unpopulated on several grades) and NOT a single point recipe
        (Grade Master.grade_items_details) taken as a hard target (real
        practice varies 86-94% around it, per Phase B analysis).
      - Current stock constraint (Bin, summed across warehouses).
      - Furnace capacity constraint (total batch mass).

    LAYERED, STATISTICALLY-GROUNDED BOUNDS (replaces the old flat-magic-number
    fallback):
      - "percentile" tier: unchanged — 5th-95th percentile of historical
        share, used only when a material has enough nonzero historical heats
        (Config.MIN_HEATS_FOR_PERCENTILE) to make that percentile stable.
      - "shrinkage"/"ceq"/"category_prior" tiers: for sparse or missing
        history, James-Stein / empirical-Bayes shrinkage (Efron & Morris,
        1975, "Data Analysis Using Stein's Estimator and Its
        Generalizations") toward a sensible prior, instead of an arbitrary
        flat 0-5%/0-2% default — see historical_pct_bounds() below.

    OPTIONAL ELEMENT-COMPOSITION CONSTRAINT — added, but deliberately narrow:
      The chemistry constraint from the reference LP formulation
      (A_i^min*m <= sum(A_ij*x_j) <= A_i^max*m) is now wired in, but ONLY for
      materials in KNOWN_COMPOSITION_ITEMS (the ~11 items with real backfilled
      composition). It is NOT applied to the ~90% of charge weight that is
      scrap (MS Scrap, CI Boring, RR Returns) — that composition is still
      unknown and faking it would produce a recommender that *looks*
      chemistry-aware but is quietly wrong on the dimension that matters
      most, exactly the risk this module originally deferred the constraint
      to avoid. The classic OR "blending/feed-mix problem" formulation
      (Dantzig, 1947, the diet-problem LP; Markowitz & Manne, 1957, "On the
      Solution of Discrete Programming Problems") is linear here because
      total charge mass is fixed, unlike phase_e_melt_correction.py's
      variable-mass dilution case — so it plugs in as ordinary A_ub/b_ub rows
      rather than needing an NLP. If those rows make the LP infeasible, the
      solver falls back to the cost-only LP and logs a warning, so an
      operator always gets a usable answer.

Solver: scipy.optimize.linprog (HiGHS).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import linprog

from config import Config, KNOWN_COMPOSITION_ITEMS, ELEMENT_MAP, compute_ceq

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                     datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger(__name__)

BASE_DIR = Config.BASE_DIR
URL = Config.FRAPPE_URL
HEADERS = Config.HEADERS


@dataclass
class Material:
    item_code: str
    item_name: str
    is_alloy: bool
    cost_per_kg: float
    stock_kg: float
    pct_min: float   # % of total charge mass, lower bound (see bounds_tier)
    pct_max: float   # % of total charge mass, upper bound (see bounds_tier)
    bounds_tier: str = ""  # "percentile" | "shrinkage" | "ceq" | "category_prior"
    price_flag: str = ""   # non-empty if the fetched price looked anomalous


# ---------------------------------------------------------------------------
# Data fetchers (live ERPNext)
# ---------------------------------------------------------------------------

def fetch_item_costs(item_codes: list[str]) -> dict[str, tuple[float, str]]:
    """
    Stock-weighted average `valuation_rate` from Bin, per item code.

    Item Price was tried first and rejected: it's a manually-maintained price
    list with no cross-check, and produced a real error this session (RR
    Returns showed Rs 1221/kg under 'Standard Buying' vs Rs 1/kg under
    'Common Party' for the identical item — a likely Rs/tonne-into-Rs/kg
    entry mistake that silently dominated the whole recommendation).

    Bin.valuation_rate is ERPNext's own perpetual-inventory moving-average
    cost — grounded in actual stock transactions, not a price list someone
    typed in. We weight by actual_qty across warehouses so a stale valuation
    left over in an empty (0 kg) warehouse can't skew the number — those do
    show up in this data (e.g. CI Boring has empty warehouses valued at
    Rs 2067/kg and Rs 10062/kg, clearly stale, next to real stock at Rs 25-36/kg).
    """
    r = requests.get(f"{URL}/api/resource/Bin", headers=HEADERS,
                      params={"filters": json.dumps([["item_code", "in", item_codes]]),
                              "fields": json.dumps(["item_code", "warehouse", "actual_qty", "valuation_rate"]),
                              "limit_page_length": 1000}, timeout=20)
    df = pd.DataFrame(r.json().get("data", []))
    costs: dict[str, tuple[float, str]] = {}
    for code in item_codes:
        sub = df[(df["item_code"] == code) & (df["actual_qty"] > 0)]
        if sub.empty or sub["valuation_rate"].sum() == 0:
            costs[code] = (float("nan"), "NO STOCK/VALUATION FOUND — excluded from cost objective, needs manual entry")
            continue
        wavg = float((sub["actual_qty"] * sub["valuation_rate"]).sum() / sub["actual_qty"].sum())
        flag = ""
        lo, hi = sub["valuation_rate"].min(), sub["valuation_rate"].max()
        if lo > 0 and hi / lo > 3:
            flag = (f"valuation_rate varies {lo:.1f}-{hi:.1f}/kg across warehouses holding stock "
                     f"(>3x spread) — using stock-weighted average {wavg:.1f}, but worth checking why")
        costs[code] = (wavg, flag)
    return costs


def fetch_stock(item_codes: list[str]) -> dict[str, float]:
    r = requests.get(f"{URL}/api/resource/Bin", headers=HEADERS,
                      params={"filters": json.dumps([["item_code", "in", item_codes]]),
                              "fields": json.dumps(["item_code", "actual_qty"]),
                              "limit_page_length": 1000}, timeout=20)
    stock: dict[str, float] = {code: 0.0 for code in item_codes}
    for d in r.json().get("data", []):
        stock[d["item_code"]] = stock.get(d["item_code"], 0.0) + (d.get("actual_qty") or 0.0)
    return stock


def fetch_grade_materials(grade: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Returns (charge_items, alloy_items) as [(item_code, item_name), ...]."""
    r = requests.get(f"{URL}/api/resource/Grade Master/{grade}", headers=HEADERS, timeout=20)
    doc = r.json()["data"]
    charge_items = [(row["item_code"], row["item_name"]) for row in doc.get("grade_items_details", [])]
    alloy_items = [(row["item_code"], row["item_name"]) for row in doc.get("grade_alloys", [])]
    return charge_items, alloy_items


# ---------------------------------------------------------------------------
# Historical weightage bounds — layered, statistically-grounded estimator
# ---------------------------------------------------------------------------

def _category_cols(sub: pd.DataFrame, is_alloy: bool) -> list[str]:
    prefix = "alloy_qty_" if is_alloy else "qty_"
    return [c for c in sub.columns if c.startswith(prefix)]


def _grade_slice(grade: str) -> tuple[pd.DataFrame, pd.Series]:
    """Rows for this grade with nonzero total charge weight, plus that total."""
    df = pd.read_parquet(Config.latest_parquet())
    sub = df[df["grade"] == grade]
    qty_cols = [c for c in sub.columns if c.startswith("qty_")]
    total = sub[qty_cols].sum(axis=1)
    valid = total > 0
    return sub[valid], total[valid]


def _global_pct_for_item(item_code: str, is_alloy: bool) -> float | None:
    """Mean historical % share for this exact item across ALL grades (not
    just the one being optimized) — used as a cold-start prior when a grade
    has zero heats of its own but the item has history elsewhere."""
    df = pd.read_parquet(Config.latest_parquet())
    col_prefix = "alloy_qty_" if is_alloy else "qty_"
    col = f"{col_prefix}{item_code.replace('-', '_')}"
    if col not in df.columns:
        return None
    qty_cols = [c for c in df.columns if c.startswith("qty_")]
    total = df[qty_cols].sum(axis=1)
    valid = (total > 0) & (df[col] > 0)
    if not valid.any():
        return None
    return float((100 * df.loc[valid, col] / total[valid]).mean())


def ceq_informed_prior(grade: str, item_code: str, sub: pd.DataFrame) -> float | None:
    """
    Derive a target % share for a KNOWN_COMPOSITION_ITEMS material from the
    grade's own carbon-equivalent spec range (CEQ = %C + (%Si + %P)/3,
    compute_ceq()) and this specific heat-grade's empirically observed
    baseline carbon level (wtd_avg_carbon, already computed by
    data_extractor.py from the known-chemistry fraction of each heat).

    This is a single-material linear dilution/blending-problem equation (the
    same mass-balance identity phase_e_melt_correction.py's resulting_conc()
    uses, here solved algebraically for one material's mass fraction x at a
    fixed baseline rather than via an optimizer call):

        target_C ~= x * C_item + (1 - x) * baseline_C
        =>  x = (target_C - baseline_C) / (C_item - baseline_C)

    Returns a % share in [0, 100], or None if the grade has no usable CEQ
    spec, the item's own carbon content is unknown, the composition API is
    unreachable, or it's indistinguishable from the baseline (no dilution
    leverage to compute from) — callers fall back to the category-pooled
    prior in every None case, so a transient API/network issue degrades
    gracefully instead of crashing the whole bounds lookup.
    """
    try:
        specs = Config.fetch_grade_element_specs(grade)
        comp = Config.fetch_item_composition([item_code])
    except requests.exceptions.RequestException as exc:
        log.warning("Could not fetch element specs/composition for CEQ prior (grade=%s, "
                    "item=%s): %s — falling back to category-pooled prior.", grade, item_code, exc)
        return None

    c_spec = specs.get("C")
    if not c_spec:
        return None
    target_c = (c_spec["min"] + c_spec["max"]) / 2.0

    item_c = comp.get(item_code, {}).get("carbon")
    if item_c is None:
        return None

    baseline_c = float(sub["wtd_avg_carbon"].mean()) if "wtd_avg_carbon" in sub.columns else None
    if baseline_c is None or abs(item_c - baseline_c) < 1e-6:
        return None

    x = (target_c - baseline_c) / (item_c - baseline_c)
    return float(np.clip(x, 0.0, 1.0) * 100.0)


def shrinkage_bounds(grade: str, item_code: str, is_alloy: bool,
                      sub: pd.DataFrame, total: pd.Series, col: str, n_nonzero: int
                      ) -> tuple[float, float, str]:
    """
    James-Stein / empirical-Bayes shrinkage (Efron & Morris, 1975) toward a
    prior, for materials with too little history for a stable percentile.

        w = n / (n + k)                      n = this material's own nonzero
                                              historical heat count
        shrunk_center = w * sample_mean + (1 - w) * prior_center
        k = max(1, within_material_var / between_material_var)

    Prior source, in priority order:
      1. CEQ-informed target share (ceq_informed_prior), for materials with
         known chemistry.
      2. Category-pooled average share across all materials of the same
         type (charge vs alloy) for this grade.
      3. True cold start (grade has zero heats at all): global average for
         this exact item across other grades, if any history exists.
      4. Last resort: equal share among materials in that category — NOT a
         flat 5%/2% constant, scales with how many materials actually
         compete for charge share.
    """
    category_cols = _category_cols(sub, is_alloy)
    category_means = []
    for c in category_cols:
        nz = sub[c] > 0
        if nz.any():
            category_means.append(float((100 * sub[c] / total)[nz].mean()))
    category_prior = float(np.mean(category_means)) if category_means else None

    tier = "shrinkage"
    if item_code in KNOWN_COMPOSITION_ITEMS:
        ceq_prior = ceq_informed_prior(grade, item_code, sub)
        if ceq_prior is not None:
            prior_center, prior_spread, tier = ceq_prior, 2.0, "ceq"
        elif category_prior is not None:
            prior_center, prior_spread = category_prior, float(np.std(category_means)) or 1.0
        else:
            prior_center, prior_spread, tier = None, 1.0, "category_prior"
    elif category_prior is not None:
        prior_center, prior_spread = category_prior, float(np.std(category_means)) or 1.0
    else:
        prior_center, prior_spread = None, 1.0

    if prior_center is None:
        # True cold start for this grade: try this item's history in other grades.
        global_pct = _global_pct_for_item(item_code, is_alloy)
        n_in_category = max(len(category_cols), 1)
        prior_center = global_pct if global_pct is not None else (100.0 / n_in_category)
        tier = "category_prior"

    if n_nonzero > 0 and col in sub.columns:
        nz_vals = (100 * sub[col] / total)[sub[col] > 0]
        sample_mean = float(nz_vals.mean())
        within_var = float(nz_vals.var(ddof=1)) if n_nonzero > 1 else prior_spread ** 2
    else:
        sample_mean, within_var = prior_center, prior_spread ** 2

    between_var = max(prior_spread ** 2, 1e-6)
    k = max(1.0, within_var / between_var)
    w = n_nonzero / (n_nonzero + k) if n_nonzero > 0 else 0.0
    shrunk_center = w * sample_mean + (1 - w) * prior_center

    spread = max(prior_spread, 0.5)  # never collapse to a zero-width band
    lo = max(0.0, shrunk_center - spread)
    hi = shrunk_center + spread
    return (lo, hi, tier)


def historical_pct_bounds(grade: str, item_code: str, is_alloy: bool,
                           lo_q: float = 0.05, hi_q: float = 0.95) -> tuple[float, float, str]:
    """
    Layered bounds estimator. Returns (lo, hi, tier):

      "percentile" — 5th-95th percentile of this material's actual historical
        share of total charge weight, used only when there are enough
        nonzero historical heats (Config.MIN_HEATS_FOR_PERCENTILE) for that
        percentile to be stable.

      "shrinkage"/"ceq"/"category_prior" — sparse or missing history; see
        shrinkage_bounds() above.
    """
    sub, total = _grade_slice(grade)

    col_prefix = "alloy_qty_" if is_alloy else "qty_"
    col = f"{col_prefix}{item_code.replace('-', '_')}"
    n_nonzero = int((sub[col] > 0).sum()) if col in sub.columns else 0

    if col in sub.columns and n_nonzero >= Config.MIN_HEATS_FOR_PERCENTILE:
        pct = 100 * sub[col] / total
        lo, hi = float(pct.quantile(lo_q)), float(pct.quantile(hi_q))
        if hi - lo >= 0.01:
            return (lo, hi, "percentile")
        # degenerate even with enough rows (e.g. always exactly the same
        # value) — fall through to the shrinkage tier rather than patching
        # with a magic-number literal.

    return shrinkage_bounds(grade, item_code, is_alloy, sub, total, col, n_nonzero)


# ---------------------------------------------------------------------------
# LP construction & solve
# ---------------------------------------------------------------------------

def build_materials(grade: str) -> list[Material]:
    charge_items, alloy_items = fetch_grade_materials(grade)
    all_items = [(c, n, False) for c, n in charge_items] + [(c, n, True) for c, n in alloy_items]
    codes = [c for c, _, _ in all_items]

    costs = fetch_item_costs(codes)
    stock = fetch_stock(codes)

    materials = []
    for code, name, is_alloy in all_items:
        price, flag = costs.get(code, (float("nan"), "no price data"))
        lo_pct, hi_pct, tier = historical_pct_bounds(grade, code, is_alloy)
        materials.append(Material(
            item_code=code, item_name=name, is_alloy=is_alloy,
            cost_per_kg=price, stock_kg=stock.get(code, 0.0),
            pct_min=lo_pct, pct_max=hi_pct, bounds_tier=tier, price_flag=flag,
        ))
    return materials


def _build_element_constraint_rows(
    materials: list[Material], target_mass_kg: float, grade_elem_specs: dict[str, dict[str, float]]
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Additional A_ub/b_ub rows for the LP, one pair per tracked element,
    constraining only KNOWN_COMPOSITION_ITEMS materials' contribution:

        lo_i/100 * M <= sum_j(comp_ij/100 * x_j) <= hi_i/100 * M

    comp_ij = 0 for any material without known composition — this is linear
    because target_mass_kg is fixed, unlike phase_e_melt_correction.py's
    variable-mass dilution case. Returns (None, None) if there's nothing to
    constrain (no known-composition materials in this grade, or no usable
    element specs).
    """
    known_codes = [m.item_code for m in materials if m.item_code in KNOWN_COMPOSITION_ITEMS]
    if not known_codes or not grade_elem_specs:
        return None, None
    comp = Config.fetch_item_composition(known_codes)
    if not comp:
        return None, None

    sym_to_elem = {sym.rstrip("%").upper(): elem for sym, elem in ELEMENT_MAP.items()}

    A_rows, b_rows = [], []
    for sym, spec in grade_elem_specs.items():
        elem = sym_to_elem.get(sym)
        if elem is None or (spec["min"] == 0 and spec["max"] == 0):
            continue
        row = np.array([comp.get(m.item_code, {}).get(elem, 0.0) / 100.0 for m in materials])
        if not row.any():
            continue
        A_rows.append(row);  b_rows.append((spec["max"] / 100.0) * target_mass_kg)
        A_rows.append(-row); b_rows.append(-(spec["min"] / 100.0) * target_mass_kg)

    if not A_rows:
        return None, None
    return np.array(A_rows), np.array(b_rows)


def solve(grade: str, target_mass_kg: float) -> pd.DataFrame:
    materials = build_materials(grade)

    missing_price = [m.item_name for m in materials if np.isnan(m.cost_per_kg)]
    if missing_price:
        raise RuntimeError(
            f"No 'Standard Buying' price found for: {missing_price}. "
            f"Add Item Price records before running the optimizer for this grade."
        )

    n = len(materials)
    c = np.array([m.cost_per_kg for m in materials])

    # Bounds: x_j in [pct_min/100 * m, pct_max/100 * m], capped by stock
    bounds = []
    for m in materials:
        lo = (m.pct_min / 100.0) * target_mass_kg
        hi = min((m.pct_max / 100.0) * target_mass_kg, m.stock_kg)
        if hi < lo:
            log.warning("  %s: stock (%.1fkg) can't even cover the historical minimum "
                        "share (%.1fkg) of a %.0fkg batch — capping at available stock.",
                        m.item_name, m.stock_kg, lo, target_mass_kg)
            hi = m.stock_kg
            lo = 0.0
        bounds.append((lo, hi))

    # Equality: charge-mix items (not alloys) must sum to target_mass_kg.
    # Alloys are corrective additions on top, not part of the mass-balance total.
    charge_idx = [i for i, m in enumerate(materials) if not m.is_alloy]
    A_eq = np.zeros((1, n))
    A_eq[0, charge_idx] = 1.0
    b_eq = np.array([target_mass_kg])

    # Optional element-composition constraint, narrow by design — see module
    # docstring: only applies to KNOWN_COMPOSITION_ITEMS materials. A
    # network/API failure here degrades to the cost-only LP rather than
    # blocking the recommendation entirely.
    try:
        grade_elem_specs = Config.fetch_grade_element_specs(grade)
    except requests.exceptions.RequestException as exc:
        log.warning("Could not fetch grade element specs (%s) — skipping the element-"
                    "composition constraint for this run.", exc)
        grade_elem_specs = {}
    A_ub, b_ub = _build_element_constraint_rows(materials, target_mass_kg, grade_elem_specs)

    ceq_constrained = A_ub is not None
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success and ceq_constrained:
        log.warning("LP infeasible with element-composition constraints active (%s) — "
                    "retrying cost-only LP without them so the operator still gets a usable "
                    "answer.", res.message)
        res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        ceq_constrained = False
    if not res.success:
        raise RuntimeError(f"LP infeasible: {res.message}")

    rows = []
    for m, x in zip(materials, res.x):
        pct_of_charge = 100 * x / target_mass_kg if not m.is_alloy else None
        rows.append({
            "item_code": m.item_code, "item_name": m.item_name, "is_alloy": m.is_alloy,
            "recommended_kg": round(x, 2),
            "pct_of_charge": round(pct_of_charge, 2) if pct_of_charge is not None else None,
            "cost_per_kg": m.cost_per_kg, "line_cost": round(x * m.cost_per_kg, 2),
            "historical_pct_range": f"{m.pct_min:.1f}-{m.pct_max:.1f}%",
            "bounds_tier": m.bounds_tier,
            "stock_kg": round(m.stock_kg, 1),
            "price_flag": m.price_flag,
        })
    out = pd.DataFrame(rows)
    out.attrs["total_cost"] = round(res.fun, 2)
    out.attrs["target_mass_kg"] = target_mass_kg
    out.attrs["grade"] = grade
    out.attrs["ceq_constrained"] = ceq_constrained
    return out


def main():
    import argparse
    Config.validate()
    ap = argparse.ArgumentParser()
    ap.add_argument("--grade", required=True, help="grade code, e.g. FG-200 (run with no --grade to list available grades)")
    ap.add_argument("--mass", type=float, default=540.0, help="target batch mass in kg")
    args = ap.parse_args()

    available = Config.get_grades()
    if available and args.grade not in available:
        log.warning("'%s' not found in Grade Master (%s) — proceeding anyway in case the "
                    "list is incomplete.", args.grade, available)

    log.info("=" * 65)
    log.info("PHASE C: CHARGE-MIX COST OPTIMIZER")
    log.info("Grade=%s  Target mass=%.0f kg", args.grade, args.mass)
    log.info("=" * 65)

    result = solve(args.grade, args.mass)
    print("\n" + result.to_string(index=False))
    print(f"\nTotal recommended charge cost: Rs {result.attrs['total_cost']:.2f} "
          f"for {result.attrs['target_mass_kg']:.0f} kg (grade {result.attrs['grade']})")
    print(f"Bounds tiers used: {sorted(result['bounds_tier'].unique().tolist())}  "
          f"| element-composition constraint active: {result.attrs['ceq_constrained']}")

    flags = result[result["price_flag"] != ""]
    if not flags.empty:
        print("\n⚠ Price data flags — verify before acting on this recommendation:")
        for _, row in flags.iterrows():
            print(f"  {row['item_name']}: {row['price_flag']}")

    out_dir = BASE_DIR / "models"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"phase_c_recommendation_{args.grade.replace('/', '_')}.csv"
    result.to_csv(out_path, index=False)
    log.info("Saved → %s", out_path)


if __name__ == "__main__":
    main()
