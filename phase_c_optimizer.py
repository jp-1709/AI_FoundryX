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

    EXPLICITLY NOT INCLUDED — DEFERRED, NOT FAKED
      - Target element chemistry constraint (A_i^min*m <= sum(A_ij*x_j) <=
        A_i^max*m from the reference LP formulation). This is the textbook
        core of a charge-mix optimizer, but building it today would mean
        pretending we know the composition of the ~90% of charge weight that
        is scrap (MS Scrap, CI Boring, RR Returns) — verified this session to
        be absent from every doctype in this ERPNext instance (Item custom
        fields, Element Composition, Pouring Lab Readings all checked).
        Wiring in a chemistry constraint on top of that would produce a
        recommender that *looks* chemistry-aware but is quietly wrong on the
        dimension that matters most. It is left out on purpose until real (or
        even just plausible-range) scrap composition data exists — at which
        point this becomes a straightforward extension using the robust-LP
        formulation (uncertainty set per material) rather than a rewrite.

Solver: scipy.optimize.linprog (HiGHS).
"""

from __future__ import annotations

import glob
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from scipy.optimize import linprog

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                     datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
load_dotenv(dotenv_path=BASE_DIR / ".env")
URL = os.getenv("FRAPPE_URL")
KEY = os.getenv("FRAPPE_API_KEY")
SEC = os.getenv("FRAPPE_API_SECRET")
HEADERS = {"Authorization": f"token {KEY}:{SEC}"}


@dataclass
class Material:
    item_code: str
    item_name: str
    is_alloy: bool
    cost_per_kg: float
    stock_kg: float
    pct_min: float   # % of total charge mass, data-driven lower bound
    pct_max: float   # % of total charge mass, data-driven upper bound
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
# Historical weightage bounds (data-driven, from Phase A parquet)
# ---------------------------------------------------------------------------

def historical_pct_bounds(grade: str, item_code: str, is_alloy: bool,
                           lo_q: float = 0.05, hi_q: float = 0.95) -> tuple[float, float]:
    """
    5th-95th percentile of this material's actual historical share of total
    charge weight, for real heats of this grade. Falls back to a small
    default band if the material has too little history to get a stable
    percentile (common for alloys, which are used in a minority of heats).
    """
    parquet = sorted(glob.glob(str(BASE_DIR / "output" / "steel_foundry_dataset_*.parquet")))[-1]
    df = pd.read_parquet(parquet)
    sub = df[df["grade"] == grade]
    qty_cols = [c for c in sub.columns if c.startswith("qty_")]
    total = sub[qty_cols].sum(axis=1)
    valid = total > 0
    sub, total = sub[valid], total[valid]

    col_prefix = "alloy_qty_" if is_alloy else "qty_"
    safe_code = item_code.replace("-", "_")
    col = f"{col_prefix}{safe_code}"
    if col not in sub.columns:
        return (0.0, 2.0 if is_alloy else 5.0)  # material barely/never used historically

    pct = 100 * sub[col] / total
    lo, hi = pct.quantile(lo_q), pct.quantile(hi_q)
    if hi - lo < 0.01:  # degenerate (e.g. always exactly 0)
        hi = max(hi, 2.0 if is_alloy else 5.0)
    return (float(lo), float(hi))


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
        lo_pct, hi_pct = historical_pct_bounds(grade, code, is_alloy)
        materials.append(Material(
            item_code=code, item_name=name, is_alloy=is_alloy,
            cost_per_kg=price, stock_kg=stock.get(code, 0.0),
            pct_min=lo_pct, pct_max=hi_pct, price_flag=flag,
        ))
    return materials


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

    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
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
            "stock_kg": round(m.stock_kg, 1),
            "price_flag": m.price_flag,
        })
    out = pd.DataFrame(rows)
    out.attrs["total_cost"] = round(res.fun, 2)
    out.attrs["target_mass_kg"] = target_mass_kg
    out.attrs["grade"] = grade
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--grade", default="FG-200")
    ap.add_argument("--mass", type=float, default=540.0, help="target batch mass in kg")
    args = ap.parse_args()

    log.info("=" * 65)
    log.info("PHASE C: CHARGE-MIX COST OPTIMIZER (v1 — chemistry constraint deferred)")
    log.info("Grade=%s  Target mass=%.0f kg", args.grade, args.mass)
    log.info("=" * 65)

    result = solve(args.grade, args.mass)
    print("\n" + result.to_string(index=False))
    print(f"\nTotal recommended charge cost: Rs {result.attrs['total_cost']:.2f} "
          f"for {result.attrs['target_mass_kg']:.0f} kg (grade {result.attrs['grade']})")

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
