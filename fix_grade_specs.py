"""
fix_grade_specs.py
==================
Post-processing step for Phase A dataset:

1. Fill the `grade` column using the Foundry Pouring Summary CSV export
   (ID → Grade mapping).

2. Fetch Element Composition records from Frappe via REST API.
   Extract per-grade, per-element min/max specs from BOTH child tables:
     - element_grade_item_details  → min_percentage, max_percentage
     - element_grade_alloys        → target_min_percentage, target_max_percentage
   When both tables have values for the same element, we take the maximum
   of the two min values and the minimum of the two max values (intersection).

3. Remove _range and _wt grade spec columns (redundant for ML).

4. Overwrite the master Parquet with the corrected dataset.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=False)
except ImportError:
    pass

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

FRAPPE_URL  = os.environ.get("FRAPPE_URL",  "http://10.10.30.69:8003").rstrip("/")
API_KEY     = os.environ.get("FRAPPE_API_KEY",    "")
API_SECRET  = os.environ.get("FRAPPE_API_SECRET", "")

OUTPUT_DIR  = Path(__file__).parent / "output"
CSV_FILE    = Path(__file__).parent / "Foundry Pouring Summary__2025-04-01_2026-08-20______.csv"
PARQUET_IN  = sorted(OUTPUT_DIR.glob("steel_foundry_dataset_*.parquet"))[-1]


# ---------------------------------------------------------------------------
# Frappe session
# ---------------------------------------------------------------------------
def build_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "Authorization": f"token {API_KEY}:{API_SECRET}",
        "Content-Type":  "application/json",
        "Accept":        "application/json",
        "Expect":        "",          # suppress 100-continue
    })
    retry = Retry(total=4, backoff_factor=1.5,
                  status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"])
    adapter = HTTPAdapter(max_retries=retry)
    s.mount("http://",  adapter)
    s.mount("https://", adapter)
    return s


def get_doc(session: requests.Session, doctype: str, name: str) -> dict:
    url = f"{FRAPPE_URL}/api/resource/{doctype}/{requests.utils.quote(name, safe='')}"
    r = session.get(url, timeout=30)
    r.raise_for_status()
    return r.json().get("data", {})


def list_docs(session: requests.Session, doctype: str, fields: list[str]) -> list[dict]:
    url = f"{FRAPPE_URL}/api/resource/{doctype}"
    import json
    r = session.get(url, params={
        "fields": json.dumps(fields),
        "limit_page_length": 500,
    }, timeout=30)
    r.raise_for_status()
    return r.json().get("data", [])


# ---------------------------------------------------------------------------
# Step 1 — Grade mapping from CSV
# ---------------------------------------------------------------------------
def build_grade_map(csv_path: Path) -> dict[str, str]:
    """Return {POUR-XXXXX: grade_name} from the Foundry Pouring Summary CSV."""
    df = pd.read_csv(csv_path, usecols=["ID", "Grade"])
    df = df.dropna(subset=["Grade"])
    mapping = dict(zip(df["ID"].str.strip(), df["Grade"].str.strip()))
    log.info("Grade map: %d Pouring → grade mappings loaded from CSV", len(mapping))
    return mapping


# ---------------------------------------------------------------------------
# Step 2 — Element Composition specs from Frappe
# ---------------------------------------------------------------------------
def fetch_element_composition_specs(session: requests.Session) -> dict[str, dict[str, dict]]:
    """
    Returns:
        {grade_name: {element_symbol: {"min": float, "max": float}}}

    Sources:
        element_grade_item_details  → min_percentage / max_percentage
        element_grade_alloys        → target_min_percentage / target_max_percentage

    When both tables have non-zero values for the same (grade, element), we take
    the values from whichever row has non-zero data (alloys supplement items).
    """
    records = list_docs(session, "Element Composition", ["name", "grade_master"])
    log.info("Found %d Element Composition records", len(records))

    grade_specs: dict[str, dict[str, dict]] = {}

    for rec in records:
        doc_name = rec["name"]
        grade    = rec.get("grade_master") or doc_name
        try:
            doc = get_doc(session, "Element Composition", doc_name)
        except Exception as exc:
            log.warning("Could not fetch Element Composition '%s': %s", doc_name, exc)
            continue

        elem_map: dict[str, dict] = {}

        # --- element_grade_item_details ---
        for row in doc.get("element_grade_item_details", []) or []:
            sym = (row.get("element_symbol") or "").strip().upper()
            if not sym:
                continue
            mn = float(row.get("min_percentage") or 0)
            mx = float(row.get("max_percentage") or 0)
            if sym not in elem_map:
                elem_map[sym] = {"min": mn, "max": mx}
            else:
                # If item row has values, prefer them; else keep existing
                if mn != 0 or mx != 0:
                    elem_map[sym] = {"min": mn, "max": mx}

        # --- element_grade_alloys (supplements / overrides if item rows are zero) ---
        for row in doc.get("element_grade_alloys", []) or []:
            sym = (row.get("element_symbol") or "").strip().upper()
            if not sym:
                continue
            mn = float(row.get("target_min_percentage") or 0)
            mx = float(row.get("target_max_percentage") or 0)
            if sym not in elem_map:
                elem_map[sym] = {"min": mn, "max": mx}
            else:
                # Only overwrite if current entry is still zero and alloys has values
                existing = elem_map[sym]
                if (existing["min"] == 0 and existing["max"] == 0) and (mn != 0 or mx != 0):
                    elem_map[sym] = {"min": mn, "max": mx}

        grade_specs[grade] = elem_map
        log.info("  Grade %-20s → %d elements", grade, len(elem_map))

    return grade_specs


# ---------------------------------------------------------------------------
# Step 3 — Build wide spec DataFrame
# ---------------------------------------------------------------------------
def build_spec_wide(grade_specs: dict[str, dict[str, dict]]) -> pd.DataFrame:
    """
    Convert the nested grade_specs dict into a wide DataFrame:
        grade | grade_spec_C_min | grade_spec_C_max | grade_spec_SI_min | ...
    """
    rows = []
    for grade, elems in grade_specs.items():
        row = {"grade": grade}
        for sym, vals in elems.items():
            row[f"grade_spec_{sym}_min"] = vals["min"]
            row[f"grade_spec_{sym}_max"] = vals["max"]
        rows.append(row)

    df = pd.DataFrame(rows)
    log.info(
        "Spec wide table: %d grades × %d spec columns",
        len(df), df.shape[1] - 1,
    )
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    if not API_KEY or not API_SECRET:
        log.error("FRAPPE_API_KEY / FRAPPE_API_SECRET not set.")
        sys.exit(1)

    log.info("Reading master parquet: %s", PARQUET_IN)
    master = pd.read_parquet(PARQUET_IN)
    log.info("Master shape: %d rows × %d cols", *master.shape)

    # ── 1. Fill grade from CSV ───────────────────────────────────────────────
    grade_map = build_grade_map(CSV_FILE)
    master["grade"] = master["name"].map(grade_map)
    filled = master["grade"].notna().sum()
    log.info("Grade filled: %d / %d rows (%.1f%%)", filled, len(master),
             100 * filled / len(master))
    log.info("Grade distribution:\n%s", master["grade"].value_counts().to_string())

    # ── 2. Drop _range and _wt grade spec columns ───────────────────────────
    drop_cols = [c for c in master.columns
                 if c.startswith("grade_spec_") and (c.endswith("_range") or c.endswith("_wt"))]
    if drop_cols:
        master = master.drop(columns=drop_cols)
        log.info("Dropped %d redundant spec columns: %s", len(drop_cols), drop_cols)

    # Also drop the old zero-filled _min/_max columns — we'll re-join fresh ones
    old_spec_cols = [c for c in master.columns if c.startswith("grade_spec_")]
    if old_spec_cols:
        master = master.drop(columns=old_spec_cols)
        log.info("Dropped %d old (zero-filled) spec columns to replace with real values", len(old_spec_cols))

    # ── 3. Fetch Element Composition specs from Frappe ───────────────────────
    session = build_session()
    grade_specs = fetch_element_composition_specs(session)
    spec_wide   = build_spec_wide(grade_specs)

    # ── 4. Join spec columns onto master ────────────────────────────────────
    before_cols = master.shape[1]
    master = master.merge(spec_wide, on="grade", how="left")
    new_spec_cols = [c for c in master.columns if c.startswith("grade_spec_")]
    log.info(
        "Joined %d grade spec columns (%d cols total). "
        "Heats with grade specs: %d / %d",
        len(new_spec_cols), master.shape[1],
        master[new_spec_cols[0]].notna().sum() if new_spec_cols else 0,
        len(master),
    )

    # ── 5. Summary of spec coverage ─────────────────────────────────────────
    if new_spec_cols:
        log.info("Grade spec columns added: %s", new_spec_cols)
        # Show which grades resolved specs
        cov = master.groupby("grade")[new_spec_cols[0]].apply(lambda x: x.notna().sum())
        log.info("Spec coverage per grade:\n%s", cov.to_string())

    # ── 6. Save updated parquet (overwrite) ─────────────────────────────────
    master.to_parquet(PARQUET_IN, index=False, engine="pyarrow")
    log.info("Saved updated parquet → %s  (%d rows × %d cols)",
             PARQUET_IN, *master.shape)

    # Also update the CSV backup
    csv_out = PARQUET_IN.with_suffix(".csv")
    master.to_csv(csv_out, index=False)
    log.info("Saved updated CSV    → %s", csv_out)

    # ── 7. Final summary ────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("FIXED DATASET SUMMARY")
    log.info("  Rows    : %d", master.shape[0])
    log.info("  Columns : %d", master.shape[1])
    log.info("  Grade coverage  : %d/%d (%.1f%%)",
             filled, len(master), 100 * filled / len(master))
    log.info("  Grade spec cols : %d", len(new_spec_cols))
    miss = master[new_spec_cols].isna().all(axis=1).sum() if new_spec_cols else 0
    log.info("  Heats w/ no spec: %d (grades not in Element Composition)", miss)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
