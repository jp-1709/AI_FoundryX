"""
Phase A: Historical Data Extraction
=====================================
Steel Melting Foundry — AI Optimization System
Fetches all historical production data from ERPNext/Frappe via REST API,
runs a data-cleaning pipeline, engineers ML features, and outputs a
Parquet file ready for model training.

Environment variables required:
    FRAPPE_URL        e.g. http://10.10.30.69:8003
    FRAPPE_API_KEY    API key from Frappe user settings
    FRAPPE_API_SECRET API secret from Frappe user settings

Optional:
    FRAPPE_FROM_DATE     e.g. 2025-04-01  (defaults to 2025-04-01)
    FRAPPE_TO_DATE       e.g. 2025-08-21  (defaults to 2025-08-21)
    FRAPPE_COMPANY       Company name for report filters
                         (defaults to JAYSHIL FOUNDRY PRIVATE LIMITED)
    FURNACE_CAPACITY_KG  override max furnace capacity check (default 1500)
    OUTPUT_DIR           directory for output files (default: ./output)
"""

from __future__ import annotations

import logging
import math
import os
import sys
import time

# Load .env file if present (python-dotenv is optional — fail silently without it)
try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"), override=False)
except ImportError:
    pass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration — loaded from environment variables
# ---------------------------------------------------------------------------
class Config:
    """Central config sourced entirely from environment variables."""

    FRAPPE_URL: str = os.environ.get("FRAPPE_URL", "http://10.10.30.69:8003").rstrip("/")
    API_KEY: str = os.environ.get("FRAPPE_API_KEY", "")
    API_SECRET: str = os.environ.get("FRAPPE_API_SECRET", "")

    # Date window — scoped to the active production period
    FROM_DATE: str = os.environ.get("FRAPPE_FROM_DATE", "2025-04-01")
    TO_DATE: str = os.environ.get("FRAPPE_TO_DATE", "2026-08-21")

    # Company used as report filter (Frappe multi-company)
    COMPANY: str = os.environ.get("FRAPPE_COMPANY", "JAYSHIL FOUNDRY PRIVATE LIMITED")

    # Data-quality thresholds
    FURNACE_CAPACITY_KG: float = float(os.environ.get("FURNACE_CAPACITY_KG", 1500))
    NORMAL_LOSS_NEGATIVE_THRESHOLD: float = -0.05  # −5 %

    # Pagination
    PAGE_SIZE: int = 500

    # Output
    OUTPUT_DIR: Path = Path(os.environ.get("OUTPUT_DIR", Path(__file__).parent / "output"))

    @classmethod
    def validate(cls) -> None:
        missing = [v for v in ("API_KEY", "API_SECRET") if not getattr(cls, v)]
        if missing:
            log.error(
                "Missing required env vars: %s",
                ", ".join(f"FRAPPE_{m}" for m in missing),
            )
            sys.exit(1)
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# HTTP Session — token auth + retry logic
# ---------------------------------------------------------------------------
def build_session(cfg: type[Config]) -> requests.Session:
    """Return a requests.Session pre-configured with auth and retry."""
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"token {cfg.API_KEY}:{cfg.API_SECRET}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            # Prevent urllib3 from sending "Expect: 100-continue" on large GETs,
            # which causes Frappe/gunicorn to return 417 EXPECTATION FAILED.
            "Expect": "",
        }
    )
    retry = Retry(
        total=5,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


# ---------------------------------------------------------------------------
# Low-level API helpers
# ---------------------------------------------------------------------------

def _get_resource(
    session: requests.Session,
    cfg: type[Config],
    doctype: str,
    filters: Optional[list] = None,
    fields: Optional[list[str]] = None,
    limit_start: int = 0,
    limit_page_length: int = 500,
) -> list[dict]:
    """
    GET /api/resource/<doctype> — paginated list endpoint.
    Returns parsed message list.
    """
    params: dict[str, Any] = {
        "limit_start": limit_start,
        "limit_page_length": limit_page_length,
    }
    if filters:
        import json
        params["filters"] = json.dumps(filters)
    if fields:
        import json
        params["fields"] = json.dumps(fields)

    url = f"{cfg.FRAPPE_URL}/api/resource/{requests.utils.quote(doctype)}"
    resp = session.get(url, params=params, timeout=60)
    resp.raise_for_status()
    return resp.json().get("data", [])


def fetch_all_pages(
    session: requests.Session,
    cfg: type[Config],
    doctype: str,
    filters: Optional[list] = None,
    fields: Optional[list[str]] = None,
) -> list[dict]:
    """Fetch every page from a list endpoint and concatenate results."""
    all_rows: list[dict] = []
    start = 0
    while True:
        page = _get_resource(
            session, cfg, doctype, filters=filters,
            fields=fields, limit_start=start, limit_page_length=cfg.PAGE_SIZE,
        )
        if not page:
            break
        all_rows.extend(page)
        log.info("  %s → fetched %d rows (total so far: %d)", doctype, len(page), len(all_rows))
        if len(page) < cfg.PAGE_SIZE:
            break
        start += cfg.PAGE_SIZE
        time.sleep(0.1)  # be polite to the server
    return all_rows


def get_single_doc(
    session: requests.Session,
    cfg: type[Config],
    doctype: str,
    name: str,
) -> dict:
    """GET /api/resource/<doctype>/<name> — fetch one document with all child tables."""
    url = f"{cfg.FRAPPE_URL}/api/resource/{requests.utils.quote(doctype)}/{requests.utils.quote(name)}"
    resp = session.get(url, timeout=60)
    resp.raise_for_status()
    return resp.json().get("data", {})


def run_report(
    session: requests.Session,
    cfg: type[Config],
    report_name: str,
    filters: dict,
) -> list[dict]:
    """
    POST to frappe.desk.query_report.run to execute a named Script Report.
    Returns a list of row-dicts keyed by column fieldname.
    """
    url = f"{cfg.FRAPPE_URL}/api/method/frappe.desk.query_report.run"
    payload = {
        "report_name": report_name,
        "filters": filters,
    }
    resp = session.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    result = resp.json().get("message", {})

    columns: list[dict] = result.get("columns", [])
    rows: list[list] = result.get("result", [])

    # Build fieldname list from column definitions
    fieldnames: list[str] = []
    for col in columns:
        if isinstance(col, dict):
            fieldnames.append(col.get("fieldname") or col.get("label", f"col_{len(fieldnames)}"))
        else:
            # sometimes columns are plain strings "Label:fieldtype:width"
            fieldnames.append(str(col).split(":")[0].lower().replace(" ", "_"))

    # Convert row lists → dicts; skip "Total" footer rows
    records: list[dict] = []
    for row in rows:
        if isinstance(row, dict):
            records.append(row)
        elif isinstance(row, list):
            record = dict(zip(fieldnames, row))
            records.append(record)

    log.info("  Report '%s' → %d rows", report_name, len(records))
    return records


# ---------------------------------------------------------------------------
# Section 1 — Pouring Doctype Extraction
# ---------------------------------------------------------------------------

# Fields we need from the Pouring header
POURING_HEADER_FIELDS = [
    "name", "heat_date", "foundry_shift", "heat_number", "company",
    "furnace", "furnace_capacity", "grade", "grade_type",
    "tapping_temperature", "pouring_temperature",
    "heat_start_time", "heat_end_time", "total_heat_time",
    "initial_power_reading", "final_power_reading", "total_power_consumed",
    "total_casting_quantity", "total_casting_weight",
    "total_rr_weight", "total_pouring_weight",
    "total_consumed_weight", "total_normal_loss",
    "total_retained_items_weight", "total_alloys_qty",
    "supervisor_id", "supervisor_name",
    "operator_id", "operator_name",
    "moulding_contractor", "moulding_contractor_name",
    "docstatus",
]


def fetch_pouring_headers(
    session: requests.Session, cfg: type[Config]
) -> pd.DataFrame:
    """
    Fetch all *submitted* (docstatus=1) Pouring records within the date range.
    Returns a flat DataFrame of header fields.
    """
    log.info("Fetching Pouring headers from %s to %s …", cfg.FROM_DATE, cfg.TO_DATE)
    filters = [
        ["Pouring", "docstatus", "=", 1],
        ["Pouring", "heat_date", ">=", cfg.FROM_DATE],
        ["Pouring", "heat_date", "<=", cfg.TO_DATE],
    ]
    rows = fetch_all_pages(
        session, cfg, "Pouring",
        filters=filters,
        fields=POURING_HEADER_FIELDS,
    )
    if not rows:
        log.warning("No Pouring records found for the given date range.")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["heat_date"] = pd.to_datetime(df["heat_date"], errors="coerce")
    for col in ["total_power_consumed", "total_consumed_weight", "total_normal_loss",
                "furnace_capacity", "tapping_temperature", "pouring_temperature"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    log.info("Pouring headers: %d records", len(df))
    return df


def fetch_charge_mix_details(
    session: requests.Session,
    cfg: type[Config],
    pouring_names: list[str],
) -> pd.DataFrame:
    """
    Fetch `Pouring Charge Mix Details` child table rows for all given Pouring names.

    Frappe marks child doctypes with ``istable=1`` which restricts direct
    ``/api/resource/<ChildDoctype>`` access (returns 403).  The only reliable
    approach is to fetch each parent Pouring document individually via
    ``/api/resource/Pouring/<name>`` — the response embeds all child tables.

    We parallelise with ThreadPoolExecutor (10 workers) to keep wall-clock time
    reasonable at ~4 k documents.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    log.info(
        "Fetching Charge Mix Details via full parent docs (%d heats, 10 threads) …",
        len(pouring_names),
    )

    def _fetch_one(name: str) -> list[dict]:
        """Fetch one Pouring document; return its charge_mix_details rows."""
        s = build_session(cfg)  # each thread needs its own session
        try:
            doc = get_single_doc(s, cfg, "Pouring", name)
            rows = doc.get("charge_mix_details", []) or []
            for row in rows:
                row["parent"] = name
            return rows
        except Exception as exc:
            log.debug("Could not fetch Pouring %s: %s", name, exc)
            return []

    all_rows: list[dict] = []
    done = 0
    total = len(pouring_names)

    with ThreadPoolExecutor(max_workers=10) as executor:
        future_map = {executor.submit(_fetch_one, n): n for n in pouring_names}
        for future in as_completed(future_map):
            all_rows.extend(future.result())
            done += 1
            if done % 250 == 0 or done == total:
                log.info("  Charge mix: %d/%d docs fetched (%d rows total)", done, total, len(all_rows))

    if not all_rows:
        return pd.DataFrame(columns=["parent", "raw_item_code", "raw_item_name",
                                     "raw_item_group", "raw_item_uom",
                                     "required_quantity", "used_quantity", "source_warehouse"])

    df = pd.DataFrame(all_rows)
    df["used_quantity"] = pd.to_numeric(df.get("used_quantity"), errors="coerce").fillna(0)
    df["required_quantity"] = pd.to_numeric(df.get("required_quantity"), errors="coerce").fillna(0)
    log.info("Charge Mix Details: %d rows from %d heats", len(df), total)
    return df


def fetch_lab_readings(
    session: requests.Session,
    cfg: type[Config],
    pouring_names: list[str],
) -> pd.DataFrame:
    """
    Fetch `Pouring Lab Readings` child rows (description / value pairs).
    Returns a wide DataFrame pivoted so each description becomes a column.
    """
    # Lab Readings is also istable=1 → same 403 restriction as Charge Mix Details.
    # Re-use the already-fetched full parent docs via the cache built during charge-mix
    # fetch — but since we can't easily share that, we extract from the charge-mix
    # full-doc fetch.  To avoid double-fetching all 4k documents, we extract lab_readings
    # here from the same documents in a lightweight second pass.
    #
    # Practical approach: the full Pouring docs were fetched inside fetch_charge_mix_details.
    # Here we make a second parallel pass; total extra cost is low because Frappe caches
    # recent docs in Redis.
    log.info("Fetching Lab Readings for %d heats (via parent docs) …", len(pouring_names))
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _fetch_lab_one(name: str) -> list[dict]:
        s = build_session(cfg)
        try:
            doc = get_single_doc(s, cfg, "Pouring", name)
            rows = doc.get("lab_readings", []) or []
            for row in rows:
                row["parent"] = name
            return rows
        except Exception as exc:
            log.debug("Could not fetch lab readings for %s: %s", name, exc)
            return []

    all_rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        for rows in executor.map(_fetch_lab_one, pouring_names):
            all_rows.extend(rows)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    # Pivot: one row per Pouring, one column per lab description
    df["description"] = (
        df["description"]
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    wide = df.pivot_table(index="parent", columns="description", values="value", aggfunc="mean")
    wide.columns = [f"lab_{c}" for c in wide.columns]
    wide = wide.reset_index().rename(columns={"parent": "name"})
    log.info("Lab readings pivot: %d heats × %d lab columns", len(wide), wide.shape[1] - 1)
    return wide


# ---------------------------------------------------------------------------
# Section 2 — Item Master (Chemical Compositions)
# ---------------------------------------------------------------------------

def fetch_item_chemical_compositions(
    session: requests.Session, cfg: type[Config], item_codes: list[str]
) -> pd.DataFrame:
    """
    Fetch Item master records for all raw material item codes.
    Chemical composition fields are expected as custom fields on the Item doctype
    (e.g. custom_carbon_pct, custom_silicon_pct, etc.).
    We fetch all custom_* fields and also the standard item fields.
    We discover field names dynamically by fetching one record first.
    """
    if not item_codes:
        return pd.DataFrame()

    log.info("Fetching Item master for %d unique items …", len(item_codes))

    # Probe one item to discover available chemical composition fields
    probe_fields = ["name", "item_name", "item_group", "stock_uom"]
    probe_rows = _get_resource(
        session, cfg, "Item",
        filters=[["Item", "name", "in", item_codes[:1]]],
        fields=["name"],
        limit_page_length=1,
    )
    # Fetch first record fully to discover custom fields
    if probe_rows:
        full_doc = get_single_doc(session, cfg, "Item", probe_rows[0]["name"])
        # Custom chemical composition fields — any key starting with custom_ and ending in _pct or _percent
        chem_fields = [
            k for k in full_doc.keys()
            if k.startswith("custom_") and any(k.endswith(s) for s in ("_pct", "_percent", "_percentage"))
        ]
        if chem_fields:
            log.info("Discovered chemical composition fields: %s", chem_fields)
        else:
            # No custom chemical fields found on this Item doctype.
            # The weighted-chemistry feature step will be skipped gracefully.
            # To add chemistry data: create custom fields on the Item doctype
            # with names ending in _pct / _percent / _percentage and populate them.
            log.warning(
                "No chemical composition custom fields found on Item doctype "
                "(expected names ending in _pct / _percent / _percentage). "
                "Weighted chemistry features will be omitted from the dataset."
            )
    else:
        chem_fields = []

    # Frappe Float fields default to 0.0 in the database rather than NULL, so an
    # item whose chemistry was never entered is indistinguishable from "0% of
    # every element" by value alone. custom_chemistry_data_source is an explicit
    # marker (set only when someone actually populated the fields, from a
    # standard spec or a lab cert) — engineer_weighted_chemistry() uses it to
    # tell "known" apart from "unknown" instead of trusting the raw 0.0s.
    source_field = "custom_chemistry_data_source"
    if source_field not in probe_fields and probe_rows:
        # only include it if it actually exists on this Item doctype
        if source_field in get_single_doc(session, cfg, "Item", probe_rows[0]["name"]):
            probe_fields = probe_fields + [source_field]

    fields = probe_fields + chem_fields

    # Fetch in batches
    batch_size = 200
    all_rows: list[dict] = []
    unique_codes = list(set(item_codes))
    for i in range(0, len(unique_codes), batch_size):
        batch = unique_codes[i : i + batch_size]
        rows = fetch_all_pages(
            session, cfg, "Item",
            filters=[["Item", "name", "in", batch]],
            fields=fields,
        )
        all_rows.extend(rows)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows).rename(columns={"name": "item_code"})
    for col in chem_fields:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Blank out chemistry values for items with no known source — otherwise the
    # Frappe-default 0.0 would be read as "this item is 0% of every element",
    # which is wrong, not just imprecise.
    if source_field in df.columns and chem_fields:
        unknown = ~df[source_field].isin(["Standard Spec", "Lab Certified"])
        df.loc[unknown, chem_fields] = np.nan
        log.info("Chemistry known for %d / %d items (source=Standard Spec/Lab Certified); "
                 "%d items have no chemistry on file and will be excluded from weighted averages.",
                 (~unknown).sum(), len(df), unknown.sum())
    elif chem_fields:
        log.warning(
            "%s marker field not found on Item — cannot distinguish 'chemistry "
            "unknown' from 'chemistry is genuinely 0%%'. Add this field (or "
            "trust all chem_fields values as real) before relying on wtd_avg_* "
            "features.", source_field,
        )

    log.info("Item master: %d records, %d chem fields", len(df), len(chem_fields))
    return df


# ---------------------------------------------------------------------------
# Section 3 — Custom Reports
# ---------------------------------------------------------------------------

def _report_filters(cfg: type[Config], extra: dict | None = None) -> dict:
    """
    Build a standard filter dict for Frappe report API calls.
    Always includes from_date, to_date and company.
    Pass `extra` to merge additional report-specific filters.
    """
    f = {
        "from_date": cfg.FROM_DATE,
        "to_date": cfg.TO_DATE,
        "company": cfg.COMPANY,
    }
    if extra:
        f.update(extra)
    return f


def fetch_report_foundry_pouring_summary(
    session: requests.Session, cfg: type[Config]
) -> pd.DataFrame:
    """Foundry Pouring Summary — heat-level production KPIs including cost."""
    rows = run_report(session, cfg, "Foundry Pouring Summary", _report_filters(cfg))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    # Drop the synthetic total row that the report appends (id == "Total")
    if "id" in df.columns:
        df = df[df["id"] != "Total"].copy()
    return df


def fetch_report_foundry_pouring_register(
    session: requests.Session, cfg: type[Config]
) -> pd.DataFrame:
    """Foundry Pouring Register — item/pattern-level detail per heat."""
    rows = run_report(session, cfg, "Foundry Pouring Register", _report_filters(cfg))
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def fetch_report_foundry_production_analysis(
    session: requests.Session, cfg: type[Config]
) -> pd.DataFrame:
    """Foundry Production Analysis — stock-entry cost linkage per heat."""
    rows = run_report(
        session, cfg,
        "Foundry Production Analysis",
        _report_filters(cfg),
    )
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def fetch_report_charge_mix_consumption_analysis(
    session: requests.Session, cfg: type[Config]
) -> pd.DataFrame:
    """Foundry Charge Mix Consumption Analysis — item-level charge costs."""
    rows = run_report(
        session, cfg,
        "Foundry Charge Mix Consumption Analysis",
        _report_filters(cfg),
    )
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def fetch_report_charge_mix_consumption_summary(
    session: requests.Session, cfg: type[Config]
) -> pd.DataFrame:
    """Charge Mix Consumption Summary — date/item-group level aggregations."""
    rows = run_report(
        session, cfg,
        "Charge Mix Consumption Summary",
        _report_filters(cfg),
    )
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def fetch_report_furnace_power_consumption(
    session: requests.Session, cfg: type[Config]
) -> pd.DataFrame:
    """Furnace Power Consumption Report — furnace × date power stats."""
    rows = run_report(
        session, cfg,
        "Furnace Power Consumption Report",
        _report_filters(cfg),
    )
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def fetch_report_foundry_total_rejection(
    session: requests.Session, cfg: type[Config]
) -> pd.DataFrame:
    """
    Foundry Total Rejection Details Report — item-wise rejection breakdown.
    This report has no date filter in its SQL; we pass empty filters.
    """
    rows = run_report(
        session, cfg,
        "Foundry Total Rejection Details Report",
        {},   # report uses no date params — pass empty to avoid server error
    )
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def fetch_report_purchase_register(
    session: requests.Session, cfg: type[Config]
) -> pd.DataFrame:
    """
    Purchase Register — standard ERPNext report.
    Captures raw material procurement data (rates, supplier, qty).
    """
    rows = run_report(
        session, cfg,
        "Purchase Register",
        _report_filters(cfg),
    )
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def fetch_report_item_wise_purchase_return(
    session: requests.Session, cfg: type[Config]
) -> pd.DataFrame:
    """
    Item-wise Purchase Return — standard ERPNext report.
    Helps identify poor-quality raw material batches.
    """
    rows = run_report(
        session, cfg,
        "Item-wise Purchase Return",
        _report_filters(cfg),
    )
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def fetch_furnace_capacities(
    session: requests.Session, cfg: type[Config]
) -> dict[str, float]:
    """
    Fetch all Furnace Master records and return a dict of
    {furnace_name: furnace_capacity_kg}.

    The `furnace_capacity` field on Pouring is a fetch_from link and is NOT
    populated when using the list API.  We fetch Furnace Master directly so
    Rule 2 can use the real per-furnace limit rather than a global default.
    """
    log.info("Fetching Furnace Master capacities …")
    rows = fetch_all_pages(
        session, cfg, "Furnace Master",
        fields=["name", "furnace_capacity"],
    )
    capacities: dict[str, float] = {}
    for row in rows:
        try:
            cap = float(row.get("furnace_capacity") or 0)
            if cap > 0:
                capacities[row["name"]] = cap
        except (TypeError, ValueError):
            pass
    log.info("  Found %d furnace capacity records: %s", len(capacities), capacities)
    return capacities


def fetch_grade_master_specs(
    session: requests.Session, cfg: type[Config]
) -> pd.DataFrame:
    """
    Fetch Grade Master records and their std_spectro_details child table.

    The Element Composition doctype (element_composition.py) builds its data
    from Grade Master's `std_spectro_details` child, which holds per-element
    standard_min / standard_max / weightage.  We replicate that join here to
    create grade-level spec features for ML.

    Returns a DataFrame with columns:
        grade, element_symbol, standard_min, standard_max, weightage
    """
    log.info("Fetching Grade Master specs …")
    rows = fetch_all_pages(
        session, cfg, "Grade Master",
        fields=["name", "grade_type"],
    )
    if not rows:
        log.warning("No Grade Master records found.")
        return pd.DataFrame()

    all_specs: list[dict] = []
    for row in rows:
        grade_name = row.get("name")
        try:
            doc = get_single_doc(session, cfg, "Grade Master", grade_name)
            for sp in doc.get("std_spectro_details", []) or []:
                all_specs.append({
                    "grade":        grade_name,
                    "grade_type":   row.get("grade_type", ""),
                    "element_symbol": sp.get("element_symbol", ""),
                    "element_name": sp.get("element_name", ""),
                    "standard_min": float(sp.get("standard_min") or 0),
                    "standard_max": float(sp.get("standard_max") or 0),
                    "weightage":    float(sp.get("weightage") or 0),
                })
        except Exception as exc:
            log.debug("Could not fetch Grade Master %s: %s", grade_name, exc)

    if not all_specs:
        return pd.DataFrame()

    df = pd.DataFrame(all_specs)
    log.info(
        "Grade Master specs: %d grades × %d element rows",
        df["grade"].nunique(), len(df),
    )
    return df


def fetch_alloys_details(
    session: requests.Session,
    cfg: type[Config],
    pouring_names: list[str],
) -> pd.DataFrame:
    """
    Fetch `Pouring Alloys Item` child rows for all cleaned heats.

    Alloy additions (FeCr, FeSi, FeV…) are separate from the charge mix and
    represent corrective additions made after spectro reading.  Pivoting them
    creates features like `alloy_qty_<item_code>` which the ML model uses to
    predict alloy consumption and cost.

    Re-uses the same parallel full-document fetch pattern as charge mix.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    log.info("Fetching Alloy Details via parent docs (%d heats) …", len(pouring_names))

    def _fetch_one(name: str) -> list[dict]:
        s = build_session(cfg)
        try:
            doc = get_single_doc(s, cfg, "Pouring", name)
            rows = doc.get("alloy_details", []) or []
            for row in rows:
                row["parent"] = name
            return rows
        except Exception as exc:
            log.debug("Alloy fetch failed for %s: %s", name, exc)
            return []

    all_rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        for rows in executor.map(_fetch_one, pouring_names):
            all_rows.extend(rows)

    if not all_rows:
        log.info("No alloy addition rows found.")
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    for col in ("used_quantity", "required_quantity", "available_stock"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    log.info("Alloy Details: %d rows from %d heats", len(df), df["parent"].nunique())
    return df


def fetch_pattern_grades(
    session: requests.Session,
    cfg: type[Config],
    pouring_names: list[str],
) -> pd.DataFrame:
    """
    Fetch the actual grade per heat from `Pouring Pattern Details` child rows.

    The top-level Pouring.grade field is NOT populated on this instance (verified
    empty for both old and recent heats) — the real value lives on each
    pattern_details row instead (e.g. pattern_details[0].grade == "FG-260"). A
    heat can have multiple pattern rows (multiple boxes/patterns poured in one
    heat), but they carry the same grade in practice, so we take the most
    common value per heat and log any heat where that's not true.

    Returns a DataFrame with columns: name, grade.
    """
    from concurrent.futures import ThreadPoolExecutor

    log.info("Fetching Pattern Details (for grade) via parent docs (%d heats) …", len(pouring_names))

    def _fetch_one(name: str) -> tuple[str, list[str]]:
        s = build_session(cfg)
        try:
            doc = get_single_doc(s, cfg, "Pouring", name)
            grades = [row.get("grade") for row in (doc.get("pattern_details") or []) if row.get("grade")]
            return name, grades
        except Exception as exc:
            log.debug("Pattern details fetch failed for %s: %s", name, exc)
            return name, []

    records: list[dict] = []
    mixed_grade_heats = 0
    with ThreadPoolExecutor(max_workers=10) as executor:
        for name, grades in executor.map(_fetch_one, pouring_names):
            if not grades:
                continue
            uniq = set(grades)
            if len(uniq) > 1:
                mixed_grade_heats += 1
            # most common grade for this heat
            grade = max(uniq, key=grades.count)
            records.append({"name": name, "grade": grade})

    if mixed_grade_heats:
        log.warning("%d heats had more than one distinct grade across pattern_details "
                    "rows — used the majority grade for each.", mixed_grade_heats)

    df = pd.DataFrame(records)
    log.info("Pattern grades: resolved grade for %d / %d heats", len(df), len(pouring_names))
    return df


# ---------------------------------------------------------------------------
# Section 4 — Data Cleaning Pipeline
# ---------------------------------------------------------------------------

def clean_pouring_data(
    df: pd.DataFrame,
    cfg: type[Config],
    furnace_capacities: Optional[dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Apply the three mandatory cleaning rules to the Pouring master DataFrame.

    Rule 1: Remove heats where total_power_consumed is null.
    Rule 2: Remove heats where total_consumed_weight > furnace_capacity.
    Rule 3: Remove heats where normal_loss_pct < -5 % (i.e. < -0.05).

    Args:
        furnace_capacities: dict of {furnace_name: capacity_kg} from Furnace Master.
            When provided, per-furnace limits are used for Rule 2.
            Falls back to cfg.FURNACE_CAPACITY_KG when a furnace isn't in the dict.
    """
    if df.empty:
        return df

    n_start = len(df)
    log.info("Cleaning pipeline start: %d records", n_start)

    # --- Rule 1: Drop missing power ---
    mask_null_power = df["total_power_consumed"].isna()
    n_null_power = mask_null_power.sum()
    df = df[~mask_null_power].copy()
    log.info("  Rule 1 (null power_consumed): removed %d → %d remaining", n_null_power, len(df))

    # --- Rule 2: Drop heats exceeding furnace capacity ---
    # Priority:
    #   1. Per-furnace capacity from Furnace Master (passed in furnace_capacities dict)
    #   2. furnace_capacity column on the row (fetch_from — often 0 from list API)
    #   3. Config default (FURNACE_CAPACITY_KG env var, default 1500)
    if furnace_capacities:
        capacity = df["furnace"].map(furnace_capacities)
        # For furnaces not in the dict, fall back to the row value then to config
        row_cap = df["furnace_capacity"].replace(0, pd.NA)
        capacity = capacity.fillna(row_cap).fillna(cfg.FURNACE_CAPACITY_KG)
        log.info(
            "  Rule 2 using per-furnace capacities (%d furnaces). "
            "Fallback default: %.0f kg", len(furnace_capacities), cfg.FURNACE_CAPACITY_KG,
        )
    else:
        # No Furnace Master data — treat 0 same as missing, use config default
        capacity = df["furnace_capacity"].replace(0, pd.NA).fillna(cfg.FURNACE_CAPACITY_KG)
        log.warning(
            "  Rule 2: Furnace Master data unavailable. "
            "Using global fallback capacity of %.0f kg for all heats. "
            "Set FURNACE_CAPACITY_KG env var or check Furnace Master permissions.",
            cfg.FURNACE_CAPACITY_KG,
        )
    mask_over_capacity = df["total_consumed_weight"] > capacity
    n_over = mask_over_capacity.sum()
    df = df[~mask_over_capacity].copy()
    log.info("  Rule 2 (over furnace capacity): removed %d → %d remaining", n_over, len(df))

    # --- Rule 3: Drop heats with abnormal negative normal_loss ---
    # normal_loss_pct = total_normal_loss / total_consumed_weight
    # Flag rows where this ratio < -5 %
    df["_normal_loss_pct"] = df["total_normal_loss"] / df["total_consumed_weight"].replace(0, pd.NA)
    mask_neg_loss = df["_normal_loss_pct"] < cfg.NORMAL_LOSS_NEGATIVE_THRESHOLD
    n_neg = mask_neg_loss.sum()
    df = df[~mask_neg_loss].copy()
    df = df.drop(columns=["_normal_loss_pct"])
    log.info("  Rule 3 (negative normal_loss > 5%%): removed %d → %d remaining", n_neg, len(df))

    log.info("Cleaning complete: %d → %d records (removed %d)", n_start, len(df), n_start - len(df))
    return df


# ---------------------------------------------------------------------------
# Section 5 — Feature Engineering
# ---------------------------------------------------------------------------

def engineer_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive temporal features from heat_date and heat_start_time.

    Features added:
    - Calendar: day_of_week, month, quarter, week_of_year, year
    - Cyclical encoding (sin/cos) for day_of_week and month so tree models
      and linear models both see the circular nature correctly.
    - shift_ordinal: numeric encoding of foundry shift (A/B/C or Morning/Night)
    - heat_duration_min: computed from start/end times; handles overnight wraps
    - is_monday: flag for first day of work-week (cold furnace startup risk)
    - heat_sequence_in_day: rank of this heat within the same furnace+date
      (later heats benefit from a pre-heated furnace → less energy)
    - start_hour: hour of day heat started (proxy for shift timing)
    """
    df = df.copy()
    dt = df["heat_date"]

    df["day_of_week"]  = dt.dt.dayofweek          # 0 = Monday
    df["day_name"]     = dt.dt.day_name()
    df["month"]        = dt.dt.month
    df["quarter"]      = dt.dt.quarter
    df["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    df["year"]         = dt.dt.year
    df["is_monday"]    = (df["day_of_week"] == 0).astype(int)

    # Cyclical encoding — prevents the model treating Mon(0) and Sun(6) as far apart
    df["sin_day_of_week"] = df["day_of_week"].apply(lambda x: math.sin(2 * math.pi * x / 7))
    df["cos_day_of_week"] = df["day_of_week"].apply(lambda x: math.cos(2 * math.pi * x / 7))
    df["sin_month"]       = df["month"].apply(lambda x: math.sin(2 * math.pi * x / 12))
    df["cos_month"]       = df["month"].apply(lambda x: math.cos(2 * math.pi * x / 12))

    # Shift ordinal — covers both naming conventions used in the data
    if "foundry_shift" in df.columns:
        shift_map = {
            "A": 0, "B": 1, "C": 2,
            "Morning": 0, "Afternoon": 1, "Evening": 1, "Night": 2,
            "1": 0, "2": 1, "3": 2,
        }
        df["shift_ordinal"] = df["foundry_shift"].map(shift_map)

    # Heat duration from start/end times
    for col in ("heat_start_time", "heat_end_time", "total_heat_time"):
        if col in df.columns:
            df[col] = pd.to_timedelta(df[col].astype(str), errors="coerce")

    if "heat_start_time" in df.columns and "heat_end_time" in df.columns:
        df["heat_duration_min"] = (
            (df["heat_end_time"] - df["heat_start_time"]).dt.total_seconds() / 60
        )
        # Overnight heats cross midnight → add 24h to fix negative durations
        df["heat_duration_min"] = df["heat_duration_min"].where(
            df["heat_duration_min"] >= 0,
            df["heat_duration_min"] + 1440,
        )
        # Extract start hour for shift-timing proxy
        if "heat_start_time" in df.columns:
            df["start_hour"] = df["heat_start_time"].dt.components["hours"].astype("Int64")

    # Heat sequence within same furnace × date (1 = first heat, 2 = second, …)
    # Later heats have a warm furnace → typically lower energy per kg.
    if "furnace" in df.columns:
        df = df.sort_values(["heat_date", "furnace", "heat_start_time"])
        df["heat_seq_in_day"] = (
            df.groupby(["heat_date", "furnace"]).cumcount() + 1
        )
        # Cold-start flag: first heat of the day on this furnace
        df["cold_start"] = (df["heat_seq_in_day"] == 1).astype(int)

    # Convert timedelta cols to string for Parquet compatibility
    for col in ("heat_start_time", "heat_end_time", "total_heat_time"):
        if col in df.columns and pd.api.types.is_timedelta64_dtype(df[col]):
            df[col] = df[col].astype(str)

    return df


def engineer_charge_pivot(charge_df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot the charge-mix child table so each unique raw_item_code becomes
    a column named qty_<item_code>.

    Returns a DataFrame indexed by `name` (Pouring name / parent).
    """
    if charge_df.empty:
        return pd.DataFrame()

    log.info("Building charge-mix pivot …")

    # Sanitise item codes for use as column names
    charge_df = charge_df.copy()
    charge_df["col_name"] = (
        "qty_"
        + charge_df["raw_item_code"]
        .str.strip()
        .str.upper()
        .str.replace(r"[^A-Z0-9]+", "_", regex=True)
        .str.strip("_")
    )

    pivot = charge_df.pivot_table(
        index="parent",
        columns="col_name",
        values="used_quantity",
        aggfunc="sum",
        fill_value=0,
    ).reset_index().rename(columns={"parent": "name"})

    log.info("Charge pivot: %d heats × %d raw-material columns", len(pivot), pivot.shape[1] - 1)
    return pivot


def engineer_weighted_chemistry(
    charge_df: pd.DataFrame,
    item_df: pd.DataFrame,
    alloys_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Compute heat-level weighted-average chemical compositions.

    For each heat and each chemical element E:
        wtd_avg_E = Σ(qty_i × pct_E_i) / Σ(qty_i)

    Combines BOTH the main charge-mix materials and alloy additions (FeSi,
    FeMn, FeCr, Mg, inoculants…) into the same weighted average and the same
    total_qty denominator. Alloys are small by weight but chemically
    concentrated (that's the whole point of an alloy addition), so excluding
    them would throw away some of the most informative composition signal —
    and since both draw from the same total charge weight, mixing them into
    one weighted average is the metallurgically correct way to estimate the
    resulting melt chemistry.

    Returns a DataFrame with one row per heat (parent) and
    columns named wtd_avg_<element>.
    """
    if charge_df.empty or item_df.empty:
        log.warning("Skipping weighted chemistry: charge or item data missing.")
        return pd.DataFrame()

    # Identify chemical percentage columns from item_df
    chem_cols = [
        c for c in item_df.columns
        if c.startswith("custom_") and any(c.endswith(s) for s in ("_pct", "_percent", "_percentage"))
    ]
    if not chem_cols:
        log.warning("No chemical composition columns found in Item master; skipping.")
        return pd.DataFrame()

    log.info("Computing weighted chemistry for elements: %s", chem_cols)

    # Combine charge-mix rows and alloy-addition rows into one materials list
    materials = charge_df[["parent", "raw_item_code", "used_quantity"]].rename(
        columns={"raw_item_code": "item_code"}
    )
    if alloys_df is not None and not alloys_df.empty:
        alloy_rows = alloys_df[["parent", "item_code", "used_quantity"]]
        materials = pd.concat([materials, alloy_rows], ignore_index=True)

    # Merge quantities with item compositions
    merged = materials.merge(
        item_df[["item_code"] + chem_cols],
        on="item_code",
        how="left",
    )

    records: list[dict] = []
    for heat_name, grp in merged.groupby("parent"):
        total_qty = grp["used_quantity"].sum()
        row: dict[str, Any] = {"name": heat_name}
        if total_qty > 0:
            for chem in chem_cols:
                element = chem.replace("custom_", "").replace("_pct", "").replace("_percent", "").replace("_percentage", "")
                # IMPORTANT: a material with no chemistry on file is UNKNOWN, not 0%.
                # Averaging it in as 0 would silently bias the weighted average down
                # whenever the highest-weight materials in the charge happen to be the
                # ones missing chemistry data (e.g. scrap items not yet backfilled) —
                # that's worse than just having no feature at all, since it looks like
                # a real reading. So the denominator only counts the quantity of
                # materials that actually HAVE a value for this specific element, and
                # we separately expose what fraction of the charge that covers.
                known = grp[grp[chem].notna()]
                known_qty = known["used_quantity"].sum()
                row[f"wtd_avg_{element}"] = (
                    (known["used_quantity"] * known[chem]).sum() / known_qty
                    if known_qty > 0 else np.nan
                )
                row[f"wtd_avg_{element}_coverage_pct"] = 100.0 * known_qty / total_qty
        records.append(row)

    chem_feat_df = pd.DataFrame(records)

    # Carbon Equivalent (CEQ = %C + (%Si + %P)/3) — standard cast-iron metric
    # that governs eutectic behaviour, melting point and fluidity, so it's
    # worth exposing to Phase B even though it's derived from the same
    # partial-coverage wtd_avg_* figures (same caveat applies: only reflects
    # the known-chemistry fraction of the charge, not the full melt).
    if {"wtd_avg_carbon", "wtd_avg_silicon"}.issubset(chem_feat_df.columns):
        p = chem_feat_df["wtd_avg_phosphorus"] if "wtd_avg_phosphorus" in chem_feat_df.columns else 0.0
        chem_feat_df["wtd_avg_CEQ"] = (
            chem_feat_df["wtd_avg_carbon"] + (chem_feat_df["wtd_avg_silicon"] + p) / 3
        )

    log.info(
        "Weighted chemistry: %d heats × %d element columns",
        len(chem_feat_df), chem_feat_df.shape[1] - 1,
    )
    return chem_feat_df


def engineer_derived_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute derived KPIs and ratio features from Pouring header columns.

    Yield & efficiency ratios:
      - yield_pct:          casting weight / pouring weight × 100
      - melting_loss_pct:   normal_loss / consumed_weight × 100
      - rr_fraction:        runner-riser weight / pouring weight  (measure of mould complexity)
      - retained_fraction:  retained items weight / consumed weight

    Energy features (primary targets + derived):
      - power_per_tonne:    kWh per tonne of poured metal
      - power_per_kg_charge: kWh per kg of charge (normalised energy intensity)

    Temperature features:
      - temp_delta:         tapping_temp - pouring_temp (heat loss across ladle transit)
      - temp_ratio:         pouring_temp / tapping_temp (temperature retention ratio)

    Mass balance:
      - charge_vs_pour_ratio: consumed_weight / pouring_weight (overall efficiency)
      - alloys_fraction:    total_alloys_qty / consumed_weight
    """
    df = df.copy()

    consumed = df.get("total_consumed_weight", pd.Series(dtype=float)).replace(0, pd.NA)
    poured   = df.get("total_pouring_weight",  pd.Series(dtype=float)).replace(0, pd.NA)

    # --- Yield & loss ---
    df["yield_pct"] = (
        df.get("total_casting_weight", pd.NA) / poured * 100
    )
    df["melting_loss_pct"] = (
        df.get("total_normal_loss", pd.NA) / consumed * 100
    )

    # --- Runner/riser & retained material fractions ---
    df["rr_fraction"] = (
        df.get("total_rr_weight", pd.NA) / poured
    )
    df["retained_fraction"] = (
        df.get("total_retained_items_weight", pd.NA) / consumed
    )

    # --- Energy intensity ---
    df["power_per_tonne"] = (
        df.get("total_power_consumed", pd.NA) / (poured / 1000)
    )
    df["power_per_kg_charge"] = (
        df.get("total_power_consumed", pd.NA) / consumed
    )

    # --- Temperature ---
    tapping = df.get("tapping_temperature", pd.NA)
    pouring = df.get("pouring_temperature", pd.NA)
    df["temp_delta"] = tapping - pouring
    df["temp_ratio"]  = pouring / tapping.replace(0, pd.NA)

    # --- Mass balance ---
    df["charge_vs_pour_ratio"] = consumed / poured
    df["alloys_fraction"] = (
        df.get("total_alloys_qty", pd.NA) / consumed
    )

    return df


def engineer_charge_statistics(
    charge_df: pd.DataFrame,
    pouring_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute per-heat charge composition statistics.

    Features:
      - num_charge_materials:   count of distinct materials loaded per heat
      - charge_deviation_pct:   mean abs % deviation of used vs required qty
      - charge_hhi:             Herfindahl-Hirschman Index of material weights
                                (0 = perfectly diversified, 1 = one material dominates)
                                High HHI → single-material heats, more predictable energy.
      - charge_qty_cv:          coefficient of variation of material quantities
                                (spread / diversity of the charge mix)
    """
    if charge_df.empty:
        return pd.DataFrame()

    results: list[dict] = []
    for heat_name, grp in charge_df.groupby("parent"):
        total_used = grp["used_quantity"].sum()
        n_materials = grp["raw_item_code"].nunique()

        # Charge deviation: |used - required| / required, averaged across materials
        req = grp["required_quantity"].replace(0, pd.NA)
        deviation = ((grp["used_quantity"] - grp["required_quantity"]).abs() / req).mean()

        # HHI: Σ (qty_i / total)²
        if total_used > 0:
            shares = grp["used_quantity"] / total_used
            hhi = (shares ** 2).sum()
        else:
            hhi = pd.NA

        # Coefficient of variation of material weights
        qty_std  = grp["used_quantity"].std()
        qty_mean = grp["used_quantity"].mean()
        cv = qty_std / qty_mean if qty_mean and qty_mean > 0 else pd.NA

        results.append({
            "name":                 heat_name,
            "num_charge_materials": n_materials,
            "charge_deviation_pct": deviation,
            "charge_hhi":           hhi,
            "charge_qty_cv":        cv,
        })

    df = pd.DataFrame(results)
    log.info("Charge statistics: %d heats", len(df))
    return df


def engineer_alloys_pivot(alloys_df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot alloy additions child table so each alloy item_code becomes a column.
    Columns are named alloy_qty_<ITEM_CODE>.
    These represent corrective additions after spectro reading — key ML features.
    """
    if alloys_df.empty:
        return pd.DataFrame()

    alloys_df = alloys_df.copy()
    alloys_df["col_name"] = (
        "alloy_qty_"
        + alloys_df["item_code"].astype(str)
        .str.strip().str.upper()
        .str.replace(r"[^A-Z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    pivot = alloys_df.pivot_table(
        index="parent",
        columns="col_name",
        values="used_quantity",
        aggfunc="sum",
        fill_value=0,
    ).reset_index().rename(columns={"parent": "name"})

    # Total alloy additions per heat (useful single feature)
    alloy_cols = [c for c in pivot.columns if c.startswith("alloy_qty_")]
    pivot["total_alloy_additions_kg"] = pivot[alloy_cols].sum(axis=1)

    log.info("Alloys pivot: %d heats × %d alloy columns", len(pivot), len(alloy_cols))
    return pivot


def engineer_grade_spec_features(
    pouring_df: pd.DataFrame,
    grade_specs_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join Grade Master element specs onto the heat DataFrame.

    For each grade, the std_spectro_details child table provides
    standard_min / standard_max per element.  We pivot these into wide
    columns so the ML model can learn the grade spec context:

        grade_spec_<ELEMENT>_min, grade_spec_<ELEMENT>_max,
        grade_spec_<ELEMENT>_range  (max - min)

    This also allows post-training compliance checks:
        predicted_<ELEMENT> within [min, max]?
    """
    if grade_specs_df.empty or pouring_df.empty:
        return pouring_df.copy()

    # Pivot specs to wide: one row per grade, columns for min/max per element
    def _pivot_specs(df: pd.DataFrame) -> pd.DataFrame:
        rows = {}
        for _, r in df.iterrows():
            grade = r["grade"]
            sym   = (r.get("element_symbol") or "").strip().upper()
            if not sym:
                continue
            rows.setdefault(grade, {})
            rows[grade][f"grade_spec_{sym}_min"]   = r["standard_min"]
            rows[grade][f"grade_spec_{sym}_max"]   = r["standard_max"]
            rows[grade][f"grade_spec_{sym}_range"] = r["standard_max"] - r["standard_min"]
            rows[grade][f"grade_spec_{sym}_wt"]    = r["weightage"]
        return pd.DataFrame.from_dict(rows, orient="index").reset_index().rename(
            columns={"index": "grade"}
        )

    spec_wide = _pivot_specs(grade_specs_df)
    if spec_wide.empty:
        return pouring_df.copy()

    # Join on grade column — Pouring may have grade null; those rows get NaN specs
    merged = pouring_df.merge(spec_wide, on="grade", how="left")
    spec_cols = [c for c in spec_wide.columns if c != "grade"]
    log.info(
        "Grade spec features: joined %d spec columns for %d/%d heats with grade",
        len(spec_cols),
        merged["grade"].notna().sum(),
        len(merged),
    )
    return merged


def engineer_operator_experience(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute a cumulative heat-count proxy for operator experience.

    For each heat row, `operator_heat_count` = number of heats this operator
    has run strictly before this heat's date.  This is a temporal feature that
    avoids label leakage (we never count the current heat itself).

    Operators with more heats are expected to produce more consistent results.
    """
    if "operator_id" not in df.columns or "heat_date" not in df.columns:
        return df

    df = df.copy().sort_values("heat_date")
    df["operator_heat_count"] = (
        df.groupby("operator_id").cumcount()   # 0-indexed count before current
    )
    log.info("Operator experience feature added (max count: %d).",
             int(df["operator_heat_count"].max()) if not df.empty else 0)
    return df


def engineer_outlier_caps(
    df: pd.DataFrame,
    cols: list[str] | None = None,
    iqr_multiplier: float = 3.0,
) -> pd.DataFrame:
    """
    Winsorise (cap) extreme outliers using the IQR method.

    Values beyond  Q1 - k*IQR  or  Q3 + k*IQR  are clipped to the fence.
    Default k=3.0 is conservative — only clips extreme outliers while
    preserving natural variance in steel-process data.

    A flag column <col>_outlier_flag is added (1 = was capped).
    Capped columns and counts are logged for auditability.
    """
    df = df.copy()

    if cols is None:
        # Apply to key numeric production columns
        cols = [
            "total_power_consumed", "total_consumed_weight",
            "total_pouring_weight", "total_casting_weight",
            "tapping_temperature", "pouring_temperature",
            "heat_duration_min", "yield_pct", "melting_loss_pct",
            "power_per_tonne", "power_per_kg_charge",
        ]

    capped_summary: dict[str, int] = {}
    for col in cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lo = q1 - iqr_multiplier * iqr
        hi = q3 + iqr_multiplier * iqr
        mask = (series < lo) | (series > hi)
        n_capped = int(mask.sum())
        if n_capped > 0:
            df[f"{col}_outlier_flag"] = mask.astype(int)
            df[col] = series.clip(lower=lo, upper=hi)
            capped_summary[col] = n_capped

    if capped_summary:
        log.info("Outlier capping (IQR×%.1f): %s", iqr_multiplier,
                 {c: f"{n} rows" for c, n in capped_summary.items()})
    else:
        log.info("Outlier capping: no extreme values found.")
    return df


# ---------------------------------------------------------------------------
# Section 6 — Master Dataset Assembly
# ---------------------------------------------------------------------------

def assemble_master_dataset(
    pouring_df: pd.DataFrame,
    charge_pivot: pd.DataFrame,
    charge_stats: pd.DataFrame,
    chem_features: pd.DataFrame,
    alloys_pivot: pd.DataFrame,
    lab_wide: pd.DataFrame,
    report_dfs: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Join all feature tables onto the cleaned Pouring header DataFrame.
    Primary key throughout is `name` (Pouring document name = POUR-XXXXX).

    Join order:
      1. Charge pivot        (qty_<item_code> columns)
      2. Charge statistics   (HHI, deviation, material count)
      3. Weighted chemistry  (wtd_avg_<element> columns)
      4. Alloys pivot        (alloy_qty_<item_code> columns)
      5. Lab readings        (lab_<description> columns)
      6. Pouring Summary     (per-heat cost data from report)
      7. Production Analysis (stock-entry valuation linkage)
    """
    master = pouring_df.copy()

    def _merge(right: pd.DataFrame, label: str, key: str = "name") -> pd.DataFrame:
        if right is None or right.empty:
            return master
        m = master.merge(right, on=key, how="left")
        log.info("After %-30s merge: %d cols", label, m.shape[1])
        return m

    # 1. Charge pivot
    if not charge_pivot.empty:
        master = _merge(charge_pivot, "charge pivot")

    # 2. Charge statistics
    if not charge_stats.empty:
        master = _merge(charge_stats, "charge statistics")

    # 3. Weighted chemistry
    if not chem_features.empty:
        master = _merge(chem_features, "weighted chemistry")

    # 4. Alloys pivot
    if not alloys_pivot.empty:
        master = _merge(alloys_pivot, "alloys pivot")

    # 5. Lab readings
    if not lab_wide.empty:
        master = _merge(lab_wide, "lab readings")

    # 6. Pouring Summary — brings material_cost, additional_cost, total_cost,
    #    cost_per_kg, melting_loss%, yield% from the Frappe report
    summary_df = report_dfs.get("pouring_summary")
    if summary_df is not None and not summary_df.empty and "id" in summary_df.columns:
        # Only pull columns not already in master to avoid duplicates
        new_cols = ["id"] + [
            c for c in summary_df.columns
            if c not in master.columns and c != "id"
        ]
        master = _merge(
            summary_df[new_cols].rename(columns={"id": "name"}),
            "pouring summary (costs)",
        )

    # 7. Production Analysis — brings raw material valuation rates per heat
    prod_df = report_dfs.get("production_analysis")
    if prod_df is not None and not prod_df.empty and "pouring_id" in prod_df.columns:
        # Aggregate to heat level: total raw amount and avg valuation rate
        prod_agg = prod_df.groupby("pouring_id").agg(
            prod_total_raw_amount=("raw_amount", "sum"),
            prod_avg_raw_valuation_rate=("raw_valuation_rate", "mean"),
            prod_total_finished_amount=("finished_amount", "sum"),
        ).reset_index().rename(columns={"pouring_id": "name"})
        master = _merge(prod_agg, "production analysis (costs)")

    # Rejection data is item-level with no heat key — kept as separate CSV only
    rejection_df = report_dfs.get("rejection")
    if rejection_df is not None and not rejection_df.empty:
        log.info("Rejection report (%d rows) saved separately — no heat-level key.", len(rejection_df))

    log.info("Master dataset: %d rows × %d columns", master.shape[0], master.shape[1])
    return master


# ---------------------------------------------------------------------------
# Section 7 — Output
# ---------------------------------------------------------------------------

def save_outputs(
    master: pd.DataFrame,
    report_dfs: dict[str, pd.DataFrame],
    cfg: type[Config],
) -> None:
    """Save the master dataset as Parquet (+ CSV backup) and individual reports as CSV."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Master dataset — Parquet (primary ML-ready format)
    parquet_path = cfg.OUTPUT_DIR / f"steel_foundry_dataset_{timestamp}.parquet"
    master.to_parquet(parquet_path, index=False, engine="pyarrow")
    log.info("Saved master Parquet → %s", parquet_path)

    # CSV backup
    csv_path = cfg.OUTPUT_DIR / f"steel_foundry_dataset_{timestamp}.csv"
    master.to_csv(csv_path, index=False)
    log.info("Saved master CSV    → %s", csv_path)

    # Individual report CSVs
    for report_key, df in report_dfs.items():
        if df is not None and not df.empty:
            rp = cfg.OUTPUT_DIR / f"report_{report_key}_{timestamp}.csv"
            df.to_csv(rp, index=False)
            log.info("Saved report '%s' → %s", report_key, rp)

    # Dataset summary
    log.info("=" * 60)
    log.info("DATASET SUMMARY")
    log.info("  Rows    : %d", master.shape[0])
    log.info("  Columns : %d", master.shape[1])
    log.info("  Date range: %s → %s",
             master["heat_date"].min().date() if "heat_date" in master.columns else "?",
             master["heat_date"].max().date() if "heat_date" in master.columns else "?")
    log.info("  Missing values per column (top 10):")
    missing = master.isna().sum().sort_values(ascending=False).head(10)
    for col, n in missing.items():
        log.info("    %-40s %d (%.1f%%)", col, n, 100 * n / len(master))
    log.info("=" * 60)


# ---------------------------------------------------------------------------
# Section 8 — Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    """End-to-end Phase A pipeline."""

    # ── 0. Validate config ──────────────────────────────────────────────────
    Config.validate()
    log.info("Starting Phase A: Historical Data Extraction")
    log.info("  URL       : %s", Config.FRAPPE_URL)
    log.info("  Date range: %s → %s", Config.FROM_DATE, Config.TO_DATE)
    log.info("  Output dir: %s", Config.OUTPUT_DIR)

    session = build_session(Config)

    log.info("  Company   : %s", Config.COMPANY)

    # ── 1. Pouring headers + Furnace Master capacities ──────────────────────
    pouring_raw = fetch_pouring_headers(session, Config)
    if pouring_raw.empty:
        log.error("No Pouring data retrieved. Aborting.")
        sys.exit(1)

    # Fetch per-furnace capacities for accurate Rule 2 filtering
    try:
        furnace_capacities = fetch_furnace_capacities(session, Config)
    except Exception as exc:
        log.warning("Could not fetch Furnace Master (%s) — Rule 2 will use global default.", exc)
        furnace_capacities = {}

    # ── 2. Data cleaning ────────────────────────────────────────────────────
    pouring_clean = clean_pouring_data(pouring_raw, Config, furnace_capacities)
    if pouring_clean.empty:
        log.error("All records removed by cleaning pipeline. Aborting.")
        sys.exit(1)

    pouring_names = pouring_clean["name"].tolist()

    # ── 3. Child tables (parallel fetches) ──────────────────────────────────
    charge_df    = fetch_charge_mix_details(session, Config, pouring_names)
    lab_wide     = fetch_lab_readings(session, Config, pouring_names)
    alloys_df    = fetch_alloys_details(session, Config, pouring_names)
    pattern_grades = fetch_pattern_grades(session, Config, pouring_names)

    # ── 4. Master data enrichment ───────────────────────────────────────────
    # Include both charge-mix materials AND alloy additions (FeSi, FeMn, FeCr,
    # Mg, inoculants…) — alloy items are small by quantity but chemically
    # concentrated, so leaving them out of the chemistry fetch would silently
    # exclude some of the most informative composition data.
    unique_items = set()
    if not charge_df.empty:
        unique_items |= set(charge_df["raw_item_code"].dropna().unique().tolist())
    if not alloys_df.empty:
        unique_items |= set(alloys_df["item_code"].dropna().unique().tolist())
    unique_items = list(unique_items)
    item_df        = fetch_item_chemical_compositions(session, Config, unique_items)
    grade_specs_df = fetch_grade_master_specs(session, Config)

    # ── 5. Custom reports ───────────────────────────────────────────────────
    log.info("Fetching custom reports …")
    report_dfs: dict[str, pd.DataFrame] = {}
    report_fetchers = {
        "pouring_summary":     fetch_report_foundry_pouring_summary,
        "pouring_register":    fetch_report_foundry_pouring_register,
        "production_analysis": fetch_report_foundry_production_analysis,
        "charge_mix_analysis": fetch_report_charge_mix_consumption_analysis,
        "charge_mix_summary":  fetch_report_charge_mix_consumption_summary,
        "power_consumption":   fetch_report_furnace_power_consumption,
        "rejection":           fetch_report_foundry_total_rejection,
        "purchase_register":   fetch_report_purchase_register,
        "purchase_return":     fetch_report_item_wise_purchase_return,
    }
    for key, fetcher in report_fetchers.items():
        try:
            report_dfs[key] = fetcher(session, Config)
        except Exception as exc:
            log.warning("Report '%s' failed: %s — continuing without it.", key, exc)
            report_dfs[key] = pd.DataFrame()

    # ── 6. Feature engineering ──────────────────────────────────────────────
    log.info("Engineering features …")
    master = pouring_clean.copy()

    # Pouring.grade itself is empty on this instance for every heat — the real
    # value lives on pattern_details child rows instead (see fetch_pattern_grades
    # docstring). Overwrite the (always-null) top-level column with the resolved
    # per-heat grade so every downstream step (per-grade subsets, grade_spec
    # join, categorical encoding) gets real values.
    if not pattern_grades.empty:
        before = master["grade"].notna().sum() if "grade" in master.columns else 0
        master = master.drop(columns=["grade"], errors="ignore").merge(
            pattern_grades, on="name", how="left"
        )
        log.info("Grade resolved from pattern_details: %d → %d / %d heats non-null",
                  before, master["grade"].notna().sum(), len(master))
    else:
        log.warning("No pattern-detail grades resolved — 'grade' will remain empty.")

    # 6a. Temporal + cyclical + heat-sequence features
    master = engineer_temporal_features(master)

    # 6b. Derived KPI ratios (yield, power intensity, temp delta, fractions)
    master = engineer_derived_kpis(master)

    # 6c. Operator experience proxy (cumulative heat count)
    master = engineer_operator_experience(master)

    # 6d. IQR-based outlier capping (conservative k=3.0)
    master = engineer_outlier_caps(master)

    # 6e. Charge pivot (qty_<item_code> columns per heat)
    charge_pivot  = engineer_charge_pivot(charge_df)

    # 6f. Charge composition statistics (HHI, deviation, material count)
    charge_stats  = engineer_charge_statistics(charge_df, master)

    # 6g. Weighted chemical averages from Item master chem fields
    #     (charge mix + alloy additions combined — see function docstring)
    chem_features = engineer_weighted_chemistry(charge_df, item_df, alloys_df)

    # 6h. Alloys pivot (alloy_qty_<item_code> columns)
    alloys_pivot  = engineer_alloys_pivot(alloys_df)

    # 6i. Grade spec features (min/max per element from Grade Master)
    master = engineer_grade_spec_features(master, grade_specs_df)

    # ── 7. Assemble master dataset ──────────────────────────────────────────
    master = assemble_master_dataset(
        master, charge_pivot, charge_stats,
        chem_features, alloys_pivot, lab_wide, report_dfs,
    )

    # ── 8. Save outputs ─────────────────────────────────────────────────────
    save_outputs(master, report_dfs, Config)
    log.info("Phase A complete.")


if __name__ == "__main__":
    main()
