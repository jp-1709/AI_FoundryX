"""
config.py — single source of truth for environment/config across all phase
scripts (data_extractor.py, fix_grade_specs.py, phase_b_trainer.py,
phase_c_optimizer.py, phase_d_recommendation.py, phase_e_melt_correction.py).

Every script imports `Config` from here instead of independently calling
load_dotenv()/os.getenv() with its own hardcoded fallbacks. There are
deliberately NO hardcoded site-specific defaults (URL, company, grade codes)
— a missing .env value fails loud via Config.validate() rather than silently
falling back to a value that happened to be true for one foundry's bench.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import date, timedelta
from pathlib import Path

log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent


def _fail_loud(msg: str) -> None:
    log.error("=" * 70)
    log.error("SETUP ERROR: %s", msg)
    log.error("See docs/README.md for setup instructions.")
    log.error("=" * 70)
    sys.exit(1)


def _load_dotenv() -> None:
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        _fail_loud(f".env not found at {env_path}. Copy .env.example to .env and fill in real values.")
    try:
        from dotenv import load_dotenv
    except ImportError:
        _fail_loud("python-dotenv not installed. Run: pip install -r requirements.txt")
        return
    load_dotenv(dotenv_path=env_path, override=False)


_load_dotenv()


def compute_ceq(carbon_pct: float, silicon_pct: float, phosphorus_pct: float = 0.0) -> float:
    """Standard cast-iron Carbon Equivalent: CEQ = %C + (%Si + %P)/3."""
    return carbon_pct + (silicon_pct + phosphorus_pct) / 3.0


# The 11 items backfilled with standard-spec composition (see
# data_extractor.py's fetch_item_chemical_compositions / STANDARD_COMPOSITIONS
# backfill). Shared by phase_c_optimizer.py (CEQ-informed bounds) and
# phase_e_melt_correction.py (melt correction). "Cu%" has no corresponding
# custom field and is deliberately left out of ELEMENT_MAP, not a typo.
KNOWN_COMPOSITION_ITEMS: list[str] = [
    "RW-2425-0002", "MLT-2425-0012", "MLT-2425-0013", "MLT-2425-0018", "MLT-2425-0007",
    "MLT-2425-0001", "RW-2425-0003", "MLT-2425-0016", "ALS-2526-0031", "ALS-2425-0016",
    "CUNS-2425-0754",
]
ELEMENT_MAP: dict[str, str] = {
    "C%": "carbon", "Si%": "silicon", "Mn%": "manganese", "P%": "phosphorus",
    "S%": "sulfur", "Cr%": "chromium", "Ni%": "nickel", "Mg%": "magnesium",
    "Ba%": "barium", "Ca%": "calcium", "Al%": "aluminium",
}


class Config:
    """Central config sourced entirely from environment variables."""

    BASE_DIR = BASE_DIR
    OUTPUT_DIR: Path = Path(os.environ.get("OUTPUT_DIR", BASE_DIR / "output"))
    MODELS_DIR: Path = Path(os.environ.get("MODELS_DIR", BASE_DIR / "models"))

    FRAPPE_URL: str = os.environ.get("FRAPPE_URL", "").rstrip("/")
    API_KEY: str = os.environ.get("FRAPPE_API_KEY", "")
    API_SECRET: str = os.environ.get("FRAPPE_API_SECRET", "")
    COMPANY: str = os.environ.get("FRAPPE_COMPANY", "")

    HEADERS = {"Authorization": f"token {API_KEY}:{API_SECRET}"}

    # Date window — if unset, defaults to a runtime-computed "today - 3 years"
    # window (logged explicitly), not a baked-in literal date.
    _default_from = (date.today() - timedelta(days=3 * 365)).isoformat()
    _default_to = date.today().isoformat()
    FROM_DATE: str = os.environ.get("FRAPPE_FROM_DATE", "") or _default_from
    TO_DATE: str = os.environ.get("FRAPPE_TO_DATE", "") or _default_to

    FURNACE_CAPACITY_KG: float = float(os.environ.get("FURNACE_CAPACITY_KG", 1500))

    # Grades to train/optimize for — comma-separated env var. Empty => discover
    # dynamically from Grade Master via the API (see get_grades()).
    _grades_env = os.environ.get("TRAIN_GRADES", "").strip()
    GRADES: list[str] = [g.strip() for g in _grades_env.split(",") if g.strip()] if _grades_env else []

    # Bounds-estimation tier thresholds (phase_c_optimizer.py's layered
    # historical_pct_bounds()) — configurable, not hardcoded literals.
    MIN_HEATS_FOR_PERCENTILE: int = int(os.environ.get("MIN_HEATS_FOR_PERCENTILE", 30))
    MIN_ROWS_PER_GRADE_MODEL: int = int(os.environ.get("MIN_ROWS_PER_GRADE_MODEL", 100))
    MIN_ROWS_PER_SUBSET_TARGET: int = int(os.environ.get("MIN_ROWS_PER_SUBSET_TARGET", 30))

    PAGE_SIZE: int = 500
    NORMAL_LOSS_NEGATIVE_THRESHOLD: float = -0.05  # -5%

    @classmethod
    def validate(cls) -> None:
        missing = [name for name in ("FRAPPE_URL", "API_KEY", "API_SECRET", "COMPANY")
                   if not getattr(cls, name)]
        if missing:
            _fail_loud(
                f"Missing required .env values: {missing}. Copy .env.example to .env and fill "
                f"in real site-specific values — no built-in defaults are provided on purpose."
            )
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    @classmethod
    def latest_parquet(cls) -> Path:
        """Replaces every unguarded `sorted(glob(...))[-1]` across the phase
        scripts with a guard that fails loud instead of raising a bare
        IndexError on a fresh site with an empty OUTPUT_DIR."""
        files = sorted(cls.OUTPUT_DIR.glob("steel_foundry_dataset_*.parquet"))
        if not files:
            _fail_loud(
                f"No extracted dataset found in {cls.OUTPUT_DIR}. "
                f"Run `python data_extractor.py` first to pull data from ERPNext."
            )
        return files[-1]

    @classmethod
    def get_grades(cls) -> list[str]:
        """Returns the configured TRAIN_GRADES list, or discovers grades
        dynamically from Grade Master via the API if unset. Lets
        phase_c_optimizer.py / phase_d_recommendation.py stop defaulting
        --grade to a hardcoded site-specific code like "FG-200"."""
        if cls.GRADES:
            return cls.GRADES
        import requests
        r = requests.get(f"{cls.FRAPPE_URL}/api/resource/Grade Master",
                          headers=cls.HEADERS, params={"limit_page_length": 0}, timeout=20)
        r.raise_for_status()
        return [d["name"] for d in r.json().get("data", [])]

    @classmethod
    def resolve_model_path(cls, registry_entry: dict) -> Path:
        """A registry entry's 'path' field is a bare filename (current
        format) or a legacy absolute path (pre-migration) — handle both
        during the transition so copying the repo to a new machine doesn't
        break model loading."""
        p = Path(registry_entry["path"])
        return p if p.is_absolute() else cls.MODELS_DIR / p

    @classmethod
    def fetch_item_composition(cls, item_codes: list[str]) -> dict[str, dict[str, float]]:
        """Per-item known element composition ({item_code: {element_name: pct}}),
        from Item custom_*_pct fields, restricted to items explicitly flagged
        custom_chemistry_data_source in ("Standard Spec", "Lab Certified") —
        i.e. real backfilled chemistry, not an unset/zero default masquerading
        as a composition. Shared by phase_c_optimizer.py (CEQ-informed prior)
        and phase_e_melt_correction.py (melt correction)."""
        import requests
        if not item_codes:
            return {}
        r = requests.get(f"{cls.FRAPPE_URL}/api/resource/Item", headers=cls.HEADERS,
                          params={"filters": json.dumps([["name", "in", item_codes]]),
                                  "fields": json.dumps(["name"] + [f"custom_{e}_pct" for e in ELEMENT_MAP.values()]
                                                        + ["custom_chemistry_data_source"]),
                                  "limit_page_length": 100}, timeout=20)
        r.raise_for_status()
        out: dict[str, dict[str, float]] = {}
        for d in r.json().get("data", []):
            if d.get("custom_chemistry_data_source") not in ("Standard Spec", "Lab Certified"):
                continue
            out[d["name"]] = {e: d.get(f"custom_{e}_pct") or 0.0 for e in ELEMENT_MAP.values()}
        return out

    @classmethod
    def fetch_grade_element_specs(cls, grade: str) -> dict[str, dict[str, float]]:
        """Per-grade element % spec ranges ({ELEM_SYMBOL: {"min": .., "max": ..}}),
        from the Element Composition doctype's element_grade_item_details /
        element_grade_alloys child tables (same source fix_grade_specs.py
        backfills from, intersected the same way: prefer whichever row has
        non-zero data)."""
        import requests
        r = requests.get(f"{cls.FRAPPE_URL}/api/resource/Element Composition",
                          headers=cls.HEADERS,
                          params={"filters": json.dumps([["grade_master", "=", grade]]),
                                  "fields": json.dumps(["name"]), "limit_page_length": 5},
                          timeout=20)
        r.raise_for_status()
        records = r.json().get("data", [])
        if not records:
            return {}

        elem_map: dict[str, dict[str, float]] = {}
        for rec in records:
            doc_r = requests.get(f"{cls.FRAPPE_URL}/api/resource/Element Composition/{rec['name']}",
                                  headers=cls.HEADERS, timeout=20)
            doc_r.raise_for_status()
            doc = doc_r.json()["data"]

            for row in doc.get("element_grade_item_details", []) or []:
                sym = (row.get("element_symbol") or "").strip().upper()
                if not sym:
                    continue
                mn, mx = float(row.get("min_percentage") or 0), float(row.get("max_percentage") or 0)
                if sym not in elem_map or mn != 0 or mx != 0:
                    elem_map[sym] = {"min": mn, "max": mx}

            for row in doc.get("element_grade_alloys", []) or []:
                sym = (row.get("element_symbol") or "").strip().upper()
                if not sym:
                    continue
                mn = float(row.get("target_min_percentage") or 0)
                mx = float(row.get("target_max_percentage") or 0)
                existing = elem_map.get(sym)
                if existing is None:
                    elem_map[sym] = {"min": mn, "max": mx}
                elif existing["min"] == 0 and existing["max"] == 0 and (mn != 0 or mx != 0):
                    elem_map[sym] = {"min": mn, "max": mx}

        return {sym: v for sym, v in elem_map.items() if v["min"] != 0 or v["max"] != 0}
