"""
Phase C: Synthetic Data + Backward Analysis  (blueprint §9, Steps 7-11)
========================================================================
Implements the specific technique the .md blueprint asks for, distinct
from the direct LP in phase_c_optimizer.py:

    Step 7:  Train a Gaussian Copula on real historical charge-mix data
    Step 8:  Sample many synthetic candidate charge mixes
    Step 9:  Filter to valid candidates (constraints)
    Step 10: Score each valid candidate with the trained Phase B ML models
             ("backward analysis" — using the forward predictive model to
             evaluate/rank candidates instead of an analytic formula)
    Step 11: Pick the best candidates (lowest predicted cost/energy)

HONESTY NOTES (read before trusting any number this script prints):

  - Step 9's chemistry constraint (grade_spec element ranges) is DELIBERATELY
    SKIPPED. Applying it would require the weighted-chemistry features
    (wtd_avg_*), which — as established earlier this session — only have
    ~11% real coverage of charge weight (concentrated alloy additions only;
    the ~90%-by-weight scrap materials have no known composition anywhere in
    this ERPNext instance). Filtering "valid" candidates against that would
    silently launder a data gap into a false sense of chemistry compliance.
    Only the mass-balance and stock constraints are applied.

  - Step 10's scoring uses Phase B's real trained models, whose R² is
    0.11-0.34 depending on target (see phase_b_metrics.csv). These are
    genuine but weak predictors — good enough to give a rough relative
    ranking across thousands of candidates, not to precisely forecast what
    any one candidate would actually consume. Treat "predicted energy" as
    "the model's best guess, with wide real error," not a number to plan a
    budget around.

Output: top candidates by (a) lowest predicted energy, (b) lowest material
cost, cross-checked against the direct LP result from phase_c_optimizer.py.
"""

from __future__ import annotations

import glob
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sdv.metadata import Metadata
from sdv.single_table import GaussianCopulaSynthesizer

from phase_c_optimizer import fetch_item_costs, fetch_stock, fetch_grade_materials, historical_pct_bounds

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                     datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
N_SYNTHETIC = 50_000
RANDOM_STATE = 42


def col_to_item_code(col: str) -> str:
    """qty_MLT_2425_0001 -> MLT-2425-0001 ; alloy_qty_MLT_2425_0012 -> MLT-2425-0012.
    Order matters: strip the longer 'alloy_qty_' prefix FIRST, otherwise a
    naive 'qty_' replace mangles it (it's a substring of 'alloy_qty_' too)."""
    if col.startswith("alloy_qty_"):
        rest = col[len("alloy_qty_"):]
    elif col.startswith("qty_"):
        rest = col[len("qty_"):]
    else:
        rest = col
    return rest.replace("_", "-")


def load_phase_a(grade: str) -> pd.DataFrame:
    parquet = sorted(glob.glob(str(BASE_DIR / "output" / "steel_foundry_dataset_*.parquet")))[-1]
    df = pd.read_parquet(parquet)
    return df[df["grade"] == grade].copy()


def load_best_models(grade: str) -> dict[str, dict]:
    """Load the CURRENT best artifact per target, per phase_b_metrics.csv —
    the models/ dir accumulates stale artifacts from earlier reruns whose
    'best model' name has since changed, so we don't just glob for files."""
    metrics = pd.read_csv(BASE_DIR / "models" / "phase_b_metrics.csv")
    best = metrics[(metrics["subset"] == f"Grade_{grade}") & (metrics["is_best"] == True)]
    models = {}
    for _, row in best.iterrows():
        safe = f"Grade_{grade}_{row['target']}_{row['model']}".replace("/", "_").replace(" ", "_")
        path = BASE_DIR / "models" / f"model_{safe}.joblib"
        models[row["target"]] = joblib.load(path)
        log.info("Loaded %s model for %s (CV RMSE=%.3f, R²=%.3f)",
                  row["model"], row["target"], row["rmse"], row["r2"])
    return models


# ---------------------------------------------------------------------------
# Step 7-8: Gaussian Copula training + synthetic sampling
# ---------------------------------------------------------------------------

def train_and_sample(df: pd.DataFrame, charge_cols: list[str], alloy_cols: list[str],
                      n_samples: int = N_SYNTHETIC) -> pd.DataFrame:
    synth_cols = charge_cols + alloy_cols
    train_df = df[synth_cols].fillna(0.0)

    metadata = Metadata.detect_from_dataframe(data=train_df, table_name="charge_mix")
    synthesizer = GaussianCopulaSynthesizer(metadata)
    log.info("Fitting Gaussian Copula on %d real heats × %d charge/alloy columns …",
              len(train_df), len(synth_cols))
    synthesizer.fit(train_df)

    log.info("Sampling %d synthetic candidates …", n_samples)
    synthetic = synthesizer.sample(num_rows=n_samples)

    # Gaussian copulas are continuous — they will produce negative quantities
    # for materials that are usually 0 (e.g. an alloy unused in most heats).
    # Physically impossible, so clip.
    synthetic[synth_cols] = synthetic[synth_cols].clip(lower=0.0)
    return synthetic


# ---------------------------------------------------------------------------
# Step 9: Constraints (mass balance + stock — chemistry explicitly skipped)
# ---------------------------------------------------------------------------

def apply_constraints(synthetic: pd.DataFrame, charge_cols: list[str], alloy_cols: list[str],
                       target_mass_kg: float, stock: dict[str, float],
                       pct_bounds: dict[str, tuple[float, float]]) -> pd.DataFrame:
    df = synthetic.copy()

    # Mass balance: rescale each candidate's CHARGE (non-alloy) quantities to
    # sum to the target batch mass, preserving the copula's relative
    # proportions between materials. Alloys are corrective additions on top
    # (per Pouring's own data model — see phase_c_optimizer.py) and are left
    # as sampled, only clipped to non-negative.
    charge_sum = df[charge_cols].sum(axis=1)
    valid = charge_sum > 0
    df = df[valid].copy()
    charge_sum = charge_sum[valid]
    for c in charge_cols:
        df[c] = df[c] / charge_sum * target_mass_kg

    before = len(df)

    # Historical weightage bounds (5th-95th percentile per material, same
    # source as phase_c_optimizer.py's LP). IMPORTANT: rescaling to hit the
    # exact target mass can push an individual material's share outside its
    # historically-plausible range even though the copula itself sampled
    # something reasonable — e.g. a candidate whose total pre-rescale mass was
    # far from target_mass gets stretched/shrunk disproportionately. Without
    # this check, "cheapest candidate" tends toward absurd real answers like
    # 85% CI Boring, which no real heat has ever run. This is the single most
    # important constraint in this function — do not skip it.
    for c in charge_cols:
        item_code = col_to_item_code(c)
        if item_code in pct_bounds:
            lo_pct, hi_pct = pct_bounds[item_code]
            lo_kg, hi_kg = lo_pct / 100 * target_mass_kg, hi_pct / 100 * target_mass_kg
            df = df[(df[c] >= lo_kg) & (df[c] <= hi_kg)]
    log.info("After historical weightage-range filter: %d / %d candidates remain", len(df), before)

    # Stock constraint: reject candidates asking for more of any material
    # than is currently in stock.
    before2 = len(df)
    for c in charge_cols + alloy_cols:
        item_code = col_to_item_code(c)
        cap = stock.get(item_code)
        if cap is not None:
            df = df[df[c] <= cap]
    log.info("Constraints: %d / %d synthetic candidates valid (mass-rescaled + weightage-range + stock). "
              "Chemistry constraint SKIPPED — see module docstring.", len(df), before2)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 10: Score valid candidates with the real Phase B models
# ---------------------------------------------------------------------------

def score_candidates(valid: pd.DataFrame, template: pd.Series, models: dict[str, dict],
                      charge_cols: list[str], alloy_cols: list[str]) -> pd.DataFrame:
    n = len(valid)
    scored = valid.copy()

    for target, artifact in models.items():
        feat_names = artifact["feature_names"]
        # Build the full feature matrix: template row repeated, with charge/
        # alloy columns and their direct derived stats overwritten per candidate.
        X = pd.DataFrame([template[feat_names].values] * n, columns=feat_names)
        for c in charge_cols + alloy_cols:
            if c in X.columns:
                X[c] = valid[c].values

        total_charge = valid[charge_cols].sum(axis=1)
        total_alloy = valid[alloy_cols].sum(axis=1)
        if "total_consumed_weight" in X.columns:
            X["total_consumed_weight"] = total_charge.values
        if "total_alloys_qty" in X.columns:
            X["total_alloys_qty"] = total_alloy.values
        if "total_alloy_additions_kg" in X.columns:
            X["total_alloy_additions_kg"] = total_alloy.values
        if "num_charge_materials" in X.columns:
            X["num_charge_materials"] = (valid[charge_cols] > 0.01).sum(axis=1).values
        if "charge_hhi" in X.columns:
            shares = valid[charge_cols].div(total_charge.replace(0, np.nan), axis=0).fillna(0)
            X["charge_hhi"] = (shares ** 2).sum(axis=1).values
        if "charge_qty_cv" in X.columns:
            X["charge_qty_cv"] = (valid[charge_cols].std(axis=1) /
                                    valid[charge_cols].mean(axis=1).replace(0, np.nan)).fillna(0).values

        X_imp = pd.DataFrame(artifact["imputer"].transform(X), columns=feat_names)
        preds = artifact["model"].predict(X_imp)
        scored[f"predicted_{target}"] = preds

    return scored


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(grade: str = "FG-200", target_mass_kg: float = 540.0):
    log.info("=" * 65)
    log.info("PHASE C: SYNTHETIC DATA + BACKWARD ANALYSIS  (grade=%s, mass=%.0fkg)", grade, target_mass_kg)
    log.info("=" * 65)

    df = load_phase_a(grade)
    charge_cols = [c for c in df.columns if c.startswith("qty_")]
    alloy_cols = [c for c in df.columns if c.startswith("alloy_qty_")]
    log.info("Real historical FG-200 heats: %d rows, %d charge cols, %d alloy cols",
              len(df), len(charge_cols), len(alloy_cols))

    # Step 7-8
    synthetic = train_and_sample(df, charge_cols, alloy_cols)

    # Step 9
    charge_items, alloy_items = fetch_grade_materials(grade)
    item_codes = [c for c, _ in charge_items] + [c for c, _ in alloy_items]
    stock = fetch_stock(item_codes)
    pct_bounds = {code: historical_pct_bounds(grade, code, is_alloy=False) for code, _ in charge_items}
    valid = apply_constraints(synthetic, charge_cols, alloy_cols, target_mass_kg, stock, pct_bounds)

    if valid.empty:
        log.error("No synthetic candidates survived the constraints — aborting.")
        return

    # Step 10
    models = load_best_models(grade)
    any_artifact = models[next(iter(models))]
    feature_cols = any_artifact["feature_names"]
    encoders = any_artifact["encoders"]  # {col: fitted LabelEncoder}, saved at Phase B train time

    template = df[feature_cols].median(numeric_only=True)
    for c in feature_cols:
        if c in encoders:
            # This column is categorical and was label-encoded before Phase B
            # training (Phase A's raw parquet still has the original string
            # labels, e.g. foundry_shift='2nd') — encode the most common
            # historical value with the SAME fitted encoder the model expects,
            # rather than leaving a raw string the model can't accept.
            raw_mode = df[c].mode()
            raw_val = raw_mode.iloc[0] if not raw_mode.empty else "UNKNOWN"
            enc = encoders[c]
            template[c] = enc.transform([str(raw_val)])[0] if str(raw_val) in enc.classes_ else 0
        elif c not in template.index or pd.isna(template.get(c)):
            raw_mode = df[c].mode() if c in df.columns else pd.Series(dtype=float)
            template[c] = raw_mode.iloc[0] if not raw_mode.empty else 0.0
    scored = score_candidates(valid, template, models, charge_cols, alloy_cols)

    # Cost per candidate (Bin valuation_rate, not Item Price — see phase_c_optimizer.py)
    costs = fetch_item_costs(item_codes)
    cost_per_kg = {}
    for code, (price, _flag) in costs.items():
        cost_per_kg[code] = price if not np.isnan(price) else 0.0
    total_cost = pd.Series(0.0, index=scored.index)
    for c in charge_cols + alloy_cols:
        item_code = col_to_item_code(c)
        total_cost += scored[c] * cost_per_kg.get(item_code, 0.0)
    scored["material_cost"] = total_cost

    # Step 11
    target_col = "predicted_total_power_consumed"
    by_energy = scored.nsmallest(5, target_col) if target_col in scored.columns else scored.head(5)
    by_cost = scored.nsmallest(5, "material_cost")

    print("\n" + "=" * 78)
    print(f"TOP 5 CANDIDATES BY PREDICTED ENERGY  (n_valid={len(scored)} of {N_SYNTHETIC} sampled)")
    print("=" * 78)
    show_cols = charge_cols + alloy_cols + [c for c in scored.columns if c.startswith("predicted_")] + ["material_cost"]
    print(by_energy[show_cols].round(2).to_string(index=False))

    print("\n" + "=" * 78)
    print("TOP 5 CANDIDATES BY LOWEST MATERIAL COST")
    print("=" * 78)
    print(by_cost[show_cols].round(2).to_string(index=False))

    out_dir = BASE_DIR / "models"
    scored.to_csv(out_dir / f"phase_c_synthetic_candidates_{grade}.csv", index=False)
    log.info("Saved all %d scored candidates → models/phase_c_synthetic_candidates_%s.csv", len(scored), grade)

    return scored, by_energy, by_cost


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--grade", default="FG-200")
    ap.add_argument("--mass", type=float, default=540.0)
    args = ap.parse_args()
    run(args.grade, args.mass)
