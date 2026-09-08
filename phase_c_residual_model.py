"""
Fix for regression-to-the-mean in Phase C candidate scoring
=============================================================
Diagnosis (measured, not assumed): scoring 23,784 synthetic FG-200 candidates
with the compound Phase B model produced predicted energy std = 10.7 kWh
(26% of the real historical std of 40.7) and a full range of 72.7 kWh — barely
2x the model's own CV RMSE (35.1). Candidates with radically different charge
mixes (58% vs 45% CI Boring) got scored almost identically. That's the
textbook signature of regression-to-the-mean: when ~94 of 114 features are
frozen at template medians and only ~15 charge-quantity features vary, a tree
ensemble's splits are dominated by whichever features had the strongest
marginal signal during training (shift, temperature, temporal — see Phase B's
own SHAP rankings) and the frozen ones anchor every prediction near the same
leaf neighborhood, regardless of what the charge features do.

FIX: residualization (a standard technique for exactly this failure mode —
used e.g. in fixed-effects panel regression, and in the "orthogonalization"
step of double/debiased ML, see Chernozhukov et al. 2018 "Double/Debiased
Machine Learning"). Two-stage:

    Stage 1 (confounder model):
        target ~ f(shift, temperature, temporal, furnace, operator, ...)
        fit via OUT-OF-FOLD predictions (no leakage) -> confounder_pred
        residual = target - confounder_pred

    Stage 2 (charge-effect model):
        residual ~ g(qty_*, alloy_qty_*, charge_hhi, charge_qty_cv, ...)

Stage 2 is now forced to explain ONLY the variance charge composition can
actually account for, instead of being swamped by (or double-counting)
whatever the confounders already explain. Scoring a synthetic candidate then
becomes:

    predicted = confounder_model.predict(template confounders)   [constant]
              + charge_effect_model.predict(candidate's charge features)  [varies]

which by construction can no longer regress toward the grade mean regardless
of charge composition — if there IS a real charge effect, stage 2 will show
it; if stage 2's R² on the residual is itself near zero, that's an honest,
sharper finding (charge mix genuinely has ~no standalone effect at 11%
chemistry coverage) rather than an artifact of confounders drowning it out.
"""

from __future__ import annotations

import glob
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_predict

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                     datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
RANDOM_STATE = 42
N_FOLDS = 5


def charge_feature_cols(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith("qty_") or c.startswith("alloy_qty_")]
    for extra in ("num_charge_materials", "charge_hhi", "charge_qty_cv",
                  "total_consumed_weight", "total_alloys_qty", "total_alloy_additions_kg"):
        if extra in df.columns:
            cols.append(extra)
    return cols


def fit_residual_model(df: pd.DataFrame, target: str, all_features: list[str], encoders: dict):
    """Returns (confounder_model, charge_model, confounder_cols, charge_cols, diagnostics)."""
    charge_cols = [c for c in charge_feature_cols(df) if c in all_features]
    confounder_cols = [c for c in all_features if c not in charge_cols]

    work = df.copy()
    for col, enc in encoders.items():
        if col in work.columns:
            work[col] = work[col].astype(str).map(
                lambda v, enc=enc: enc.transform([v])[0] if v in enc.classes_ else -1
            )
    y = work[target]
    valid = y.notna()
    work, y = work[valid], y[valid]

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Stage 1: confounder-only model, OUT-OF-FOLD predictions (no leakage)
    Xc = work[confounder_cols]
    imp_c = SimpleImputer(strategy="median", keep_empty_features=True)
    Xc_imp = pd.DataFrame(imp_c.fit_transform(Xc), columns=confounder_cols, index=Xc.index)
    conf_model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, max_depth=5,
                                     num_leaves=31, random_state=RANDOM_STATE, verbose=-1)
    confounder_oof = cross_val_predict(conf_model, Xc_imp, y, cv=kf)
    conf_model.fit(Xc_imp, y)  # final fit on all data, for scoring the template later
    residual = y - confounder_oof
    conf_r2 = 1 - np.var(residual) / np.var(y)

    # Stage 2: charge-effect model on the residual, out-of-fold R² for honesty
    Xg = work[charge_cols]
    imp_g = SimpleImputer(strategy="median", keep_empty_features=True)
    Xg_imp = pd.DataFrame(imp_g.fit_transform(Xg), columns=charge_cols, index=Xg.index)
    charge_model = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.03, max_depth=3,
                                       num_leaves=8, reg_alpha=1.0, reg_lambda=1.0,
                                       random_state=RANDOM_STATE, verbose=-1)
    residual_oof = cross_val_predict(charge_model, Xg_imp, residual, cv=kf)
    charge_model.fit(Xg_imp, residual)  # final fit for scoring synthetic candidates
    charge_r2_on_residual = 1 - np.var(residual - residual_oof) / np.var(residual)

    diagnostics = {
        "confounder_r2": conf_r2,
        "residual_std": residual.std(),
        "charge_effect_r2_on_residual": charge_r2_on_residual,
        "combined_oof_r2": 1 - np.var(y - (confounder_oof + residual_oof)) / np.var(y),
    }
    return conf_model, charge_model, confounder_cols, charge_cols, imp_c, imp_g, diagnostics


if __name__ == "__main__":
    import joblib

    parquet = sorted(glob.glob(str(BASE_DIR / "output" / "steel_foundry_dataset_*.parquet")))[-1]
    df = pd.read_parquet(parquet)
    fg200 = df[df["grade"] == "FG-200"].copy()

    artifact = joblib.load(BASE_DIR / "models" / "model_Grade_FG-200_total_power_consumed_LightGBM.joblib")
    feature_names = artifact["feature_names"]
    encoders = artifact["encoders"]

    conf_model, charge_model, conf_cols, charge_cols, imp_c, imp_g, diag = fit_residual_model(
        fg200, "total_power_consumed", feature_names, encoders
    )

    print("\n=== Residualized model diagnostics (target=total_power_consumed, FG-200) ===")
    print(f"  Confounder-only model R² (shift/temp/temporal/furnace/...): {diag['confounder_r2']:.4f}")
    print(f"  Residual std after removing confounders:                    {diag['residual_std']:.2f} kWh")
    print(f"  Charge-effect model R² on that residual:                    {diag['charge_effect_r2_on_residual']:.4f}")
    print(f"  Combined (confounder + charge-effect) out-of-fold R²:       {diag['combined_oof_r2']:.4f}")
    print(f"  (for comparison, the original compound LightGBM model's R²: 0.258)")

    joblib.dump({
        "confounder_model": conf_model, "charge_model": charge_model,
        "confounder_cols": conf_cols, "charge_cols": charge_cols,
        "imputer_confounder": imp_c, "imputer_charge": imp_g,
        "diagnostics": diag,
    }, BASE_DIR / "models" / "residual_model_FG-200_total_power_consumed.joblib")
    print("\nSaved → models/residual_model_FG-200_total_power_consumed.joblib")
