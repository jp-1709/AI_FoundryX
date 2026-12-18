"""
Phase B: Model Training Pipeline
==================================
Steel Melting Foundry — AI Optimization System

Trains ML models on the Phase A dataset to predict:
  PRIMARY   → total_power_consumed  (kWh per heat)
  SECONDARY → heat_duration_min     (melt time in minutes)
  TERTIARY  → yield_pct             (casting yield %)

Strategy:
  1. Preprocessing  — imputation, encoding, leakage removal
  2. Global model   — all grades combined (LightGBM + XGBoost + RF ensemble)
  3. Per-grade models — FG-260 and FG-200 (sufficient data)
  4. Evaluation     — 5-fold CV: RMSE, MAE, MAPE, R²
  5. SHAP analysis  — feature importance for the best model
  6. Artefact saving — models, metrics CSV, SHAP plots, feature list

Output directory: ./models/
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
import lightgbm as lgb
import xgboost as xgb

from config import Config

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR    = Config.BASE_DIR
OUTPUT_DIR  = Config.OUTPUT_DIR
MODELS_DIR  = Config.MODELS_DIR

MODELS_DIR.mkdir(exist_ok=True)
(MODELS_DIR / "plots").mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
N_FOLDS      = 5

# Columns that are identifiers or cannot be known at inference time
DROP_ALWAYS = [
    "name", "heat_number", "heat_date", "company", "docstatus",
    "day_name",             # string version of day_of_week
    "heat_start_time",      # already in heat_duration_min
    "heat_end_time",
    "total_heat_time",
    "supervisor_name",      # duplicate of ID
    "operator_name",
    "moulding_contractor_name",
]

# Columns that are simultaneous/derived HEAT OUTCOMES, not known before a heat
# runs. total_power_consumed, heat_duration_min and yield_pct are all recorded
# together at the end of the same heat, so none of them (nor their arithmetic
# components / outlier flags) may be used to predict any of the others —
# doing so would leak the answer rather than model the mixture/process → outcome
# relationship the optimizer eventually needs. These are therefore dropped for
# EVERY target, not just the one they were originally derived from.
CROSS_TARGET_LEAKAGE_COLS = [
    # arithmetic components of total_power_consumed
    "initial_power_reading", "final_power_reading",
    "power_per_tonne", "power_per_kg_charge",
    "power_per_tonne_outlier_flag", "power_per_kg_charge_outlier_flag",
    "total_power_consumed_outlier_flag",
    # duration outcome flag
    "heat_duration_min_outlier_flag",
    # arithmetic components of yield_pct — total_pouring_weight = total_casting_weight
    # + total_rr_weight, and yield_pct ≈ 100*(1 - rr_fraction) ≈ 100*casting/pouring,
    # so keeping any of these lets the model reconstruct yield_pct almost exactly
    # rather than learn it from mixture/process features.
    "total_casting_weight", "total_pouring_weight", "total_rr_weight",
    "rr_fraction", "retained_fraction", "total_retained_items_weight",
    "total_normal_loss", "melting_loss_pct",
    "total_casting_weight_outlier_flag", "total_pouring_weight_outlier_flag",
    "melting_loss_pct_outlier_flag",
    "yield_pct_outlier_flag",
]

# Kept as empty per-target hooks in case a future target needs its own
# additional leakage exclusions beyond the cross-target set above.
ENERGY_LEAKAGE_COLS: list[str] = []
DURATION_LEAKAGE_COLS: list[str] = []
YIELD_LEAKAGE_COLS: list[str] = []

ALL_TARGETS = ["total_power_consumed", "heat_duration_min", "yield_pct"]


# ---------------------------------------------------------------------------
# Section 1 — Data Loading & Preprocessing
# ---------------------------------------------------------------------------

def fix_shift_ordinal(df: pd.DataFrame) -> pd.DataFrame:
    """Map actual shift names stored in foundry_shift to ordinals."""
    shift_map = {
        "1st Shift": 0, "1st": 0, "Morning": 0, "A": 0,
        "2nd":       1, "2nd Shift": 1, "Afternoon": 1, "Evening": 1, "B": 1,
        "3rd":       2, "3rd Shift": 2, "Night": 2, "C": 2,
    }
    df = df.copy()
    df["shift_ordinal"] = df["foundry_shift"].map(shift_map)
    log.info("shift_ordinal filled: %d / %d non-null",
             df["shift_ordinal"].notna().sum(), len(df))
    return df


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """
    Label-encode low-cardinality string columns.
    Returns encoded DataFrame and the encoder dict for later inverse transform.
    """
    encoders: dict[str, LabelEncoder] = {}
    cat_cols = [
        "furnace", "grade", "grade_type", "foundry_shift",
        "supervisor_id", "operator_id", "moulding_contractor",
    ]
    df = df.copy()
    for col in cat_cols:
        if col not in df.columns:
            continue
        le = LabelEncoder()
        # Fill nulls with "UNKNOWN" before encoding
        df[col] = df[col].fillna("UNKNOWN").astype(str)
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    return df, encoders


def build_feature_matrix(
    df: pd.DataFrame,
    target: str,
    extra_drop: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build X (features) and y (target) dropping leakage, identifiers, and
    other target columns.  Remaining nulls are left for downstream imputation.
    """
    # ALL_TARGETS and CROSS_TARGET_LEAKAGE_COLS are excluded for every target —
    # they are heat outcomes (or arithmetic derivatives of them) that are never
    # known at the time a charge-mix recommendation would be made, so keeping
    # any of them in X (even the current target itself) would leak the answer.
    drop = (set(DROP_ALWAYS) | set(ALL_TARGETS) | set(CROSS_TARGET_LEAKAGE_COLS)
            | set(extra_drop or []))

    feature_cols = [c for c in df.columns if c not in drop]
    # Drop remaining string-type columns (safety net)
    feature_cols = [c for c in feature_cols
                    if df[c].dtype != object]

    X = df[feature_cols].copy()
    y = df[target].copy()

    # Drop rows where the target itself is null
    valid = y.notna()
    X, y = X[valid], y[valid]
    log.info("  Feature matrix: %d rows × %d features (target=%s, null removed=%d)",
             len(X), X.shape[1], target, (~valid).sum())
    return X, y


def impute_features(X_train: pd.DataFrame, X_test: pd.DataFrame | None = None
                    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Median imputation for all numeric columns (fitted on train only)."""
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    X_train_imp = pd.DataFrame(imp.fit_transform(X_train),
                               columns=X_train.columns, index=X_train.index)
    X_test_imp = None
    if X_test is not None:
        X_test_imp = pd.DataFrame(imp.transform(X_test),
                                  columns=X_test.columns, index=X_test.index)
    return X_train_imp, X_test_imp


# ---------------------------------------------------------------------------
# Section 2 — Metrics
# ---------------------------------------------------------------------------

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, label: str = "") -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 100)
    metrics = {"label": label, "rmse": round(rmse, 4), "mae": round(mae, 4),
               "r2": round(r2, 4), "mape_pct": round(mape, 4), "n": len(y_true)}
    log.info("    %-35s RMSE=%.3f  MAE=%.3f  R²=%.4f  MAPE=%.2f%%",
             label, rmse, mae, r2, mape)
    return metrics


# ---------------------------------------------------------------------------
# Section 3 — Model Definitions
# ---------------------------------------------------------------------------

def get_models(n_samples: int) -> dict[str, Pipeline]:
    """Return a dict of named sklearn-compatible model pipelines."""
    # LightGBM — typically best for tabular foundry data
    lgbm = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=7,
        num_leaves=63, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=0.1,
        random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
    )
    # XGBoost — complementary to LGBM (different bias)
    xgboost = xgb.XGBRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0,
        random_state=RANDOM_STATE, n_jobs=-1,
        verbosity=0, eval_metric="rmse",
    )
    # Random Forest — good baseline, robust to outliers
    rf_n = min(300, max(100, n_samples // 10))
    rf = RandomForestRegressor(
        n_estimators=rf_n, max_depth=12, min_samples_leaf=5,
        max_features=0.7, random_state=RANDOM_STATE, n_jobs=-1,
    )
    # Ridge — linear baseline (catches linear relationships)
    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge",  Ridge(alpha=10.0)),
    ])

    return {"LightGBM": lgbm, "XGBoost": xgboost, "RandomForest": rf, "Ridge": ridge}


# ---------------------------------------------------------------------------
# Section 4 — Cross-Validation Training
# ---------------------------------------------------------------------------

def cross_validate_models(
    X: pd.DataFrame,
    y: pd.Series,
    models: dict,
    label: str,
) -> tuple[dict, dict[str, np.ndarray]]:
    """
    Run 5-fold CV for each model.  Returns metrics dict and OOF predictions.
    """
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    all_metrics: dict[str, dict] = {}
    oof_preds:   dict[str, np.ndarray] = {}

    log.info("  Cross-validating %d models on %d samples …", len(models), len(X))
    for model_name, model in models.items():
        fold_preds = np.zeros(len(y))
        for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X)):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

            X_tr_imp, X_val_imp = impute_features(X_tr, X_val)

            m = clone(model)   # fresh copy per fold
            m.fit(X_tr_imp, y_tr)
            fold_preds[val_idx] = m.predict(X_val_imp)

        oof_preds[model_name] = fold_preds
        m_label = f"{label} | {model_name} ({N_FOLDS}-fold CV)"
        all_metrics[model_name] = regression_metrics(y.values, fold_preds, m_label)

    return all_metrics, oof_preds


# ---------------------------------------------------------------------------
# Section 5 — Final Model Training + SHAP
# ---------------------------------------------------------------------------

def train_final_model(
    X: pd.DataFrame,
    y: pd.Series,
    best_model_name: str,
    models_dict: dict,
    label: str,
) -> tuple[object, SimpleImputer, list[str]]:
    """
    Retrain the best model on the full dataset.
    Returns (fitted_model, fitted_imputer, feature_names).
    """
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    X_imp = pd.DataFrame(imp.fit_transform(X), columns=X.columns)

    model = clone(models_dict[best_model_name])
    model.fit(X_imp, y)
    log.info("  Final %s model trained on %d samples.", best_model_name, len(y))
    return model, imp, X.columns.tolist()


def compute_shap(
    model,
    X_sample: pd.DataFrame,
    model_name: str,
    label: str,
    plot_dir: Path,
) -> pd.DataFrame:
    """
    Compute SHAP values for the trained model on a representative sample.
    Saves beeswarm plot and returns mean |SHAP| importance DataFrame.
    """
    log.info("  Computing SHAP values for %s …", label)
    try:
        if model_name in ("LightGBM", "XGBoost", "RandomForest"):
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.LinearExplainer(
                model.named_steps["ridge"],
                shap.sample(X_sample, 200, random_state=RANDOM_STATE),
            )
        # Sample up to 500 rows for speed
        sample = X_sample.sample(min(500, len(X_sample)), random_state=RANDOM_STATE)
        shap_values = explainer.shap_values(sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        importance = pd.DataFrame({
            "feature": X_sample.columns,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

        # Beeswarm / summary plot — top 20 features
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            shap_values, sample,
            feature_names=X_sample.columns.tolist(),
            max_display=20, show=False,
        )
        safe_label = label.replace("/", "_").replace(" ", "_")
        plot_path = plot_dir / f"shap_{safe_label}.png"
        plt.title(f"SHAP Feature Importance — {label}", fontsize=12)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        log.info("  SHAP plot saved → %s", plot_path)

        return importance
    except Exception as exc:
        log.warning("  SHAP computation failed for %s: %s", label, exc)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Section 6 — Residual & Distribution Plots
# ---------------------------------------------------------------------------

def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label: str,
    target_name: str,
    plot_dir: Path,
) -> None:
    """Residual plots: actual vs predicted, residual distribution."""
    safe_label = label.replace("/", "_").replace(" ", "_")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    residuals = y_true - y_pred

    # Actual vs Predicted
    ax = axes[0]
    ax.scatter(y_pred, y_true, alpha=0.3, s=8, color="steelblue")
    mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], "r--", lw=1.5, label="Perfect fit")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{label}\nActual vs Predicted"); ax.legend()

    # Residual vs Predicted
    ax = axes[1]
    ax.scatter(y_pred, residuals, alpha=0.3, s=8, color="darkorange")
    ax.axhline(0, color="red", lw=1.5, ls="--")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Residual (Actual - Predicted)")
    ax.set_title("Residual Plot")

    # Residual distribution
    ax = axes[2]
    ax.hist(residuals, bins=40, color="teal", edgecolor="white", alpha=0.8)
    ax.axvline(0, color="red", lw=1.5, ls="--")
    ax.set_xlabel("Residual"); ax.set_ylabel("Count")
    ax.set_title(f"Residual Distribution\nMean={residuals.mean():.2f}, Std={residuals.std():.2f}")

    plt.suptitle(f"Model: {label} | Target: {target_name}", fontsize=11, y=1.01)
    plt.tight_layout()
    path = plot_dir / f"residuals_{safe_label}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Residual plot → %s", path)


def plot_feature_importance_bar(
    importance_df: pd.DataFrame,
    label: str,
    plot_dir: Path,
    top_n: int = 20,
) -> None:
    """Bar chart of top-N features by mean |SHAP|."""
    if importance_df.empty:
        return
    top = importance_df.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top["feature"][::-1], top["mean_abs_shap"][::-1], color="steelblue")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Top {top_n} Features by SHAP — {label}")
    plt.tight_layout()
    safe_label = label.replace("/", "_").replace(" ", "_")
    path = plot_dir / f"feature_importance_{safe_label}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Section 7 — Full Training Run
# ---------------------------------------------------------------------------

def run_training(
    df: pd.DataFrame,
    subset_name: str,
    target: str,
    leakage_cols: list[str],
    encoders: dict,
    plot_dir: Path,
    all_results: list[dict],
    saved_models: list[dict],
    skipped: list[dict],
) -> None:
    """
    Full training run for one (subset, target) combination.
    Updates all_results in place with metrics.
    """
    log.info("")
    log.info("=" * 65)
    log.info("TRAINING  subset=%-15s  target=%s", subset_name, target)
    log.info("=" * 65)

    X, y = build_feature_matrix(df, target=target, extra_drop=leakage_cols)
    if len(y) < Config.MIN_ROWS_PER_SUBSET_TARGET:
        log.warning("  Too few samples (%d, need >= %d) for %s/%s — skipping.",
                    len(y), Config.MIN_ROWS_PER_SUBSET_TARGET, subset_name, target)
        skipped.append({"subset": subset_name, "target": target, "n_rows": len(y),
                         "reason": f"only {len(y)} rows, need >= {Config.MIN_ROWS_PER_SUBSET_TARGET}"})
        return

    models = get_models(len(y))
    cv_metrics, oof_preds = cross_validate_models(X, y, models, subset_name)

    # Pick best model by CV RMSE
    best_name = min(cv_metrics, key=lambda k: cv_metrics[k]["rmse"])
    best_rmse = cv_metrics[best_name]["rmse"]
    log.info("  Best model: %s (CV RMSE=%.3f)", best_name, best_rmse)

    # Collect metrics
    for model_name, m in cv_metrics.items():
        all_results.append({
            "subset":     subset_name,
            "target":     target,
            "model":      model_name,
            "n_samples":  len(y),
            "is_best":    model_name == best_name,
            **m,
        })

    # Residual plot for best model
    plot_residuals(
        y.values, oof_preds[best_name],
        label=f"{subset_name}_{best_name}",
        target_name=target,
        plot_dir=plot_dir,
    )

    # Train final model on full data
    X_imp_full, _ = impute_features(X)
    final_model, imputer, feature_names = train_final_model(
        X, y, best_name, models, label=subset_name
    )

    # SHAP on full imputed X
    shap_imp = compute_shap(
        final_model, X_imp_full, best_name,
        label=f"{subset_name}_{target}",
        plot_dir=plot_dir,
    )
    if not shap_imp.empty:
        plot_feature_importance_bar(shap_imp, f"{subset_name}_{target}", plot_dir)
        shap_path = MODELS_DIR / f"shap_{subset_name}_{target}.csv".replace("/", "_")
        shap_imp.to_csv(shap_path, index=False)

    # Save model artefact
    safe = f"{subset_name}_{target}_{best_name}".replace("/", "_").replace(" ", "_")
    artefact = {
        "model":         final_model,
        "imputer":       imputer,
        "feature_names": feature_names,
        "encoders":      encoders,
        "best_cv_rmse":  best_rmse,
        "subset":        subset_name,
        "target":        target,
        "model_name":    best_name,
        "n_train":       len(y),
        "shap_importance": shap_imp.to_dict("records") if not shap_imp.empty else [],
    }
    model_path = MODELS_DIR / f"model_{safe}.joblib"
    joblib.dump(artefact, model_path)
    log.info("  Model saved → %s", model_path)
    # Store a bare filename, not an absolute path — keeps model_registry.json
    # portable if the repo is copied to a different machine/directory
    # (resolved back via Config.resolve_model_path() at load time).
    saved_models.append({"path": model_path.name, "subset": subset_name,
                          "target": target, "model": best_name, "cv_rmse": best_rmse})


# ---------------------------------------------------------------------------
# Section 8 — Grade Distribution Plot
# ---------------------------------------------------------------------------

def plot_target_distributions(df: pd.DataFrame, plot_dir: Path) -> None:
    """EDA plots — target distributions by grade."""
    targets = [
        ("total_power_consumed", "Energy Consumed (kWh)"),
        ("heat_duration_min",    "Heat Duration (min)"),
        ("yield_pct",            "Yield %"),
    ]
    for col, label in targets:
        if col not in df.columns:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        # Overall distribution
        axes[0].hist(df[col].dropna(), bins=50, color="steelblue",
                     edgecolor="white", alpha=0.8)
        axes[0].set_xlabel(label); axes[0].set_ylabel("Count")
        axes[0].set_title(f"{label} — Overall Distribution")
        axes[0].axvline(df[col].mean(), color="red", ls="--",
                        label=f"Mean={df[col].mean():.1f}")
        axes[0].legend()
        # By-grade boxplot
        grades = df["grade"].dropna().unique()
        grade_data = [df[df["grade"] == g][col].dropna().values for g in grades]
        axes[1].boxplot(grade_data, tick_labels=grades, vert=True)
        axes[1].set_xlabel("Grade"); axes[1].set_ylabel(label)
        axes[1].set_title(f"{label} — By Grade")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        path = plot_dir / f"eda_{col}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        log.info("EDA plot → %s", path)


def plot_correlation_heatmap(df: pd.DataFrame, target: str, plot_dir: Path,
                              top_n: int = 25) -> None:
    """Pearson correlation heatmap: top-N features vs target."""
    num_df = df.select_dtypes(include="number")
    if target not in num_df.columns:
        return
    corr = num_df.corr()[target].drop(target).abs().sort_values(ascending=False)
    top_cols = corr.head(top_n).index.tolist()
    sub = num_df[top_cols + [target]]
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(sub.corr(), dtype=bool))
    sns.heatmap(sub.corr(), mask=mask, annot=False, fmt=".2f",
                cmap="coolwarm", center=0, ax=ax, linewidths=0.3)
    ax.set_title(f"Correlation Heatmap — Top {top_n} features vs {target}")
    plt.tight_layout()
    path = plot_dir / f"correlation_{target}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Correlation heatmap → %s", path)


# ---------------------------------------------------------------------------
# Section 9 — Model Comparison Plot
# ---------------------------------------------------------------------------

def plot_model_comparison(results_df: pd.DataFrame, plot_dir: Path) -> None:
    """Bar chart comparing models across targets and subsets."""
    if "is_best" not in results_df.columns:
        return
    best = results_df[results_df["is_best"] == True].copy()
    if best.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, metric in zip(axes, ["rmse", "r2"]):
        pivot = best.pivot_table(index="subset", columns="target",
                                  values=metric, aggfunc="mean")
        pivot.plot(kind="bar", ax=ax, colormap="Set2", edgecolor="white")
        ax.set_title(f"Best Model {metric.upper()} by Subset & Target")
        ax.set_xlabel("Subset"); ax.set_ylabel(metric.upper())
        ax.legend(title="Target", bbox_to_anchor=(1, 1))
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    plt.tight_layout()
    path = plot_dir / "model_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Model comparison plot → %s", path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    Config.validate()
    PARQUET_IN = Config.latest_parquet()

    log.info("=" * 65)
    log.info("PHASE B: MODEL TRAINING")
    log.info("Dataset: %s", PARQUET_IN)
    log.info("=" * 65)

    # ── Load & preprocess ───────────────────────────────────────────────────
    df = pd.read_parquet(PARQUET_IN)
    log.info("Loaded: %d rows × %d cols", *df.shape)

    df = fix_shift_ordinal(df)
    df, encoders = encode_categoricals(df)

    plot_dir = MODELS_DIR / "plots"

    # ── EDA plots ───────────────────────────────────────────────────────────
    log.info("Generating EDA plots …")
    plot_target_distributions(df, plot_dir)
    plot_correlation_heatmap(df, "total_power_consumed", plot_dir)
    plot_correlation_heatmap(df, "heat_duration_min", plot_dir)

    # ── Define training subsets ─────────────────────────────────────────────
    # Decode grade back to string for filtering (was label-encoded in place)
    # We stored the encoded values; for subset filtering decode with encoder
    grade_enc = encoders.get("grade")
    def grade_mask(grade_str: str) -> pd.Series:
        if grade_enc is None:
            return df["grade"] == grade_str
        enc_val = list(grade_enc.classes_).index(grade_str)
        return df["grade"] == enc_val

    # Subsets: global + per-grade for grades with enough samples
    grade_counts = pd.read_parquet(PARQUET_IN)["grade"].value_counts()
    large_grades = grade_counts[grade_counts >= Config.MIN_ROWS_PER_GRADE_MODEL].index.tolist()
    log.info("Large-sample grades (>= %d rows): %s", Config.MIN_ROWS_PER_GRADE_MODEL, large_grades)

    subsets = {"Global (All Grades)": df}
    for g in large_grades:
        subset_df = df[grade_mask(g)]
        subsets[f"Grade_{g}"] = subset_df
        log.info("Subset '%s': %d rows", g, len(subset_df))

    # ── Target × leakage mapping ────────────────────────────────────────────
    target_configs = [
        ("total_power_consumed", ENERGY_LEAKAGE_COLS),
        ("heat_duration_min",    DURATION_LEAKAGE_COLS),
        ("yield_pct",            YIELD_LEAKAGE_COLS),
    ]

    # ── Train all combinations ──────────────────────────────────────────────
    all_results: list[dict] = []
    saved_models: list[dict] = []
    skipped: list[dict] = []

    for subset_name, subset_df in subsets.items():
        for target, leakage in target_configs:
            run_training(
                df=subset_df,
                subset_name=subset_name,
                target=target,
                leakage_cols=leakage,
                encoders=encoders,
                plot_dir=plot_dir,
                all_results=all_results,
                saved_models=saved_models,
                skipped=skipped,
            )

    if skipped:
        log.warning("")
        log.warning("=" * 65)
        log.warning("%d (subset, target) combination(s) SKIPPED — not silent, see below:", len(skipped))
        for s in skipped:
            log.warning("  %-20s target=%-22s %s", s["subset"], s["target"], s["reason"])
        log.warning("=" * 65)

    if not saved_models:
        log.error("")
        log.error("=" * 65)
        log.error(
            "No models could be trained — every (subset, target) combination had fewer "
            "than the required row count. phase_c_optimizer.py will fall back entirely to "
            "the statistical/shrinkage bounds estimator (no ML-based energy/duration/yield "
            "predictions available yet). Run data_extractor.py again after more heats have "
            "been logged in ERPNext, then re-run this script."
        )
        log.error("=" * 65)

    # ── Results summary ─────────────────────────────────────────────────────
    results_df = pd.DataFrame(all_results)
    results_path = MODELS_DIR / "phase_b_metrics.csv"
    results_df.to_csv(results_path, index=False)
    log.info("\nAll metrics saved → %s", results_path)

    plot_model_comparison(results_df, plot_dir)

    # Save model registry
    registry_path = MODELS_DIR / "model_registry.json"
    with open(registry_path, "w") as f:
        json.dump(saved_models, f, indent=2)
    log.info("Model registry → %s", registry_path)

    # ── Final summary table ─────────────────────────────────────────────────
    log.info("")
    log.info("=" * 65)
    log.info("PHASE B COMPLETE — BEST MODELS SUMMARY")
    log.info("=" * 65)
    if "is_best" in results_df.columns:
        best = results_df[results_df["is_best"] == True].sort_values(
            ["target", "subset"]
        )[["subset", "target", "model", "n_samples", "rmse", "mae", "r2", "mape_pct"]]
        log.info("\n%s", best.to_string(index=False))
    else:
        log.info("(no models trained this run)")
    log.info("")
    log.info("Artefacts in: %s", MODELS_DIR)


if __name__ == "__main__":
    main()
