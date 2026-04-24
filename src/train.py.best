"""
train.py — Sales Forecasting pipeline (agent modifies this file)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evaluator import log_experiment

SEED = 42
TARGETS = ["Revenue", "COGS"]
LAG_WINDOWS  = [1, 7, 14, 28, 56, 90, 180, 365]
ROLL_WINDOWS = [7, 14, 28, 56, 90]

HOLDOUT_START = "2022-01-01"
HOLDOUT_END   = "2022-12-31"

# ---------------------------------------------------------------------------
# Hyperparameters — agent edits these
# ---------------------------------------------------------------------------

TRAIN_START  = "2019-01-01"
MODEL_PARAMS = {
    "objective": "regression", "metric": "l1", "verbosity": -1,
    "n_estimators": 1000, "learning_rate": 0.05, "num_leaves": 63,
    "max_depth": 8, "min_child_samples": 20, "subsample": 0.8,
    "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 0.1,
    "random_state": SEED, "n_jobs": -1,
}

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_history() -> pd.DataFrame:
    sales = pd.read_csv(ROOT / "data/raw/sales.csv", parse_dates=["Date"])
    sales = sales.rename(columns={"Date": "date"})[["date", "Revenue", "COGS"]]
    sales = sales[sales["date"] >= TRAIN_START].sort_values("date")
    full  = pd.DataFrame({"date": pd.date_range(sales["date"].min(), sales["date"].max(), freq="D")})
    return full.merge(sales, on="date", how="left")

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def cyclical_encode(series: pd.Series, period: int, prefix: str) -> pd.DataFrame:
    angle = 2 * np.pi * series / period
    return pd.DataFrame({f"{prefix}_sin": np.sin(angle), f"{prefix}_cos": np.cos(angle)}, index=series.index)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["year"]             = out["date"].dt.year
    out["month"]            = out["date"].dt.month
    out["day"]              = out["date"].dt.day
    out["dayofweek"]        = out["date"].dt.dayofweek
    out["dayofyear"]        = out["date"].dt.dayofyear
    out["quarter"]          = out["date"].dt.quarter
    out["is_weekend"]       = out["dayofweek"].isin([5, 6]).astype(int)
    out["is_month_end"]     = out["date"].dt.is_month_end.astype(int)
    out["is_quarter_end"]   = out["date"].dt.is_quarter_end.astype(int)
    out["trend_idx"]        = (out["date"] - out["date"].min()).dt.days.astype(int)
    out["post_2019_regime"] = (out["year"] >= 2019).astype(int)
    out["odd_year"]         = (out["year"] % 2 == 1).astype(int)

    out = pd.concat([out,
        cyclical_encode(out["dayofweek"], 7, "dow"),
        cyclical_encode(out["month"], 12, "month"),
        cyclical_encode(out["dayofyear"], 366, "doy"),
    ], axis=1)

    month, day = out["month"], out["day"]
    out["is_spring_sale"]   = (((month == 3) & (day >= 18)) | ((month == 4) & (day <= 17))).astype(int)
    out["is_mid_year_sale"] = (((month == 6) & (day >= 23)) | ((month == 7) & (day <= 22))).astype(int)
    out["is_fall_launch"]   = (((month == 8) & (day >= 30)) | (month == 9) | ((month == 10) & (day <= 2))).astype(int)
    out["is_year_end_sale"] = (((month == 11) & (day >= 18)) | (month == 12) | ((month == 1) & (day <= 2))).astype(int)

    out["gross_profit"] = out["Revenue"] - out["COGS"]
    out["margin_ratio"] = out["gross_profit"] / out["Revenue"].replace(0, np.nan)

    for col in ["Revenue", "COGS", "gross_profit", "margin_ratio"]:
        key = col.lower()
        for lag in LAG_WINDOWS:
            out[f"{key}_lag_{lag}"] = out[col].shift(lag)
        for w in ROLL_WINDOWS:
            s = out[col].shift(1)
            out[f"{key}_roll_mean_{w}"] = s.rolling(w).mean()
            out[f"{key}_roll_std_{w}"]  = s.rolling(w).std()

    out["rev_cogs_ratio_lag1"] = out["revenue_lag_1"] / out["cogs_lag_1"].replace(0, np.nan)
    return out


def get_feature_cols(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in {"date", "Revenue", "COGS", "gross_profit", "margin_ratio"}]

# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

def fit_models(frame: pd.DataFrame, feature_cols: list[str]) -> dict:
    weights = np.linspace(0.7, 1.3, len(frame))
    weights[frame["post_2019_regime"].values == 1] += 0.2
    models = {}
    for target in TARGETS:
        m = lgb.LGBMRegressor(**MODEL_PARAMS)
        m.fit(frame[feature_cols], frame[target], sample_weight=weights)
        models[target] = m
    return models

# ---------------------------------------------------------------------------
# Recursive forecast
# ---------------------------------------------------------------------------

def recursive_forecast(history: pd.DataFrame, future_dates: pd.DatetimeIndex,
                        models: dict, feature_cols: list[str]) -> pd.DataFrame:
    working = history.copy().reset_index(drop=True)
    rows = []
    for date in future_dates:
        working = pd.concat([working, pd.DataFrame([{"date": date, "Revenue": np.nan, "COGS": np.nan}])], ignore_index=True)
        feat = build_features(working)
        row  = feat.iloc[[-1]].reindex(columns=feature_cols, fill_value=0).fillna(0)
        rev  = max(0.0, float(models["Revenue"].predict(row)[0]))
        cogs = max(0.0, float(models["COGS"].predict(row)[0]))
        if cogs > rev:
            cogs = rev * 0.985
        working.loc[working.index[-1], ["Revenue", "COGS"]] = rev, cogs
        rows.append({"date": date, "Revenue": rev, "COGS": cogs})
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(run_name: str = "train") -> dict:
    history = load_history()
    print(f"History: {history['date'].min().date()} → {history['date'].max().date()}  ({len(history)} rows)")

    train_hist   = history[history["date"] < HOLDOUT_START].copy()
    frame        = build_features(train_hist)
    feature_cols = get_feature_cols(frame)
    frame        = frame.dropna(subset=feature_cols + TARGETS).reset_index(drop=True)

    print(f"Train shape: {frame.shape}")
    print("\n--- Fitting models ---")
    models = fit_models(frame, feature_cols)

    print("\n--- Holdout forecast ---")
    holdout_dates = pd.date_range(HOLDOUT_START, HOLDOUT_END, freq="D")
    preds = recursive_forecast(train_hist, holdout_dates, models, feature_cols)

    actual = history[(history["date"] >= HOLDOUT_START) & (history["date"] <= HOLDOUT_END)].copy()
    merged = actual.merge(preds, on="date", suffixes=("_true", "_pred"))
    holdout_mse = float(np.mean((merged["Revenue_true"] - merged["Revenue_pred"]) ** 2))
    holdout_mae = float(np.mean(np.abs(merged["Revenue_true"] - merged["Revenue_pred"])))
    print(f"holdout_mse: {holdout_mse:.2f}")
    print(f"holdout_mae: {holdout_mae:.2f}")

    out = ROOT / "experiments" / "holdout_preds.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    preds.rename(columns={"date": "Date"})[["Date", "Revenue"]].to_csv(out, index=False)
    print(f"Saved → {out}")

    log_experiment(run_name=run_name, metrics={"mse": holdout_mse, "mae": holdout_mae})
    return {"mse": holdout_mse, "mae": holdout_mae}


if __name__ == "__main__":
    run()
