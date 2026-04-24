"""
feature_engineering.py
-----------------------
Build all features for the Sales Forecasting model (Part 3).

Key design:
- Derived targets (gross_profit, margin_ratio) computed BEFORE lags
- Lag/rolling built on sorted history → safe for recursive inference
- No Revenue/COGS from test rows used directly
"""

import numpy as np
import pandas as pd
import yaml
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "config" / "feature_config.yaml"


def load_config(path: Path = CFG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Calendar features
# ---------------------------------------------------------------------------

def add_calendar_features(df: pd.DataFrame, date_col: str = "Date") -> pd.DataFrame:
    df = df.copy()
    d = df[date_col]
    df["day_of_week"]     = d.dt.dayofweek
    df["day_of_month"]    = d.dt.day
    df["week_of_year"]    = d.dt.isocalendar().week.astype(int)
    df["month"]           = d.dt.month
    df["quarter"]         = d.dt.quarter
    df["year"]            = d.dt.year
    df["day_of_year"]     = d.dt.dayofyear
    df["is_weekend"]      = (d.dt.dayofweek >= 5).astype(int)
    df["is_month_start"]  = d.dt.is_month_start.astype(int)
    df["is_month_end"]    = d.dt.is_month_end.astype(int)
    df["is_quarter_start"]= d.dt.is_quarter_start.astype(int)
    df["is_quarter_end"]  = d.dt.is_quarter_end.astype(int)
    df["is_year_start"]   = d.dt.is_year_start.astype(int)
    df["is_year_end"]     = d.dt.is_year_end.astype(int)

    # Trend
    days_from_start = (d - d.min()).dt.days
    df["trend_idx"]    = days_from_start.astype(int)
    df["trend_idx_sq"] = df["trend_idx"] ** 2

    # Regime flags (data-driven breakpoints)
    df["post_2019_regime"] = (df["year"] >= 2019).astype(int)
    df["odd_year"]         = (df["year"] % 2 == 1).astype(int)

    # Cyclical encoding
    for col, period in [("day_of_week", 7), ("month", 12), ("day_of_year", 366)]:
        angle = 2 * np.pi * df[col] / period
        df[f"{col}_sin"] = np.sin(angle)
        df[f"{col}_cos"] = np.cos(angle)

    # Sale windows (from EDA)
    m, day = df["month"], df["day_of_month"]
    df["is_spring_sale"]    = (((m == 3) & (day >= 18)) | ((m == 4) & (day <= 17))).astype(int)
    df["is_mid_year_sale"]  = (((m == 6) & (day >= 23)) | ((m == 7) & (day <= 22))).astype(int)
    df["is_fall_launch"]    = (((m == 8) & (day >= 30)) | (m == 9) | ((m == 10) & (day <= 2))).astype(int)
    df["is_year_end_sale"]  = (((m == 11) & (day >= 18)) | (m == 12) | ((m == 1) & (day <= 2))).astype(int)
    df["is_peak_revenue"]   = m.isin([3, 4, 5, 6]).astype(int)

    return df


# ---------------------------------------------------------------------------
# Fourier features
# ---------------------------------------------------------------------------

def add_fourier_features(
    df: pd.DataFrame,
    date_col: str = "Date",
    periods: list[float] | None = None,
    orders: list[int] | None = None,
) -> pd.DataFrame:
    if periods is None:
        periods = [7, 30.5, 91.25, 365.25]
    if orders is None:
        orders = [1, 2, 3]

    t = (df[date_col] - df[date_col].min()).dt.days.values
    new_cols = {}
    for period in periods:
        for order in orders:
            angle = 2 * np.pi * order * t / period
            new_cols[f"sin_p{int(period)}_o{order}"] = np.sin(angle)
            new_cols[f"cos_p{int(period)}_o{order}"] = np.cos(angle)
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


# ---------------------------------------------------------------------------
# Derived targets (compute BEFORE lags so they can also be lagged)
# ---------------------------------------------------------------------------

def add_derived_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["gross_profit"] = df["Revenue"] - df["COGS"]
    df["margin_ratio"] = df["gross_profit"] / df["Revenue"].replace(0, np.nan)
    return df


# ---------------------------------------------------------------------------
# Lag features
# ---------------------------------------------------------------------------

def add_lag_features(
    df: pd.DataFrame,
    targets: list[str] | None = None,
    lags: list[int] | None = None,
) -> pd.DataFrame:
    if targets is None:
        targets = ["Revenue", "COGS", "gross_profit", "margin_ratio"]
    if lags is None:
        lags = [1, 2, 3, 7, 14, 21, 28, 56, 90, 180, 365]

    df = df.sort_values("Date").reset_index(drop=True)
    new_cols = {}
    for target in targets:
        if target not in df.columns:
            continue
        for lag in lags:
            new_cols[f"{target}_lag{lag}"] = df[target].shift(lag)

    # Cross-target ratio lags
    if "Revenue" in df.columns and "COGS" in df.columns:
        rev_lag1  = df["Revenue"].shift(1)
        cogs_lag1 = df["COGS"].shift(1)
        rev_lag7  = df["Revenue"].shift(7)
        cogs_lag7 = df["COGS"].shift(7)
        new_cols["rev_cogs_ratio_lag1"] = rev_lag1  / cogs_lag1.replace(0, np.nan)
        new_cols["rev_cogs_ratio_lag7"] = rev_lag7  / cogs_lag7.replace(0, np.nan)

    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


# ---------------------------------------------------------------------------
# Rolling window features
# ---------------------------------------------------------------------------

def add_rolling_features(
    df: pd.DataFrame,
    targets: list[str] | None = None,
    windows: list[int] | None = None,
    functions: list[str] | None = None,
) -> pd.DataFrame:
    if targets is None:
        targets = ["Revenue", "COGS", "gross_profit"]
    if windows is None:
        windows = [7, 14, 28, 90, 365]
    if functions is None:
        functions = ["mean", "std", "min", "max"]

    df = df.sort_values("Date").reset_index(drop=True)
    new_cols = {}
    for target in targets:
        if target not in df.columns:
            continue
        shifted = df[target].shift(1)
        for w in windows:
            roll = shifted.rolling(window=w, min_periods=1)
            for fn in functions:
                new_cols[f"{target}_roll{w}_{fn}"] = getattr(roll, fn)()
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


# ---------------------------------------------------------------------------
# Master builder
# ---------------------------------------------------------------------------

def build_features(
    df: pd.DataFrame,
    feature_set: list[str] | None = None,
    cfg: dict | None = None,
    date_col: str = "Date",
) -> pd.DataFrame:
    """
    Build feature matrix from a DataFrame that has Revenue/COGS columns.
    For test rows, Revenue/COGS should already be filled (via recursive forecast).
    """
    if cfg is None:
        cfg = load_config()
    if feature_set is None:
        feature_set = ["calendar", "fourier", "derived", "lags", "rolling"]

    df = df.copy().sort_values(date_col).reset_index(drop=True)

    # Derived targets first — so they can be lagged too
    if "derived" in feature_set or "lags" in feature_set or "rolling" in feature_set:
        df = add_derived_targets(df)

    if "calendar" in feature_set:
        df = add_calendar_features(df, date_col)

    if "fourier" in feature_set:
        df = add_fourier_features(
            df, date_col,
            periods=cfg.get("fourier_features", {}).get("periods", [7, 30.5, 91.25, 365.25]),
            orders=cfg.get("fourier_features", {}).get("orders", [1, 2, 3]),
        )

    if "lags" in feature_set:
        lags = cfg.get("lag_features", {}).get("lags", [1, 7, 14, 28, 90, 180, 365])
        df = add_lag_features(df, lags=lags)

    if "rolling" in feature_set:
        windows   = cfg.get("rolling_features", {}).get("windows", [7, 28, 90, 365])
        functions = cfg.get("rolling_features", {}).get("functions", ["mean", "std"])
        df = add_rolling_features(df, windows=windows, functions=functions)

    return df


def get_feature_columns(df: pd.DataFrame, drop_cols: list[str] | None = None) -> list[str]:
    if drop_cols is None:
        drop_cols = ["Date", "Revenue", "COGS", "gross_profit", "margin_ratio"]
    return [c for c in df.columns if c not in drop_cols]
