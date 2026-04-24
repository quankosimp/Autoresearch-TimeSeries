"""
data_loader.py
--------------
Load and merge all CSV tables from data/raw.
Returns clean DataFrames ready for feature engineering.
"""

import os
import pandas as pd
import yaml
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "config" / "data_config.yaml"


def load_config(path: Path = CFG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _path(cfg: dict, key: str) -> Path:
    return ROOT / cfg["paths"]["raw_dir"] / cfg["files"][key]


def load_raw(cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    """Load every raw CSV into a dict keyed by table name."""
    if cfg is None:
        cfg = load_config()

    tables = {}
    for key, fname in cfg["files"].items():
        fpath = ROOT / cfg["paths"]["raw_dir"] / fname
        if fpath.exists():
            tables[key] = pd.read_csv(fpath, low_memory=False)
        else:
            # processed dir fallback
            fpath2 = ROOT / cfg["paths"]["processed_dir"] / fname
            if fpath2.exists():
                tables[key] = pd.read_csv(fpath2)

    # Parse common date columns
    date_cols_map = {
        "sales_train": ["Date"],
        "sample_submission": ["Date"],
        "orders": ["order_date"],
        "shipments": ["ship_date", "delivery_date"],
        "returns": ["return_date"],
        "reviews": ["review_date"],
        "promotions": ["start_date", "end_date"],
        "customers": ["signup_date"],
        "web_traffic": ["date"],
        "inventory": ["snapshot_date"],
    }
    for key, cols in date_cols_map.items():
        if key in tables:
            for col in cols:
                if col in tables[key].columns:
                    tables[key][col] = pd.to_datetime(tables[key][col])

    return tables


def load_sales_train(cfg: dict | None = None) -> pd.DataFrame:
    """Load sales.csv (training set) with Date as index."""
    if cfg is None:
        cfg = load_config()
    df = pd.read_csv(_path(cfg, "sales_train"), parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def load_sample_submission(cfg: dict | None = None) -> pd.DataFrame:
    """Load sample_submission.csv — defines the rows to predict."""
    if cfg is None:
        cfg = load_config()
    df = pd.read_csv(_path(cfg, "sample_submission"), parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def build_daily_orders(tables: dict) -> pd.DataFrame:
    """
    Aggregate orders.csv → daily signals:
    order_count, cancelled_ratio, cod_ratio.
    Safe to use as features (no Revenue/COGS leakage).
    """
    orders = tables["orders"].copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"])

    agg = (
        orders.groupby("order_date")
        .agg(
            order_count=("order_id", "count"),
            cancelled_count=("order_status", lambda x: (x == "cancelled").sum()),
            cod_count=("payment_method", lambda x: (x == "cod").sum()),
        )
        .reset_index()
        .rename(columns={"order_date": "Date"})
    )
    agg["cancelled_ratio"] = agg["cancelled_count"] / agg["order_count"]
    agg["cod_ratio"] = agg["cod_count"] / agg["order_count"]
    agg = agg.drop(columns=["cancelled_count", "cod_count"])
    return agg


def build_daily_web_traffic(tables: dict) -> pd.DataFrame:
    """Aggregate web_traffic.csv → daily signals."""
    wt = tables["web_traffic"].copy()
    wt = wt.rename(columns={"date": "Date"})
    wt["Date"] = pd.to_datetime(wt["Date"])
    # Average across traffic_source for the day
    agg = (
        wt.groupby("Date")
        .agg(
            sessions=("sessions", "sum"),
            unique_visitors=("unique_visitors", "sum"),
            bounce_rate=("bounce_rate", "mean"),
            avg_session_duration_sec=("avg_session_duration_sec", "mean"),
        )
        .reset_index()
    )
    return agg


def build_daily_promotions(tables: dict) -> pd.DataFrame:
    """
    Expand promotions.csv → daily active-promotion signals.
    Returns a DataFrame with columns: Date, active_promo_count,
    has_percentage_promo, has_fixed_promo.
    """
    promos = tables["promotions"].copy()
    promos["start_date"] = pd.to_datetime(promos["start_date"])
    promos["end_date"] = pd.to_datetime(promos["end_date"])

    # Build a date range covering all promo activity
    min_date = promos["start_date"].min()
    max_date = promos["end_date"].max()
    dates = pd.date_range(min_date, max_date, freq="D")

    rows = []
    for d in dates:
        active = promos[(promos["start_date"] <= d) & (promos["end_date"] >= d)]
        rows.append(
            {
                "Date": d,
                "active_promo_count": len(active),
                "has_percentage_promo": int((active["promo_type"] == "percentage").any()),
                "has_fixed_promo": int((active["promo_type"] == "fixed").any()),
            }
        )
    return pd.DataFrame(rows)


def load_full_feature_base(cfg: dict | None = None) -> pd.DataFrame:
    """
    Load sales_train + all safe external signals merged into one DataFrame.
    This is the base input for feature_engineering.py.
    """
    if cfg is None:
        cfg = load_config()
    tables = load_raw(cfg)

    sales = load_sales_train(cfg)
    orders_daily = build_daily_orders(tables)
    wt_daily = build_daily_web_traffic(tables)
    promo_daily = build_daily_promotions(tables)

    df = sales.copy()
    df = df.merge(orders_daily, on="Date", how="left")
    df = df.merge(wt_daily, on="Date", how="left")
    df = df.merge(promo_daily, on="Date", how="left")
    df = df.fillna(0)
    return df


if __name__ == "__main__":
    df = load_full_feature_base()
    print(df.shape)
    print(df.dtypes)
    print(df.tail())
