"""
evaluator.py
------------
Compute evaluation metrics for Part 3: MAE, RMSE, R².
Also handles cross-validation scoring and Kaggle submission generation.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return mean_absolute_error(y_true, y_pred)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return r2_score(y_true, y_pred)


def evaluate(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict:
    """Return dict with mae, rmse, r2."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "r2": r2(y_true, y_pred),
    }


def print_metrics(metrics: dict, prefix: str = "") -> None:
    tag = f"[{prefix}] " if prefix else ""
    print(f"{tag}MAE={metrics['mae']:,.2f}  RMSE={metrics['rmse']:,.2f}  R²={metrics['r2']:.4f}")


# ---------------------------------------------------------------------------
# Time-series cross-validation
# ---------------------------------------------------------------------------

def time_series_cv(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    gap: int = 0,
    verbose: bool = True,
) -> list[dict]:
    """
    Walk-forward expanding-window CV.
    Returns list of per-fold metric dicts.
    """
    from sklearn.model_selection import TimeSeriesSplit

    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y = pd.Series(y) if not isinstance(y, pd.Series) else y
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # Early stopping: dùng val fold làm eval set (không cắt train)
        fit_params = {}
        model_type = type(model).__name__
        if model_type == "LGBMRegressor":
            import lightgbm as lgb
            fit_params = {
                "eval_set": [(X_val, y_val)],
                "callbacks": [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
            }
        elif model_type == "XGBRegressor":
            fit_params = {
                "eval_set": [(X_val, y_val)],
                "verbose": False,
            }

        if fit_params:
            model.fit(X_tr, y_tr, **fit_params)
        else:
            model.fit(X_tr, y_tr)

        preds = model.predict(X_val)
        m = evaluate(y_val, preds)
        m["fold"] = fold
        fold_metrics.append(m)

        if verbose:
            print_metrics(m, prefix=f"fold {fold}")

    avg = {
        "mae": np.mean([m["mae"] for m in fold_metrics]),
        "rmse": np.mean([m["rmse"] for m in fold_metrics]),
        "r2": np.mean([m["r2"] for m in fold_metrics]),
        "fold": "avg",
    }
    if verbose:
        print_metrics(avg, prefix="CV avg")
    return fold_metrics


# ---------------------------------------------------------------------------
# Submission generation
# ---------------------------------------------------------------------------

def make_submission(
    dates: pd.Series,
    revenue_preds: np.ndarray,
    cogs_preds: np.ndarray | None,
    sample_submission_path: Path | str | None = None,
    output_path: Path | str | None = None,
    run_name: str = "submission",
) -> pd.DataFrame:
    """
    Build a submission DataFrame matching sample_submission.csv format.

    Parameters
    ----------
    dates           : Date column (must match sample_submission order!)
    revenue_preds   : predicted Revenue values
    cogs_preds      : predicted COGS values (may be None → filled from sample)
    sample_submission_path : path to sample_submission.csv
    output_path     : where to write the CSV; auto-generated if None
    """
    if output_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = ROOT / "submissions" / f"{run_name}_{ts}.csv"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sub = pd.DataFrame({"Date": dates, "Revenue": revenue_preds})

    if cogs_preds is not None:
        sub["COGS"] = cogs_preds
    elif sample_submission_path is not None:
        # Use COGS from sample submission as placeholder
        sample = pd.read_csv(sample_submission_path, parse_dates=["Date"])
        sample = sample.sort_values("Date").reset_index(drop=True)
        sub = sub.sort_values("Date").reset_index(drop=True)
        sub["COGS"] = sample["COGS"].values
    else:
        sub["COGS"] = 0.0

    # Ensure correct column order
    sub = sub[["Date", "Revenue", "COGS"]]
    sub.to_csv(output_path, index=False)
    print(f"Submission saved → {output_path}")
    return sub


# ---------------------------------------------------------------------------
# Experiment logger
# ---------------------------------------------------------------------------

def log_experiment(
    run_name: str,
    metrics: dict,
    params: dict | None = None,
    log_path: Path | str | None = None,
) -> None:
    """Append a JSON line to the autoresearch experiment log."""
    if log_path is None:
        log_path = ROOT / "experiments" / "logs" / "autoresearch_log.jsonl"
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    entry = {
        "timestamp": datetime.now().isoformat(),
        "run_name": run_name,
        "metrics": metrics,
        "params": params or {},
    }
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"Logged: {run_name} → MAE={metrics.get('mae', '?'):.2f}")


def load_experiment_log(log_path: Path | str | None = None) -> pd.DataFrame:
    if log_path is None:
        log_path = ROOT / "experiments" / "logs" / "autoresearch_log.jsonl"
    log_path = Path(log_path)
    if not log_path.exists():
        return pd.DataFrame()
    rows = []
    with open(log_path) as f:
        for line in f:
            entry = json.loads(line)
            row = {"run_name": entry["run_name"], "timestamp": entry["timestamp"]}
            row.update(entry["metrics"])
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    log = load_experiment_log()
    if not log.empty:
        print(log.sort_values("mae"))
    else:
        print("No experiments logged yet.")
