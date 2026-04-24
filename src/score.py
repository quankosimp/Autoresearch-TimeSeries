"""
score.py  —  FIXED SCORER, DO NOT MODIFY
-----------------------------------------
Computes holdout MSE for the Karpathy-style autoresearch loop.

Protocol:
  1. train.py trains on data BEFORE HOLDOUT_START
  2. train.py writes predictions for holdout dates → experiments/holdout_preds.csv
     Format: Date (YYYY-MM-DD), Revenue (float)
  3. This script reads that file and computes MSE vs actual Revenue

Output (stdout, last line): a single float  →  the MSE score
Lower is better.
"""

from pathlib import Path
import sys
import pandas as pd
import numpy as np

ROOT        = Path(__file__).resolve().parent.parent
SALES_PATH  = ROOT / "data" / "raw" / "sales.csv"
PREDS_PATH  = ROOT / "experiments" / "holdout_preds.csv"

HOLDOUT_START = "2022-01-01"   # train.py must NOT use data from this date onward
HOLDOUT_END   = "2022-12-31"


def main() -> float:
    # --- Load actual values ---
    actual = pd.read_csv(SALES_PATH, parse_dates=["Date"])
    holdout = actual[
        (actual["Date"] >= HOLDOUT_START) &
        (actual["Date"] <= HOLDOUT_END)
    ][["Date", "Revenue"]].copy()

    if holdout.empty:
        print(f"[score] ERROR: no actual data in {HOLDOUT_START}..{HOLDOUT_END}", file=sys.stderr)
        sys.exit(1)

    # --- Load predictions ---
    if not PREDS_PATH.exists():
        print(f"[score] ERROR: {PREDS_PATH} not found — train.py must write this file", file=sys.stderr)
        sys.exit(1)

    preds = pd.read_csv(PREDS_PATH, parse_dates=["Date"])

    # --- Merge ---
    merged = holdout.merge(preds.rename(columns={"Revenue": "Revenue_pred"}), on="Date", how="inner")

    if len(merged) == 0:
        print(f"[score] ERROR: no overlapping dates between actual and preds", file=sys.stderr)
        sys.exit(1)

    if len(merged) < len(holdout) * 0.9:
        print(f"[score] WARNING: only {len(merged)}/{len(holdout)} holdout days predicted", file=sys.stderr)

    mse  = float(np.mean((merged["Revenue"] - merged["Revenue_pred"]) ** 2))
    mae  = float(np.mean(np.abs(merged["Revenue"] - merged["Revenue_pred"])))
    rmse = float(np.sqrt(mse))

    print(f"[score] Holdout: {len(merged)} days  |  MSE={mse:,.2f}  RMSE={rmse:,.2f}  MAE={mae:,.2f}")
    print(f"[score] MSE={mse:.6f}")   # last line parsed by autoresearch loop

    return mse


if __name__ == "__main__":
    main()
