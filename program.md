# program.md — Instructions for the AI research agent

## Task

Autonomous Sales Forecasting experiments. **Goal: minimize holdout MAE on Revenue for 2022.**

## What you can change in train.py

Pick ONE of these axes per experiment:

### Axis 1 — TRAIN_START
Try: `"2018-01-01"`, `"2019-01-01"`, `"2020-01-01"`
Current best: `"2019-01-01"`

### Axis 2 — MODEL_PARAMS (LightGBM only)
Tune these knobs:
- `n_estimators`: 500–2000
- `learning_rate`: 0.01–0.1
- `num_leaves`: 31–127
- `max_depth`: 4–12
- `min_child_samples`: 5–50
- `subsample`: 0.6–1.0
- `colsample_bytree`: 0.6–1.0
- `reg_alpha`, `reg_lambda`: 0.01–10.0

### Axis 3 — Features (add/remove from build_features)
Safe additions:
- More lag windows (e.g. add 21, 42 to LAG_WINDOWS)
- More roll windows (e.g. add 90 to ROLL_WINDOWS)
- Additional sale windows based on EDA
- Log-transform of lag features (e.g. `np.log1p(out["revenue_lag_1"])`)
- Interaction features (e.g. `month × is_weekend`)

### Axis 4 — Sample weights
Try different weighting schemes in `fit_models`:
- Exponential decay: `weights = np.exp(np.linspace(0, 1, len(frame)))`
- Step function: upweight only last 12 months

## Hard constraints (NEVER violate)

1. Only use LightGBM (no XGBoost, Ridge, sklearn Pipeline, ensembles)
2. Never use `train_test_split` — time-series data only splits by date
3. Train only on data before `HOLDOUT_START = "2022-01-01"`
4. `recursive_forecast` feeds raw Revenue back as lags (no log-transform inside)
5. Must print `holdout_mse: <value>` and `holdout_mae: <value>`
6. Must save to `experiments/holdout_preds.csv`

## Current best

MAE ≈ 695K (holdout 2022). Target: push below 600K.

## Known failure modes (DO NOT repeat these)

- Increasing n_estimators alone (tried many times, no gain beyond 1000)
- Adding `revenue_lag_1_log` (tried, no gain)
- Exponential sample weights `np.exp(np.linspace(0,1,n))` (tried, worse)
- Stacking/ensembles (violates hard constraint #1)
- XGBoost (violates hard constraint #1)
- TRAIN_START="2018-01-01" with linear weights → MAE 740K (worse)
- step weights (last 12 months ×2) → MAE 769K (worse)
- strong reg (reg_alpha=1.0, reg_lambda=5.0, min_child_samples=50) → MAE 778K (worse)

## Confirmed improvements

- ROLL_WINDOWS=[7,14,28,56,90] (added roll_90): MAE 695K ✓ (current best)

## Promising directions NOT yet tried

- **Axis 3**: Add `lag_21`, `lag_42` to LAG_WINDOWS (tried alone: 749K, try combined with roll_90)
- **Axis 3**: Add `roll_mean_180` or `roll_mean_365` to ROLL_WINDOWS
- **Axis 3**: `revenue_yoy_ratio = revenue_lag_365 / revenue_lag_730` (year-over-year signal)
- **Axis 2**: `num_leaves=95` or `num_leaves=127` with current roll_90 setup
- **Axis 2**: `learning_rate=0.03, n_estimators=1500` (slower learning, more trees)
- **Axis 4**: Upweight last 6 months only: `weights[-180:] *= 1.5`

## Experiment history

See results.tsv for all past runs.
