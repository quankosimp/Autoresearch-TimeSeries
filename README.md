# autoresearch-datathon26

Autonomous ML research agent for sales forecasting — Datathon 2026.

The agent runs a self-directed experiment loop: it reads the current `train.py`, proposes a targeted change via LLM (GPT-4o), runs the experiment, evaluates holdout MAE, and iterates.

## Goal

Minimize holdout MAE on Revenue for 2022. Current best: **~695K MAE**. Target: **< 600K**.

## Project Structure

```
├── src/
│   ├── train.py               # LightGBM training + recursive forecast
│   ├── autoresearch_loop.py   # Autonomous experiment loop
│   ├── data_loader.py         # Data loading utilities
│   ├── feature_engineering.py # Feature construction
│   ├── evaluator.py           # Holdout evaluation
│   └── score.py               # Scoring utilities
├── config/
│   ├── autoresearch_config.yaml  # Loop settings (max_iterations, LLM config)
│   ├── model_config.yaml         # LightGBM hyperparameters
│   ├── data_config.yaml          # Data paths and splits
│   └── feature_config.yaml       # Feature flags
├── data/
│   ├── raw/                   # Raw input data
│   └── processed/             # Preprocessed data
├── experiments/
│   ├── holdout_preds.csv      # Latest holdout predictions
│   └── logs/                  # Experiment logs (JSONL)
├── submissions/               # Competition submission CSVs
├── results.tsv                # All experiment results
└── program.md                 # Agent instructions and constraints
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set your OpenAI API key in `src/.env`:
```
OPENAI_API_KEY=<your_key>
```

## Usage

Run a single training experiment:
```bash
python src/train.py
```

Run the autonomous research loop:
```bash
python src/autoresearch_loop.py
```

## Constraints

- Model: LightGBM only
- No `train_test_split` — time-series splits by date only
- Train data: before `2022-01-01`
- Holdout: 2022
- Each loop iteration changes exactly ONE axis (features, hyperparams, train start, or sample weights)
