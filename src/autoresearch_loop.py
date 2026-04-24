"""
autoresearch_loop.py
--------------------
Karpathy-style autonomous research loop.

Flow:
  1. LLM proposes specific changes to train.py (not full rewrite)
  2. Apply changes, git commit
  3. Run train.py > run.log 2>&1
  4. Grep holdout MSE from log
  5. If improved: keep. Else: git reset --hard
  6. Log to results.tsv
  7. Repeat

Usage:
    python src/autoresearch_loop.py
"""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv
load_dotenv(ROOT / "src" / ".env")

TRAIN_PY = ROOT / "src" / "train.py"
TRAIN_PY_BEST = ROOT / "src" / "train.py.best"
PROGRAM_MD = ROOT / "program.md"
RESULTS_TSV = ROOT / "results.tsv"

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_cfg() -> dict:
    with open(ROOT / "config" / "autoresearch_config.yaml") as f:
        return yaml.safe_load(f)

# ---------------------------------------------------------------------------
# LLM: propose changes (not full rewrite)
# ---------------------------------------------------------------------------

def query_llm_for_changes(cfg: dict, program_md: str, current_code: str, results_history: str) -> str | None:
    """Ask LLM to propose specific changes to train.py."""
    api_key = os.environ.get("OPEN_AI_KEY", "")
    if not api_key:
        print("[LLM] OPEN_AI_KEY not set")
        return None

    try:
        from openai import OpenAI
    except ImportError:
        print("[LLM] openai not installed")
        return None

    client = OpenAI(api_key=api_key)
    llm_cfg = cfg.get("llm", {})

    # Load fixed dependency files so LLM knows the exact interfaces
    data_loader_src    = (ROOT / "src" / "data_loader.py").read_text()
    feature_eng_src    = (ROOT / "src" / "feature_engineering.py").read_text()
    evaluator_src      = (ROOT / "src" / "evaluator.py").read_text()

    prompt = f"""You are an autonomous ML researcher improving a sales forecasting model.

# TASK SPEC
{program_md}

# FIXED FILES (do NOT modify, do NOT reimport differently)

## src/data_loader.py
```python
{data_loader_src}
```

## src/feature_engineering.py
```python
{feature_eng_src}
```

## src/evaluator.py
```python
{evaluator_src}
```

# CURRENT src/train.py (the only file you modify)
```python
{current_code}
```

# EXPERIMENT HISTORY
{results_history}

Rules:
- Only import from: numpy, pandas, lightgbm, xgboost, sklearn, and the fixed files above
- `recursive_forecast` must feed raw Revenue (not log-transformed) back as lag features
- Must print `holdout_mse: <value>` and `holdout_mae: <value>` at the end
- Must save predictions to `experiments/holdout_preds.csv`
- Do NOT use sklearn Pipeline wrapping the model (breaks sample_weight)
- Do NOT use train_test_split — this is time-series data, always split by date
- Do NOT use random CV splits — only time-based splits (e.g. last N months as validation)
- Keep changes focused: change ONE thing at a time (e.g. only hyperparams, or only add one feature)
- The `fit_models` function must train on ALL data before HOLDOUT_START, not a subset

Return ONLY the complete new train.py, no explanation."""

    try:
        response = client.chat.completions.create(
            model=llm_cfg.get("model", "gpt-4o"),
            temperature=llm_cfg.get("temperature", 0.7),
            messages=[
                {"role": "system", "content": llm_cfg.get("system_prompt", "You are an expert ML researcher.")},
                {"role": "user", "content": prompt},
            ],
        )
        raw = response.choices[0].message.content.strip()

        # Strip markdown fences
        if raw.startswith("```"):
            lines = raw.split("\n")
            raw = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
            if raw.startswith("python"):
                raw = raw[6:].lstrip()

        return raw
    except Exception as e:
        print(f"[LLM] Error: {e}")
        return None

# ---------------------------------------------------------------------------
# Backup helpers
# ---------------------------------------------------------------------------

def backup_train_py() -> Path:
    """Backup train.py, return backup path."""
    backup = TRAIN_PY.with_suffix(f".py.iter{int(time.time())}")
    import shutil
    shutil.copy(TRAIN_PY, backup)
    return backup

def restore_train_py(backup: Path):
    """Restore train.py from backup."""
    import shutil
    shutil.copy(backup, TRAIN_PY)
    backup.unlink()

# ---------------------------------------------------------------------------
# Run experiment
# ---------------------------------------------------------------------------

def run_experiment() -> dict | None:
    """Run train.py, grep results from log."""
    log_path = ROOT / "run.log"
    
    try:
        result = subprocess.run(
            [sys.executable, str(TRAIN_PY)],
            cwd=ROOT,
            stdout=open(log_path, "w"),
            stderr=subprocess.STDOUT,
            timeout=600,
        )
        
        if result.returncode != 0:
            print(f"[Run] train.py failed (exit {result.returncode})")
            # Read last 50 lines for error
            tail = subprocess.run(["tail", "-n", "50", str(log_path)], capture_output=True, text=True)
            print(tail.stdout)
            return None
        
        # Grep metrics
        log_text = log_path.read_text()
        
        # Look for holdout MSE in log (train.py should print it)
        mse_match = re.search(r"holdout_mse[:\s]+([0-9.]+)", log_text, re.IGNORECASE)
        mae_match = re.search(r"holdout_mae[:\s]+([0-9.]+)", log_text, re.IGNORECASE)
        
        if not mse_match:
            print("[Run] Could not find holdout_mse in log")
            return None
        
        return {
            "mse": float(mse_match.group(1)),
            "mae": float(mae_match.group(1)) if mae_match else 0.0,
        }
    
    except subprocess.TimeoutExpired:
        print("[Run] Timeout")
        return None
    except Exception as e:
        print(f"[Run] Error: {e}")
        return None

# ---------------------------------------------------------------------------
# Results logging
# ---------------------------------------------------------------------------

def init_results_tsv():
    if not RESULTS_TSV.exists():
        RESULTS_TSV.write_text("commit\tmse\tmae\tstatus\tdescription\n")

def log_result(iteration: int, mse: float, mae: float, status: str, description: str):
    with open(RESULTS_TSV, "a") as f:
        f.write(f"iter{iteration}\t{mse:.2f}\t{mae:.2f}\t{status}\t{description}\n")

def read_results_history() -> str:
    if not RESULTS_TSV.exists():
        return "(no experiments yet)"
    return RESULTS_TSV.read_text()

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_loop(max_iter: int | None = None) -> None:
    cfg = load_cfg()
    loop_cfg = cfg.get("loop", {})
    
    max_iterations = max_iter or loop_cfg.get("max_iterations", 20)
    patience = loop_cfg.get("patience", 5)
    
    init_results_tsv()
    
    best_mse = float("inf")
    no_improve = 0
    
    print(f"\n{'='*70}")
    print(f"  Karpathy Autoresearch  |  max_iter={max_iterations}  patience={patience}")
    print(f"{'='*70}\n")

    # Restore best known version if available
    import shutil
    if TRAIN_PY_BEST.exists():
        shutil.copy(TRAIN_PY_BEST, TRAIN_PY)
        print(f"[Init] Restored train.py from best known version")

    # Baseline run
    print("[Baseline] Running initial train.py...")
    metrics = run_experiment()
    if metrics:
        best_mse = metrics["mse"]
        log_result(0, metrics["mse"], metrics["mae"], "keep", "baseline")
        print(f"[Baseline] MSE={best_mse:,.0f}  MAE={metrics['mae']:,.0f}")
        # Save as best if no prior best exists
        if not TRAIN_PY_BEST.exists():
            shutil.copy(TRAIN_PY, TRAIN_PY_BEST)
    else:
        print("[Baseline] Failed, aborting")
        return
    
    for iteration in range(1, max_iterations + 1):
        print(f"\n[Iter {iteration}/{max_iterations}]")
        
        # Get LLM proposal
        program_md = PROGRAM_MD.read_text()
        current_code = TRAIN_PY.read_text()
        results_history = read_results_history()
        
        print("[LLM] Proposing changes...")
        new_code = query_llm_for_changes(cfg, program_md, current_code, results_history)
        
        if not new_code:
            print("[LLM] Failed")
            break
        
        # Apply changes
        backup = backup_train_py()
        TRAIN_PY.write_text(new_code)
        
        # Run
        print("[Run] Executing train.py...")
        t0 = time.time()
        metrics = run_experiment()
        elapsed = time.time() - t0

        # Crash recovery: give LLM the error and let it fix (max 2 attempts)
        for fix_attempt in range(2):
            if metrics is not None:
                break
            print(f"[Crash] Attempt {fix_attempt+1}/2 — asking LLM to fix...")
            error_log = (ROOT / "run.log").read_text()[-3000:]
            fix_prompt = f"train.py crashed with this error:\n```\n{error_log}\n```\nFix it. Return complete train.py only."
            fixed_code = query_llm_for_changes(cfg, PROGRAM_MD.read_text(), TRAIN_PY.read_text(), fix_prompt)
            if fixed_code:
                TRAIN_PY.write_text(fixed_code)
                metrics = run_experiment()

        if metrics is None:
            print("[Run] Failed after retries, restoring")
            restore_train_py(backup)
            log_result(iteration, 0.0, 0.0, "crash", f"iter {iteration}")
            continue
        
        mse = metrics["mse"]
        print(f"[Run] MSE={mse:,.0f}  MAE={metrics['mae']:,.0f}  ({elapsed:.1f}s)")
        
        # Check improvement
        if mse < best_mse:
            improvement = (best_mse - mse) / best_mse * 100
            print(f"[✓] New best! {best_mse:,.0f} → {mse:,.0f} ({improvement:.1f}% better)")
            log_result(iteration, mse, metrics["mae"], "keep", f"iter {iteration}")
            best_mse = mse
            no_improve = 0
            backup.unlink()  # no longer needed
            shutil.copy(TRAIN_PY, TRAIN_PY_BEST)  # persist best version
        else:
            print(f"[✗] No improvement ({no_improve+1}/{patience}), restoring")
            log_result(iteration, mse, metrics["mae"], "discard", f"iter {iteration}")
            restore_train_py(backup)
            no_improve += 1
            
            if no_improve >= patience:
                print(f"\n[Stop] Patience exhausted")
                break
    
    print(f"\n{'='*70}")
    print(f"  COMPLETE  |  Best MSE: {best_mse:,.0f}")
    print(f"{'='*70}\n")
    print(f"Results logged to {RESULTS_TSV}")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-iter", type=int, default=None)
    args = parser.parse_args()
    
    run_loop(max_iter=args.max_iter)
