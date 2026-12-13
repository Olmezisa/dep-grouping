"""Regenerate every result, table and figure of the paper from data/raw.

  python experiments/run_all.py            # data must already be fetched (src/fetch.py)
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ["experiments/fit_models.py"],
    ["experiments/replay_all.py"],
    ["experiments/replay_all.py", "--quick", "--ev", "independent", "--out", "results/replay_ev_indep.csv"],
    ["experiments/static.py"],
    ["experiments/robust.py"],
    # real test runs are slow (hours) and need npm; run_all only re-summarises the cached runs.
    # To redo them: python experiments/validate_real.py --rounds 8
    ["experiments/validate_real.py", "--report"],
    ["experiments/summarize.py"],
    ["experiments/figures.py"],
]
for s in STEPS:
    print(">>", " ".join(s), flush=True)
    subprocess.run([sys.executable, *s], cwd=ROOT, check=True)
