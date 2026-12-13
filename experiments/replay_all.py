"""Replay every repository's held-out update stream under all policies.

Decisions use the model fitted on the oldest 70% of each repository's PRs; costs are
evaluated with the model fitted on all PRs (the best available estimate of the truth).
Writes results/replay.csv. Usage: python experiments/replay_all.py [--repos data/repos.json]
"""
from __future__ import annotations

import argparse
import math
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import WINDOW_END_ISO, load, ts  # noqa: E402
from estimate import fit, split_temporal  # noqa: E402
from replay import run  # noqa: E402

TIMINGS = ["immediate", "every:1", "every:7", "every:14", "every:30", "breakeven", "offline"]
RULES = ["single", "patch", "semver", "eco", "opt"]
TOOL_INTERVALS = {"daily": 1, "weekly": 7, "monthly": 30}
TOOL_RULES = ["single", "patch", "semver", "eco"]  # what dependabot.yml can express


def tool_choice(train_ups, dec, repo, delta, proc, t_end=None):
    """depgroup's per-ecosystem choice of (interval, grouping), made on the training period."""
    by = {}
    for u in train_ups:
        by.setdefault(u.eco, []).append(u)
    choice = {}
    for eco, us in by.items():
        best = None
        for k in TOOL_INTERVALS.values():
            for rule in TOOL_RULES:
                c = run(us, f"every:{k}", rule, dec, dec, repo, delta, proc, t_end)["cost"]
                if best is None or c < best[0]:
                    best = (c, k, rule)
        choice[eco] = best[1:]
    return choice


def run_tool(test_ups, choice, dec, ev, repo, delta, proc, t_end=None):
    by = {}
    for u in test_ups:
        by.setdefault(u.eco, []).append(u)
    tot = {"tests": 0.0, "delay": 0.0, "prs": 0, "coalesced": 0, "cost": 0.0}
    for eco, us in by.items():
        k, rule = choice.get(eco, (7, "semver"))  # unseen ecosystem: a common default
        r = run(us, f"every:{k}", rule, dec, ev, repo, delta, proc, t_end)
        for key in tot:
            tot[key] += r[key]
    return tot


T_END = math.floor(ts(WINDOW_END_ISO))  # common horizon (day index)
DELTAS = [1 / 7, 1 / 30, 1 / 90]
PROCS = ["dorfman_rerun", "dorfman", "bisect_rerun"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", default=str(ROOT / "data" / "repos.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "replay.csv"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ev", default="noisy_or", choices=["noisy_or", "independent"],
                    help="model used to evaluate costs (robustness check)")
    a = ap.parse_args()
    obs = load(repos_file=Path(a.repos))
    withci = [o for o in obs if o.fail is not None]
    tr, te, cut = split_temporal(withci)
    dec = fit(tr)
    ev = fit(withci, noisy_or=(a.ev == "noisy_or"))
    repos = sorted(cut)
    procs = PROCS[:1] if a.quick else PROCS
    deltas = DELTAS[1:2] if a.quick else DELTAS
    rows = []
    t0 = time.time()
    for repo in repos:
        ups = [u for o in obs if o.repo == repo and o.t >= cut[repo] for u in o.updates]
        train_ups = [u for o in obs if o.repo == repo and o.t < cut[repo] for u in o.updates]
        if len(ups) < 5:
            continue
        for proc in procs:
            for delta in deltas:
                if proc != "dorfman_rerun" and delta != DELTAS[1]:
                    continue  # procedure variants only at the default delay cost
                for timing in TIMINGS:
                    for rule in RULES:
                        if timing == "immediate" and rule != "single":
                            continue
                        r = run(ups, timing, rule, dec, ev, repo, delta, proc, T_END)
                        rows.append({"repo": repo, "n_updates": len(ups), "proc": proc,
                                     "delta": round(delta, 6), "timing": timing, "rule": rule,
                                     "b_dec": round(dec.b(repo), 4), **r})
                ch = tool_choice(train_ups, dec, repo, delta, proc, math.floor(cut[repo]))
                r = run_tool(ups, ch, dec, ev, repo, delta, proc, T_END)
                rows.append({"repo": repo, "n_updates": len(ups), "proc": proc,
                             "delta": round(delta, 6), "timing": "tool", "rule": "tool",
                             "b_dec": round(dec.b(repo), 4), **r})
        print(f"  {repo}: {len(ups)} updates ({time.time() - t0:.0f}s)", flush=True)
    Path(a.out).parent.mkdir(exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
