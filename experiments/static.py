"""Static grouping on real weekly rounds, and MILP scaling.

Rounds: for every repository, the held-out updates are batched weekly (coalescing repeated
updates of a dependency); one round = the pending updates of one ecosystem in one week.
q comes from the decision model (fitted on the oldest 70%). b only rescales costs when
common-cause failures are re-run, so rounds are solved with b = 0.

Writes results/static_rounds.csv and results/static_scaling.csv.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import load  # noqa: E402
from estimate import fit, split_temporal  # noqa: E402
from milp import solve  # noqa: E402
from model import group_cost, ordered_dp, partition_cost  # noqa: E402


def weekly_rounds(obs, cut):
    by = defaultdict(dict)
    for o in obs:
        if o.t < cut.get(o.repo, float("inf")):
            continue
        for u in o.updates:
            wk = math.floor(u.t / 7)
            by[(o.repo, u.eco, wk)][u.key] = u  # newest version of each dependency wins
    return {k: list(v.values()) for k, v in by.items()}


def rule_groups(us, rule):
    if rule == "single":
        return [[i] for i in range(len(us))]
    if rule == "eco":
        return [list(range(len(us)))]
    if rule == "patch":
        pp = [i for i, u in enumerate(us) if u.kind == "patch"]
        return ([pp] if pp else []) + [[i] for i, u in enumerate(us) if u.kind != "patch"]
    if rule == "semver":
        mm = [i for i, u in enumerate(us) if u.kind != "major"]
        return ([mm] if mm else []) + [[i] for i, u in enumerate(us) if u.kind == "major"]
    raise ValueError(rule)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", default=str(ROOT / "data" / "repos.json"))
    ap.add_argument("--max-n", type=int, default=14, help="largest round solved by MILP")
    a = ap.parse_args()
    obs = load(repos_file=Path(a.repos))
    withci = [o for o in obs if o.fail is not None]
    tr, _, cut = split_temporal(withci)
    dec = fit(tr)
    rounds = weekly_rounds(obs, cut)
    rows = []
    t0 = time.time()
    for (repo, eco, wk), us in sorted(rounds.items()):
        n = len(us)
        if n < 2:
            continue
        qs = [dec.q(u) for u in us]
        cls = [u.kind for u in us]
        row = {"repo": repo, "eco": eco, "week": wk, "n": n, "majors": cls.count("major"),
               "mean_q": sum(qs) / n}
        for proc in ("dorfman", "bisect"):
            for rule in ("single", "patch", "eco", "semver"):
                row[f"{proc}_{rule}"] = partition_cost(qs, rule_groups(us, rule), 0, proc)
            ts = time.perf_counter()
            dp_c, _ = ordered_dp(qs, 0, proc)
            row[f"{proc}_dp"] = dp_c
            row[f"{proc}_dp_s"] = time.perf_counter() - ts
            if n <= a.max_n:
                ts = time.perf_counter()
                r = solve(qs, proc=proc)
                row[f"{proc}_milp"] = r["cost"]
                row[f"{proc}_milp_s"] = time.perf_counter() - ts
                r1 = solve(qs, cls=cls, proc=proc, max_per_group={"major": 1})
                row[f"{proc}_milp_major1"] = r1["cost"]
                row[f"{proc}_semver_opt"] = semver_opt(qs, us, proc)
        rows.append(row)
    print(f"{len(rows)} rounds ({time.time() - t0:.0f}s)")
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(ROOT / "results" / "static_rounds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    scaling()


def semver_opt(qs, us, proc):
    """Best grouping that keeps every major update alone (a policy some teams want)."""
    idx = [i for i, u in enumerate(us) if u.kind != "major"]
    c = sum(1.0 for u in us if u.kind == "major")
    if idx:
        c += ordered_dp([qs[i] for i in idx], 0, proc)[0]
    return c


def scaling():
    rng = random.Random(11)
    rows = []
    for n in (4, 6, 8, 10, 12, 14, 16, 20, 30, 50):
        for seed in range(3):
            qs = [min(0.9, rng.betavariate(0.6, 4)) for _ in range(n)]
            ts = time.perf_counter()
            dp = ordered_dp(qs, 0, "bisect")[0]
            t_dp = time.perf_counter() - ts
            ts = time.perf_counter()
            r = solve(qs, proc="bisect", full_up_to=14, time_limit=120)
            t_m = time.perf_counter() - ts
            rows.append({"n": n, "seed": seed, "dp": dp, "dp_s": t_dp, "milp": r["cost"],
                         "milp_s": t_m, "exact": r["exact"], "lp": r["lp_bound"],
                         "cols": r["n_cols"]})
            print(f"  n={n} seed={seed} milp {t_m:.1f}s exact={r['exact']}", flush=True)
    with open(ROOT / "results" / "static_scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
