"""Robustness to the failure model: minimax-regret decisions over three scenarios.

The savings in the main replay depend on two modelling choices: the noisy-OR breakage model
and the assumption that common-cause failures are cleared by a rerun. We treat both as
uncertain and use three scenarios, all fitted on the training period (oldest 70%):

  S1 noisy-OR, reruns       (the default)
  S2 noisy-OR, no reruns    (common-cause failures persist; every failed group is split)
  S3 independent model      (no common cause), Dorfman

1. Rounds: for weekly rounds with n <= 12 updates we solve the minimax relative regret MILP
   (milp.solve_robust) and compare it with the solution that is optimal for one scenario.
2. Configurations: depgroup chooses, per ecosystem, one of 12 dependabot.yml settings on the
   training period. The nominal tool optimises S1 only; the robust tool picks the setting
   with the smallest maximum relative regret over S1-S3. We also pick one global rule for all
   repositories in the same way. All are evaluated on the held-out updates under the three
   scenarios with the models fitted on all PRs.

Writes results/robust_rounds.csv and results/robust_replay.csv.
"""
from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from data import WINDOW_END_ISO, load, ts  # noqa: E402
from estimate import fit, split_temporal  # noqa: E402
from milp import solve_robust  # noqa: E402
from model import ordered_dp, partition_cost  # noqa: E402
from replay import run  # noqa: E402
from static import rule_groups, weekly_rounds  # noqa: E402

T_END = math.floor(ts(WINDOW_END_ISO))
DELTA = round(1 / 30, 6)
INTERVALS = [1, 7, 30]
RULES = ["single", "patch", "semver", "eco"]
CONFIGS = [(k, r) for k in INTERVALS for r in RULES]
SCEN = ["S1_noisy_rerun", "S2_noisy_norerun", "S3_independent"]


def scen_models(noisy, indep):
    """(model, proc) per scenario."""
    return [(noisy, "dorfman_rerun"), (noisy, "dorfman"), (indep, "dorfman")]


def rounds_part(obs, cut, dec, dec_i, max_n=12):
    rows = []
    for (repo, eco, wk), us in sorted(weekly_rounds(obs, cut).items()):
        n = len(us)
        if n < 2 or n > max_n:
            continue
        b = dec.b(repo)
        q1 = [dec.q(u) for u in us]
        q3 = [dec_i.q(u) for u in us]
        sc = [(q1, b, "dorfman_rerun"), (q1, b, "dorfman"), (q3, 0.0, "dorfman")]
        opt = [ordered_dp(qs, bb, p)[0] for (qs, bb, p) in sc]
        cand = {f"opt_{SCEN[j][:2]}": ordered_dp(*sc[j])[1] for j in range(3)}
        for rule in ("single", "eco", "semver"):
            cand[rule] = rule_groups(us, rule)
        r = solve_robust(sc, opt)
        cand["robust"] = r["groups"]
        row = {"repo": repo, "eco": eco, "week": wk, "n": n}
        for name, g in cand.items():
            for j, (qs, bb, p) in enumerate(sc):
                row[f"{name}|{SCEN[j][:2]}"] = partition_cost(qs, g, bb, p)
        for j in range(3):
            row[f"OPT|{SCEN[j][:2]}"] = opt[j]
        rows.append(row)
    return rows


def eco_split(ups):
    by = {}
    for u in ups:
        by.setdefault(u.eco, []).append(u)
    return by


def cfg_costs(us, models, repo, t_end):
    """cost of every config under every scenario: list over configs of [c_S1, c_S2, c_S3]."""
    out = []
    for k, rule in CONFIGS:
        out.append([run(us, f"every:{k}", rule, m, m, repo, DELTA, p, t_end)["cost"]
                    for (m, p) in models])
    return out


def pick(costs, mode):
    """mode 'S1' (nominal), 'S2', 'S3' or 'robust' (min max relative regret)."""
    if mode.startswith("S"):
        j = int(mode[1]) - 1
        return min(range(len(costs)), key=lambda c: costs[c][j])
    best = [min(c[j] for c in costs) for j in range(3)]

    def reg(c):
        return max(costs[c][j] / best[j] - 1 if best[j] > 0 else 0.0 for j in range(3))
    return min(range(len(costs)), key=reg)


def replay_part(obs, cut, dec, dec_i, ev, ev_i):
    dmods = scen_models(dec, dec_i)
    emods = scen_models(ev, ev_i)
    rows = []
    glob_train = [[0.0] * 3 for _ in CONFIGS]
    per_repo = []
    for repo in sorted(cut):
        ups = [u for o in obs if o.repo == repo and o.t >= cut[repo] for u in o.updates]
        tr = [u for o in obs if o.repo == repo and o.t < cut[repo] for u in o.updates]
        if len(ups) < 5:
            continue
        tr_by, te_by = eco_split(tr), eco_split(ups)
        # evaluation of every config on the test period, per ecosystem and scenario
        te_cost = {eco: cfg_costs(us, [(m, p) for (m, p) in emods], repo, T_END)
                   for eco, us in te_by.items()}
        # note: cfg_costs uses the same model for decisions and evaluation; fixed rules do
        # not use the model to decide, so this is the evaluation of the config
        base = [sum(run(us, "immediate", "single", m, m, repo, DELTA, p, T_END)["cost"]
                    for us in te_by.values()) for (m, p) in emods]
        choice = {}
        for eco in te_by:
            if eco in tr_by:
                c = cfg_costs(tr_by[eco], dmods, repo, math.floor(cut[repo]))
                for i in range(len(CONFIGS)):
                    for j in range(3):
                        glob_train[i][j] += c[i][j]
                choice[eco] = {m: pick(c, m) for m in ("S1", "S2", "S3", "robust")}
            else:
                default = CONFIGS.index((7, "semver"))
                choice[eco] = {m: default for m in ("S1", "S2", "S3", "robust")}
        per_repo.append((repo, len(ups), te_cost, base, choice))
    g_choice = {m: pick(glob_train, m) for m in ("S1", "robust")}
    for repo, n, te_cost, base, choice in per_repo:
        row = {"repo": repo, "n_updates": n}
        for j, s in enumerate(SCEN):
            row[f"immediate|{s[:2]}"] = base[j]
            for m in ("S1", "S2", "S3", "robust"):
                row[f"tool_{m}|{s[:2]}"] = sum(te_cost[e][choice[e][m]][j] for e in te_cost)
            for m in ("S1", "robust"):
                row[f"global_{m}|{s[:2]}"] = sum(te_cost[e][g_choice[m]][j] for e in te_cost)
            for i, (k, r) in enumerate(CONFIGS):
                row[f"every:{k}_{r}|{s[:2]}"] = sum(te_cost[e][i][j] for e in te_cost)
        rows.append(row)
    return rows, {m: CONFIGS[g_choice[m]] for m in g_choice}


def write(rows, path):
    keys = list(rows[0])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    t0 = time.time()
    obs = load(repos_file=ROOT / "data" / "repos.json")
    withci = [o for o in obs if o.fail is not None]
    tr, _, cut = split_temporal(withci)
    dec, dec_i = fit(tr), fit(tr, noisy_or=False)
    ev, ev_i = fit(withci), fit(withci, noisy_or=False)
    rr = rounds_part(obs, cut, dec, dec_i)
    write(rr, ROOT / "results" / "robust_rounds.csv")
    print(f"{len(rr)} rounds ({time.time() - t0:.0f}s)", flush=True)
    rp, g = replay_part(obs, cut, dec, dec_i, ev, ev_i)
    write(rp, ROOT / "results" / "robust_replay.csv")
    (ROOT / "results" / "robust_global.txt").write_text(
        "\n".join(f"{m}: every:{k} {r}" for m, (k, r) in g.items()) + "\n")
    print(f"{len(rp)} repos; global rules {g} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
