"""depgroup: recommend how a repository should batch its Dependabot updates.

  python src/depgroup.py OWNER/REPO [--delta 0.0333] [--since 2025-01-01] [--offline FILE] [--robust]

1. Reads the repository's Dependabot PRs and their CI results with the gh CLI (or a raw file
   produced by fetch.py with --offline).
2. Adapts the pooled breakage model (results/model.json) to the repository: two parameters,
   its common-cause rate b and its update-breakage shift.
3. For each package ecosystem, replays the repository's own update history under every
   configuration that dependabot.yml can express (schedule.interval x grouping) and picks the
   cheapest: expected CI runs + delta * update-days of delay. With --robust it instead picks
   the setting with the smallest maximum relative regret over three failure scenarios:
   S1 noisy-OR with reruns, S2 noisy-OR without reruns, S3 independent model.
4. Groups the currently open Dependabot PRs optimally (Hwang ordered-partition DP).
Prints a dependabot.yml snippet and the plan for the open PRs.
"""
from __future__ import annotations

import argparse
import json
import sys
import math
import tempfile
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import load  # noqa: E402
from estimate import fit_repo_effects, load_model  # noqa: E402
from model import ordered_dp  # noqa: E402
from replay import run  # noqa: E402

INTERVALS = {"daily": 1, "weekly": 7, "monthly": 30}
GROUPINGS = {
    "none": "single",
    "patch": "patch",
    "minor-and-patch": "semver",
    "all": "eco",
}
PROC = "dorfman_rerun"


def pick_robust(costs):
    """index of the config with the smallest max relative regret; costs[c][s] per scenario s."""
    best = [min(c[s] for c in costs) for s in range(len(costs[0]))]

    def reg(c):
        return max(costs[c][s] / best[s] - 1 if best[s] > 0 else 0.0 for s in range(len(best)))
    return min(range(len(costs)), key=reg)


def fetch(repo: str, since: str) -> Path:
    import fetch as F
    tmp = Path(tempfile.mkdtemp())
    (tmp / "repos.json").write_text(json.dumps([{"full_name": repo}]))
    F.DATA, F.RAW = tmp, tmp / "raw"
    F.cmd_prs(since, 500)
    return tmp


ECO_YAML = {"npm_and_yarn": "npm", "go_modules": "gomod", "github_actions": "github-actions",
            "submodules": "gitsubmodule", "dotnet_sdk": "dotnet-sdk",
            "docker_compose": "docker-compose"}


def yaml_block(eco: str, interval: str, grouping: str) -> str:
    eco_yaml = ECO_YAML.get(eco, eco)
    lines = [f'  - package-ecosystem: "{eco_yaml}"',
             '    directory: "/"  # adjust if the manifests live elsewhere',
             "    schedule:", f'      interval: "{interval}"']
    if grouping == "all":
        # patterns catch every update, including SHA-pinned ones that have no semver level
        lines += ["    groups:", f"      {eco_yaml}-all:", "        patterns:", '          - "*"']
    elif grouping != "none":
        types = {"patch": ["patch"], "minor-and-patch": ["minor", "patch"]}[grouping]
        lines += ["    groups:", f"      {eco_yaml}-{grouping}:", "        update-types:"]
        lines += [f'          - "{t}"' for t in types]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--delta", type=float, default=1 / 30,
                    help="delay cost: PR-equivalents per update per day (default 1/30)")
    ap.add_argument("--since", default="2025-01-01")
    ap.add_argument("--offline", help="raw JSON written by fetch.py instead of calling gh")
    ap.add_argument("--model", default=str(ROOT / "results" / "model.json"))
    ap.add_argument("--robust", action="store_true",
                    help="choose settings by minimax relative regret over three failure models")
    ap.add_argument("--model-independent", default=str(ROOT / "results" / "model_independent.json"))
    a = ap.parse_args()

    if a.offline:
        raw_dir = Path(a.offline).parent
        obs = [o for o in load(raw_dir) if o.repo == a.repo]
        open_numbers = None
        raw = json.loads(Path(a.offline).read_text())
    else:
        tmp = fetch(a.repo, a.since)
        obs = load(tmp / "raw")
        raw = json.loads(next((tmp / "raw").glob("*.json")).read_text())
    open_numbers = {p["number"] for p in raw["prs"] if p["state"] == "OPEN"}
    if not obs:
        print("No Dependabot PRs found.")
        return
    model = fit_repo_effects(load_model(a.model), obs)
    b = model.b(a.repo)
    # scenarios (model, procedure); only S1 unless --robust
    scen = [(model, PROC)]
    if a.robust:
        indep = fit_repo_effects(load_model(a.model_independent), obs)
        scen += [(model, "dorfman"), (indep, "dorfman")]
    n_ci = sum(o.fail is not None for o in obs)
    print(f"# {a.repo}: {len(obs)} Dependabot PRs ({n_ci} with CI results)")
    print(f"# estimated common-cause failure rate b = {b:.2f}; delay cost = {a.delta:.4f}/update/day\n")

    by_eco = defaultdict(list)
    for o in obs:
        for u in o.updates:
            by_eco[u.eco].append(u)
    blocks, report = [], []
    # common horizon: the day after the data was read; every candidate ships what is pending then
    t_end = max(math.floor(time.time() / 86400.0) + 1,
                max((math.floor(u.t) + 1 for us in by_eco.values() for u in us), default=0))
    for eco, ups in sorted(by_eco.items(), key=lambda kv: -len(kv[1])):
        if eco == "other":
            continue
        base = run(ups, "immediate", "single", model, model, a.repo, a.delta, PROC)["cost"]
        cands, costs = [], []
        for iv, k in INTERVALS.items():
            for gname, rule in GROUPINGS.items():
                cands.append((iv, gname))
                costs.append([run(ups, f"every:{k}", rule, m, m, a.repo, a.delta, p, t_end)["cost"]
                              for (m, p) in scen])
        j = pick_robust(costs) if a.robust else min(range(len(costs)), key=lambda c: costs[c][0])
        c, (iv, gname) = costs[j][0], cands[j]
        report.append(f"#   {eco:16s} {len(ups):4d} updates: {iv:7s} + group {gname:15s} "
                      f"expected cost {c / base:5.1%} of one-PR-per-update")
        blocks.append(yaml_block(eco, iv, gname))
    print("# Best expressible configuration per ecosystem (replay of this repository's history):")
    print("\n".join(report))
    print("\nversion: 2\nupdates:")
    print("\n".join(blocks))

    open_obs = [o for o in obs if o.number in open_numbers]
    if open_obs:
        print("\n# Open Dependabot PRs: optimal combination (expected CI runs, Dorfman procedure)")
        items = [(o, u) for o in open_obs for u in o.updates]
        by = defaultdict(list)
        for o, u in items:
            by[u.eco].append((o, u))
        for eco, lst in by.items():
            qs = [model.q(u) for _, u in lst]
            cost, groups = ordered_dp(qs, 0.0, "dorfman")
            for g in groups:
                nums = sorted({lst[i][0].number for i in g})
                deps = ", ".join(f"{lst[i][1].dep} ({lst[i][1].kind}, q={qs[i]:.2f})" for i in g)
                print(f"#   combine PRs {nums}: {deps}")


if __name__ == "__main__":
    main()
