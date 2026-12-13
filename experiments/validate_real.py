"""Validation with real test runs: apply held-out dependency updates alone and in groups and
run the repository's tests locally.

For each repository, held-out npm updates of single-update Dependabot PRs are batched by week
(as in experiments/static.py). For each round we check out the default branch as of the end of
the week (the base), install its dependencies as of that date, and run the tests:
  * on the base alone (a local common-cause check),
  * with each update alone,
  * with every group that some policy would open: one PR for the ecosystem, minor+patch
    grouped, and the optimal Dorfman groups from the decision model.
An update is applied with `npm install dep@version`; an install error counts as a failure,
as it would in CI. Results are cached per run in results/validate/<repo>.json, so the script
can be resumed. Work trees live outside the repository (env DEPVAL_WORK, default D:/depval).

Usage: python experiments/validate_real.py [--rounds 6] [--repo NAME ...] [--report]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import load  # noqa: E402
from estimate import fit, split_temporal  # noqa: E402
from model import ordered_dp  # noqa: E402

WORK = Path(os.environ.get("DEPVAL_WORK", "D:/depval"))
OUT = ROOT / "results" / "validate"
NPM = "npm"  # resolved by the shell (npm.cmd on Windows)
NPX = "npx"

# test command per repository: the repository's own `npm test`, minus steps that need a
# real browser or network services (stated in the paper)
REPOS = {
    "cure53/DOMPurify": "npm run lint && npm run build && npm run test:jsdom",
    "mercurius-js/mercurius": "npm run lint && npm run unit && npm run typescript",
    "thevahidal/soul": "npm test",
    # PHP application: npm updates are checked by its front-end build
    "LycheeOrg/Lychee": "npm run build",
    "Aster-Privacy/Aster-Mail": "npm run build && npm test",
}
TIMEOUT = 1500


def sh(cmd, cwd, timeout=TIMEOUT, env=None):
    e = dict(os.environ)
    e.update({"npm_config_cache": str(WORK / "npm-cache"), "CI": "true",
              "npm_config_audit": "false", "npm_config_fund": "false",
              "npm_config_update_notifier": "false"})
    if env:
        e.update(env)
    t = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout, env=e)
        return p.returncode, (p.stdout + p.stderr)[-3000:], time.time() - t
    except subprocess.TimeoutExpired:
        return 124, "timeout", time.time() - t


def rounds_for(repo, obs, cut, rng, max_rounds):
    by = {}
    for o in obs:
        if o.repo != repo or o.t < cut[repo] or o.grouped or len(o.updates) != 1:
            continue
        u = o.updates[0]
        if u.eco != "npm_and_yarn" or u.dir not in ("/", ""):
            continue
        wk = math.floor(u.t / 7)
        by.setdefault(wk, {})[u.dep] = u  # newest version of a dependency wins
    rs = [(wk, list(d.values())) for wk, d in sorted(by.items()) if 2 <= len(d) <= 8]
    if len(rs) > max_rounds:
        rs = sorted(rng.sample(rs, max_rounds))
    return rs


def groups_for(us, dec):
    n = len(us)
    gs = {"single": [[i] for i in range(n)], "eco": [list(range(n))]}
    mm = [i for i, u in enumerate(us) if u.kind != "major"]
    gs["semver"] = ([mm] if mm else []) + [[i] for i, u in enumerate(us) if u.kind == "major"]
    qs = [dec.q(u) for u in us]
    _, opt = ordered_dp(qs, 0.0, "dorfman")
    gs["opt"] = [sorted(g) for g in opt]
    return gs, qs


_STATE = {}  # tree -> base sha whose dependencies are installed in node_modules


def _prepare_base(tree, base, before):
    """Check out `base` and install its dependencies once; keep copies of the manifests."""
    rc, out, _ = sh(f"git checkout -q -f {base} && git clean -q -fdx", tree, timeout=900)
    if rc:
        return out
    lock = (tree / "package-lock.json").exists()
    inst = f"{NPM} ci" if lock else f"{NPM} install --before={before}"
    rc, out, _ = sh(inst, tree)
    if rc:
        return out
    snap = WORK / "state" / tree.name
    snap.mkdir(parents=True, exist_ok=True)
    for f in ("package.json", "package-lock.json"):
        if (tree / f).exists():
            shutil.copy2(tree / f, snap / f)
    _STATE[str(tree)] = base
    return None


def _reset_to_base(tree):
    """Restore tracked files and the base manifests, keep node_modules, re-sync it."""
    snap = WORK / "state" / tree.name
    rc, out, _ = sh("git checkout -q -f -- . && git clean -q -fdx -e node_modules", tree, timeout=900)
    for f in ("package.json", "package-lock.json"):
        if (snap / f).exists():
            shutil.copy2(snap / f, tree / f)
    rc2, out2, _ = sh(f"{NPM} install --prefer-offline", tree)
    return None if rc == 0 and rc2 == 0 else (out + out2)


def run_set(repo, tree, base, before, us, members, test_cmd):
    """Base dependencies are installed once per round (npm ci); each update set is applied
    on top with `npm install dep@version` and undone afterwards (manifests restored and
    node_modules re-synced), which is equivalent to a clean install but much faster."""
    if _STATE.get(str(tree)) != base:
        err = _prepare_base(tree, base, before)
        if err:
            _STATE.pop(str(tree), None)
            return {"status": "base_install_error", "log": err[-3000:]}
    else:
        err = _reset_to_base(tree)
        if err:
            _STATE.pop(str(tree), None)
            return {"status": "reset_error", "log": err[-3000:]}
    t2 = 0.0
    if members:
        spec = " ".join(f"{us[i].dep}@{us[i].to}" for i in members)
        rc, out, t2 = sh(f"{NPM} install {spec}", tree)
        if rc:
            return {"status": "fail", "stage": "install", "log": out, "secs": t2}
    rc, out, t_test = sh(test_cmd, tree)
    return {"status": "pass" if rc == 0 else "fail", "stage": "test", "rc": rc,
            "log": out if rc else "", "secs": t_test}


def validate_repo(repo, obs, cut, dec, max_rounds, seed):
    rng = random.Random(seed)
    tree = WORK / "repos" / repo.replace("/", "__")
    OUT.mkdir(parents=True, exist_ok=True)
    out_f = OUT / (repo.replace("/", "__") + ".json")
    res = json.loads(out_f.read_text()) if out_f.exists() else {"repo": repo, "rounds": {}}
    sh("git fetch -q origin", tree, timeout=600)
    head = sh("git rev-parse --abbrev-ref origin/HEAD", tree)[1].strip().splitlines()[-1]
    for wk, us in rounds_for(repo, obs, cut, rng, max_rounds):
        key = str(wk)
        rd = res["rounds"].setdefault(key, {"runs": {}})
        end = datetime.fromtimestamp((wk + 1) * 7 * 86400, tz=timezone.utc)
        before = end.strftime("%Y-%m-%dT%H:%M:%SZ")
        base = sh(f"git rev-list -1 --before={before} {head}", tree)[1].strip().splitlines()[-1]
        gs, qs = groups_for(us, dec)
        rd.update({"base": base, "before": before, "q": qs,
                   "updates": [[u.dep, u.frm, u.to, u.kind] for u in us], "groups": gs})
        sets = {(): None}
        for g in gs.values():
            for x in g:
                sets[tuple(x)] = None
        for s in sorted(sets, key=len):
            k = ",".join(map(str, s)) or "base"
            if k in rd["runs"]:
                continue
            r = run_set(repo, tree, base, before, us, list(s), REPOS[repo])
            rd["runs"][k] = r
            print(f"  {repo} wk{wk} [{k}] {r['status']}", flush=True)
            out_f.write_text(json.dumps(res, indent=1))
            if k == "base" and r["status"] != "pass":
                break  # broken base: a local common cause; nothing to learn from this round
        out_f.write_text(json.dumps(res, indent=1))


def report():
    """Summarise results/validate/*.json -> results/validate/summary.json + printed table."""
    rows, agg = [], {"rounds": 0, "base_broken": 0, "runs": 0, "minutes": 0.0}
    pol_tests = {p: 0.0 for p in ("single", "eco", "semver", "opt")}
    pred_tests = {p: 0.0 for p in ("single", "eco", "semver", "opt")}
    inter = {"groups": 0, "consistent": 0, "group_fail_no_member": 0, "member_fail_group_pass": 0}
    cal = []
    for f in sorted(OUT.glob("*.json")):
        if f.name == "summary.json":
            continue
        d = json.loads(f.read_text())
        for wk, rd in d["rounds"].items():
            runs = rd["runs"]
            agg["runs"] += len(runs)
            agg["minutes"] += sum(r.get("secs", 0) for r in runs.values()) / 60
            if runs.get("base", {}).get("status") != "pass":
                if "base" in runs:
                    agg["base_broken"] += 1
                continue
            n = len(rd["updates"])
            need = {",".join(map(str, x)) for g in rd["groups"].values() for x in g}
            if not all(k in runs for k in need):
                continue
            agg["rounds"] += 1
            fail = {k: runs[k]["status"] == "fail" for k in need}
            single_fail = [fail[str(i)] for i in range(n)]
            qs = rd["q"]
            for i in range(n):
                cal.append((qs[i], single_fail[i]))
            for k in need:
                idx = [int(x) for x in k.split(",")]
                if len(idx) < 2:
                    continue
                anym = any(single_fail[i] for i in idx)
                inter["groups"] += 1
                inter["consistent"] += fail[k] == anym
                inter["group_fail_no_member"] += fail[k] and not anym
                inter["member_fail_group_pass"] += (not fail[k]) and anym
            for p, g in rd["groups"].items():
                t = pt = 0.0
                for x in g:
                    k = ",".join(map(str, x))
                    if len(x) == 1:
                        t += 1
                        pt += 1
                    else:
                        t += 1 + (len(x) if fail[k] else 0)
                        pq = 1 - math.prod(1 - qs[i] for i in x)
                        pt += 1 + len(x) * pq
                pol_tests[p] += t
                pred_tests[p] += pt
            rows.append({"repo": d["repo"], "week": wk, "n": n, "fails": sum(single_fail),
                         **{f"real_{p}": None for p in ()}})
    q = [c[0] for c in cal]
    y = [c[1] for c in cal]
    summ = {**agg, "updates": len(cal), "single_fail_rate": sum(y) / max(1, len(y)),
            "mean_q": sum(q) / max(1, len(q)), "interaction": inter,
            "realized_tests": pol_tests, "predicted_tests": pred_tests,
            "rounds_detail": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "rounds_detail"}, indent=1))
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--repo", nargs="*")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report()
        return
    obs = load(repos_file=ROOT / "data" / "repos.json")
    withci = [o for o in obs if o.fail is not None]
    tr, _, cut = split_temporal(withci)
    dec = fit(tr)
    for repo in a.repo or REPOS:
        validate_repo(repo, obs, cut, dec, a.rounds, a.seed)
    report()


if __name__ == "__main__":
    main()
