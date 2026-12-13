"""Fit and compare breakage models; write results/estimation.json, results/calibration.csv,
results/model.json (pooled noisy-OR model used by the depgroup tool) and
results/model_independent.json (pooled independent model, for depgroup --robust).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import load  # noqa: E402
from estimate import ECOS, KINDS, RepoRate, fit, save_model, scores, split_temporal  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", default=str(ROOT / "data" / "repos.json"))
    a = ap.parse_args()
    obs = load(repos_file=Path(a.repos))
    withci = [o for o in obs if o.fail is not None]
    tr, te, _ = split_temporal(withci)
    out = {"n_obs_all": len(obs), "n_obs_ci": len(withci), "n_repos": len({o.repo for o in obs}),
           "n_repos_ci": len({o.repo for o in withci}),
           "n_updates": sum(len(o.updates) for o in obs),
           "n_grouped_ci": sum(o.grouped for o in withci),
           "fail_rate_single": float(np.mean([o.fail for o in withci if not o.grouped])),
           "fail_rate_grouped": float(np.mean([o.fail for o in withci if o.grouped])),
           "failed_but_merged": sum(1 for o in withci if o.fail and o.state == "MERGED"),
           "human_commit_share": float(np.mean([o.human_commits > 0 for o in withci])),
           "kinds": dict(Counter(u.kind for o in obs for u in o.updates)),
           "ecos": dict(Counter(u.eco for o in obs for u in o.updates).most_common()),
           "group_size_median": float(np.median([len(o.updates) for o in withci if o.grouped]))}
    by_kind = {}
    for k in ("patch", "minor", "major"):
        xs = [o.fail for o in withci if not o.grouped and o.updates[0].kind == k]
        by_kind[k] = {"n": len(xs), "fail": float(np.mean(xs)) if xs else None}
    out["single_fail_by_kind"] = by_kind
    models = {"repo_rate": RepoRate(tr), "independent": fit(tr, noisy_or=False),
              "noisy_or": fit(tr, noisy_or=True)}
    out["scores"] = {}
    cal_rows = []
    for name, m in models.items():
        out["scores"][name] = {
            "single": scores(m, [o for o in te if not o.grouped]),
            "grouped": scores(m, [o for o in te if o.grouped]),
            "all": scores(m, te)}
        # calibration on held-out grouped PRs: deciles of predicted probability
        g = [o for o in te if o.grouped]
        p = np.array([m.p_fail(o) for o in g])
        y = np.array([1.0 if o.fail else 0.0 for o in g])
        for lo in np.arange(0, 1, 0.1):
            sel = (p >= lo) & (p < lo + 0.1)
            if sel.sum() >= 5:
                cal_rows.append({"model": name, "bin_lo": round(lo, 1), "n": int(sel.sum()),
                                 "pred": float(p[sel].mean()), "obs": float(y[sel].mean())})
    nm = models["noisy_or"]
    out["coef_noisy_or"] = dict(zip(["intercept"] + KINDS + ECOS, map(float, nm.w)))
    out["beta0"] = nm.beta0
    bs = [nm.b(r) for r in nm.u]
    out["b_quantiles"] = [float(x) for x in np.quantile(bs, [0.1, 0.25, 0.5, 0.75, 0.9])]
    # q of a patch / minor / major npm update for a typical repository (v_r = 0)
    from data import Update
    out["q_npm"] = {k: nm.q(Update("x", "npm_and_yarn", "/", "d", "1", "2", k, 0)) for k in ("patch", "minor", "major")}
    out["q_actions"] = {k: nm.q(Update("x", "github_actions", "/", "d", "1", "2", k, 0)) for k in ("patch", "minor", "major")}
    full = fit(withci, noisy_or=True)
    save_model(full, ROOT / "results" / "model.json")
    # pooled independent model, used by `depgroup --robust` as scenario S3
    save_model(fit(withci, noisy_or=False), ROOT / "results" / "model_independent.json")
    (ROOT / "results" / "estimation.json").write_text(json.dumps(out, indent=1))
    with open(ROOT / "results" / "calibration.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cal_rows[0]))
        w.writeheader()
        w.writerows(cal_rows)
    print(json.dumps({k: out[k] for k in ("n_repos", "n_obs_ci", "scores")}, indent=1)[:3000])


if __name__ == "__main__":
    main()
