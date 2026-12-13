"""Print every number quoted in the paper -> results/summary.txt"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIXED_T = ["every:1", "every:7", "every:14", "every:30"]
FIXED_R = ["single", "patch", "semver", "eco"]
DEFAULT_DELTA = round(1 / 30, 6)


def rel_table(g):
    base = g[g.timing == "immediate"].cost.sum()
    t = g.groupby(["timing", "rule"]).cost.sum() / base
    return t, base


def policies(g):
    """Aggregate relative costs of the headline policies on one (proc, delta) slice."""
    base = g[g.timing == "immediate"].groupby("repo").cost.sum()
    tot = base.sum()
    fixed = g[g.timing.isin(FIXED_T) & g.rule.isin(FIXED_R)]
    by_pol = fixed.groupby(["timing", "rule"]).cost.sum()
    best_global = by_pol.idxmin()
    per_repo_best = fixed.groupby("repo").cost.min()

    def s(t, r):
        return g[(g.timing == t) & (g.rule == r)].set_index("repo").cost

    out = {
        "immediate": 1.0,
        "best_fixed_global": by_pol.min() / tot, "best_fixed_global_name": best_global,
        "dependabot_weekly_semver": s("every:7", "semver").sum() / tot,
        "best_fixed_hindsight_per_repo": per_repo_best.sum() / tot,
        "tool": s("tool", "tool").sum() / tot,
        "weekly_opt": s("every:7", "opt").sum() / tot,
        "breakeven_opt": s("breakeven", "opt").sum() / tot,
        "breakeven_eco": s("breakeven", "eco").sum() / tot,
        "offline_opt": s("offline", "opt").sum() / tot,
        "offline_eco": s("offline", "eco").sum() / tot,
    }
    return out, base, per_repo_best, s


def main():
    L = []
    p = L.append
    est = json.loads((RES / "estimation.json").read_text())
    p("== data")
    for k in ("n_repos", "n_repos_ci", "n_obs_all", "n_obs_ci", "n_updates", "n_grouped_ci",
              "fail_rate_single", "fail_rate_grouped", "failed_but_merged", "human_commit_share",
              "group_size_median"):
        p(f"{k}: {est[k]}")
    import sys as _s
    _s.path.insert(0, str(ROOT / "src"))
    from data import load as _load
    _obs = _load(repos_file=ROOT / "data" / "repos.json")
    from collections import Counter as _C
    _cnt = _C(o.repo for o in _obs)
    p(f"sampled repos: {len(__import__('json').loads((ROOT / 'data' / 'repos.json').read_text()))} (>=20 Dependabot PRs ever at sampling); "
      f"with PRs since 2025-01-01: {len(_cnt)}; of these with <20 PRs in the window: {sum(v < 20 for v in _cnt.values())} (min {min(_cnt.values())})")
    _ci = [o for o in _obs if o.fail is not None]
    _grp = {o.repo for o in _ci if o.grouped}
    p(f"failing PRs with CI: {sum(bool(o.fail) for o in _ci)}; repos with CI: {len({o.repo for o in _ci})}, "
      f"with grouped PRs: {len(_grp)}, without: {len({o.repo for o in _ci}) - len(_grp)}")
    import json as _json
    _rec = {"fail_first": 0, "pass_later_no_human": 0, "pass_after_human": 0}
    _keep = {(o.repo, o.number) for o in _ci}  # the PRs used in the analysis (141 repos, CI)
    for _f in sorted((ROOT / "data" / "raw").glob("*.json")):
        _d = _json.loads(_f.read_text(encoding="utf-8"))
        for _p in (_d["prs"] if isinstance(_d, dict) else _d):
            if _p.get("ci_first") not in ("FAILURE", "ERROR"):
                continue
            if (_d["repo"]["full_name"], _p.get("number")) not in _keep:
                continue
            _rec["fail_first"] += 1
            if _p.get("ci_last") == "SUCCESS":
                _rec["pass_later_no_human" if not _p.get("human_commits") else "pass_after_human"] += 1
    p(f"PRs failing on first commit: {_rec['fail_first']}; later passing with no human commit: "
      f"{_rec['pass_later_no_human']} ({100 * _rec['pass_later_no_human'] / _rec['fail_first']:.1f}%), "
      f"after a human commit: {_rec['pass_after_human']} ({100 * _rec['pass_after_human'] / _rec['fail_first']:.1f}%)")
    p(f"single fail by kind: {est['single_fail_by_kind']}")
    p(f"kinds: {est['kinds']}")
    p(f"ecosystems: {est['ecos']}")
    p("== estimation (held-out newest 30%)")
    for m, sc in est["scores"].items():
        for part in ("single", "grouped"):
            x = sc[part]
            p(f"{m:12s} {part:8s} n={x['n']} logloss={x['logloss']:.3f} brier={x['brier']:.3f} "
              f"pred={x['mean_pred']:.3f} obs={x['mean_obs']:.3f}")
    p(f"b quantiles (10,25,50,75,90): {np.round(est['b_quantiles'], 3).tolist()}")
    p(f"q npm patch/minor/major: {[round(v, 3) for v in est['q_npm'].values()]}")
    p(f"q actions patch/minor/major: {[round(v, 3) for v in est['q_actions'].values()]}")
    p(f"coefficients: { {k: round(v, 2) for k, v in est['coef_noisy_or'].items()} }")

    d = pd.read_csv(RES / "replay.csv")
    d["delta"] = d.delta.round(6)
    p("== replay: cost relative to one PR per update at arrival (aggregate over repos)")
    p("(replay keeps repositories with at least 5 held-out updates)")
    p(f"repos replayed: {d.repo.nunique()}, held-out updates: {d.drop_duplicates('repo').n_updates.sum()}")
    main_g = d[(d.proc == "dorfman_rerun") & (d.delta == DEFAULT_DELTA)]
    t, _ = rel_table(main_g)
    p(t.unstack().round(3).to_string())
    pol, base, prb, s = policies(main_g)
    for k, v in pol.items():
        p(f"{k}: {v if isinstance(v, tuple) else round(v, 3)}")
    bf = pol["best_fixed_global"]
    for k in ("tool", "breakeven_opt", "offline_opt", "best_fixed_hindsight_per_repo"):
        p(f"saving of {k} vs best global fixed rule: {100 * (1 - pol[k] / bf):.1f}%")
    p(f"saving of breakeven_opt vs dependabot weekly+semver: "
      f"{100 * (1 - pol['breakeven_opt'] / pol['dependabot_weekly_semver']):.1f}%")
    p(f"saving of opt vs eco grouping (breakeven): {100 * (1 - pol['breakeven_opt'] / pol['breakeven_eco']):.1f}%; "
      f"(offline): {100 * (1 - pol['offline_opt'] / pol['offline_eco']):.1f}%")
    p(f"online gap: breakeven_opt / offline_opt = {pol['breakeven_opt'] / pol['offline_opt']:.3f}")
    # components
    for (tm, r) in [("immediate", "single"), ("every:7", "semver"), ("breakeven", "opt"), ("offline", "opt"), ("tool", "tool")]:
        x = main_g[(main_g.timing == tm) & (main_g.rule == r)]
        n_up = main_g[main_g.timing == "immediate"].n_updates.sum()
        p(f"  {tm:9s} {r:6s}: tests/update {x.tests.sum() / n_up:.3f}, PRs/update {x.prs.sum() / n_up:.3f}, "
          f"mean delay days/update {x.delay.sum() / n_up:.2f}, coalesced {x.coalesced.sum()}")
    n_up = main_g[main_g.timing == "immediate"].n_updates.sum()
    bt, br = pol["best_fixed_global_name"]
    x = main_g[(main_g.timing == bt) & (main_g.rule == br)]
    p(f"  best fixed global ({bt} {br}): tests/update {x.tests.sum() / n_up:.3f}, PRs/update {x.prs.sum() / n_up:.3f}, "
      f"mean delay days/update {x.delay.sum() / n_up:.2f}")
    fx = main_g[main_g.timing.isin(FIXED_T) & main_g.rule.isin(FIXED_R)]
    x = fx.loc[fx.groupby("repo").cost.idxmin()]
    p(f"  best fixed per repo (hindsight): tests/update {x.tests.sum() / n_up:.3f}, PRs/update {x.prs.sum() / n_up:.3f}, "
      f"mean delay days/update {x.delay.sum() / n_up:.2f}")
    # per repo
    be = s("breakeven", "opt") / base
    off = s("offline", "opt") / base
    p(f"per repo breakeven_opt relative cost: median {be.median():.3f}, q25 {be.quantile(.25):.3f}, "
      f"q75 {be.quantile(.75):.3f}; repos worse than immediate: {(be > 1 + 1e-9).sum()} of {len(be)}")
    vs_best = s("breakeven", "opt") / prb
    p(f"per repo breakeven_opt / best fixed in hindsight: median {vs_best.median():.3f}; "
      f"repos where breakeven_opt is cheaper: {(vs_best < 1 - 1e-9).sum()} of {len(vs_best)}")

    p("== sensitivity to delay cost (dorfman_rerun)")
    for delta, g in d[d.proc == "dorfman_rerun"].groupby("delta"):
        pol_d, *_ = policies(g)
        p(f"delta={delta:.4f}: " + ", ".join(
            f"{k}={pol_d[k]:.3f}" for k in ("best_fixed_global", "best_fixed_hindsight_per_repo", "tool",
                                            "weekly_opt", "breakeven_opt", "offline_opt"))
          + f"  best global = {pol_d['best_fixed_global_name']}")
    p("== failure-handling procedure (delta = 1/30)")
    for proc, g in d[d.delta == DEFAULT_DELTA].groupby("proc"):
        pol_d, *_ = policies(g)
        p(f"{proc:14s}: " + ", ".join(
            f"{k}={pol_d[k]:.3f}" for k in ("best_fixed_global", "tool", "breakeven_opt", "offline_opt"))
          + f"  best global = {pol_d['best_fixed_global_name']}")
    if (RES / "replay_ev_indep.csv").exists():
        e = pd.read_csv(RES / "replay_ev_indep.csv")
        e["delta"] = e.delta.round(6)
        pol_e, *_ = policies(e[(e.proc == "dorfman_rerun") & (e.delta == DEFAULT_DELTA)])
        p("== robustness: costs evaluated with the independence model")
        p(", ".join(f"{k}={pol_e[k]:.3f}" for k in ("best_fixed_global", "tool", "breakeven_opt", "offline_opt"))
          + f"  best global = {pol_e['best_fixed_global_name']}")
        p(f"saving breakeven_opt vs best global: {100 * (1 - pol_e['breakeven_opt'] / pol_e['best_fixed_global']):.1f}%")

    st = pd.read_csv(RES / "static_rounds.csv")
    p("== static weekly rounds (q from decision model, b = 0)")
    p(f"rounds (n>=2): {len(st)}, size median {st.n.median():.0f}, max {st.n.max()}, "
      f"rounds solved by full MILP (n<=14): {st.dorfman_milp.notna().sum()} ({100*st.dorfman_milp.notna().mean():.1f}%), rounds with n>14: {(st.n>14).sum()} from {st[st.n>14].repo.nunique()} repos")
    p(f"rounds with n>14 by ecosystem: {st[st.n > 14].eco.value_counts().to_dict()}")
    s12 = st[st.dorfman_milp.notna()]
    for proc in ("dorfman", "bisect"):
        base = s12[f"{proc}_single"].sum()
        p(f"{proc}: " + ", ".join(f"{c}={s12[f'{proc}_{c}'].sum() / base:.3f}"
                                  for c in ("patch", "semver", "eco", "dp", "milp", "milp_major1", "semver_opt")))
        diff = (s12[f"{proc}_dp"] - s12[f"{proc}_milp"]) / s12[f"{proc}_milp"]
        p(f"  DP above MILP in {(diff > 1e-9).sum()} rounds, max {100 * diff.max():.2f}%, "
          f"MILP time median {s12[f'{proc}_milp_s'].median():.3f}s max {s12[f'{proc}_milp_s'].max():.2f}s, "
          f"DP time max {st[f'{proc}_dp_s'].max() * 1000:.2f}ms")
        p(f"  opt saving vs eco: {100 * (1 - s12[f'{proc}_milp'].sum() / s12[f'{proc}_eco'].sum()):.1f}%, "
          f"vs semver: {100 * (1 - s12[f'{proc}_milp'].sum() / s12[f'{proc}_semver'].sum()):.1f}%, "
          f"price of 'max one major per PR': {100 * (s12[f'{proc}_milp_major1'].sum() / s12[f'{proc}_milp'].sum() - 1):.1f}%")
    sc = pd.read_csv(RES / "static_scaling.csv")
    p("== MILP scaling (bisect, synthetic q ~ Beta(0.6, 4))")
    for n, g in sc.groupby("n"):
        p(f"n={n:3d} cols={int(g.cols.mean()):6d} milp_s={g.milp_s.mean():7.3f} exact={g.exact.all()} "
          f"dp/milp={(g.dp / g.milp).mean():.4f} milp/lp={(g.milp / g.lp).mean():.4f} dp_ms={1000 * g.dp_s.mean():.2f}")
    rx = sc[~sc.exact.astype(bool)]
    p(f"max over instances: dp/milp={(sc.dp / sc.milp).max():.4f}; restricted milp/lp={(rx.milp / rx.lp).max():.4f}")
    vf = RES / "validate" / "summary.json"
    if vf.exists():
        import json as _j
        v = _j.loads(vf.read_text())
        p("== real test runs (local npm installs + test commands, cached in results/validate)")
        p(f"rounds usable: {v['rounds']}, rounds with broken base: {v['base_broken']}, runs: {v['runs']}, "
          f"test minutes: {v['minutes']:.0f}, updates: {v['updates']}")
        p(f"single-update fail rate {v['single_fail_rate']:.3f} vs mean q {v['mean_q']:.3f}")
        it = v["interaction"]
        p(f"groups: {it['groups']}, group fails iff some member fails: {it['consistent']}, "
          f"group fails with no failing member: {it['group_fail_no_member']}, "
          f"group passes with a failing member: {it['member_fail_group_pass']}")
        rt, pt = v["realized_tests"], v["predicted_tests"]
        base = rt.get("single") or 1
        p("Dorfman tests, realized (predicted), relative to one PR per update: " + ", ".join(
            f"{k}={rt[k] / base:.3f} ({pt[k] / base:.3f})" for k in rt))
    rf = RES / "robust_rounds.csv"
    if rf.exists():
        r = pd.read_csv(rf)
        S = ["S1", "S2", "S3"]
        p("== robustness: minimax regret over S1 noisy-OR+rerun, S2 noisy-OR no rerun, S3 independent")
        p(f"rounds with 2<=n<=12: {len(r)}; aggregate regret % vs each scenario's optimum (S1/S2/S3), "
          f"mean over rounds of the worst-case regret %")
        for name in ["single", "eco", "semver", "opt_S1", "opt_S2", "opt_S3", "robust"]:
            regs = [100 * (r[f"{name}|{x}"].sum() / r[f"OPT|{x}"].sum() - 1) for x in S]
            mr = 100 * pd.concat([r[f"{name}|{x}"] / r[f"OPT|{x}"] - 1 for x in S], axis=1).max(axis=1)
            p(f"  {name:8s} {regs[0]:6.2f} {regs[1]:6.2f} {regs[2]:6.2f} | worst {max(regs):6.2f} | "
              f"per-round worst mean {mr.mean():5.2f}")
        q = pd.read_csv(RES / "robust_replay.csv")
        cfg = sorted({c.split("|")[0] for c in q.columns if c.startswith("every:")})
        p(f"replay ({len(q)} repos, delta=1/30): cost relative to one PR per update under each scenario")
        p("  global rules chosen on train: " + (RES / "robust_global.txt").read_text().strip().replace("\n", "; "))
        for x in S:
            base = q[f"immediate|{x}"].sum()
            best = min(q[f"{c}|{x}"].sum() for c in cfg)
            hind = pd.concat([q[f"{c}|{x}"] for c in cfg], axis=1).min(axis=1).sum()
            vals = {m: q[f"{m}|{x}"].sum() / base for m in
                    ("tool_S1", "tool_S2", "tool_S3", "tool_robust", "global_S1", "global_robust")}
            match = vals[f"tool_{x}"]
            p(f"  {x}: best global (hindsight) {best / base:.3f}, per-repo hindsight {hind / base:.3f}, "
              + ", ".join(f"{m} {v:.3f}" for m, v in vals.items())
              + f" | robust vs matched tool {100 * (vals['tool_robust'] / match - 1):+.1f}%, "
              f"nominal vs matched {100 * (vals['tool_S1'] / match - 1):+.1f}%, "
              f"robust vs best global {100 * (vals['tool_robust'] / (best / base) - 1):+.1f}%, "
              f"nominal vs best global {100 * (vals['tool_S1'] / (best / base) - 1):+.1f}%")
    (RES / "summary.txt").write_text("\n".join(str(x) for x in L), encoding="utf-8")
    print("\n".join(str(x) for x in L))


if __name__ == "__main__":
    main()
