"""Figures of the paper from results/*.csv (no recomputation). Plain matplotlib."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figs"
sys.path.insert(0, str(ROOT / "experiments"))
from summarize import DEFAULT_DELTA, policies  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
W = 3.45  # IEEE column width (in)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def fig_policies(d):
    g = d[(d.proc == "dorfman_rerun") & (d.delta == DEFAULT_DELTA)]
    base = g[g.timing == "immediate"].cost.sum()
    rows = [("One PR per update (default)", "immediate", "single"),
            ("Weekly, minor+patch grouped", "every:7", "semver"),
            ("Weekly, one PR per ecosystem", "every:7", "eco"),
            ("Best fixed rule, hindsight (daily, per eco.)", "every:1", "eco"),
            ("depgroup config (chosen on train)", "tool", "tool"),
            ("Weekly, optimal groups", "every:7", "opt"),
            ("Break-even timing, optimal groups", "breakeven", "opt"),
            ("Best flush-all schedule (foresight)", "offline", "opt")]
    labels, tests, delay = [], [], []
    for lab, t, r in rows:
        x = g[(g.timing == t) & (g.rule == r)]
        labels.append(lab)
        tests.append(x.tests.sum() / base)
        delay.append((x.cost.sum() - x.tests.sum()) / base)
    fig, ax = plt.subplots(figsize=(W, 2.5))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, tests, color="0.35", label="CI runs")
    ax.barh(y, delay, left=tests, color="0.75", label="delay cost")
    for yi, a, b_ in zip(y, tests, delay):
        ax.text(a + b_ + 0.01, yi, f"{a + b_:.2f}", va="center", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("expected cost relative to one PR per update")
    ax.set_xlim(0, max(np.add(tests, delay)) * 1.15)
    ax.legend(loc="lower right", frameon=False)
    save(fig, "fig_policies")


def fig_delta(d):
    keys = [("best_fixed_global", "best fixed rule (all repos)", "s-"),
            ("best_fixed_hindsight_per_repo", "best fixed rule per repo, hindsight", "^-"),
            ("tool", "depgroup config", "d--"),
            ("breakeven_opt", "break-even + optimal groups", "o-"),
            ("offline_opt", "best flush-all schedule (foresight)", "v:")]
    g = d[d.proc == "dorfman_rerun"]
    deltas = sorted(g.delta.unique())
    vals = {k: [] for k, *_ in keys}
    for de in deltas:
        pol, *_ = policies(g[g.delta == de])
        for k, *_ in keys:
            vals[k].append(pol[k])
    fig, ax = plt.subplots(figsize=(W, 2.1))
    x = [1 / de for de in deltas]
    for k, lab, st in keys:
        ax.plot(x, vals[k], st, color="black", markersize=3.5, linewidth=0.9, label=lab,
                markerfacecolor="white")
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.0f}" for v in x])
    ax.set_xlabel(r"days of delay that cost as much as one PR ($1/\delta$)")
    ax.set_ylabel("relative cost")
    ax.grid(True, color="0.9", linewidth=0.5)
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    save(fig, "fig_delta")


def fig_calibration():
    c = pd.read_csv(RES / "calibration.csv")
    fig, ax = plt.subplots(figsize=(W * 0.62, W * 0.62))
    ax.plot([0, 1], [0, 1], color="0.6", linewidth=0.7)
    for m, st, lab in [("independent", "s--", "independent"), ("noisy_or", "o-", "noisy-OR")]:
        x = c[c.model == m]
        ax.plot(x.pred, x.obs, st, color="black", markersize=3.5, linewidth=0.9, label=lab,
                markerfacecolor="white")
    ax.set_xlabel("predicted P(group PR fails)")
    ax.set_ylabel("observed failure rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fig_calibration")


def fig_scaling():
    s = pd.read_csv(RES / "static_scaling.csv")
    g = s.groupby("n").agg(milp=("milp_s", "mean"), dp=("dp_s", "mean"), exact=("exact", "all"))
    fig, ax = plt.subplots(figsize=(W * 0.62, W * 0.62))
    ex = g[g.exact]
    ne = g[~g.exact]
    ax.plot(ex.index, ex.milp, "o-", color="black", markersize=3.5, linewidth=0.9,
            label="MILP, all subsets (exact)", markerfacecolor="white")
    ax.plot(ne.index, ne.milp, "o--", color="0.5", markersize=3.5, linewidth=0.9,
            label="MILP, restricted columns")
    ax.plot(g.index, g.dp, "s:", color="black", markersize=3, linewidth=0.9, label="ordered DP")
    ax.set_yscale("log")
    ax.set_xlabel("updates in the round")
    ax.set_ylabel("solve time (s)")
    ax.grid(True, color="0.9", linewidth=0.5)
    ax.legend(frameon=False, fontsize=6)
    save(fig, "fig_scaling")


def graphical_abstract(d):
    g = d[(d.proc == "dorfman_rerun") & (d.delta == DEFAULT_DELTA)]
    pol, *_ = policies(g)
    est = json.loads((RES / "estimation.json").read_text())
    fig = plt.figure(figsize=(8, 3.2))
    fig.text(0.02, 0.92, "How should a repository batch its Dependabot updates?", fontsize=13, weight="bold")
    n_rep = d[d.timing == "immediate"].repo.nunique()
    fig.text(0.02, 0.83, f"{est['n_obs_ci']} bot PRs with CI results from {est['n_repos_ci']} GitHub repositories; "
             f"replay of {n_rep} repositories' held-out updates",
             fontsize=9, color="0.3")
    # left: model
    ax = fig.add_axes([0.02, 0.05, 0.42, 0.72])
    ax.axis("off")
    txt = ("1  Estimate breakage risk\n"
           "    P(PR fails) = 1 - (1-b) * prod(1 - q_i)\n"
           "    b: common cause (broken base, flaky CI)\n"
           "    q_i: update i (semver kind, ecosystem)\n\n"
           "2  Group each round optimally\n"
           "    group testing; ordered-partition DP, MILP\n\n"
           "3  Decide when to release\n"
           "    CI runs vs. delay; break-even rule online,\n"
           "    shortest path over days with foresight\n\n"
           "Caveat: costs are model-based (noisy-OR,\n"
           "common-cause failures rerun). Without reruns\n"
           "or under an independence model the timing\n"
           "savings shrink to a few percent; settings\n"
           "chosen per repo still beat the best global\n"
           "rule (hindsight) under all three models.")
    ax.text(0, 1, txt, va="top", family="monospace", fontsize=8.2)
    # right: result bars
    ax2 = fig.add_axes([0.58, 0.12, 0.38, 0.6])
    labs = ["one PR per update", "best fixed rule\n(hindsight)", "depgroup config", "break-even + opt", "flush-all, foresight"]
    vals = [1.0, pol["best_fixed_global"], pol["tool"], pol["breakeven_opt"], pol["offline_opt"]]
    y = np.arange(len(labs))[::-1]
    ax2.barh(y, vals, color=["0.75", "0.6", "0.45", "0.3", "0.15"])
    for yi, v in zip(y, vals):
        ax2.text(v + 0.02, yi, f"{v:.2f}", va="center", fontsize=8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labs, fontsize=8)
    ax2.set_xlim(0, 1.2)
    ax2.set_xlabel("expected cost (CI runs + delay), held-out updates", fontsize=8)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(ROOT / "paper" / "graphical_abstract.pdf")
    fig.savefig(ROOT / "paper" / "graphical_abstract.png", dpi=200)
    plt.close(fig)


def main():
    d = pd.read_csv(RES / "replay.csv")
    d["delta"] = d.delta.round(6)
    fig_policies(d)
    fig_delta(d)
    fig_calibration()
    fig_scaling()
    graphical_abstract(d)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
