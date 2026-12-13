# How to batch dependency updates

Code and data for the term paper *When and How to Batch Dependency Updates: Cost-Optimal
Grouping of Dependabot Pull Requests*, plus `depgroup`, a small tool that recommends a
`dependabot.yml` configuration for a repository.

## Layout

| Path | Contents |
|---|---|
| `src/fetch.py` | samples GitHub repositories and fetches their Dependabot PRs and CI results (needs `gh`, logged in) |
| `src/data.py` | parses PRs into update events and CI observations |
| `src/estimate.py` | breakage models (noisy-OR, independent, per-repo rate), temporal split, scores |
| `src/model.py` | group-testing cost of a PR group (Dorfman / bisection, with and without reruns), ordered-partition DP, brute force |
| `src/milp.py` | set-partitioning MILP with ecosystem, must-together, "at most k majors per PR" and PR-count constraints (SciPy/HiGHS) |
| `src/replay.py` | replays an update stream under timing x grouping policies; offline optimum by shortest path over days |
| `src/depgroup.py` | the tool |
| `experiments/` | `run_all.py` regenerates every number, table and figure; `summarize.py` writes `results/summary.txt` |
| `data/repos.json`, `data/raw/` | the sample (160 repositories) and the fetched PRs (compact, no PR bodies) |
| `paper/` | LaTeX source, figures, graphical abstract |

## Reproduce

```
pip install -r requirements.txt
python -m pytest -q tests                 # unit tests
python experiments/run_all.py             # ~15 min; uses the data in data/raw
```

To fetch fresh data (takes about an hour, GitHub API rate limits apply):

```
python src/fetch.py sample --n 60 --seed 7     # wave 1
python src/fetch.py sample --n 160 --seed 8    # wave 2 extends data/repos.json
python src/fetch.py prs --since 2025-01-01
```

## Tool

```
python src/depgroup.py OWNER/REPO                       # reads the repo's Dependabot PRs via gh
python src/depgroup.py OWNER/REPO --delta 0.0143        # delay is cheaper: 70 days of delay = one PR
python src/depgroup.py OWNER/REPO --offline data/raw/OWNER__REPO.json
python src/depgroup.py OWNER/REPO --robust               # minimax regret over three failure models
```

It prints, per package ecosystem, the cheapest configuration that `dependabot.yml` can express
(`schedule.interval` x `groups.update-types`), the `dependabot.yml` snippet, and how to combine
the currently open Dependabot PRs. Adjust `directory:` in the snippet to your layout.
`--delta` is the cost of one day of delay of one update, in units of one PR with one CI run.
