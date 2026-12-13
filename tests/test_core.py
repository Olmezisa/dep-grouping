import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import Update, parse_title, semver_kind  # noqa: E402
from milp import solve  # noqa: E402
from model import brute_force, group_cost, ordered_dp, partition_cost, pi, set_partitions  # noqa: E402
from replay import run  # noqa: E402


def test_pi_and_singleton():
    assert pi([0.5, 0.5]) == pytest.approx(0.75)
    assert pi([0.0], 0.2) == pytest.approx(0.2)
    assert group_cost([0.3]) == 1.0
    assert group_cost([0.1, 0.2]) == pytest.approx(1 + 2 * (1 - 0.9 * 0.8))


def test_rerun_scales():
    qs = [0.1, 0.2, 0.05]
    assert group_cost(qs, 0.3, "dorfman_rerun") == pytest.approx(group_cost(qs, 0, "dorfman") / 0.7)


def test_bisect_b0_known_values():
    # two items, b=0: test both (1); if fail (p), test first (1); second needs no test
    q = [0.2, 0.3]
    p = pi(q)
    pa = 0.2 / p
    exp = 1 + p * (1 + pa * (0 + 1) + (1 - pa) * 0)
    assert group_cost(q, 0, "bisect") == pytest.approx(exp)


@pytest.mark.parametrize("seed", range(40))
def test_ordered_dp_optimal_dorfman(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 7)
    qs = [rng.uniform(0, 0.6) for _ in range(n)]
    b = rng.choice([0.0, 0.1, 0.3])
    c, g = ordered_dp(qs, b, "dorfman")
    assert c == pytest.approx(brute_force(qs, b, "dorfman")[0])
    assert c == pytest.approx(partition_cost(qs, g, b, "dorfman"))
    assert sorted(i for x in g for i in x) == list(range(n))


def test_ordered_dp_not_optimal_for_bisect():
    qs = [0.075, 0.187, 0.339, 0.221, 0.27, 0.342]
    assert ordered_dp(qs, 0, "bisect")[0] > brute_force(qs, 0, "bisect")[0] + 1e-3


@pytest.mark.parametrize("seed", range(25))
def test_milp_matches_brute_force_with_constraints(seed):
    rng = random.Random(100 + seed)
    n = rng.randint(2, 7)
    qs = [rng.uniform(0, 0.5) for _ in range(n)]
    cls = [rng.choice(["major", "minor"]) for _ in range(n)]
    proc = rng.choice(["dorfman", "bisect"])
    L = rng.choice([None, 2])

    def feas(part):
        return (L is None or len(part) <= L) and all(
            len(g) == 1 or sum(cls[i] == "major" for i in g) <= 1 for g in part)

    r = solve(qs, cls=cls, proc=proc, max_per_group={"major": 1}, max_groups=L)
    bf = brute_force(qs, 0, proc, feas)[0]
    if bf == float("inf"):  # infeasible, e.g. three majors but at most two PRs
        assert r["groups"] is None
    else:
        assert r["cost"] == pytest.approx(bf)
        assert r["exact"]


def test_milp_ecosystem_and_together():
    qs = [0.1, 0.2, 0.3, 0.05]
    eco = ["npm", "npm", "pip", "pip"]
    r = solve(qs, eco=eco, together=[(0, 1)])
    for g in r["groups"]:
        assert len({eco[i] for i in g}) == 1
    assert any(0 in g and 1 in g for g in r["groups"])


def test_semver_and_titles():
    assert semver_kind("1.2.3", "1.2.4") == "patch"
    assert semver_kind("1.2.3", "1.3.0") == "minor"
    assert semver_kind("1.2.3", "2.0.0") == "major"
    assert semver_kind("0.2.3", "0.3.0") == "major"
    assert parse_title("build(deps): bump eslint from 8.1.0 to 9.0.0 in /web")[0] == [("eslint", "8.1.0", "9.0.0")]
    assert parse_title("build(deps): bump eslint from 8.1.0 to 9.0.0 in /web")[1] == "/web"


class _M:
    def __init__(self, q=0.1, b=0.0):
        self._q, self._b = q, b

    def q(self, u):
        return self._q

    def b(self, r):
        return self._b


def _ups(times, dep=None):
    return [Update("r", "npm", "/", dep or f"d{i}", "1.0.0", "1.0.1", "patch", t)
            for i, t in enumerate(times)]


def test_replay_immediate_and_coalescing():
    m = _M(0.1)
    ups = _ups([0.1, 0.2, 0.3])
    r = run(ups, "immediate", "single", m, m, "r", 0.1)
    assert r["tests"] == pytest.approx(3) and r["delay"] == 0
    same = _ups([0.1, 2.5, 3.5], dep="x")
    r = run(same, "every:7", "single", m, m, "r", 0.1)
    assert r["prs"] == 1 and r["coalesced"] == 2
    assert r["delay"] == pytest.approx(7 - 0.1)


def test_offline_not_worse_than_fixed_cadences():
    rng = random.Random(3)
    m = _M(0.05)
    ups = _ups(sorted(rng.uniform(0, 60) for _ in range(30)))
    off = run(ups, "offline", "opt", m, m, "r", 1 / 30)["cost"]
    for k in (1, 7, 14, 30):
        assert off <= run(ups, f"every:{k}", "opt", m, m, "r", 1 / 30)["cost"] + 1e-9


def test_breakeven_does_not_know_end_of_stream():
    # one cheap update; with a far horizon the online rule waits until delay cost = round cost
    m = _M(0.0)
    ups = _ups([0.5])
    r = run(ups, "breakeven", "opt", m, m, "r", 0.1, "dorfman", t_end=100)
    assert r["delay"] == pytest.approx(10 - 0.5, abs=1.0)  # released when 0.1*wait >= 1
    r2 = run(ups, "breakeven", "opt", m, m, "r", 0.1, "dorfman", t_end=3)
    assert r2["delay"] == pytest.approx(3 - 0.5)  # common horizon forces the release


def test_every_k_flushes_at_horizon():
    m = _M(0.0)
    r = run(_ups([0.5, 1.5]), "every:30", "eco", m, m, "r", 0.1, "dorfman", t_end=10)
    assert r["delay"] == pytest.approx((10 - 0.5) + (10 - 1.5))


def test_robust_milp_minimax_regret_brute_force():
    from milp import solve_robust
    rng = random.Random(3)
    for _ in range(10):
        n = rng.randint(2, 6)
        q1 = [rng.uniform(0.0, 0.5) for _ in range(n)]
        q2 = [min(0.9, x * rng.uniform(0.5, 3)) for x in q1]
        sc = [(q1, 0.2, "dorfman_rerun"), (q1, 0.2, "dorfman"), (q2, 0.0, "dorfman")]
        opt = [brute_force(qs, b, p)[0] for (qs, b, p) in sc]
        best = min(max(partition_cost(qs, part, b, p) / o - 1 for (qs, b, p), o in zip(sc, opt))
                   for part in set_partitions(list(range(n))))
        r = solve_robust(sc)
        assert r["regret"] == pytest.approx(best, abs=1e-6)
        assert r["regret"] <= 1e-9 + min(
            max(partition_cost(qs, ordered_dp(sc[j][0], sc[j][1], sc[j][2])[1], b, p) / o - 1
                for (qs, b, p), o in zip(sc, opt)) for j in range(3))


def test_depgroup_pick_robust_minimax_regret():
    from depgroup import pick_robust
    # config 0 is best in scenario 0 but 50% off in scenario 1; config 2 is never worst by much
    costs = [[1.0, 3.0], [1.4, 2.0], [1.1, 2.1]]
    assert pick_robust(costs) == 2
