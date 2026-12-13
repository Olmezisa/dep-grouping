"""Cost model for grouping dependency updates into pull requests.

A *test* is one PR with one CI run; it costs 1 unit (CI + review/merge handling, normalised).
Update i breaks CI on its own with probability q_i, independently; in addition the PR fails for
a common cause (broken base branch, flaky job) with probability b, independently of its content
("noisy-OR" model). A PR with update set S therefore fails with probability

    pi(S) = 1 - (1-b) * prod_{i in S} (1 - q_i).

Procedures after a failed group (|S| >= 2):
  dorfman : open one PR per member (|S| more tests)              -> F = 1 + pi(S) |S|
  bisect  : split in halves recursively until culprits are isolated (expected cost computed
            exactly below under the model)
A singleton costs 1. Fixing a broken update costs the same under every grouping and is left out.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from math import prod
from typing import Sequence


def pi(qs: Sequence[float], b: float = 0.0) -> float:
    return 1.0 - (1.0 - b) * prod(1.0 - q for q in qs)


def group_cost(qs: Sequence[float], b: float = 0.0, proc: str = "dorfman") -> float:
    """Expected number of tests (PR CI runs) to resolve one group.

    proc = "dorfman" | "bisect": a common-cause failure is not recognised as such and is
    handled like a content failure (split). proc = "dorfman_rerun" | "bisect_rerun": a
    common-cause failure is recognised from the log and the same PR is simply re-run, so
    every test costs 1/(1-b) in expectation and b no longer affects the grouping decision.
    """
    if proc.endswith("_rerun"):
        return group_cost(qs, 0.0, proc[:-6]) / (1.0 - b)
    n = len(qs)
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    if proc == "dorfman":
        return 1.0 + pi(qs, b) * n
    if proc == "bisect":
        return _bisect_unknown(tuple(sorted(qs)), b)  # canonical split order: by q
    raise ValueError(proc)


@lru_cache(maxsize=200_000)
def _bisect_unknown(qs: tuple, b: float) -> float:
    """Expected tests to resolve set qs when nothing is known yet (one test, then recurse)."""
    if len(qs) <= 1:
        return 1.0 if qs else 0.0
    return 1.0 + pi(qs, b) * _bisect_failed(qs, b)


@lru_cache(maxsize=200_000)
def _bisect_failed(qs: tuple, b: float) -> float:
    """Expected further tests for a set known to have failed.

    Split into halves A, B. Test A. Under the noisy-OR model, a failure of the parent is
    explained by the updates in it or by the common cause; we treat the common cause as
    re-drawn independently on every run (flaky) -- the conservative choice for grouping.
    If A fails, resolve A (known failed) and test B as unknown. If A passes, B is resolved
    from scratch as well (it may also have failed by common cause). Exact for b = 0 (then B is
    known to contain a culprit); for b > 0 an approximation (P(A fails | S failed) is
    approximated by p_A / p_S). All reported bisection results use bisect_rerun, i.e. b = 0.
    """
    if len(qs) == 1:
        return 0.0  # a failed singleton is resolved: it is the culprit (or flaky)
    h = len(qs) // 2
    a, bb = qs[:h], qs[h:]
    p_s = pi(qs, b)
    p_a = pi(a, b)
    # P(A fails | S failed): with b = 0 exact; with b > 0 approximation (independent reruns)
    pa_given = min(1.0, p_a / p_s) if p_s > 0 else 0.0
    cost_if_a_fails = _bisect_failed(a, b) + _bisect_unknown(bb, b)
    if b == 0.0:
        cost_if_a_passes = _bisect_failed(bb, b)  # B must contain a culprit, no test needed
    else:
        cost_if_a_passes = _bisect_unknown(bb, b)
    return 1.0 + pa_given * cost_if_a_fails + (1 - pa_given) * cost_if_a_passes


# ---------------------------------------------------------------- exact solvers

def ordered_dp(qs: Sequence[float], b: float = 0.0, proc: str = "dorfman",
               max_size: int | None = None, max_groups: int | None = None):
    """Best partition into blocks that are contiguous in nondecreasing order of q (Hwang 1975).

    Returns (cost, groups) with groups as lists of original indices. O(n^2) for Dorfman, using
    a running product over each block (O(n^2 * G) with a limit on the number of groups); for
    bisection every block cost is evaluated separately and the DP is a heuristic.
    """
    n = len(qs)
    order = sorted(range(n), key=lambda i: qs[i])
    s = [qs[i] for i in order]
    INF = float("inf")
    rerun = proc.endswith("_rerun")
    fast = proc in ("dorfman", "dorfman_rerun")

    def blocks(j):
        """Yield (i, cost of block s[i:j]) for every admissible start i, newest first."""
        lo = 0 if max_size is None else max(0, j - max_size)
        prod_ = 1.0  # product of (1 - q) over s[i:j], extended leftwards: O(1) per block
        for i in range(j - 1, lo - 1, -1):
            prod_ *= 1.0 - s[i]
            if fast:
                m = j - i
                fc = 1.0 if m == 1 else 1.0 + m * (1.0 - (1.0 - (0.0 if rerun else b)) * prod_)
                if rerun:
                    fc /= 1.0 - b
            else:
                fc = group_cost(s[i:j], b, proc)
            yield i, fc

    if max_groups is None:
        # Hwang's prefix DP: best[j] = cost of the first j items; O(n^2) block evaluations
        best = [INF] * (n + 1)
        arg = [-1] * (n + 1)
        best[0] = 0.0
        for j in range(1, n + 1):
            for i, fc in blocks(j):
                c = best[i] + fc
                if c < best[j] - 1e-15:
                    best[j], arg[j] = c, i
        groups, j = [], n
        while j > 0:
            i = arg[j]
            groups.append([order[k] for k in range(i, j)])
            j = i
        return (best[n] if n else 0.0), groups[::-1]

    G = max_groups
    # best[g][j]: cost of the first j items in exactly g groups; O(n^2 G)
    best = [[INF] * (n + 1) for _ in range(G + 1)]
    arg = [[-1] * (n + 1) for _ in range(G + 1)]
    best[0][0] = 0.0
    for j in range(1, n + 1):
        for i, fc in blocks(j):
            for g in range(1, G + 1):
                if best[g - 1][i] == INF:
                    continue
                c = best[g - 1][i] + fc
                if c < best[g][j] - 1e-15:
                    best[g][j], arg[g][j] = c, i
    g_best = min(range(1, G + 1), key=lambda g: best[g][n]) if n else 0
    cost = best[g_best][n] if n else 0.0
    groups, j, g = [], n, g_best
    while j > 0:
        i = arg[g][j]
        groups.append([order[k] for k in range(i, j)])
        j, g = i, g - 1
    return cost, groups[::-1]


def set_partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in set_partitions(rest):
        for k in range(len(part)):
            yield part[:k] + [[first] + part[k]] + part[k + 1:]
        yield [[first]] + part


def brute_force(qs, b=0.0, proc="dorfman", feasible=None):
    """Exact optimum over all set partitions (n <= 10); feasible(groups) -> bool."""
    best, arg = float("inf"), None
    for part in set_partitions(list(range(len(qs)))):
        if feasible and not feasible(part):
            continue
        c = sum(group_cost([qs[i] for i in g], b, proc) for g in part)
        if c < best - 1e-12:
            best, arg = c, part
    return best, arg


def partition_cost(qs, groups, b=0.0, proc="dorfman"):
    return sum(group_cost([qs[i] for i in g], b, proc) for g in groups)
