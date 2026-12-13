"""Set-partitioning MILP for grouping updates (one release round).

Columns are candidate groups G with cost F(G) from model.group_cost; x_G in {0,1};
every update is covered exactly once. Side constraints:
  * ecosystem: only columns inside one ecosystem are generated (Dependabot groups are per
    package ecosystem);
  * must_together: items merged into one super-item beforehand (q = 1 - prod(1-q_i));
  * max_per_group[k]: at most m_k items of class k per group (e.g. at most one major update),
    enforced by not generating violating columns;
  * max_groups: at most L PRs in the round (one linear row).
Exact when every subset of each ecosystem block is enumerated (block size <= `full_up_to`);
otherwise the column pool is restricted (all subsets up to `small_size` items plus every block
of the q-sorted order) and the result is a heuristic with the restricted LP as its bound.
"""
from __future__ import annotations

from itertools import combinations
from math import prod

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from model import group_cost


def merge_together(qs, together):
    """Union-find merge of must-together pairs. Returns (q_super, members)."""
    parent = list(range(len(qs)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in together:
        parent[find(a)] = find(b)
    groups = {}
    for i in range(len(qs)):
        groups.setdefault(find(i), []).append(i)
    members = list(groups.values())
    q_super = [1 - prod(1 - qs[i] for i in m) for m in members]
    return q_super, members


def _columns(idx, qs, cls, max_per_group, full_up_to, small_size):
    n = len(idx)
    if n <= full_up_to:
        sizes = range(1, n + 1)
        cand = (c for k in sizes for c in combinations(idx, k))
    else:
        srt = sorted(idx, key=lambda i: qs[i])
        blocks = {tuple(srt[i:j]) for i in range(n) for j in range(i + 1, n + 1)}
        small = {c for k in range(1, small_size + 1) for c in combinations(idx, k)}
        cand = iter(blocks | small)
    for c in cand:
        if max_per_group:
            ok = True
            for k, m in max_per_group.items():
                if sum(1 for i in c if cls[i] == k) > m:
                    ok = False
                    break
            if not ok:
                continue
        yield c


def solve(qs, eco=None, cls=None, b=0.0, proc="dorfman", together=(), max_per_group=None,
          max_groups=None, full_up_to=14, small_size=3, time_limit=60.0):
    """Returns dict(cost, groups (original indices), exact, lp_bound, n_cols, status)."""
    n0 = len(qs)
    eco = eco or ["*"] * n0
    cls = cls or [""] * n0
    q, members = merge_together(qs, together)
    m = len(q)
    s_eco = [eco[mem[0]] for mem in members]
    # class counts of a super item: count members per class
    s_cls_count = [{} for _ in range(m)]
    for j, mem in enumerate(members):
        for i in mem:
            s_cls_count[j][cls[i]] = s_cls_count[j].get(cls[i], 0) + 1

    blocks = {}
    for j in range(m):
        blocks.setdefault(s_eco[j], []).append(j)
    cols, costs = [], []
    exact = True
    for e, idx in blocks.items():
        if len(idx) > full_up_to:
            exact = False
        for c in _columns(idx, q, None, None, full_up_to, small_size):
            if max_per_group:
                tot = {}
                for j in c:
                    for k, v in s_cls_count[j].items():
                        tot[k] = tot.get(k, 0) + v
                if any(tot.get(k, 0) > lim for k, lim in max_per_group.items()):
                    if len(c) > 1:
                        continue
            cols.append(c)
            # cost uses the original updates (a super item is several updates in one PR)
            costs.append(group_cost([q[j] for j in c], b, proc))
    rows, cidx = [], []
    for k, c in enumerate(cols):
        for j in c:
            rows.append(j); cidx.append(k)
    A = csc_matrix((np.ones(len(rows)), (rows, cidx)), shape=(m, len(cols)))
    cons = [LinearConstraint(A, 1, 1)]
    if max_groups is not None:
        cons.append(LinearConstraint(np.ones((1, len(cols))), 0, max_groups))
    c = np.array(costs)
    res = milp(c, constraints=cons, integrality=np.ones(len(cols)), bounds=Bounds(0, 1),
               options={"time_limit": time_limit})
    lp = milp(c, constraints=cons, bounds=Bounds(0, 1))
    if res.x is None:
        return {"cost": float("inf"), "groups": None, "exact": False, "status": res.status,
                "lp_bound": lp.fun if lp.x is not None else None, "n_cols": len(cols)}
    chosen = [cols[k] for k in np.flatnonzero(res.x > 0.5)]
    groups = [sorted(i for j in g for i in members[j]) for g in chosen]
    return {"cost": float(res.fun), "groups": groups, "exact": exact and res.status == 0,
            "lp_bound": float(lp.fun) if lp.x is not None else None, "n_cols": len(cols),
            "status": res.status, "gap": getattr(res, "mip_gap", None)}


def solve_robust(scenarios, opt=None, time_limit=60.0):
    """Minimax relative regret grouping of one round over a finite set of scenarios.

    scenarios: list of (qs, b, proc), one per failure model, all over the same n updates.
    opt: optimal cost of each scenario (computed with ordered_dp if omitted; exact for the
    Dorfman procedures).

        min  t
        s.t. sum_G x_G = 1 for every update i (G containing i)
             sum_G F_s(G) x_G <= (1 + t) * OPT_s     for every scenario s
             x_G in {0,1},  t >= 0

    Every subset is a column, so use it for small rounds (n <= 12 or so).
    Returns dict(groups, regret (max relative regret t), costs per scenario, status).
    """
    from model import ordered_dp

    n = len(scenarios[0][0])
    if opt is None:
        opt = [ordered_dp(qs, b, proc)[0] for (qs, b, proc) in scenarios]
    cols = [c for k in range(1, n + 1) for c in combinations(range(n), k)]
    S = len(scenarios)
    F = np.array([[group_cost([qs[i] for i in c], b, proc) for c in cols]
                  for (qs, b, proc) in scenarios])  # S x C
    C = len(cols)
    rows, cidx = [], []
    for k, c in enumerate(cols):
        for i in c:
            rows.append(i); cidx.append(k)
    A = csc_matrix((np.ones(len(rows)), (rows, cidx)), shape=(n, C)).toarray()
    # variables: x (C binaries), t (1 continuous)
    A_cov = np.hstack([A, np.zeros((n, 1))])
    A_reg = np.hstack([F, -np.array(opt).reshape(S, 1)])
    cons = [LinearConstraint(A_cov, 1, 1), LinearConstraint(A_reg, -np.inf, np.array(opt))]
    cost = np.zeros(C + 1)
    cost[-1] = 1.0
    integ = np.r_[np.ones(C), 0]
    lb = np.zeros(C + 1)
    ub = np.r_[np.ones(C), np.inf]
    res = milp(cost, constraints=cons, integrality=integ, bounds=Bounds(lb, ub),
               options={"time_limit": time_limit})
    if res.x is None:
        return {"groups": None, "regret": float("inf"), "status": res.status}
    x = res.x[:C]
    chosen = [list(cols[k]) for k in np.flatnonzero(x > 0.5)]
    costs = [float(F[s, x > 0.5].sum()) for s in range(S)]
    return {"groups": chosen, "regret": float(res.x[-1]), "costs": costs, "opt": list(opt),
            "status": res.status}
