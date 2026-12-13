"""Replay a repository's update stream under release-timing x grouping policies.

Cost of a policy on one repository = expected tests (PR CI runs, model.group_cost under the
*evaluation* model) + delta * update-days of delay. Updates of the same dependency key that
arrive while an earlier one is pending coalesce into one (the newest version wins), and the
delay counts from the first pending arrival.

Timing policies
  immediate   every update gets its own PR at arrival (Dependabot default); no delay
  every:k     release everything pending every k days (daily, weekly, monthly)
  breakeven   online: release when accumulated delay cost >= expected cost of the round
  offline     optimal release days with foresight (flush-all class), DP over days
Grouping rules (applied at each release, per ecosystem)
  single      one PR per update
  eco         one PR per ecosystem
  semver      per ecosystem: patch+minor in one PR, every major alone (common configuration)
  all         alias of eco (Dependabot groups never span ecosystems)
  patch       per ecosystem: patch updates in one PR, the rest alone
  opt         Hwang ordered-partition DP (exact for Dorfman-type procedures)
"""
from __future__ import annotations

import math
from collections import defaultdict

from model import group_cost, ordered_dp


class Stream:
    def __init__(self, updates):
        self.updates = sorted(updates, key=lambda u: u.t)


def round_groups(pend, rule, qf, b, proc):
    """pend: list of Update. Returns list of groups (lists of Update)."""
    by_eco = defaultdict(list)
    for u in pend:
        by_eco[u.eco].append(u)
    groups = []
    for eco, us in by_eco.items():
        if rule == "single":
            groups += [[u] for u in us]
        elif rule in ("eco", "all"):
            groups.append(us)
        elif rule == "semver":
            mm = [u for u in us if u.kind != "major"]
            if mm:
                groups.append(mm)
            groups += [[u] for u in us if u.kind == "major"]
        elif rule == "patch":
            pp = [u for u in us if u.kind == "patch"]
            if pp:
                groups.append(pp)
            groups += [[u] for u in us if u.kind != "patch"]
        elif rule == "opt":
            qs = [qf(u) for u in us]
            if proc.endswith("_rerun"):  # b only rescales every test: grouping as with b = 0
                _, gs = ordered_dp(qs, 0.0, proc[:-6])
            else:
                _, gs = ordered_dp(qs, b, proc)
            groups += [[us[i] for i in g] for g in gs]
        else:
            raise ValueError(rule)
    return groups


def eval_groups(groups, qe, b, proc):
    return sum(group_cost([qe(u) for u in g], b, proc) for g in groups)


def _coalesce(pend: dict, u):
    k = u.key
    if k in pend:
        first_t = pend[k][1]
        pend[k] = (u, first_t)
        return True
    pend[k] = (u, u.t)
    return False


def run(updates, timing, rule, dec, ev, repo, delta, proc="dorfman_rerun", t_end=None):
    """dec / ev: models with q(update), b(repo). Returns dict(tests, delay, prs, coalesced, cost).

    Every ecosystem is scheduled separately (dependabot.yml schedules are per ecosystem).
    t_end is a common horizon known to every policy (the end of the observation window): at
    t_end every policy ships whatever is still pending, so no policy can exploit the end of
    the data. Default: no horizon (policies run until everything has shipped).
    """
    ups = sorted(updates, key=lambda u: u.t)
    tot = {"tests": 0.0, "delay": 0.0, "prs": 0, "coalesced": 0, "cost": 0.0}
    if not ups:
        return tot
    t_end = t_end if t_end is not None else math.inf
    by_eco = defaultdict(list)
    for u in ups:
        by_eco[u.eco].append(u)
    for us in by_eco.values():
        r = _run_one(us, timing, rule, dec, ev, repo, delta, proc, t_end)
        for k in tot:
            tot[k] += r[k]
    return tot


def _run_one(ups, timing, rule, dec, ev, repo, delta, proc, t_end):
    bd, be = dec.b(repo), ev.b(repo)
    tests = delay = 0.0
    prs = coal = 0

    def release(pend, now):
        nonlocal tests, delay, prs
        items = [u for (u, _) in pend.values()]
        delay += sum(now - t0 for (_, t0) in pend.values())
        gs = round_groups(items, rule, dec.q, bd, proc)
        tests += eval_groups(gs, ev.q, be, proc)
        prs += len(gs)
        pend.clear()

    def result():
        return {"tests": tests, "delay": delay, "prs": prs, "coalesced": coal,
                "cost": tests + delta * delay}

    if timing == "immediate":
        for u in ups:
            tests += group_cost([ev.q(u)], be, proc)
            prs += 1
        return result()

    if timing.startswith("every:"):
        k = float(timing.split(":")[1])
        pend = {}
        i = 0
        day = math.floor(ups[0].t) + k
        while i < len(ups) or pend:
            day_eff = min(day, t_end) if t_end >= ups[-1].t else day
            last = day_eff >= t_end  # at the horizon everything that has arrived ships
            while i < len(ups) and (ups[i].t < day_eff or (last and ups[i].t <= day_eff)):
                coal += _coalesce(pend, ups[i])
                i += 1
            if pend:
                release(pend, day_eff)
            day += k
        return result()

    if timing == "breakeven":
        pend = {}
        i = 0
        day = math.floor(ups[0].t) + 1
        # release days are whole days; callers pass an integer t_end (T_END is floored), so the
        # break-even rule and every:k flush at the same moment
        horizon = t_end if t_end >= ups[-1].t else math.inf
        while i < len(ups) or pend:
            while i < len(ups) and ups[i].t < day:
                coal += _coalesce(pend, ups[i])
                i += 1
            if pend:
                items = [u for (u, _) in pend.values()]
                acc = delta * sum(day - t0 for (_, t0) in pend.values())
                c_round = eval_groups(round_groups(items, rule, dec.q, bd, proc), dec.q, bd, proc)
                if acc >= c_round or day >= horizon:  # the common horizon, known in advance
                    release(pend, day)
            day += 1
        return result()

    if timing == "offline":
        return offline(ups, rule, dec, ev, repo, delta, proc)
    raise ValueError(timing)


def offline(ups, rule, dec, ev, repo, delta, proc, max_gap=60):
    """Best flush-all release schedule with foresight of arrivals: shortest path over days.

    Node d = 'everything that arrived before day d has been released'. Edge (s, t): release at
    day t everything that arrived in [s, t). The path is chosen with the *decision* model's
    costs (foresight of arrivals only, not of the evaluation model); the chosen schedule is
    then evaluated with the evaluation model. Intervals are limited to max_gap days.
    """
    bd, be = dec.b(repo), ev.b(repo)
    d0 = math.floor(ups[0].t)
    d1 = math.floor(ups[-1].t) + 1
    idx_by_day = defaultdict(list)
    for u in ups:
        idx_by_day[math.floor(u.t)].append(u)
    # only days right after an arrival day can be optimal release days (waiting longer with
    # nothing new only adds delay)
    cand = sorted({d + 1 for d in idx_by_day} | {d1})
    INF = float("inf")
    best = {d0: (0.0, None, None)}
    nodes = [d0] + cand
    for ti, t in enumerate(cand):
        bt = (INF, None, None)
        pend = {}
        coal = 0
        prev = t
        for s in reversed(nodes[: ti + 1]):
            for d in range(s, prev):
                for u in reversed(idx_by_day.get(d, [])):
                    k = u.key
                    if k in pend:  # an older version of a pending update: coalesces
                        pend[k] = (pend[k][0], u.t)
                        coal += 1
                    else:
                        pend[k] = (u, u.t)
            prev = s
            if pend and min(t0 for (_, t0) in pend.values()) < t - max_gap:
                break
            if s not in best or not pend:
                continue
            items = [u for (u, _) in pend.values()]
            gs = round_groups(items, rule, dec.q, bd, proc)
            plan = eval_groups(gs, dec.q, bd, proc)
            dl = sum(t - t0 for (_, t0) in pend.values())
            c = best[s][0] + plan + delta * dl
            if c < bt[0]:
                bt = (c, s, (gs, dl, coal))
        if bt[1] is not None:
            best[t] = bt
    t = d1
    tests = delay = 0.0
    prs = coal = 0
    while t != d0 and t in best and best[t][1] is not None:
        _, s, (gs, dl, c) = best[t]
        tests += eval_groups(gs, ev.q, be, proc)
        delay += dl
        prs += len(gs)
        coal += c
        t = s
    return {"tests": tests, "delay": delay, "prs": prs, "coalesced": coal,
            "cost": tests + delta * delay}
