"""Breakage-probability models fitted by maximum likelihood on PR-level CI outcomes.

noisy-OR (default):  P(PR fails) = 1 - (1 - b_r) * prod_i (1 - q_i)
    b_r = sigmoid(beta0 + u_r)                        common cause per repository
    q_i = sigmoid(w . x_i + v_r)                      update i (semver kind, ecosystem)
independent:         the same without b_r (b_r = 0)
u_r, v_r are repository effects with an L2 penalty (random-effects style shrinkage).
Grouped PRs enter the likelihood with all their updates, which is what identifies b_r
separately from v_r: the common cause does not grow with group size.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

KINDS = ["minor", "major", "other"]  # patch is the reference level; other = SHA pins etc.
ECOS = ["npm_and_yarn", "github_actions", "go_modules", "bundler", "nuget", "pip", "uv",
        "maven", "cargo", "bun", "docker", "terraform", "gradle", "composer"]


def features(u) -> np.ndarray:
    x = [1.0] + [1.0 if u.kind == k else 0.0 for k in KINDS]
    x += [1.0 if u.eco == e else 0.0 for e in ECOS]
    return np.array(x)


N_FEAT = 1 + len(KINDS) + len(ECOS)


def _softplus(a):
    return np.logaddexp(0.0, a)


def _sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))


@dataclass
class Model:
    w: np.ndarray
    beta0: float
    u: dict
    v: dict
    noisy_or: bool

    def q(self, upd) -> float:
        return float(_sigmoid(features(upd) @ self.w + self.v.get(upd.repo, 0.0)))

    def b(self, repo) -> float:
        if not self.noisy_or:
            return 0.0
        return float(_sigmoid(self.beta0 + self.u.get(repo, 0.0)))

    def p_fail(self, obs) -> float:
        s = np.log1p(-self.b(obs.repo)) if self.noisy_or else 0.0
        for upd in obs.updates:
            s += np.log1p(-min(self.q(upd), 1 - 1e-12))
        return float(1 - np.exp(s))


def fit(obs, noisy_or=True, lam=1.0, lam_w=0.01):
    obs = [o for o in obs if o.fail is not None]
    repos = sorted({o.repo for o in obs})
    rid = {r: k for k, r in enumerate(repos)}
    R = len(repos)
    X, upd_obs, upd_repo = [], [], []
    for j, o in enumerate(obs):
        for upd in o.updates:
            X.append(features(upd))
            upd_obs.append(j)
            upd_repo.append(rid[o.repo])
    X = np.array(X)
    upd_obs = np.array(upd_obs)
    upd_repo = np.array(upd_repo)
    y = np.array([1.0 if o.fail else 0.0 for o in obs])
    obs_repo = np.array([rid[o.repo] for o in obs])
    M = csr_matrix((np.ones(len(upd_obs)), (upd_obs, np.arange(len(upd_obs)))),
                   shape=(len(obs), len(upd_obs)))
    nw = X.shape[1]

    def unpack(th):
        w = th[:nw]
        beta0 = th[nw]
        u = th[nw + 1: nw + 1 + R]
        v = th[nw + 1 + R:]
        return w, beta0, u, v

    def f(th):
        w, beta0, u, v = unpack(th)
        z = X @ w + v[upd_repo]
        lq = -_softplus(z)                      # log(1 - q)
        S = M @ lq
        if noisy_or:
            a = beta0 + u[obs_repo]
            S = S - _softplus(a)
        S = np.minimum(S, -1e-10)
        eS = np.exp(S)
        ll = y * np.log1p(-eS) + (1 - y) * S
        dS = (1 - y) - y * eS / (1 - eS)        # dll/dS
        # gradients of the negative penalised log-likelihood
        g_lq = M.T @ dS                          # per update
        g_z = g_lq * (-_sigmoid(z))
        gw = -(X.T @ g_z) + lam_w * np.r_[0.0, w[1:]]
        gv = -np.bincount(upd_repo, weights=g_z, minlength=R) + lam * v
        if noisy_or:
            g_a = dS * (-_sigmoid(a))
            gb = -g_a.sum()
            gu = -np.bincount(obs_repo, weights=g_a, minlength=R) + lam * u
        else:
            gb, gu = 0.0, lam * u
        obj = -ll.sum() + 0.5 * lam * (u @ u + v @ v) + 0.5 * lam_w * (w[1:] @ w[1:])
        return obj, np.r_[gw, gb, gu, gv]

    th0 = np.zeros(nw + 1 + 2 * R)
    th0[0] = -1.5
    th0[nw] = -2.5
    res = minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": 3000})
    w, beta0, u, v = unpack(res.x)
    return Model(w, float(beta0), {r: float(u[k]) for r, k in rid.items()},
                 {r: float(v[k]) for r, k in rid.items()}, noisy_or)


class RepoRate:
    """Baseline: per-repository failure rate of single-update PRs (Laplace), independence."""

    noisy_or = False

    def __init__(self, obs):
        self.rate = {}
        by = {}
        for o in obs:
            if o.fail is None or len(o.updates) != 1:
                continue
            by.setdefault(o.repo, []).append(o.fail)
        allf = [x for v in by.values() for x in v]
        self.glob = (sum(allf) + 1) / (len(allf) + 2)
        for r, v in by.items():
            self.rate[r] = (sum(v) + 2 * self.glob) / (len(v) + 2)

    def q(self, upd):
        return self.rate.get(upd.repo, self.glob)

    def b(self, repo):
        return 0.0

    def p_fail(self, obs):
        return 1 - float(np.prod([1 - self.q(u) for u in obs.updates]))


def split_temporal(obs, frac=0.7):
    """Per repository: oldest frac of observations train, rest test."""
    by = {}
    for o in obs:
        by.setdefault(o.repo, []).append(o)
    tr, te, cut = [], [], {}
    for r, os_ in by.items():
        os_.sort(key=lambda o: o.t)
        k = int(round(frac * len(os_)))
        tr += os_[:k]
        te += os_[k:]
        cut[r] = os_[k].t if k < len(os_) else float("inf")
    return tr, te, cut


def scores(model, obs):
    obs = [o for o in obs if o.fail is not None]
    p = np.clip(np.array([model.p_fail(o) for o in obs]), 1e-6, 1 - 1e-6)
    y = np.array([1.0 if o.fail else 0.0 for o in obs])
    if len(y) == 0:
        return {}
    return {"n": int(len(y)), "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "brier": float(np.mean((p - y) ** 2)), "mean_pred": float(p.mean()),
            "mean_obs": float(y.mean())}


def fit_repo_effects(model: Model, obs, lam=1.0) -> Model:
    """Keep the pooled w, beta0; estimate this repository's u_r, v_r (MAP, L2 prior)."""
    obs = [o for o in obs if o.fail is not None]
    if not obs:
        return model
    repo = obs[0].repo

    def nll(th):
        u, v = th
        m = Model(model.w, model.beta0, {repo: u}, {repo: v}, model.noisy_or)
        p = np.clip([m.p_fail(o) for o in obs], 1e-9, 1 - 1e-9)
        y = np.array([1.0 if o.fail else 0.0 for o in obs])
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * lam * (u * u + v * v)

    res = minimize(nll, np.zeros(2), method="Nelder-Mead")
    u, v = res.x
    return Model(model.w, model.beta0, {**model.u, repo: float(u)}, {**model.v, repo: float(v)},
                 model.noisy_or)


def save_model(model: Model, path):
    import json
    from pathlib import Path
    Path(path).write_text(json.dumps({"w": model.w.tolist(), "beta0": model.beta0,
                                      "noisy_or": model.noisy_or, "kinds": KINDS, "ecos": ECOS}, indent=1))


def load_model(path) -> Model:
    import json
    from pathlib import Path
    d = json.loads(Path(path).read_text())
    return Model(np.array(d["w"]), d["beta0"], {}, {}, d["noisy_or"])
