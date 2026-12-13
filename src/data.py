"""Turn raw PR files into update events and CI observations.

observation = one PR with a CI result on its first commit: (repo, time, list of updates, fail)
update      = (repo, ecosystem, directory, dep, from, to, kind, time)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAIL = {"FAILURE", "ERROR"}
OK = {"SUCCESS"}

SINGLE_RE = re.compile(r"[Bb]ump (\S+) from (\S+) to (\S+?)(?: in (\S+))?$")
REQ_RE = re.compile(r"[Uu]pdate (\S+) requirement from (.+?) to (.+?)(?: in (\S+))?$")
GROUP_DIR_RE = re.compile(r" in (/\S*)")


HEX_RE = re.compile(r"^[0-9a-f]{7,40}$")
# end of the observation window: PRs were fetched on 2026-12-12; every policy ships what is
# still pending at this day (a horizon known in advance, the same for every policy)
WINDOW_END_ISO = "2026-12-13T00:00:00Z"


def semver_kind(a: str, b: str) -> str:
    if HEX_RE.match(a.strip()) or HEX_RE.match(b.strip()):
        return "other"  # commit-SHA pins (mostly GitHub Actions) have no semver level
    pa = [int(x) for x in re.findall(r"\d+", a)[:3]]
    pb = [int(x) for x in re.findall(r"\d+", b)[:3]]
    if not pa or not pb:
        return "other"
    pa += [0] * (3 - len(pa))
    pb += [0] * (3 - len(pb))
    if pb[0] != pa[0]:
        # 0.x: a minor bump is breaking by semver convention
        return "major"
    if pb[1] != pa[1]:
        return "major" if pa[0] == 0 else "minor"
    return "patch"


def ecosystem(head: str) -> str:
    parts = (head or "").split("/")
    return parts[1] if len(parts) > 2 and parts[0] == "dependabot" else "other"


def ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() / 86400.0  # days


@dataclass
class Update:
    repo: str
    eco: str
    dir: str
    dep: str
    frm: str
    to: str
    kind: str
    t: float  # days since epoch

    @property
    def key(self):
        return (self.repo, self.eco, self.dir, self.dep)


@dataclass
class Obs:
    repo: str
    t: float
    updates: list = field(default_factory=list)
    fail: bool | None = None
    grouped: bool = False
    number: int = 0
    state: str = ""
    human_commits: int = 0


def parse_title(title: str):
    t = re.sub(r"^[\w()\-!:\s]*?(?=[Bb]ump |[Uu]pdate )", "", title.strip())
    m = SINGLE_RE.search(t)
    if m:
        return [(m[1], m[2], m[3])], m[4] or "/"
    m = REQ_RE.search(t)
    if m:
        return [(m[1], m[2], m[3])], m[4] or "/"
    return [], (GROUP_DIR_RE.search(title)[1] if GROUP_DIR_RE.search(title) else "/")


def load(raw_dir: Path | None = None, repos_file: Path | None = None):
    raw_dir = raw_dir or ROOT / "data" / "raw"
    allowed = None
    if repos_file and repos_file.exists():
        allowed = {r["full_name"] for r in json.loads(repos_file.read_text())}
    obs = []
    for f in sorted(raw_dir.glob("*.json")):
        d = json.loads(f.read_text())
        repo = d["repo"]["full_name"]
        if allowed is not None and repo not in allowed:
            continue
        for p in d["prs"]:
            eco = ecosystem(p.get("head"))
            ups_t, dirr = parse_title(p["title"])
            ups = [(u["dep"], u["from"], u["to"]) for u in p["updates"]] or ups_t
            if not ups:
                continue
            t = ts(p["created"])
            updates = [Update(repo, eco, dirr, dep, a, b, semver_kind(a, b), t) for dep, a, b in ups]
            fail = True if p["ci_first"] in FAIL else False if p["ci_first"] in OK else None
            obs.append(Obs(repo, t, updates, fail, bool(p["group"]) or len(updates) > 1,
                           p["number"], p["state"], p["human_commits"]))
    obs.sort(key=lambda o: (o.repo, o.t))
    return obs
