"""Fetch Dependabot pull requests and their CI outcomes from GitHub (via the gh CLI).

Usage:
  python src/fetch.py sample  --n 60 --seed 7      # pick candidate repositories -> data/repos.json
  python src/fetch.py prs     [--since 2025-01-01]  # fetch PRs of every repo  -> data/raw/<owner>__<name>.json

Only compact, parsed fields are stored (no PR bodies): title, dates, state, the update lines
parsed from the body, CI rollup of the first and last commit, and who authored each commit.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"

LANGS = ["JavaScript", "TypeScript", "Python", "Go", "Rust", "Java", "Ruby", "PHP", "C#"]
STAR_BUCKETS = [(100, 500), (500, 2000), (2000, 20000)]

UPDATE_RE = re.compile(r"Updates? `([^`]+)` from ([^\s]+) to ([^\s]+?)\.?\s*$", re.M)
SINGLE_RE = re.compile(r"[Bb]ump (\S+) from (\S+) to (\S+)")
GROUP_RE = re.compile(r"[Bb]ump the (\S+) group\b.*?with (\d+) updates?")


def gh(args: list[str], retries: int = 4) -> dict:
    for attempt in range(retries):
        p = subprocess.run(["gh", *args], capture_output=True, text=True, encoding="utf-8")
        if p.returncode == 0:
            return json.loads(p.stdout)
        msg = p.stderr + p.stdout
        if "rate limit" in msg.lower() or "abuse" in msg.lower() or "502" in msg or "timeout" in msg.lower():
            time.sleep(30 * (attempt + 1))
            continue
        raise RuntimeError(msg[:500])
    raise RuntimeError("gh failed after retries")


def cmd_sample(n: int, seed: int) -> None:
    rng = random.Random(seed)
    cands: dict[str, dict] = {}
    for lang in LANGS:
        for lo, hi in STAR_BUCKETS:
            q = f"language:{lang} stars:{lo}..{hi} pushed:>2026-11-01 archived:false fork:false"
            page = rng.randint(1, 5)
            res = gh(["api", "-X", "GET", "search/repositories", "-f", f"q={q}",
                      "-f", "per_page=30", "-f", f"page={page}", "-f", "sort=updated"])
            for it in res.get("items", []):
                cands[it["full_name"]] = {"full_name": it["full_name"], "lang": lang,
                                          "stars": it["stargazers_count"], "bucket": f"{lo}-{hi}"}
            time.sleep(2.2)  # search API: 30 req/min
    names = sorted(cands)
    rng.shuffle(names)
    # keep repos that actually use Dependabot (>= 20 PRs) until n are found;
    # an existing data/repos.json is extended, never reshuffled
    keep = json.loads((DATA / "repos.json").read_text()) if (DATA / "repos.json").exists() else []
    have = {r["full_name"] for r in keep}
    for name in names:
        if name in have:
            continue
        if len(keep) >= n:
            break
        r = gh(["api", "graphql", "-f",
                f'query=query{{search(query:"repo:{name} is:pr author:app/dependabot", type:ISSUE, first:1){{issueCount}}}}'])
        cnt = r["data"]["search"]["issueCount"]
        if cnt >= 20:
            keep.append({**cands[name], "dependabot_prs": cnt})
            print(f"  {name}: {cnt}", flush=True)
            if len(keep) >= n:
                break
    DATA.mkdir(exist_ok=True)
    (DATA / "repos.json").write_text(json.dumps(keep, indent=1))
    print(f"{len(keep)} repos (of {len(names)} candidates checked in order)")


PR_QUERY = """
query($q:String!, $cursor:String) {
  search(query:$q, type:ISSUE, first:50, after:$cursor) {
    pageInfo { hasNextPage endCursor }
    nodes { ... on PullRequest {
      number title createdAt mergedAt closedAt state body
      headRefName baseRefName
      first: commits(first:1) { nodes { commit { statusCheckRollup { state
        contexts(first:60) { nodes { __typename
          ... on CheckRun { name conclusion }
          ... on StatusContext { context state } } } } } } }
      last: commits(last:1) { nodes { commit { statusCheckRollup { state } } } }
      allc: commits(first:30) { totalCount nodes { commit { authors(first:3) { nodes { user { login } name } } } } }
    } }
  }
}"""


def parse_pr(pr: dict) -> dict:
    title = pr["title"]
    body = pr.get("body") or ""
    updates = [{"dep": m[0], "from": m[1], "to": m[2]} for m in UPDATE_RE.findall(body)]
    g = GROUP_RE.search(title)
    s = SINGLE_RE.search(title)
    if not updates and s:
        updates = [{"dep": s[1], "from": s[2], "to": s[3]}]
    first = (pr["first"]["nodes"] or [{}])[0].get("commit", {}).get("statusCheckRollup") or {}
    last = (pr["last"]["nodes"] or [{}])[0].get("commit", {}).get("statusCheckRollup") or {}
    checks = []
    for c in (first.get("contexts") or {}).get("nodes", []):
        if c.get("__typename") == "CheckRun":
            checks.append([c.get("name"), c.get("conclusion")])
        elif c.get("__typename") == "StatusContext":
            checks.append([c.get("context"), c.get("state")])
    authors = []
    for n in pr["allc"]["nodes"]:
        for a in n["commit"]["authors"]["nodes"]:
            authors.append((a.get("user") or {}).get("login") or a.get("name"))
    human = [a for a in authors if a and "dependabot" not in a.lower()]
    return {
        "number": pr["number"], "title": title, "state": pr["state"],
        "created": pr["createdAt"], "merged": pr["mergedAt"], "closed": pr["closedAt"],
        "head": pr["headRefName"], "base": pr["baseRefName"],
        "group": g[1] if g else None, "group_n": int(g[2]) if g else None,
        "updates": updates,
        "ci_first": first.get("state"), "ci_last": last.get("state"), "checks_first": checks,
        "n_commits": pr["allc"]["totalCount"], "human_commits": len(human),
    }


def cmd_prs(since: str, max_prs: int) -> None:
    repos = json.loads((DATA / "repos.json").read_text())
    RAW.mkdir(parents=True, exist_ok=True)
    for r in repos:
        name = r["full_name"]
        out = RAW / (name.replace("/", "__") + ".json")
        if out.exists():
            continue
        q = f"repo:{name} is:pr author:app/dependabot created:>={since}"
        prs, cursor = [], None
        while len(prs) < max_prs:
            args = ["api", "graphql", "-f", f"query={PR_QUERY}", "-f", f"q={q}"]
            if cursor:
                args += ["-f", f"cursor={cursor}"]
            res = gh(args)["data"]["search"]
            prs += [parse_pr(p) for p in res["nodes"] if p]
            if not res["pageInfo"]["hasNextPage"]:
                break
            cursor = res["pageInfo"]["endCursor"]
        out.write_text(json.dumps({"repo": r, "since": since, "prs": prs}))
        print(f"  {name}: {len(prs)} PRs", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sample"); a.add_argument("--n", type=int, default=60); a.add_argument("--seed", type=int, default=7)
    b = sub.add_parser("prs"); b.add_argument("--since", default="2025-01-01"); b.add_argument("--max", type=int, default=500)
    args = ap.parse_args()
    if args.cmd == "sample":
        cmd_sample(args.n, args.seed)
    else:
        cmd_prs(args.since, args.max)


if __name__ == "__main__":
    sys.exit(main())
