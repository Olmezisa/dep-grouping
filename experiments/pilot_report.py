"""Pilot statistics over data/raw/*.json -> results/pilot.md

Answers the go/no-go questions of plan-depgroup.md: how often do Dependabot PRs fail CI,
does it depend on semver type, and do grouped PRs fail about as often as independence predicts?
"""
from __future__ import annotations

import json
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAIL = {"FAILURE", "ERROR"}


def semver_kind(a: str, b: str) -> str:
    pa = [int(x) for x in re.findall(r"\d+", a)[:3]]
    pb = [int(x) for x in re.findall(r"\d+", b)[:3]]
    if not pa or not pb:
        return "other"
    pa += [0] * (3 - len(pa)); pb += [0] * (3 - len(pb))
    if pb[0] != pa[0]:
        return "major"
    if pb[1] != pa[1]:
        return "minor"
    return "patch"


def main() -> None:
    files = sorted((ROOT / "data" / "raw").glob("*.json"))
    rows, per_repo = [], {}
    for f in files:
        d = json.loads(f.read_text())
        prs = [p for p in d["prs"] if p["ci_first"] in FAIL | {"SUCCESS"}]
        per_repo[d["repo"]["full_name"]] = (len(d["prs"]), len(prs))
        for p in prs:
            p["repo"] = d["repo"]["full_name"]
            p["fail"] = p["ci_first"] in FAIL
            rows.append(p)
    single = [p for p in rows if not p["group"] and len(p["updates"]) == 1]
    grouped = [p for p in rows if p["group"] and len(p["updates"]) >= 2]

    out = ["# Pilot: Dependabot PR'ları ve CI sonuçları", ""]
    out.append(f"- repo: {len(files)}; CI sonucu olan PR: {len(rows)} "
               f"(tüm PR: {sum(a for a, _ in per_repo.values())})")
    out.append(f"- CI'si olan repo: {sum(1 for a, b in per_repo.values() if b > 0)}")
    out.append(f"- tekil PR: {len(single)}, grup PR: {len(grouped)}, "
               f"grup PR'lı repo: {len({p['repo'] for p in grouped})}")
    fr = lambda xs: 100 * sum(p['fail'] for p in xs) / max(1, len(xs))
    out.append(f"- ilk commit CI başarısız: tümü %{fr(rows):.1f}, tekil %{fr(single):.1f}, grup %{fr(grouped):.1f}")
    hum = [p for p in rows if p["human_commits"] > 0]
    out.append(f"- insan commit'i eklenmiş PR: %{100*len(hum)/max(1,len(rows)):.1f}")
    st_ = Counter(p["state"] for p in rows)
    out.append(f"- durum: {dict(st_)}")
    merged_fail = [p for p in rows if p["fail"] and p["state"] == "MERGED"]
    out.append(f"- başarısız olup yine de birleştirilen: {len(merged_fail)} "
               f"(ana dal/flaky gürültüsü işareti)")

    # by semver kind (single PRs)
    kinds = defaultdict(list)
    for p in single:
        u = p["updates"][0]
        kinds[semver_kind(u["from"], u["to"])].append(p)
    out += ["", "## Tekil PR'larda semver türüne göre başarısızlık", "", "| tür | n | başarısız % |", "|---|---|---|"]
    for k in ("patch", "minor", "major", "other"):
        out.append(f"| {k} | {len(kinds[k])} | {fr(kinds[k]):.1f} |")

    # per-repo failure-rate spread
    by_repo = defaultdict(list)
    for p in single:
        by_repo[p["repo"]].append(p)
    rates = [fr(v) for v in by_repo.values() if len(v) >= 10]
    if rates:
        out += ["", f"## Repo başına tekil başarısızlık oranı (n>=10 olan {len(rates)} repo)",
                f"medyan %{st.median(rates):.1f}, min %{min(rates):.1f}, max %{max(rates):.1f}; "
                f"%0 olan: {sum(r == 0 for r in rates)}, %50 üstü: {sum(r > 50 for r in rates)}"]

    # independence check: grouped PRs vs prediction from same-repo single PRs by kind
    pred, obs = [], []
    for g in grouped:
        rs = [p for p in by_repo.get(g["repo"], [])]
        if len(rs) < 10:
            continue
        rate_k = {}
        for k in ("patch", "minor", "major", "other"):
            ks = [p for p in rs if semver_kind(p["updates"][0]["from"], p["updates"][0]["to"]) == k]
            rate_k[k] = (sum(p["fail"] for p in ks) + 1) / (len(ks) + 2)  # Laplace
        q = 1.0
        for u in g["updates"]:
            q *= 1 - rate_k[semver_kind(u["from"], u["to"])]
        pred.append(1 - q); obs.append(g["fail"])
    if pred:
        out += ["", "## Bağımsızlık kontrolü (grup PR'ları, aynı repodaki tekil oranlarla)",
                f"{len(pred)} grup PR: tahmin edilen ortalama başarısızlık %{100*st.mean(pred):.1f}, "
                f"gözlenen %{100*st.mean(obs):.1f}",
                f"grup boyutu medyan {st.median([len(g['updates']) for g in grouped]):.0f}, "
                f"max {max(len(g['updates']) for g in grouped)}"]

    out += ["", "## Repo listesi (tüm PR / CI sonucu olan)", ""]
    out += [f"- {k}: {a} / {b}" for k, (a, b) in sorted(per_repo.items())]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "pilot.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out[:40]))


if __name__ == "__main__":
    main()
