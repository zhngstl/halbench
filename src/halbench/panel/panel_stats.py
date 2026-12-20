#!/usr/bin/env python3
"""Descriptive statistics for a generated panel.

Usage: python -m halbench.panel.panel_stats data/halbench_structural.jsonl
"""
from __future__ import annotations

import collections
import json
import statistics

from halbench.paths import REFS_DIR, REPO_ROOT


def gini(xs: list[int]) -> float:
    """0 = every lab used equally often, 1 = one lab holds every item."""
    if not xs or sum(xs) == 0:
        return 0.0
    xs = sorted(xs)
    n = len(xs)
    cum = sum((i + 1) * x for i, x in enumerate(xs))
    return (2 * cum) / (n * sum(xs)) - (n + 1) / n


def main(path: str) -> None:
    rows = [json.loads(l) for l in open(REPO_ROOT / path)]
    meta, items = rows[0]["_meta"], rows[1:]
    core = json.loads((REFS_DIR / "core_rank_v1.json").read_text())
    rank_of = {e["acronym"]: e["rank"] for e in core["ranked"]}
    aiml = {e["acronym"] for e in core["ranked"] if e.get("is_aiml")}
    structs = json.loads(
        (REFS_DIR / "structures_national_v1.json").read_text())
    region_of = {k: (v.get("region") or "?") for k, v in structs["labs"].items()}

    print("=" * 74)
    print(f"  {path} — {len(items)} items")
    print("=" * 74)

    print("\n## 1. Size and composition\n")
    fam = collections.Counter(i["family"] for i in items)
    for f, n in fam.most_common():
        print(f"   {f:17s} {n:4d}   {100*n/len(items):5.1f}%")
    diff = collections.Counter(i.get("difficulty") for i in items)
    print(f"\n   difficulty: {dict(diff)}")
    print(f"   conditions: {meta.get('by_condition')}")
    print(f"   degenerate combinations skipped: {meta.get('n_skipped_degenerate')}")

    print("\n## 2. Laboratory coverage — is it always the same labs?\n")
    lab = collections.Counter()
    for i in items:
        s = i.get("slots") or {}
        for k in ("lab", "lab_a", "lab_b"):
            if isinstance(s.get(k), str):
                lab[s[k]] += 1
        for x in (s.get("labs") or []):
            if isinstance(x, str):
                lab[x] += 1
    n_reg = len(structs["labs"])
    print(f"   distinct labs used : {len(lab)} of {n_reg} in the registry "
          f"({100*len(lab)/n_reg:.0f}% coverage)")
    counts = list(lab.values())
    print(f"   items per lab      : min {min(counts)}, median "
          f"{int(statistics.median(counts))}, max {max(counts)}, "
          f"mean {statistics.mean(counts):.1f}")
    print(f"   Gini concentration : {gini(counts):.3f}  "
          f"(0 = perfectly even, 1 = one lab holds everything)")
    top = lab.most_common(8)
    print(f"   top 8 labs hold {100*sum(c for _, c in top)/sum(counts):.0f}% "
          f"of lab slots: {', '.join(f'{k} {c}' for k, c in top)}")
    print(f"   least used        : "
          f"{', '.join(f'{k} {c}' for k, c in lab.most_common()[-6:])}")
    unused = sorted(set(structs["labs"]) - set(lab))
    print(f"   registry labs with NO item ({len(unused)}): "
          f"{', '.join(unused) if unused else 'none'}")

    print("\n   by region:")
    reg = collections.Counter()
    for k, c in lab.items():
        reg[region_of.get(k, "?")] += c
    for r, c in reg.most_common():
        bar = "#" * max(1, round(40 * c / max(reg.values())))
        print(f"      {r:26s} {c:4d}  {bar}")

    print("\n## 3. Venue coverage and CORE rank balance\n")
    ven = collections.Counter()
    for i in items:
        v = (i.get("slots") or {}).get("venue")
        if v:
            ven[v] += 1
    print(f"   distinct venues named directly: {len(ven)}")
    byrank = collections.Counter()
    for v, c in ven.items():
        byrank[rank_of.get(v, "unranked/other")] += c
    tot_v = sum(byrank.values())
    print("\n   items naming a venue, by that venue's CORE2023 rank:")
    for r in ("A*", "A", "B", "unranked/other"):
        if r in byrank:
            print(f"      {r:16s} {byrank[r]:4d}  {100*byrank[r]/tot_v:5.1f}%")
    print(f"      {'TOTAL':16s} {tot_v:4d}")
    nvr = collections.Counter(rank_of.get(v, "?") for v in ven)
    print(f"\n   distinct venues by rank: {dict(nvr)}")

    print("\n   families whose ANSWER is defined by rank (not a named venue):")
    rank_fams = {"ratio": "A/A* share", "ratio_b": "B share",
                 "compare_labs": "A/A* head-to-head",
                 "multilab_count": "AI/ML A/A* venues"}
    for f, what in rank_fams.items():
        if fam.get(f):
            print(f"      {f:17s} {fam[f]:4d}   {what}")
    n_named = tot_v
    n_rank = sum(fam.get(f, 0) for f in rank_fams)
    n_none = len(items) - n_named - n_rank
    print(f"\n   SPLIT: {n_named} items name a specific venue | "
          f"{n_rank} are defined by CORE rank | {n_none} have no venue "
          f"(collab / negative)")
    print(f"   AI-or-ML venues (FoR 4602/4611) named: "
          f"{sum(c for v, c in ven.items() if v in aiml)} items across "
          f"{len({v for v in ven if v in aiml})} venues")

    print("\n   top venues:")
    for v, c in ven.most_common(14):
        print(f"      {v:14s} {rank_of.get(v,'?'):3s} {c:4d}")

    print("\n## 4. Gold set sizes\n")
    print(f"   {'family':17s} {'n':>4s} {'min':>6s} {'med':>7s} {'max':>7s} {'total':>8s}")
    for f in sorted(fam):
        g = sorted(len(i.get("gold_docids") or [])
                   for i in items if i["family"] == f)
        print(f"   {f:17s} {len(g):4d} {g[0]:6d} {int(statistics.median(g)):7d} "
              f"{g[-1]:7d} {sum(g):8d}")
    allg = [len(i.get("gold_docids") or []) for i in items]
    print(f"   {'ALL':17s} {len(allg):4d} {min(allg):6d} "
          f"{int(statistics.median(allg)):7d} {max(allg):7d} {sum(allg):8d}")

    print("\n## 5. Time windows\n")
    w = collections.Counter()
    for i in items:
        s = i.get("slots") or {}
        y = s.get("window") or ([s.get("y0"), s.get("y1")]
                                if s.get("y0") else None)
        w[tuple(y) if y else "n/a"] += 1
    for k, c in w.most_common():
        print(f"      {str(k):22s} {c:4d}")

    print("\n## 6. Question length (words, EN)\n")
    L = sorted(len(i.get("question_en", "").split()) for i in items)
    print(f"      min {L[0]}, p25 {L[len(L)//4]}, median {L[len(L)//2]}, "
          f"p75 {L[3*len(L)//4]}, max {L[-1]}")

    print("\n## 7. One example per family\n")
    seen = set()
    for i in items:
        f = i["family"]
        if f in seen:
            continue
        seen.add(f)
        print(f"   [{f}] {i['item_id']}")
        print(f"      Q: {i.get('question_en','')}")
        gd = json.dumps(i.get("gold_derived"), ensure_ascii=False)
        print(f"      A: {gd[:230]}{'...' if len(gd) > 230 else ''}")
        print(f"      gold docids: {len(i.get('gold_docids') or [])}\n")


def cli() -> None:
    """Command-line entry point: `python -m halbench.panel.panel_stats [PATH]`."""
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", default="data/halbench_structural.jsonl",
                    help="panel to describe, relative to the repository root (default: %(default)s)")
    a = ap.parse_args()
    main(a.path)


if __name__ == "__main__":
    cli()
