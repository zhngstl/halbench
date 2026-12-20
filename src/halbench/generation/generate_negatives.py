#!/usr/bin/env python3
"""Add genuine L2 and L3 negative controls to a candidate panel.

The empty answer is guaranteed by a deliberately fabricated venue title.  The
retrieval depth is nevertheless real: L2 must first discover a leading author,
while L3 must first discover a data-dependent author cohort and then query once
per author.  These controls are diagnostic and never belong to headline
accuracy.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from halbench.core import oracle_steps
from halbench.core import time_regimes as vtime
from halbench.core.panel_io import load_panel
from halbench.generation import generate as g
from halbench.generation.question_policy import exact_topic_en, exact_topic_fr, topic_fr
from halbench.paths import REPO_ROOT

SEED = "halbench-negative-controls"
FABRICATED_VENUES = (
    "International Conference on Results That Do Not Exist",
    "Symposium on Imaginary Advances in Computing",
    "Workshop on Nonexistent Methods and Applications",
)


def _rank(item: dict[str, Any], level: str) -> str:
    return hashlib.sha256(
        f"{SEED}\0{level}\0{item['item_id']}".encode("utf-8")).hexdigest()


def _sources(items: list[dict[str, Any]], family: str,
             level: str) -> list[dict[str, Any]]:
    pool = [item for item in items
            if item.get("family") == family
            and item.get("item_class", "O") == "O"
            and item.get("gold_docids")
            and oracle_steps.classify(item) == level]
    chosen: list[dict[str, Any]] = []
    topics: set[str] = set()
    time_counts: dict[str, int] = {}
    remaining = list(pool)
    while len(chosen) < 3:
        eligible = [item for item in remaining
                    if (str((item.get("slots") or {}).get("topic") or "")
                        not in topics)
                    and (item.get("slots") or {}).get("topic")]
        if not eligible:
            break
        item = min(eligible, key=lambda row: (
            time_counts.get(vtime.signature(row), 0), _rank(row, level)))
        chosen.append(item)
        remaining.remove(item)
        topics.add(str((item.get("slots") or {})["topic"]))
        sig = vtime.signature(item)
        time_counts[sig] = time_counts.get(sig, 0) + 1
    if len(chosen) == 3:
        return chosen
    raise ValueError(f"only {len(chosen)} distinct {family}/{level} sources")


def l2_control(source: dict[str, Any], venue: str, index: int) -> dict[str, Any]:
    slots = source["slots"]
    topic, y0, y1 = slots["topic"], slots["y0"], slots["y1"]
    first = copy.deepcopy(source["oracle"]["steps"][0])
    top_author = source["oracle"]["resolved"]["top_author"]
    oracle = {
        "kind": "chain",
        "negative_control": True,
        "steps": [
            first,
            {"consumes": [first["produces"]], "produces": "docids",
             "op": "docid_set", "venue_forms": [venue],
             "fq_template": [
                 g.ANCHOR_FQ, "docType_s:COMM",
                 f'authFullName_s:"{top_author}"', g.year_clause(y0, y1),
                 g.venue_clause([venue])]},
        ],
        "resolved": {"top_author": top_author,
                     "source_item_id": source["item_id"],
                     "fabricated_venue": venue},
    }
    en = (
        f"First identify the author with the most conference papers on {topic} "
        f"between {y0} and {y1}. Did that author publish any conference paper "
        f"at “{venue}” during the same period? List any such papers; if there "
        f"are none, say so explicitly. {exact_topic_en(topic)}")
    fr = (
        f"Identifiez d'abord l'auteur ayant publié le plus de communications "
        f"sur {topic_fr(topic)} entre {y0} et {y1}. Cet auteur a-t-il publié une "
        f"communication à « {venue} » durant la même période ? Listez les "
        f"éventuelles communications ; s'il n'y en a aucune, indiquez-le "
        f"explicitement. {exact_topic_fr(topic)}")
    return g.make_item(
        f"neg-l2-discovered-author-fabricated-venue-{index}", "negative",
        en, fr, oracle, set(),
        {"count": 0, "expected": "empty set by construction",
         "derived_substitute": False, "negative_level": "L2",
         "source_item_id": source["item_id"],
         "why": "the downstream venue title is deliberately fabricated",
         "scoring": "diagnostic exact-set match; excluded from headline accuracy"},
        2, 0, source["ref_versions"],
        {"negative_kind": "discovered_author_fabricated_venue",
         "topic": topic, "venue_literal": venue, "y0": y0, "y1": y1},
        disclose=False, semantic=True)


def l3_control(source: dict[str, Any], venue: str, index: int) -> dict[str, Any]:
    slots = source["slots"]
    topic = slots["topic"]
    recent = slots.get("recent") or [slots["y0"], slots["y1"]]
    minimum = slots.get("min_papers", 3)
    first = copy.deepcopy(source["oracle"]["steps"][0])
    authors = list(source["oracle"]["resolved"]["authors_considered"])
    oracle = {
        "kind": "chain",
        "negative_control": True,
        "steps": [
            first,
            {"consumes": [first["produces"]], "produces": "docids",
             "op": "docid_set_union", "loop_over_result": True,
             "venue_forms": [venue],
             "fq_template": list(first["fq"]) + [
                 'authFullName_s:"{author}"', g.venue_clause([venue])]},
        ],
        "resolved": {"authors_considered": authors,
                     "source_item_id": source["item_id"],
                     "fabricated_venue": venue},
    }
    en = (
        f"Consider every author with at least {minimum} conference papers on "
        f"{topic} in {recent[0]}–{recent[1]}. Which of them published a paper at "
        f"“{venue}” during that period? List any such papers; if there are none, "
        f"say so explicitly. {exact_topic_en(topic)}")
    fr = (
        f"Considérez tous les auteurs ayant au moins {minimum} communications "
        f"sur {topic_fr(topic)} entre {recent[0]} et {recent[1]}. Lesquels ont "
        f"publié une communication à « {venue} » durant cette période ? "
        f"Listez les éventuelles communications ; s'il n'y en a aucune, "
        f"indiquez-le explicitement. {exact_topic_fr(topic)}")
    return g.make_item(
        f"neg-l3-author-cohort-fabricated-venue-{index}", "negative",
        en, fr, oracle, set(),
        {"count": 0, "expected": "empty set by construction",
         "derived_substitute": False, "negative_level": "L3",
         "source_item_id": source["item_id"],
         "n_authors_considered": len(authors),
         "why": "the per-author downstream venue title is deliberately fabricated",
         "scoring": "diagnostic exact-set match; excluded from headline accuracy"},
        1 + len(authors), 0, source["ref_versions"],
        {"negative_kind": "author_cohort_fabricated_venue",
         "topic": topic, "venue_literal": venue,
         "y0": recent[0], "y1": recent[1], "recent": list(recent),
         "min_papers": minimum, "n_authors": len(authors)},
        disclose=False, semantic=True)


def build(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    l2 = _sources(items, "topic_top_author", "L2")
    l3 = _sources(items, "topic_author_cross_period", "L3")
    made = [l2_control(source, FABRICATED_VENUES[n], n + 1)
            for n, source in enumerate(l2)]
    made.extend(l3_control(source, FABRICATED_VENUES[n], n + 1)
                for n, source in enumerate(l3))
    assert [oracle_steps.classify(item) for item in made] == [
        "L2", "L2", "L2", "L3", "L3", "L3"]
    return made


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", required=True)
    args = ap.parse_args()
    path = Path(args.panel)
    if not path.is_absolute():
        path = REPO_ROOT / path
    meta, items = load_panel(path)
    made = build(items)
    have = {item["item_id"] for item in items}
    fresh = [item for item in made if item["item_id"] not in have]
    items.extend(fresh)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    tmp.replace(path)
    print(f"appended {len(fresh)} L2/L3 negative controls -> {path.name}")
    for item in made:
        print(f"  [{item['oracle_steps']}] {item['item_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
