#!/usr/bin/env python3
"""Additional Class-O families with genuine result-dependent structure.

These builders exist to increase semantic family diversity, not merely item
count. L2 discovers one filter value before fetching the answer. L3 loops over
a data-dependent cohort. Every emitted item retains the ordinary volume,
margin, identity, anchor, and oracle-budget guards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from halbench.core import hal
from halbench.core import time_regimes as vtime
from halbench.core.panel_io import load_panel
from halbench.core.schema import ANCHOR_PROSE_EN
from halbench.generation import generate as g
from halbench.generation.generate_l2l3 import (
    BAD_VENUES,
    IDENTITY_CAVEAT_EN,
    author_clause,
    base_fq,
    forms_present,
)
from halbench.generation.generate_topic_families import (
    H_TOPICS,
    TOPICS,
    facet_authors,
    topic_base,
    topic_prose,
)
from halbench.paths import OUTPUTS_DIR, REPO_ROOT

YEAR_FIELD = "producedDateY_i"
LAB_FIELD = "labStructId_i"
MIN_GOLD = g.MIN_GOLD_PER_ITEM
MIN_MARGIN = 2


def _slug(value: str) -> str:
    return (value.lower().replace(" ", "-").replace("/", "-")
            .replace("'", ""))


def _vary_surface(item: dict) -> dict:
    """Apply one of four deterministic, meaning-preserving surface forms."""
    variant = int(hashlib.sha256(item["item_id"].encode()).hexdigest()[:8], 16) % 4
    item["surface_form_variant"] = f"structural-{variant}"
    if variant == 0:
        return item
    substitutions = {
        1: [
            ("Between ", "Across ", "Entre ", "Sur la période "),
            ("During ", "Across ", "Entre ", "Sur la période "),
            ("Consider every author", "Take every author",
             "Parmi tous les auteurs", "Considérer tous les auteurs"),
            ("Among all authors", "Looking at all authors",
             "Parmi les auteurs", "En examinant les auteurs"),
        ],
        2: [
            ("List the papers", "Return the papers",
             "Lister les communications", "Rapporter les communications"),
            ("Return all", "List all", "Rapporter toutes", "Lister toutes"),
            ("Return their", "List their", "Rapporter leurs", "Lister leurs"),
            ("Return those", "Report those", "Rapporter leurs", "Donner leurs"),
        ],
        3: [
            ("in which year did HAL record the most",
             "what was HAL’s peak year for", "quelle année compte le plus de",
             "quelle a été l’année de pointe pour les"),
            ("most productive at", "busiest at", "la plus productive pour",
             "la plus active pour"),
            ("Which of them also published", "Identify those who also published",
             "lesquels avaient déjà publié", "identifier ceux qui avaient déjà publié"),
            ("which appear with", "identify those appearing with",
             "lesquels apparaissent avec", "identifier ceux qui apparaissent avec"),
        ],
    }
    en, fr = item["question_en"], item.get("question_fr") or ""
    before = en
    for en_old, en_new, fr_old, fr_new in substitutions[variant]:
        en = en.replace(en_old, en_new)
        fr = fr.replace(fr_old, fr_new)
    if en == before:
        en = "Using the stated HAL rule, " + en[0].lower() + en[1:]
        if fr:
            fr = "En appliquant la règle HAL indiquée, " + fr[0].lower() + fr[1:]
    item["question_en"] = en
    if fr:
        item["question_fr"] = fr
    return item


def _ranked_years(fq: list[str], y0: int, y1: int) -> list[tuple[int, int]]:
    pairs = hal.facet({"q": "*:*", "fq": fq}, YEAR_FIELD, limit=80)
    years = [(int(y), n) for y, n in pairs
             if str(y).isdigit() and y0 <= int(y) <= y1]
    return sorted(years, key=lambda pair: (-pair[1], pair[0]))


def _winner(years: list[tuple[int, int]]) -> tuple[int, int, int] | None:
    if len(years) < 2:
        return None
    (year, n_top), (_runner_year, n_second) = years[:2]
    if n_top - n_second < MIN_MARGIN:
        return None
    return year, n_top, n_second


def build_topic_peak_year(topic: str, y0: int, y1: int,
                          ref_versions: dict) -> tuple[dict | None, dict]:
    base = topic_base(topic, y0, y1)
    years = _ranked_years(base, y0, y1)
    win = _winner(years)
    if win is None:
        return None, {"reason": f"{topic}: no unique year margin >= {MIN_MARGIN}"}
    year, n_top, n_second = win
    ids, calls = g.plain_docids(base + [g.year_clause(year, year)])
    if len(ids) < MIN_GOLD:
        return None, {"reason": f"{topic}/{year}: gold {len(ids)} < {MIN_GOLD}"}
    oracle = {
        "kind": "chain",
        "steps": [
            {"produces": "peak_year", "op": "facet_argmax",
             "field": YEAR_FIELD, "fq": base,
             "tie_margin_required": MIN_MARGIN},
            {"consumes": ["peak_year"], "produces": "docids",
             "op": "docid_set"},
        ],
        "resolved": {"peak_year": year, "n_top": n_top,
                     "n_second": n_second, "margin": n_top - n_second},
    }
    en = (f"Between {y0} and {y1}, in which year did HAL record the most "
          f"conference papers on {topic}? List the papers from that peak year "
          f"and give their docids and count. {topic_prose(topic)} "
          f"{ANCHOR_PROSE_EN}")
    fr = (f"Entre {y0} et {y1}, quelle année compte le plus de communications "
          f"sur {topic} dans HAL ? Lister les communications de cette année, "
          f"avec leurs docids et leur nombre.")
    item = g.make_item(
        f"topic-peak-year-{_slug(topic)}-{y0}_{y1}-idsheld-semantic",
        "topic_peak_year", en, fr, oracle, ids,
        {"count": len(ids), "peak_year": year, "n_top": n_top,
         "runner_up_n": n_second}, calls + 1, 0, ref_versions,
        {"topic": topic, "y0": y0, "y1": y1, "peak_year": year},
        disclose=False, semantic=True)
    return item, {}


def build_lab_venue_peak_year(lab: str, lv: dict, venue: str, vv: dict,
                              y0: int, y1: int,
                              ref_versions: dict) -> tuple[dict | None, dict]:
    base = base_fq(lv["struct_ids"], y0, y1)
    present = forms_present(base, vv["forms"])
    if not present:
        return None, {"reason": "venue absent from lab output"}
    scoped = base + [g.venue_clause(present)]
    years = _ranked_years(scoped, y0, y1)
    win = _winner(years)
    if win is None:
        return None, {"reason": "no unique peak year with a stable margin"}
    year, n_top, n_second = win
    ids, calls = g.plain_docids(scoped + [g.year_clause(year, year)])
    if len(ids) < MIN_GOLD:
        return None, {"reason": f"gold {len(ids)} < {MIN_GOLD}"}
    city = lv.get("city")
    label = f"{lab} ({city})" if lv.get("acronym_ambiguous") and city else lab
    oracle = {
        "kind": "chain", "venue_field": g.VENUE_FIELD,
        "steps": [
            {"produces": "peak_year", "op": "facet_argmax",
             "field": YEAR_FIELD, "fq": scoped,
             "tie_margin_required": MIN_MARGIN},
            {"consumes": ["peak_year"], "produces": "docids",
             "op": "docid_set"},
        ],
        "resolved": {"peak_year": year, "n_top": n_top,
                     "n_second": n_second, "margin": n_top - n_second,
                     "venue_forms": present},
    }
    en = (f"During {y0}–{y1}, which year was {label}'s most productive at "
          f"{venue}? Return all of that laboratory's {venue} papers from the "
          f"winning year, with docids and count. {ANCHOR_PROSE_EN}")
    fr = (f"Entre {y0} et {y1}, quelle année a été la plus productive pour "
          f"{label} à {venue} ? Rapporter toutes les communications de cette "
          f"année, avec leurs docids et leur nombre.")
    item = g.make_item(
        f"lab-venue-peak-{_slug(lab)}-{_slug(venue)}-{y0}_{y1}"
        f"-idsheld-semantic", "lab_venue_peak_year", en, fr, oracle, ids,
        {"count": len(ids), "peak_year": year, "n_top": n_top,
         "runner_up_n": n_second}, calls + 2, 1, ref_versions,
        {"lab": lab, "struct_ids": lv["struct_ids"], "venue": venue,
         "y0": y0, "y1": y1, "peak_year": year,
         "n_venue_forms": len(present)}, disclose=False, semantic=True)
    return item, {}


def build_topic_lab_cross_period(topic: str, lab: str, lv: dict,
                                 ref_versions: dict,
                                 recent=(2020, 2024), earlier=(2015, 2019),
                                 min_papers=2) -> tuple[dict | None, dict]:
    lab_clause = g.struct_clause(lv["struct_ids"])
    current = topic_base(topic, *recent, [lab_clause])
    authors = [(a, n) for a, n in facet_authors(current) if n >= min_papers]
    calls = 1
    if not (4 <= len(authors) <= 20):
        return None, {"reason": f"{len(authors)} current authors outside 4-20"}
    persistent: list[str] = []
    evidence: list[dict] = []
    for author, n_current in authors:
        n_earlier = g.plain_count(
            topic_base(topic, *earlier, [author_clause(author)]))
        calls += 1
        evidence.append({"author": author, "n_current_at_lab": n_current,
                         "n_earlier_any_affiliation": n_earlier})
        if n_earlier:
            persistent.append(author)
    if not persistent:
        return None, {"reason": "no author has earlier topic output"}
    gold: set[str] = set()
    for author in persistent:
        ids, n_calls = g.plain_docids(current + [author_clause(author)])
        gold |= ids
        calls += n_calls
    if len(gold) < MIN_GOLD:
        return None, {"reason": f"gold {len(gold)} < {MIN_GOLD}"}
    oracle = {
        "kind": "chain", "topic": topic,
        "steps": [
            {"produces": "current_authors", "op": "facet",
             "field": "authFullName_s", "fq": current,
             "min_count": min_papers},
            {"consumes": ["current_authors"], "produces": "persistent",
             "op": "count_per_element", "loop_over_result": True},
            {"consumes": ["persistent"], "produces": "docids",
             "op": "docid_set_union", "loop_over_result": True},
        ],
        "resolved": {"authors_considered": [a for a, _ in authors],
                     "persistent": persistent, "evidence": evidence},
    }
    en = (f"Consider every author with at least {min_papers} {lab} conference "
          f"papers on {topic} in {recent[0]}–{recent[1]}. Which also published "
          f"a conference paper on that topic during {earlier[0]}–{earlier[1]}, "
          f"with any affiliation? Return their {lab} papers from the recent "
          f"period, with docids and count. {topic_prose(topic)} "
          f"{IDENTITY_CAVEAT_EN} {ANCHOR_PROSE_EN}")
    fr = (f"Parmi les auteurs ayant au moins {min_papers} communications de "
          f"{lab} sur {topic} en {recent[0]}–{recent[1]}, lesquels avaient déjà "
          f"publié sur ce thème en {earlier[0]}–{earlier[1]} ? Rapporter leurs "
          f"communications récentes de {lab}.")
    item = g.make_item(
        f"topic-lab-cross-period-{_slug(lab)}-{_slug(topic)}-"
        f"{earlier[0]}_{recent[1]}-min{min_papers}-idsheld-semantic",
        "topic_lab_cross_period", en, fr, oracle, gold,
        {"count": len(gold), "n_authors_considered": len(authors),
         "n_persistent": len(persistent), "persistent_authors": persistent},
        calls, 1, ref_versions,
        {"topic": topic, "lab": lab, "struct_ids": lv["struct_ids"],
         "y0": earlier[0], "y1": recent[1], "earlier": list(earlier),
         "recent": list(recent), "n_authors": len(authors),
         "min_papers": min_papers},
        disclose=False, semantic=True)
    return item, {}


def build_topic_author_cross_period(topic: str, ref_versions: dict,
                                    recent=(2020, 2024), earlier=(2015, 2019),
                                    min_papers=3) -> tuple[dict | None, dict]:
    """Recent topic authors who also have earlier output on the same topic."""
    current = topic_base(topic, *recent)
    authors = [(a, n) for a, n in facet_authors(current) if n >= min_papers]
    calls = 1
    if not (4 <= len(authors) <= 20):
        return None, {"reason": f"{len(authors)} recent authors outside 4-20"}
    persistent: list[str] = []
    evidence: list[dict] = []
    for author, n_current in authors:
        n_earlier = g.plain_count(
            topic_base(topic, *earlier, [author_clause(author)]))
        calls += 1
        evidence.append({"author": author, "n_recent": n_current,
                         "n_earlier": n_earlier})
        if n_earlier:
            persistent.append(author)
    if not persistent:
        return None, {"reason": "no author has earlier topic output"}
    gold: set[str] = set()
    for author in persistent:
        ids, n_calls = g.plain_docids(current + [author_clause(author)])
        gold |= ids
        calls += n_calls
    if len(gold) < MIN_GOLD:
        return None, {"reason": f"gold {len(gold)} < {MIN_GOLD}"}
    oracle = {
        "kind": "chain", "topic": topic,
        "steps": [
            {"produces": "recent_authors", "op": "facet",
             "field": "authFullName_s", "fq": current,
             "min_count": min_papers},
            {"consumes": ["recent_authors"], "produces": "persistent",
             "op": "count_per_element", "loop_over_result": True},
            {"consumes": ["persistent"], "produces": "docids",
             "op": "docid_set_union", "loop_over_result": True},
        ],
        "resolved": {"authors_considered": [a for a, _ in authors],
                     "persistent": persistent, "evidence": evidence},
    }
    en = (f"Consider every author with at least {min_papers} conference papers "
          f"on {topic} in {recent[0]}–{recent[1]}. Which of them also published "
          f"a conference paper on that topic during {earlier[0]}–{earlier[1]}? "
          f"Return those authors' recent topic papers, with docids and count. "
          f"{topic_prose(topic)} {IDENTITY_CAVEAT_EN} {ANCHOR_PROSE_EN}")
    fr = (f"Parmi tous les auteurs ayant au moins {min_papers} communications "
          f"sur {topic} en {recent[0]}–{recent[1]}, lesquels avaient déjà publié "
          f"sur ce thème en {earlier[0]}–{earlier[1]} ? Rapporter leurs "
          f"communications récentes sur le thème.")
    item = g.make_item(
        f"topic-author-cross-period-{_slug(topic)}-{earlier[0]}_"
        f"{recent[1]}-min{min_papers}-idsheld-semantic",
        "topic_author_cross_period", en, fr, oracle, gold,
        {"count": len(gold), "n_authors_considered": len(authors),
         "n_persistent": len(persistent), "persistent_authors": persistent},
        calls, 0, ref_versions,
        {"topic": topic, "y0": earlier[0], "y1": recent[1],
         "earlier": list(earlier), "recent": list(recent),
         "n_authors": len(authors), "min_papers": min_papers},
        disclose=False, semantic=True)
    return item, {}


def build_topic_author_cross_lab(topic: str, y0: int, y1: int,
                                 labs_by_id: dict[str, dict],
                                 ref_versions: dict,
                                 min_papers=3) -> tuple[dict | None, dict]:
    base = topic_base(topic, y0, y1)
    authors = [(a, n) for a, n in facet_authors(base) if n >= min_papers]
    calls = 1
    if not (4 <= len(authors) <= 20):
        return None, {"reason": f"{len(authors)} authors outside 4-20"}
    multi: list[str] = []
    evidence: list[dict] = []
    for author, n_topic in authors:
        pairs = hal.facet({"q": "*:*", "fq": base + [author_clause(author)]},
                          LAB_FIELD, limit=200)
        calls += 1
        labs = sorted({labs_by_id[sid]["acronym"] for sid, _ in pairs
                       if sid in labs_by_id})
        evidence.append({"author": author, "n_topic": n_topic,
                         "registered_labs": labs})
        if len(labs) >= 2:
            multi.append(author)
    if not multi:
        return None, {"reason": "no author appears with two registered labs"}
    gold: set[str] = set()
    for author in multi:
        ids, n_calls = g.plain_docids(base + [author_clause(author)])
        gold |= ids
        calls += n_calls
    if len(gold) < MIN_GOLD:
        return None, {"reason": f"gold {len(gold)} < {MIN_GOLD}"}
    oracle = {
        "kind": "chain", "topic": topic,
        "steps": [
            {"produces": "authors", "op": "facet",
             "field": "authFullName_s", "fq": base,
             "min_count": min_papers},
            {"consumes": ["authors"], "produces": "multi_lab_authors",
             "op": "facet_per_element", "field": LAB_FIELD,
             "loop_over_result": True},
            {"consumes": ["multi_lab_authors"], "produces": "docids",
             "op": "docid_set_union", "loop_over_result": True},
        ],
        "resolved": {"authors_considered": [a for a, _ in authors],
                     "multi_lab_authors": multi, "evidence": evidence},
    }
    en = (f"Among all authors with at least {min_papers} conference papers on "
          f"{topic} between {y0} and {y1}, which appear with at least two "
          f"different registered French laboratories across those papers? "
          f"Return their topic papers with docids and count. "
          f"{topic_prose(topic)} {IDENTITY_CAVEAT_EN} {ANCHOR_PROSE_EN}")
    fr = (f"Parmi les auteurs ayant au moins {min_papers} communications sur "
          f"{topic} entre {y0} et {y1}, lesquels apparaissent avec au moins "
          f"deux laboratoires français enregistrés ? Rapporter leurs "
          f"communications sur ce thème.")
    item = g.make_item(
        f"topic-author-cross-lab-{_slug(topic)}-{y0}_{y1}-min{min_papers}"
        f"-idsheld-semantic",
        "topic_author_cross_lab", en, fr, oracle, gold,
        {"count": len(gold), "n_authors_considered": len(authors),
         "n_multi_lab": len(multi), "multi_lab_authors": multi},
        calls, 0, ref_versions,
        {"topic": topic, "y0": y0, "y1": y1,
         "n_authors": len(authors), "min_papers": min_papers},
        disclose=False, semantic=True)
    return item, {}


def build_all(ref_versions: dict, venues: dict, labs: dict,
              labs_by_id: dict[str, dict], caps: dict[str, int]):
    made: list[dict] = []
    skipped: list[dict] = []
    counts: Counter[str] = Counter()

    def emit(result, family: str, context: dict) -> bool:
        item, why = result
        if item is None:
            skipped.append({"family": family, **context, **why})
            return False
        item = _vary_surface(item)
        made.append(item)
        counts[family] += 1
        print(f"  [{item['oracle_steps']}] {item['item_id']}", flush=True)
        return True

    topics = list(dict.fromkeys(H_TOPICS + TOPICS))
    for topic in topics:
        if counts["topic_peak_year"] >= caps["topic_peak_year"]:
            break
        for window in vtime.ordered(vtime.O_WINDOWS, "topic_peak_year", topic):
            if emit(build_topic_peak_year(topic, *window, ref_versions),
                    "topic_peak_year", {"topic": topic, "window": window}):
                break

    lab_order = sorted(labs, key=lambda k: -labs[k].get("n_comm_anchored", 0))
    venue_order = [v for v in sorted(
        venues, key=lambda k: -len(venues[k]["forms"])) if v not in BAD_VENUES]
    for lab in lab_order:
        if counts["lab_venue_peak_year"] >= caps["lab_venue_peak_year"]:
            break
        for venue in venue_order[:50]:
            window = vtime.choose(
                vtime.O_WINDOWS, "lab_venue_peak_year", lab, venue)
            if emit(build_lab_venue_peak_year(
                    lab, labs[lab], venue, venues[venue], *window,
                    ref_versions), "lab_venue_peak_year",
                    {"lab": lab, "venue": venue, "window": window}):
                break

    used_cross_labs: Counter[str] = Counter()
    used_cross_topics: Counter[str] = Counter()
    lab_cross_cap = min(caps["topic_lab_cross_period"], 16)
    for topic in topics:
        for lab in lab_order:
            if counts["topic_lab_cross_period"] >= lab_cross_cap:
                break
            if used_cross_labs[lab] >= 2 or used_cross_topics[topic] >= 3:
                continue
            done = False
            assigned = vtime.choose(
                vtime.CROSS_PERIODS, "topic_lab_cross_period", topic, lab)
            candidate_periods = tuple(dict.fromkeys(
                (assigned, vtime.CROSS_PERIODS[0])))
            for earlier, recent in candidate_periods:
                for min_papers in (2, 3, 5, 8):
                    if emit(build_topic_lab_cross_period(
                            topic, lab, labs[lab], ref_versions,
                            recent=recent, earlier=earlier,
                            min_papers=min_papers),
                            "topic_lab_cross_period",
                            {"topic": topic, "lab": lab,
                             "earlier": earlier, "recent": recent,
                             "min_papers": min_papers}):
                        used_cross_labs[lab] += 1
                        used_cross_topics[topic] += 1
                        done = True
                        break
                if done:
                    break
        if counts["topic_lab_cross_period"] >= lab_cross_cap:
            break

    for topic in topics:
        if counts["topic_author_cross_period"] >= caps["topic_author_cross_period"]:
            break
        done = False
        for earlier, recent in vtime.ordered(
                vtime.CROSS_PERIODS, "topic_author_cross_period", topic):
            for min_papers in (3, 5, 8, 12, 20):
                if emit(build_topic_author_cross_period(
                        topic, ref_versions, recent=recent, earlier=earlier,
                        min_papers=min_papers),
                        "topic_author_cross_period",
                        {"topic": topic, "earlier": earlier,
                         "recent": recent, "min_papers": min_papers}):
                    done = True
                    break
            if done:
                break

    for topic in topics:
        if counts["topic_author_cross_lab"] >= caps["topic_author_cross_lab"]:
            break
        done = False
        for window in vtime.ordered(
                vtime.O_WINDOWS, "topic_author_cross_lab", topic):
            for min_papers in (3, 5, 8, 12, 20):
                if emit(build_topic_author_cross_lab(
                        topic, *window, labs_by_id, ref_versions,
                        min_papers=min_papers),
                        "topic_author_cross_lab", {"topic": topic,
                                                    "window": window,
                                                    "min_papers": min_papers}):
                    done = True
                    break
            if done:
                break

    return made, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", metavar="PANEL")
    ap.add_argument("--target-l2-family", type=int, default=30)
    ap.add_argument("--target-l3-family", type=int, default=35)
    args = ap.parse_args()

    core, venues, structs, venue_ref_id = g.load_refs("provisional")
    ref_versions = {"core": core["_meta"]["ref_id"],
                    "venues": f"venue_candidates_{venue_ref_id}(provisional)",
                    "structures": structs["_meta"]["version"]}
    labs = {k: v for k, v in structs["labs"].items() if v["struct_ids"]}
    labs_by_id: dict[str, dict] = {}
    for key, value in labs.items():
        for sid in value["struct_ids"]:
            labs_by_id[str(sid)] = {
                **value, "acronym": value.get("acronym") or key}

    caps = {"topic_peak_year": args.target_l2_family,
            "lab_venue_peak_year": args.target_l2_family,
            "topic_lab_cross_period": args.target_l3_family,
            "topic_author_cross_period": args.target_l3_family,
            "topic_author_cross_lab": args.target_l3_family}
    made, skipped = build_all(ref_versions, venues, labs, labs_by_id, caps)
    print("built", len(made), "items", dict(Counter(i["family"] for i in made)))
    print("skipped", len(skipped))

    preview = OUTPUTS_DIR / "cohort_families_preview.json"
    preview.parent.mkdir(parents=True, exist_ok=True)
    preview.write_text(json.dumps({"items": made, "skipped": skipped[:100]},
                                  indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.write:
        print("dry run; pass --write PANEL to append")
        return 0

    path = Path(args.write)
    if not path.is_absolute():
        path = REPO_ROOT / path
    meta, items = load_panel(path)
    have = {item["item_id"] for item in items}
    fresh = [item for item in made if item["item_id"] not in have]
    items.extend(fresh)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    tmp.replace(path)
    print(f"appended {len(fresh)} items -> {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
