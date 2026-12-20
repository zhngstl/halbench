#!/usr/bin/env python3
"""Thesis-supervision families: docType_s:THESE + director_s (the advisor).

These families leave docType_s:COMM. Everything below was measured against the
live search endpoint before it was encoded; each measurement is why the family
is shaped the way it is.

WHAT HAL HOLDS. A thesis record carries `director_s` -- the officially recorded
directeur(s) de these -- as a multi-valued, exact-match, case-sensitive name
field. Measured: 183,685 of 188,120 anchored THESE carry it (97.6%);
`director_s:"Patrick Gallinari"` == `director_s:*Gallinari*` == 34; a co-directed
thesis lists both names (Chaoub -> [Cerisara, Voisin]). `defenseDateY_i` is a
queryable int-year with ~100% coverage (188,109/188,120) and windows exactly.
So "whose theses did Y direct, defended y0-y1" is a clean, re-derivable docid
set -> Class O.

WHAT HAL DOES NOT HOLD, AND WHY THE SPLIT IS REAL.

  1. director_s records the OFFICIAL director, not the de-facto supervisor. Under
     the French system only an HDR holder can be the recorded directeur, so a
     junior co-supervisor is dropped. Measured case: Pavel Kral's 2007 thesis
     lists director_s=['Yves Laprie'] only, yet Kral is first author with
     Cerisara last on nine papers across 2004-2008 -- the textbook student/
     advisor byline. director_s says Laprie; the byline says Laprie AND Cerisara.
     Consequence: a director_s NON-match is NOT a reliable "was not supervised
     by". The Class O oracle is therefore stated over RECORDED directorship, and
     the recall gap (unrecorded co-supervision) is what the Class H family is
     for.

  2. A CURRENT student has no THESE record at all -- the thesis is deposited at
     defence. "Who are Y's current PhD students" is thus unanswerable from
     director_s and needs a different, noisier signal (authorship position) plus
     a human/external label -> Class H. It also has a genuine drift story: a
     candidate flagged today ("first author under Y, no thesis yet") becomes a
     RECORDED former student once the thesis lands, so the same pool_key crosses
     from candidate to confirmed as the live index accretes.

AUTHOR ORDER IS PRESERVED. authFullName_s is stored in byline order, not
alphabetised -- proven on Cerisara (surname "C") sitting first 30 / middle 38 /
last 30 across his 98 papers; an alphabetised field would front-load a "C". So
"first author" / "last author" are real, queryable positions, which is what the
Class H candidate filter rests on.

    uv run python -m halbench.generation.generate_thesis_families            # dry run
    uv run python -m halbench.generation.generate_thesis_families --write PANEL
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

from halbench.core import hal, oracle_steps
from halbench.core import time_regimes as vtime
from halbench.core.panel_io import load_panel
from halbench.core.schema import ANCHOR_FQ, ANCHOR_PROSE_EN, ANCHOR_PROSE_FR
from halbench.generation import generate as g
from halbench.generation.generate_topic_families import _has_common_surname
from halbench.generation.question_policy import exact_topic_en, exact_topic_fr, topic_fr
from halbench.paths import OUTPUTS_DIR, REPO_ROOT

DIRECTOR_FIELD = "director_s"
AUTHOR_FIELD = "authFullName_s"
MIN_GOLD = g.MIN_GOLD_PER_ITEM
MIN_MARGIN = 2

# Legacy prose kept for candidate builders. The benchmark moves this global
# interpretation to the system prompt and keeps field names out of user questions.
RECORDED_EN = (
    "Count a thesis only if this person is recorded as one of its directors "
    "(director_s) in HAL; HAL records the official directeur de these (an HDR "
    "holder), so an unrecorded co-supervisor will not appear."
)
RECORDED_FR = (
    "Ne comptez une these que si cette personne figure parmi ses directeurs "
    "(director_s) dans HAL ; HAL enregistre le directeur officiel (titulaire "
    "d'une HDR), de sorte qu'un co-encadrant non enregistre n'y figurera pas."
)


def director_clause(name: str) -> str:
    return f"{DIRECTOR_FIELD}:{g.phrase(name)}"


def author_clause(name: str) -> str:
    return f"{AUTHOR_FIELD}:{g.phrase(name)}"


def topic_clause(topic: str) -> str:
    return f'(title_t:"{topic}" OR keyword_t:"{topic}")'


def defense_clause(y0: int, y1: int) -> str:
    return f"defenseDateY_i:[{y0} TO {y1}]"


def thesis_base(y0: int, y1: int, extra: list[str] | None = None) -> list[str]:
    return [ANCHOR_FQ, "docType_s:THESE", defense_clause(y0, y1)] + list(extra or [])


def facet_directors(fq, limit=400):
    return hal.facet({"q": "*:*", "fq": fq}, DIRECTOR_FIELD, limit=limit)


def _slug(s: str) -> str:
    return (s.lower().replace(" ", "-").replace("'", "").replace(".", "")
            .replace("/", "-"))


# ---------------------------------------------------------------------------
# Class O -- L1: the theses one named advisor is RECORDED as directing
# ---------------------------------------------------------------------------

def build_thesis_advisor_students(name, y0, y1, ref_versions):
    """gold = anchored THESE whose director_s lists `name`, defended in window.

    L1: every filter is readable from the question (the advisor is named). The
    only judgment HAL makes -- "is this person a recorded director" -- is exactly
    what director_s answers, so the docid set is the answer.
    """
    if _has_common_surname(name):
        return None, {"reason": f"{name}: common surname, homonym risk on the "
                                f"director name; excluded from Class O"}
    base = thesis_base(y0, y1, [director_clause(name)])
    ids, calls = g.plain_docids(base)
    if len(ids) < MIN_GOLD:
        return None, {"reason": f"{name}: {len(ids)} recorded theses < {MIN_GOLD}"}

    en = (f"Which doctoral theses defended between {y0} and {y1} were directed "
          f"by {name}? Give the total.")
    fr = (f"Quelles thèses de doctorat soutenues entre {y0} et {y1} ont été "
          f"dirigées par {name} ? Donnez-en également le nombre total.")
    oracle = {"kind": "single", "fq": base, "director": name,
              "note": "docType_s:THESE filtered on an exact director_s name and "
                      "a defenseDateY_i window; the students are the authors of "
                      "the returned theses"}
    return g.make_item(
        f"thesis-students-{_slug(name)}-{y0}_{y1}-idsheld-semantic",
        "thesis_advisor_students", en, fr, oracle, ids,
        {"count": len(ids), "advisor": name,
         "homonym_guard": "surname not in the common-surname prior",
         "recall_caveat": "gold is RECORDED directorships (director_s); an "
                          "unrecorded co-supervisor is invisible, so this is a "
                          "lower bound on the people this person actually "
                          "supervised (see the Kral/Cerisara case)"},
        calls, 0, ref_versions, {"advisor": name, "y0": y0, "y1": y1},
        disclose=False, semantic=True), {}


# ---------------------------------------------------------------------------
# Class O -- L2: which researcher directed the most theses on a topic, then list
# ---------------------------------------------------------------------------

def build_thesis_top_advisor(topic, y0, y1, ref_versions):
    """Facet director_s on a topic, argmax with a margin, then that advisor's
    theses on the topic. L2: the winning name appears nowhere in the question."""
    base = thesis_base(y0, y1, [topic_clause(topic)])
    pairs = facet_directors(base)
    calls = 1
    # A merged-homonym name would win on a count that is really two people, so
    # the distinctive-surname prior gates the ARGMAX, not just the final item.
    pairs = [(n, c) for n, c in pairs if not _has_common_surname(n)]
    if len(pairs) < 2:
        return None, {"reason": f"{topic}: {len(pairs)} distinctive directors"}
    (top, n_top), (_s, n_second) = pairs[0], pairs[1]
    if n_top - n_second < MIN_MARGIN:
        return None, {"reason": f"{topic}: director margin "
                                f"{n_top - n_second} < {MIN_MARGIN}"}
    ids, c = g.plain_docids(base + [director_clause(top)])
    calls += c
    if len(ids) < MIN_GOLD:
        return None, {"reason": f"{topic}: gold {len(ids)} < {MIN_GOLD}"}

    en = (f"Who directed the most doctoral theses on {topic}, defended between "
          f"{y0} and {y1}? List that person's theses on the topic from the same "
          f"period and give the total. {exact_topic_en(topic)}")
    fr_topic = topic_fr(topic)
    fr = (f"Qui a dirigé le plus de thèses de doctorat sur {fr_topic}, soutenues "
          f"entre {y0} et {y1} ? Listez les thèses correspondantes dirigées par "
          f"cette personne durant la même période et donnez-en le nombre total. "
          f"{exact_topic_fr(topic)}")
    oracle = {
        "kind": "chain", "topic": topic, "topic_clause": topic_clause(topic),
        "steps": [
            {"produces": "top_director", "op": "facet_argmax",
             "field": DIRECTOR_FIELD, "fq": base,
             "tie_margin_required": MIN_MARGIN},
            {"consumes": ["top_director"], "produces": "docids",
             "op": "docid_set"},
        ],
        "resolved": {"top_director": top, "n_top": n_top, "n_second": n_second,
                     "margin": n_top - n_second},
    }
    return g.make_item(
        f"thesis-topadvisor-{_slug(topic)}-{y0}_{y1}-idsheld-semantic",
        "thesis_top_advisor", en, fr, oracle, ids,
        {"count": len(ids), "top_director": top, "n_top": n_top,
         "runner_up_n": n_second, "margin": n_top - n_second,
         "recall_caveat": "counts RECORDED directorships only (director_s)"},
        calls, 0, ref_versions, {"topic": topic, "y0": y0, "y1": y1},
        disclose=False, semantic=True), {}


# ---------------------------------------------------------------------------
# Class H -- current PhD students: derivable candidate pool, human/external label
# ---------------------------------------------------------------------------

_H_INVARIANT = "no LLM may generate a label (invariant 3)"
# "Recent" is measured up to the anchor year: a current student is publishing
# now and has no defended thesis yet.
RECENT = (2022, 2026)
POOL_MIN = 3
POOL_MAX = 40


def _is_recorded_director(name: str) -> bool:
    """True if `name` is recorded as a thesis director anywhere (a peer senior
    researcher, not a student). One rows=0 count; used to strip senior
    collaborators from the pool.
    """
    return g.plain_count([ANCHOR_FQ, "docType_s:THESE",
                          director_clause(name)]) > 0


def build_class_h_current_students(advisor, y0, y1, ref_versions,
                                   recent=RECENT):
    """Pool = first authors on the advisor's recent papers where the advisor sits
    in a senior slot, minus the advisor, minus recorded former students, minus
    peer senior researchers. Label (per candidate): current-student /
    former-student / not-a-student / unknown -- external, never a HAL field,
    never an LLM.
    """
    r0, r1 = recent
    # The advisor's recent COMM/ART. authFullName_s is byline-ordered (proven), so
    # index 0 is the first author and index -1 the last.
    resp = hal.raw_search({
        "q": "*:*",
        "fq": [ANCHOR_FQ, "docType_s:(COMM OR ART)", author_clause(advisor),
               f"producedDateY_i:[{r0} TO {r1}]"],
        "rows": 400, "fl": f"{g.ID_FIELD},{AUTHOR_FIELD},producedDateY_i",
        "wt": "json"})
    docs = resp.get("response", {}).get("docs", [])
    calls = 1

    # Former students the record already confirms -- exclude, they are answered by
    # the Class O family, not candidates for "current".
    former_ids, c = g.plain_docids([ANCHOR_FQ, "docType_s:THESE",
                                    director_clause(advisor)])
    calls += c
    fresp = hal.raw_search({
        "q": "*:*", "fq": [ANCHOR_FQ, "docType_s:THESE",
                           director_clause(advisor)],
        "rows": 200, "fl": AUTHOR_FIELD, "wt": "json"})
    calls += 1
    former = {a for d in fresp.get("response", {}).get("docs", [])
              for a in (d.get(AUTHOR_FIELD) or [])}

    cand_evidence: dict[str, dict] = {}
    for d in docs:
        au = d.get(AUTHOR_FIELD) or []
        if advisor not in au or len(au) < 2:
            continue
        pos = au.index(advisor)
        senior_slot = pos in (len(au) - 1, len(au) - 2)   # last or second-last
        first = au[0]
        if first == advisor:
            continue
        e = cand_evidence.setdefault(
            first, {"first_author_n": 0, "advisor_senior_n": 0,
                    "years": set()})
        e["first_author_n"] += 1
        e["advisor_senior_n"] += int(senior_slot)
        if d.get("producedDateY_i"):
            e["years"].add(int(d["producedDateY_i"]))

    # Keep candidates who led >=1 paper with the advisor in a senior slot, are not
    # already recorded students, and are not themselves recorded directors (peers).
    candidates = []
    for name, e in cand_evidence.items():
        if e["advisor_senior_n"] < 1 or name in former:
            continue
        peer = _is_recorded_director(name)
        calls += 1
        if peer:
            continue
        candidates.append((name, e))
    candidates.sort(key=lambda p: (-p[1]["first_author_n"], p[0]))

    if not (POOL_MIN <= len(candidates) <= POOL_MAX):
        return None, {"reason": f"{advisor}: {len(candidates)} candidates "
                                f"outside [{POOL_MIN},{POOL_MAX}]"}

    evidence = [{"name": n, "first_author_papers": e["first_author_n"],
                 "advisor_in_senior_slot": e["advisor_senior_n"],
                 "years": sorted(e["years"])} for n, e in candidates]
    pool_keys = [n for n, _ in candidates]

    en = (f"Who are the current PhD students of {advisor}, as of the anchor "
          f"date? A current student typically appears as first author on recent "
          f"papers with {advisor} in a senior (last or second-last) position but "
          f"has not yet deposited a defended thesis. {ANCHOR_PROSE_EN}")
    fr = (f"Qui sont les doctorants actuels de {advisor}, a la date d'ancrage ? "
          f"Un doctorant en cours figure typiquement en premier auteur sur des "
          f"articles recents avec {advisor} en position senior (dernier ou "
          f"avant-dernier) mais n'a pas encore depose de these soutenue. "
          f"{ANCHOR_PROSE_FR}")
    item = g.make_item(
        f"classh-current-students-{_slug(advisor)}-idsheld-semantic",
        "class_h_current_students", en, fr,
        {"kind": "pool",
         "pool_query": {
             "fq": [ANCHOR_FQ, "docType_s:(COMM OR ART)", author_clause(advisor),
                    f"producedDateY_i:[{r0} TO {r1}]"],
             "op": "first_author_where_advisor_senior",
             "exclude_authors_field": AUTHOR_FIELD,
             "exclude_former": [director_clause(advisor)],
             "exclude_recorded_directors": True},
         "advisor": advisor,
         "steps": [
             {"produces": "pool", "op": "first_author_where_advisor_senior",
              "note": "byline-ordered authFullName_s; keep first authors on the "
                      "advisor's recent papers where the advisor is last or "
                      "second-last, drop the advisor, recorded former students, "
                      "and recorded directors (peers)"},
             {"consumes": ["pool"], "produces": "labels", "op": "human_label",
              "loop_over_result": True,
              "note": "current-student status is not a HAL field and needs "
                      "external confirmation (lab page, theses.fr in-progress "
                      "registration); no LLM may supply it"}],
         "resolved": {"pool_size": len(pool_keys), "recent_window": [r0, r1]}},
        set(),
        {"labels_status": "pending", "pool_size": len(pool_keys),
         "recent_window": [r0, r1],
         "candidate_evidence": evidence,
         "why_not_oracle_derivable":
             "a current student has no THESE record yet, so director_s cannot "
             "name them; the authorship-position signal is a candidate generator "
             "that also admits postdocs, engineers, master's students and "
             "external first authors, and 'last author = advisor' is only a "
             "prior (measured false for some real students)",
         "director_s_incompleteness":
             "even for defended students director_s can omit an unrecorded "
             "co-supervisor (HDR rule; Kral 2007 lists only Laprie though "
             "Cerisara co-supervised, visible in the 2004-2008 byline), so the "
             "advisor->student graph is only partially observable from HAL",
         "name_variant_caveat":
             "former students are excluded by EXACT name string only; one whose "
             "paper byline differs from the thesis record by an accent or a "
             "dropped middle name (measured: 'Leon Migus' vs 'Léon Migus', "
             "'Skander Karkar' vs 'Ahmed Skander Karkar', 'Song Duong' vs 'Song "
             "Phuc Thien Duong') stays in the pool and must be labelled "
             "former-student -- consistent with the benchmark's name-level "
             "identity model (labels attach to a name, not a person)",
         "drift_note":
             "a candidate here becomes a RECORDED former student once the thesis "
             "is deposited under director_s:advisor; the same pool_key crosses "
             "from candidate to confirmed as the live index accretes -- a "
             "measurable label transition under drift",
         "labelling_requirements": [
             "labels are per-candidate: current-student / former-student / "
             "not-a-student (postdoc/engineer/master's/external/peer) / unknown",
             "an 'unknown' label must be permitted AND scored",
             "confirm against an external source (lab team page, theses.fr, the "
             "person's own page); a label attaches to a NAME, not a person",
             "scored as set precision/recall/F1 of the current-student subset "
             "within the pool, never docid-set F1 against HAL",
             _H_INVARIANT]},
        calls, 0, ref_versions, {"advisor": advisor, "y0": y0, "y1": y1},
        disclose=False, semantic=True)
    # Class-H contract (overwrites the Class-O defaults make_item stamped).
    item["item_class"] = "H"
    item["scorable"] = False
    item["gold_docids"] = None
    item["labels_v1"] = None
    item["pool_keys"] = pool_keys
    return item, {}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

# Topics for the L2 top-advisor family (measured to have enough anchored THESE).
THESIS_TOPICS = ["deep learning", "reinforcement learning", "machine translation",
                 "speech recognition", "knowledge graph", "computer vision",
                 "natural language processing", "semantic segmentation"]
CS_THESE_FQ = [ANCHOR_FQ, "docType_s:THESE", 'domain_s:"0.info"']
WINDOW = (2015, 2024)
CAPS = {"thesis_advisor_students": 10, "thesis_top_advisor": 8,
        "class_h_current_students": 8}


def _cs_advisor_ranking(y0, y1, limit=60):
    """CS thesis directors ranked by anchored theses in window -- the entity
    source for both the L1 Class O family and the Class H family. Faceted, not
    hand-picked, so the selection is re-derivable."""
    pairs = facet_directors(CS_THESE_FQ + [defense_clause(y0, y1)], limit=limit)
    return [n for n, _ in pairs if not _has_common_surname(n)]


def build_all_thesis(ref_versions, caps=None):
    caps = caps or CAPS
    made: list[dict] = []
    skipped: list[dict] = []

    def n_from(tag):
        return sum(1 for i in made if i["family"] == tag)

    def emit(res, tag):
        item, why = res
        if item is None:
            skipped.append({"builder": tag, **why})
            return False
        made.append(item)
        gold = item.get("gold_docids")
        size = (len(gold) if gold is not None
                else item["gold_derived"].get("pool_size"))
        print(f"  [{item.get('oracle_steps')}] {item['item_id'][:60]:60s} "
              f"{'gold' if gold is not None else 'pool'}={size:>3}", flush=True)
        return True

    y0, y1 = WINDOW
    advisors = _cs_advisor_ranking(y0, y1)

    print("=== Class O (L1): a named advisor's recorded theses ===")
    for name in advisors:
        if n_from("thesis_advisor_students") >= caps["thesis_advisor_students"]:
            break
        for window in vtime.ordered(
                vtime.O_WINDOWS, "thesis_advisor_students", name):
            try:
                if emit(build_thesis_advisor_students(
                        name, *window, ref_versions),
                        "thesis_advisor_students"):
                    break
            except Exception as e:                            # noqa: BLE001
                skipped.append({"builder": "thesis_advisor_students",
                                "name": name, "window": list(window),
                                "reason": f"{type(e).__name__}: {e}"})

    print("=== Class O (L2): top thesis advisor on a topic, then their theses ===")
    for topic in THESIS_TOPICS:
        if n_from("thesis_top_advisor") >= caps["thesis_top_advisor"]:
            break
        for window in vtime.ordered(
                vtime.O_WINDOWS, "thesis_top_advisor", topic):
            try:
                if emit(build_thesis_top_advisor(
                        topic, *window, ref_versions), "thesis_top_advisor"):
                    break
            except Exception as e:                            # noqa: BLE001
                skipped.append({"builder": "thesis_top_advisor",
                                "topic": topic, "window": list(window),
                                "reason": f"{type(e).__name__}: {e}"})

    print("=== Class H: current PhD students (candidate pool, labels pending) ===")
    for name in advisors:
        if n_from("class_h_current_students") >= caps["class_h_current_students"]:
            break
        try:
            emit(build_class_h_current_students(name, y0, y1, ref_versions),
                 "class_h_current_students")
        except Exception as e:                                # noqa: BLE001
            skipped.append({"builder": "class_h_current_students", "name": name,
                            "reason": f"{type(e).__name__}: {e}"})

    return made, skipped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", metavar="PANEL", default=None,
                    help="append fresh items to this panel file (modified in place)")
    a = ap.parse_args()

    core, venues, structs, vid = g.load_refs("provisional")
    ref_versions = {"core": core["_meta"]["ref_id"],
                    "venues": f"venue_candidates_{vid}(provisional)",
                    "structures": structs["_meta"]["version"]}
    t0 = hal.api_calls()

    made, skipped = build_all_thesis(ref_versions)

    print(f"\n{len(made)} items built, {len(skipped)} skipped, "
          f"{hal.api_calls() - t0} HAL requests")
    print("by family :", dict(Counter(i["family"] for i in made)))
    print("by level  :", dict(Counter(i.get("oracle_steps") for i in made)))
    print("skips     :", Counter(s.get("reason", "?")[:46]
                                 for s in skipped).most_common(8))

    out = OUTPUTS_DIR / "thesis_families_preview.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"items": made, "skipped": skipped[:60]},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote preview -> {out.relative_to(REPO_ROOT)}")

    if not a.write:
        print("dry run -- pass --write PANEL to append to a root panel")
        return 0

    path = REPO_ROOT / a.write
    if not path.exists():
        print(f"!! {a.write} does not exist; create it first")
        return 1
    meta, items = load_panel(path)
    have = {i["item_id"] for i in items}
    fresh = [i for i in made if i["item_id"] not in have]
    items.extend(fresh)
    scorable = [i for i in items if i.get("scorable") is not False]
    meta["oracle_steps"] = oracle_steps.histogram(scorable)["counts"]
    meta["class_h_pending"] = sum(1 for i in items
                                  if i.get("scorable") is False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        for i in items:
            fh.write(json.dumps(i, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    print(f"appended {len(fresh)} -> {a.write} (now {len(items)} items)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
