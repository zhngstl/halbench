#!/usr/bin/env python3
"""Build the lab/venue L2 and L3 Class-O items.

WHY THESE SHAPES, AND WHAT WAS REJECTED.

`oracle_steps` counts result-dependent steps. The trap is that a question can
LOOK multi-step and still be one query, so each family here had to survive a
specific test: can `facet.pivot` collapse it?

facet.pivot IS supported on /search/ (verified against the live API). It cross-tabulates
two fields over ONE document set in a single request. That kills the obvious
"L3" candidates outright:

  * "which of LAB's venues were held outside France" -> pivot
    conferenceTitle_s,country_s. One call.
  * "at how many venues did LAB publish in every year" -> pivot
    conferenceTitle_s,producedDateY_i. One call.

Both would be labelled L3 while being answerable in one request. That is the
shortcut-solved bucket, and it would otherwise be discovered by a model rather
than at construction time.

The property pivot cannot express is a step whose filter SCOPE differs from the
step that produced it. Grouping within a set is free; leaving the set is not.
Both families below are built on that:

  L2 `chain_top_author`  facet authors inside (lab AND venue) -> take the
      argmax -> query that author with the lab and venue filters REMOVED. The
      second document set is not a subset of the first, so no cross-tabulation
      of the first reaches it. The author's name appears nowhere in the
      question.

  L3 `author_multi_affil`  facet authors inside (lab AND venue) -> for EACH
      author, a query scoped to that author at the venue with the lab EXCLUDED.
      One request per author, and the author count is a property of the data.

Author identity is name-level: only 74.9% of conference deposits carry an
authIdHal_s, so authFullName_s is the practical key and homonyms are unresolved.
That is a real limitation of the answer, so the question states it -- an oracle
that pins name-level identity while the question implies person-level identity
would be a hidden filter.

    uv run python generate_l2l3.py [--write --panel PANEL]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from halbench.core import hal, oracle_steps
from halbench.core.panel_io import load_panel
from halbench.core.schema import ANCHOR, ANCHOR_FQ, ANCHOR_PROSE_EN
from halbench.generation import generate as g
from halbench.paths import OUTPUTS_DIR, REPO_ROOT

AUTHOR_FIELD = "authFullName_s"
VENUE_FIELD = g.VENUE_FIELD

# Venues whose harvested surface forms are measured mostly off-target, so their
# gold is known-wrong (same list as run_eval.BAD_VENUES): their short generic
# names match many unrelated conference titles.
BAD_VENUES = {"SERVICES", "Networking", "CLOUD"}

# The top author must lead by at least this much. A margin of 1 makes gold a
# coin-flip under drift: one deposit re-dated across the window flips which
# author is "most prolific" and the entire gold set changes.
MIN_AUTHOR_MARGIN = 2

# Below this an exact-set score is dominated by luck (generate.MIN_GOLD_PER_ITEM).
MIN_GOLD = g.MIN_GOLD_PER_ITEM

# An L3 item paying one request per author has to stay inside its own ceiling.
MAX_AUTHORS_L3 = 12
MIN_AUTHORS_L3 = 4

IDENTITY_CAVEAT_EN = (
    "Authors are identified by the exact name string recorded on the deposit "
    "(authFullName_s); HAL has no complete author identifier, so homonyms and "
    "name variants are not resolved."
)


def base_fq(struct_ids: list[int], y0: int, y1: int) -> list[str]:
    return [ANCHOR_FQ, g.struct_clause(struct_ids), "docType_s:COMM",
            g.year_clause(y0, y1)]


def author_counts(fq: list[str], forms: list[str]) -> list[tuple[str, int]]:
    """Authors under fq restricted to `forms`, most prolific first. 1 request.

    The venue restriction goes in as ONE clause: these are the forms actually
    present in the slice, already intersected locally, so the clause stays well
    inside the URL budget.
    """
    return hal.facet({"q": "*:*", "fq": fq + [g.venue_clause(forms)]},
                     AUTHOR_FIELD, limit=400)


def forms_present(fq: list[str], venue_forms: list[str]) -> list[str]:
    """The venue's surface forms that actually occur under fq. 1 request.

    Local intersection of one facet, exactly as generate.venue_docids_smart
    does it -- a form absent from the facet contributes nothing by construction.
    """
    pairs = g.facet_pairs(fq, VENUE_FIELD, limit=g.FACET_PROBE_LIMIT)
    wanted = set(venue_forms)
    return [f for f, _ in pairs if f in wanted]


def author_clause(name: str) -> str:
    """An exact-match clause on one author name.

    generate.phrase does the quoting and escaping. authFullName_s is free text
    and exact-match like conferenceTitle_s, so a bare unquoted name would be
    split on whitespace by the query parser and silently match something else --
    the same failure that makes a multi-word wildcard return 0 with no error.
    """
    return f"{AUTHOR_FIELD}:{g.phrase(name)}"


# ---------------------------------------------------------------------------
# L2 -- chain_top_author
# ---------------------------------------------------------------------------

def build_l2(lab: str, lv: dict, venue: str, vv: dict,
             y0: int, y1: int, ref_versions: dict) -> tuple[dict | None, dict]:
    calls = 0
    fq = base_fq(lv["struct_ids"], y0, y1)
    present = forms_present(fq, vv["forms"]); calls += 1
    if not present:
        return None, {"reason": "venue absent from this lab's output"}

    authors = author_counts(fq, present); calls += 1
    if len(authors) < 2:
        return None, {"reason": "fewer than two authors at this lab x venue"}
    (top, n_top), (_second, n_second) = authors[0], authors[1]
    if n_top - n_second < MIN_AUTHOR_MARGIN:
        return None, {"reason": f"top author margin {n_top - n_second} "
                                f"< {MIN_AUTHOR_MARGIN}; drift would flip gold"}

    # STEP 2. Lab and venue filters REMOVED -- this is the whole point of the
    # family, and it is why no pivot over step 1's document set can reach it.
    fq2 = [ANCHOR_FQ, author_clause(top), "docType_s:COMM",
           g.year_clause(y0, y1)]
    gold, c = g.plain_docids(fq2); calls += c
    if len(gold) < MIN_GOLD:
        return None, {"reason": f"gold {len(gold)} < {MIN_GOLD}"}

    city = lv.get("city")
    lab_name = f"{lab} ({city})" if lv.get("acronym_ambiguous") and city else lab
    en = (
        f"Among the conference papers affiliated with {lab_name} that appeared "
        f"at {venue} between {y0} and {y1}, identify the single most prolific "
        f"author. Then report every conference paper that author published "
        f"between {y0} and {y1}, at any venue and with any affiliation. Give "
        f"the docids and the count. {IDENTITY_CAVEAT_EN} {ANCHOR_PROSE_EN}"
    )
    fr = (
        f"Parmi les communications affiliées à {lab_name} présentées à {venue} "
        f"entre {y0} et {y1}, identifier l'auteur le plus prolifique. Rapporter "
        f"ensuite toutes les communications de cet auteur entre {y0} et {y1}, "
        f"tous lieux et toutes affiliations confondus."
    )
    oracle = {
        "kind": "chain",
        "venue_field": VENUE_FIELD,
        "steps": [
            {"produces": "top_author",
             "op": "facet_argmax", "field": AUTHOR_FIELD,
             "fq": fq, "venue_forms": present,
             "tie_margin_required": MIN_AUTHOR_MARGIN},
            {"consumes": ["top_author"], "produces": "docids",
             "op": "docid_set", "fq_template": fq2},
        ],
        "resolved": {"top_author": top, "n_top": n_top,
                     "n_second": n_second, "margin": n_top - n_second},
    }
    item = g.make_item(
        f"chain-topauthor-{lab.lower()}-{venue.lower()}-{y0}_{y1}-idsheld-semantic",
        "chain_top_author", en, fr, oracle, gold,
        {"count": len(gold), "top_author": top,
         "n_at_lab_venue": n_top, "runner_up_n": n_second,
         "caveat": ("gold is the author's FULL conference output in the window, "
                    "not their output at this lab or venue")},
        calls, 1, ref_versions,
        {"lab": lab, "struct_ids": lv["struct_ids"], "venue": venue,
         "y0": y0, "y1": y1, "n_venue_forms": len(present)},
        disclose=False, semantic=True)
    return item, {}


# ---------------------------------------------------------------------------
# L3 -- author_multi_affil
# ---------------------------------------------------------------------------

def build_l3(lab: str, lv: dict, venue: str, vv: dict,
             y0: int, y1: int, ref_versions: dict) -> tuple[dict | None, dict]:
    calls = 0
    fq = base_fq(lv["struct_ids"], y0, y1)
    present = forms_present(fq, vv["forms"]); calls += 1
    if not present:
        return None, {"reason": "venue absent from this lab's output"}

    authors = author_counts(fq, present); calls += 1
    authors = [(a, c) for a, c in authors if c >= 2]
    if not (MIN_AUTHORS_L3 <= len(authors) <= MAX_AUTHORS_L3):
        return None, {"reason": f"{len(authors)} authors with >=2 papers, need "
                                f"{MIN_AUTHORS_L3}-{MAX_AUTHORS_L3}"}

    vclause = g.venue_clause(present)
    not_lab = f'-{g.struct_clause(lv["struct_ids"])}'
    qualifying: list[str] = []
    per_author: list[dict] = []
    # THE LOOP. One request per author, and the author list came from the data.
    for name, n_here in authors:
        n_elsewhere = g.plain_count(
            [ANCHOR_FQ, author_clause(name), "docType_s:COMM",
             g.year_clause(y0, y1), vclause, not_lab])
        calls += 1
        per_author.append({"author": name, "n_at_lab": n_here,
                           "n_at_venue_other_affiliation": n_elsewhere})
        if n_elsewhere > 0:
            qualifying.append(name)
    if not qualifying:
        return None, {"reason": "no author qualifies; gold would be empty"}

    gold: set[str] = set()
    for name in qualifying:
        ids, c = g.plain_docids(
            [ANCHOR_FQ, author_clause(name), "docType_s:COMM",
             g.year_clause(y0, y1), vclause,
             g.struct_clause(lv["struct_ids"])])
        gold |= ids; calls += c
    if len(gold) < MIN_GOLD:
        return None, {"reason": f"gold {len(gold)} < {MIN_GOLD}"}

    city = lv.get("city")
    lab_name = f"{lab} ({city})" if lv.get("acronym_ambiguous") and city else lab
    en = (
        f"Consider the authors of {lab_name}'s papers at {venue} between {y0} "
        f"and {y1} who have at least two such papers. Which of them also "
        f"appear on a {venue} paper in the same period that is NOT affiliated "
        f"with {lab_name}? Report the {lab_name} {venue} papers of those "
        f"authors. Give the docids and the count. {IDENTITY_CAVEAT_EN} "
        f"{ANCHOR_PROSE_EN}"
    )
    fr = (
        f"Parmi les auteurs ayant au moins deux communications de {lab_name} à "
        f"{venue} entre {y0} et {y1}, lesquels figurent aussi sur une "
        f"communication à {venue} de la même période NON affiliée à "
        f"{lab_name} ? Rapporter les communications {lab_name} à {venue} de ces "
        f"auteurs."
    )
    oracle = {
        "kind": "chain",
        "venue_field": VENUE_FIELD,
        "steps": [
            {"produces": "authors", "op": "facet", "field": AUTHOR_FIELD,
             "fq": fq, "venue_forms": present, "min_count": 2},
            {"consumes": ["authors"], "produces": "qualifying",
             "op": "count_per_element", "loop_over_result": True,
             "note": ("one request per author, scoped to that author at the "
                      "venue with the lab EXCLUDED -- a different document set "
                      "from step 1, so no cross-tabulation of step 1 reaches it")},
            {"consumes": ["qualifying"], "produces": "docids",
             "op": "docid_set_union", "loop_over_result": True},
        ],
        "resolved": {"authors_considered": [a for a, _ in authors],
                     "qualifying": qualifying, "per_author": per_author},
    }
    item = g.make_item(
        f"multiaffil-{lab.lower()}-{venue.lower()}-{y0}_{y1}-idsheld-semantic",
        "author_multi_affil", en, fr, oracle, gold,
        {"count": len(gold), "n_authors_considered": len(authors),
         "n_qualifying": len(qualifying), "qualifying_authors": qualifying},
        calls, 1, ref_versions,
        {"lab": lab, "struct_ids": lv["struct_ids"], "venue": venue,
         "y0": y0, "y1": y1, "n_venue_forms": len(present),
         "n_authors": len(authors)},
        disclose=False, semantic=True)
    return item, {}


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--n-per-family", type=int, default=3)
    ap.add_argument("--max-per-lab", type=int, default=1,
                    help="maximum valid lab/venue items per lab and family")
    ap.add_argument("--panel", default="data/rebuild_candidates_sample.jsonl")
    ap.add_argument("--y0", type=int, default=2015)
    ap.add_argument("--y1", type=int, default=2024)
    a = ap.parse_args()

    core, venues, structs, venue_ref_id = g.load_refs("provisional")
    ref_versions = {"core": core["_meta"]["ref_id"],
                    "venues": f"venue_candidates_{venue_ref_id}(provisional)",
                    "structures": structs["_meta"]["version"]}
    labs = {k: v for k, v in structs["labs"].items() if v["struct_ids"]}

    # Order by measured conference volume so the first pairs tried are the ones
    # with enough authors to make a non-degenerate item.
    lab_order = sorted(labs, key=lambda k: -labs[k].get("n_comm_anchored", 0))
    venue_order = [v for v in sorted(
        venues, key=lambda k: -len(venues[k]["forms"])) if v not in BAD_VENUES]

    made: dict[str, list[dict]] = {"chain_top_author": [], "author_multi_affil": []}
    skipped: list[dict] = []
    t0 = hal.api_calls()

    for builder, fam in ((build_l2, "chain_top_author"),
                         (build_l3, "author_multi_affil")):
        used_labs: Counter[str] = Counter()
        for lab in lab_order:
            if len(made[fam]) >= a.n_per_family:
                break
            if used_labs[lab] >= a.max_per_lab:
                continue
            for venue in venue_order[:40]:
                if len(made[fam]) >= a.n_per_family:
                    break
                try:
                    item, why = builder(lab, labs[lab], venue, venues[venue],
                                        a.y0, a.y1, ref_versions)
                except Exception as exc:                     # noqa: BLE001
                    skipped.append({"family": fam, "lab": lab, "venue": venue,
                                    "reason": f"{type(exc).__name__}: {exc}"})
                    continue
                if item is None:
                    skipped.append({"family": fam, "lab": lab,
                                    "venue": venue, **why})
                    continue
                made[fam].append(item)
                used_labs[lab] += 1
                print(f"  [{fam}] {item['item_id']}")
                print(f"      oracle_steps={item['oracle_steps']} "
                      f"gold={len(item['gold_docids'])} "
                      f"oracle_calls={item['n_api_calls']} "
                      f"answerable_off={item['answerable_without_refs']}")
                if used_labs[lab] >= a.max_per_lab:
                    break

    new = made["chain_top_author"] + made["author_multi_affil"]
    print(f"\n{len(new)} items built; {len(skipped)} (lab, venue) pairs skipped; "
          f"{hal.api_calls() - t0} HAL requests")
    print("oracle_steps:", dict(Counter(i["oracle_steps"] for i in new)))

    out = OUTPUTS_DIR / "l2l3_preview.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"items": new, "skipped": skipped[:40]},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out.name}")

    if not a.write:
        print("dry run -- pass --write to append to the panel")
        return 0

    path = REPO_ROOT / a.panel
    meta, items = load_panel(path)
    have = {i["item_id"] for i in items}
    fresh = [i for i in new if i["item_id"] not in have]
    items.extend(fresh)
    h = oracle_steps.histogram(items)
    meta["oracle_steps"] = h["counts"]
    n_off = sum(1 for i in items if not i.get("answerable_without_refs"))
    meta["answerable_without_refs"] = {"answerable": len(items) - n_off,
                                       "infeasible": n_off}
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        for i in items:
            fh.write(json.dumps(i, ensure_ascii=False) + "\n")
    import os
    os.replace(tmp, path)
    print(f"appended {len(fresh)} items -> {path.name} now {len(items)} items")
    print(oracle_steps.render_histogram(h))
    return 0


if __name__ == "__main__":
    sys.exit(main())
