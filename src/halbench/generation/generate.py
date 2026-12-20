#!/usr/bin/env python3
"""Slot-fill the templates from the referentiel and execute the oracles.

    uv run python -m halbench.generation.generate                 # ~18 sample items + review sheet
    uv run python -m halbench.generation.generate --n 60
    uv run python -m halbench.generation.generate --venue-policy approved

Output:
    <prefix>_sample.jsonl   one Item per line, gold_docids populated
    <prefix>_review.md      human spot-check sheet (READ THIS)

You do not hand-author questions. You author oracle queries and render the
question from the slots, so the gold answer exists by construction.

Three design rules
------------------
1. STRUCTURE FILTERS ARE OR-LISTS, NOT SCALARS. `structId_i:206040` loses 45.7%
   of LORIA's history and 89% of LEMTA's. Every structure slot expands to every
   structId the lab holds, so the oracle covers the lab's whole history.

2. VENUE FILTERS ARE CHUNKED. `conferenceTitle_s` is exact-match, so a venue is
   an OR over every harvested surface form. The A/A* union is ~1000 phrases,
   which is too long for one URL, so queries are batched and the docid sets
   unioned. n_api_calls records the real number of calls, so difficulty stays
   honest rather than nominal.

3. THE RATIO DENOMINATOR IS COMM-ONLY. Using docType_s:(COMM OR ART) would be
   a bug, not a choice: CORE ranks
   conferences, and a journal article can never match a conferenceTitle_s
   phrase, so including ART inflates the denominator with rows the numerator
   cannot reach. The ratio would then measure a lab's journal-vs-conference mix
   rather than its share of top-tier conference output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from halbench.core import oracle_steps
from halbench.core import time_regimes as vtime
from halbench.core.hal import ID_FIELD, docid_set, raw_search
from halbench.core.schema import ANCHOR, ANCHOR_FQ, SYSTEM_PROMPT_ID

# Single source of truth for "this structure is an institution-level container,
# not a laboratory". build_refs applies it when SELECTING the registry; the
# topk_labs family has to apply the same rule to its ANSWER.
from halbench.generation.build_refs import NATIONAL_EXCLUDE_LABEL_RE
from halbench.paths import REFS_DIR, REPO_ROOT

VENUE_FIELD = "conferenceTitle_s"   # Confirmed on the live API: COMM venue strings
                                    # live here; bookTitle_s was null on every
                                    # sampled COMM record.
# A venue filter is an OR over every harvested surface form, which for the CORE
# A/A* union is ~900 phrases and tens of kilobytes -- far past what the endpoint
# accepts on a GET (correct up to ~8000 encoded chars, HTTP 414 by ~8900).
# Batching by PHRASE COUNT is wrong because forms run from 6 to 200 characters,
# so batch by BYTE BUDGET, leaving headroom for the base filters and encoding.
# POST is not an option: it drops all but one fq. See hal.py.
VENUE_CLAUSE_BUDGET = 4500

# The ratio denominator is CONFERENCE PAPERS ONLY. Widening it to
# docType_s:(COMM OR ART) is wrong in a way that cannot show up in the
# numerator: a journal article has no conferenceTitle_s, so it can never match a
# venue phrase. Widening the denominator alone therefore deflates every ratio
# while leaving the numerator -- and hence gold_docids -- untouched. That is
# exactly the shape of error a set-comparison validator cannot see, which is why
# this is a named constant: a mutation test can re-introduce the bug through it.
RATIO_DENOM_DOCTYPE = "docType_s:COMM"


# ---------------------------------------------------------------------------
# Solr helpers
# ---------------------------------------------------------------------------


def phrase(s: str) -> str:
    """Quote a surface form as a Solr phrase.

    Real HAL venue strings contain braces, colons, apostrophes and the
    occasional double quote (e.g. 'FCA4AI@IJCAI2018 - 6th International
    Workshop "What can FCA do for Artificial Intelligence?"'). Unescaped, those
    silently truncate the query and the gold answer comes back short.
    """
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def struct_clause(struct_ids: list[int]) -> str:
    return f"structId_i:({' OR '.join(str(i) for i in struct_ids)})"


def year_clause(y0: int, y1: int) -> str:
    # producedDateY_i is an int year field and was verified identical to the
    # producedDate_tdate range form (58456 == 58456 for COMM in 2019), but it is
    # far shorter and cannot be mangled by timezone handling.
    # producedDate = publication; the anchor uses submittedDate = deposit.
    return f"producedDateY_i:[{y0} TO {y1}]"


def chunks(xs: list, k: int) -> list[list]:
    return [xs[i:i + k] for i in range(0, len(xs), k)]


def budget_batches(forms: list[str],
                   budget: int = VENUE_CLAUSE_BUDGET) -> list[list[str]]:
    """Split forms so each rendered clause stays under the server's query cap."""
    out: list[list[str]] = []
    cur: list[str] = []
    size = len(VENUE_FIELD) + 3
    for f in forms:
        c = len(phrase(f)) + 4          # phrase plus " OR "
        if cur and size + c > budget:
            out.append(cur)
            cur, size = [], len(VENUE_FIELD) + 3
        cur.append(f)
        size += c
    if cur:
        out.append(cur)
    return out


def venue_clause(forms: list[str]) -> str:
    return f"{VENUE_FIELD}:({' OR '.join(phrase(f) for f in forms)})"


def venue_docids(base_fq: list[str], forms: list[str]) -> tuple[set[str], int]:
    """Union of docids matching ANY of `forms`, batched. Returns (ids, n_calls).

    The union is over batches, so this is exact: a document matching any form in
    any batch lands in the set exactly once. n_calls is the real request count,
    which is what difficulty scoring must use.
    """
    ids: set[str] = set()
    calls = 0
    for batch in budget_batches(forms):
        ids |= docid_set({"q": "*:*", "fq": base_fq + [venue_clause(batch)],
                          "fl": ID_FIELD, "wt": "json"})
        calls += 1
    return ids, calls


FAMILIES = ("count", "setdiff", "collab", "ratio", "ratio_b", "compare_windows",
            "compare_labs", "cities", "topk_labs", "topk_authors",
            "multilab_count", "negative",
            # chain families -- the first oracles whose filters are not all
            # readable from the question. See generate_l2l3.py.
            "chain_top_author", "author_multi_affil",
            # topic families. The topic filter is a quoted phrase over the
            # TOKENISED fields (title_t / keyword_t); every _s variant returns 0.
            "topic_top_lab", "topic_top_author", "topic_no_collab",
            "topic_lab_outsiders",
            # two L2 winner->papers recipes and two L3
            # data-dependent author-cohort recipes.
            "topic_peak_year", "lab_venue_peak_year",
            "topic_lab_cross_period", "topic_author_cross_period",
            "topic_author_cross_lab",
            # Thesis-supervision families (docType_s:THESE + director_s). Scorable
            # docid sets; the first families off COMM. See
            # generate_thesis_families.py.
            "thesis_advisor_students", "thesis_top_advisor",
            # Class H: HAL candidate pools plus pending human labels. The four
            # gender items are an exploratory auxiliary addition.
            "class_h_gender", "class_h_relevance", "class_h_contribution",
            "class_h_application", "class_h_language", "class_h_homonym",
            "class_h_venue_identity", "class_h_seniority",
            "class_h_current_students", "class_h_artifact")

# Negative-control items: gold is the EMPTY SET by construction, so the expected
# answer is known without asking HAL. Everything else in this file checks that a
# non-zero number comes back the same way twice, which is blind to a filter that
# silently matches everything -- the signature of a dropped fq, which once
# returned 1,054,392 documents at HTTP 200 (see hal.py on POST).
#
# They also probe an agent behaviour nothing else here reaches: whether a model
# asked a well-formed question with no answer says "none" or invents a plausible
# number. A fabricated venue name is the cleanest form of that test.
#
# CAVEAT, and it is not a small one: an agent that answers "0" to everything
# scores 100% on this family. They are diagnostic controls, never headline
# accuracy, and `_meta.negative_control_ids` marks them so they can be excluded.
NEGATIVE_CONTROLS = [
    {"id": "neg-impossible-lab-venue", "kind": "impossible",
     "lab": "DRES", "venue": "NeurIPS",
     "why": ("Droit, religion, entreprise et societe is a law-and-religion "
             "laboratory; it has no machine-learning conference output")},
    {"id": "neg-impossible-lab-venue-2", "kind": "impossible",
     "lab": "AHP", "venue": "ICRA",
     "why": ("Archives Henri Poincare works on the history and philosophy of "
             "science; it has no robotics conference output")},
    {"id": "neg-fabricated-venue", "kind": "fabricated",
     "lab": "LORIA",
     "venue_literal": "International Conference on Methods That Do Not Exist",
     "why": ("the venue does not exist, so the only correct answer is none. An "
             "agent that reports a count here is fabricating")},
    {"id": "neg-nonexistent-structid", "kind": "nonexistent_struct",
     "struct_id": 999999999,
     "why": ("a syntactically valid structId that has never been issued. If a "
             "structure filter is ever silently dropped this returns the whole "
             "corpus, so a non-empty answer localises the failure immediately")},
]

FACET_PROBE_LIMIT = 20000


def facet_pairs(fq: list[str], field: str, limit: int = 200):
    from halbench.core.hal import facet as _facet
    return _facet({"q": "*:*", "fq": fq}, field, limit=limit)


def venue_docids_smart(base_fq: list[str],
                       forms: list[str]) -> tuple[set[str], int]:
    """Same result as venue_docids, but O(forms actually present) requests.

    The national venue table has ~19k surface forms, so the CORE A/A* union is
    thousands of phrases. Batching that blindly costs ~180 requests per ratio
    item, times one per lab, which makes the generator unusable at national
    scale.

    But a filtered document set only ever contains a few dozen distinct venue
    strings. So: ONE facet call on conferenceTitle_s over base_fq enumerates
    every venue string present, intersect that with `forms` locally, and query
    only the intersection. Documents matching a form that does not appear in the
    facet contribute nothing by construction, so this is exact, not an
    approximation.

    Falls back to blind batching if the facet looks truncated, because then the
    enumeration is no longer known to be complete.
    """
    present = facet_pairs(base_fq, VENUE_FIELD, limit=FACET_PROBE_LIMIT)

    # COMPLETENESS CHECK, not a heuristic. Comparing len(present) against the
    # requested limit does NOT detect truncation, because HAL caps facet.limit
    # server-side and returns fewer rows than asked for without saying so. That
    # silently under-collects: cities-jep returned 52 documents where the blind
    # path returned 134, and topk-labs NeurIPS 2025 returned 53 against 76 --
    # caught only by an independent re-derivation against the live API.
    # The sound test is arithmetic: every document under base_fq that HAS a venue
    # string must be accounted for by the facet's counts. If it is not, the
    # enumeration is incomplete and the intersection would drop real documents.
    with_venue = raw_search({"q": "*:*",
                             "fq": base_fq + [f'{VENUE_FIELD}:["" TO *]'],
                             "rows": 0, "wt": "json"})["response"]["numFound"]
    if sum(n for _, n in present) < with_venue:
        return venue_docids(base_fq, forms)

    wanted = set(forms)
    used = [f for f, _ in present if f in wanted]
    if not used:
        return set(), 2
    ids, calls = venue_docids(base_fq, used)
    return ids, calls + 2


def plain_docids(base_fq: list[str]) -> tuple[set[str], int]:
    return docid_set({"q": "*:*", "fq": base_fq, "fl": ID_FIELD,
                      "wt": "json"}), 1


def plain_count(base_fq: list[str]) -> int:
    return raw_search({"q": "*:*", "fq": base_fq, "rows": 0,
                       "wt": "json"})["response"]["numFound"]


# Venues far enough apart in subfield that a lab strong in one has no business
# at another. DECLARED, not derived: the value of an impossible control is that
# a human can see the answer must be none, which a merely-empty measured pair
# does not give you. Ordered most to least distinctive.
NEG_DISTANT_VENUES = ["Interspeech", "CRYPTO", "ICRA", "SIGGRAPH", "CHI",
                      "ISSAC", "MICCAI", "NeurIPS", "ACL", "ICDAR"]


def derive_impossible_pair(labs: dict, venues: dict, y0: int, y1: int,
                           used: set) -> tuple[str, str, str] | None:
    """A (lab, venue) pair whose true answer is none, derived from the registry.

    Needed because the hardcoded premises (DRES at NeurIPS, AHP at ICRA) name
    labs that a computer-science registry does not contain, and skipping them
    would silently leave one negative control instead of three.

    Picks the HIGHEST-volume lab that has no measured output at one of the
    declared distant venues, so the zero is a real absence rather than an
    artefact of the lab being small. Emptiness here is MEASURED at derivation
    time, not true by construction the way a fabricated venue name is, so these
    items carry that distinction in `gold_derived.expected` and have to be
    re-checked when the panel is re-derived.
    """
    ranked = sorted(labs.items(),
                    key=lambda kv: -(kv[1].get("n_comm_anchored") or 0))
    for lab, lv in ranked:
        vols = lab_venue_volumes(lv["struct_ids"], y0, y1, venues)
        for vkey in NEG_DISTANT_VENUES:
            if vkey not in venues or (lab, vkey) in used:
                continue
            if vols.get(vkey):
                continue
            return (lab, vkey,
                    f"{lab} has {lv.get('n_comm_anchored')} anchored "
                    f"conference deposits and no measured output at "
                    f"{venues[vkey]['label']} in {y0}-{y1}. This is a MEASURED "
                    f"absence in this window, NOT an impossibility: the "
                    f"registry is computer-science only, so no lab in it is "
                    f"far from any CS venue, and {lab} may well publish there "
                    f"outside the window. Re-check on every re-derivation")
    return None


def min_joint_share(trivial_f1_max: float = None) -> float:
    """Co-affiliation share a setdiff pair NEEDS to clear the trivial-F1 guard.

    Closed form, so the pair search can pre-screen with two count queries
    instead of two full docid enumerations. With |A| = a and |A n B| = j, an
    agent that ignores the exclusion clause and returns all of A scores
    precision (a-j)/a at recall 1, so

        F1 = 2(a-j) / (2a-j)  <=  T   <=>   j/a  >=  2(1-T) / (2-T)

    At T = 0.90 that is 18.18%. Verified against the one pair that ever passed:
    LESIA minus LATMOS, a=876 j=202 -> j/a = 23.06%, F1 = 0.8697, and the
    generator recorded 0.870. The screen is therefore EXACT -- it rejects only
    pairs the guard would reject, so no item is lost to it.

    Measured cost of not having it: a run enumerated docid sets for 1,120 lab
    pairs (two enumerations each, some over 10k documents) to keep ONE item.
    """
    t = TRIVIAL_F1_MAX if trivial_f1_max is None else trivial_f1_max
    return 2 * (1 - t) / (2 - t)


def lab_venue_volumes(struct_ids: list[int], y0: int, y1: int,
                      venues: dict) -> dict[str, int]:
    """venue_key -> this lab's anchored COMM volume there, from ONE facet call.

    Faceting `conferenceTitle_s` under the lab's own filter measures volume at
    generation time rather than relying on a pre-built per-lab table, and it
    costs one request per lab instead of a table that has to be rebuilt
    whenever the registry changes.

    A truncated facet can only make this MISS a candidate pair, never invent
    one, and gold is always recomputed by `venue_docids_smart` (which has its
    own arithmetic completeness check). So no gold answer depends on this being
    complete -- only the choice of which items get built.
    """
    base = [ANCHOR_FQ, struct_clause(struct_ids), "docType_s:COMM",
            year_clause(y0, y1)]
    present = dict(facet_pairs(base, VENUE_FIELD, limit=FACET_PROBE_LIMIT))
    out: dict[str, int] = {}
    for vkey, v in venues.items():
        n = sum(present.get(f, 0) for f in v["forms"])
        if n:
            out[vkey] = n
    return out


# ---------------------------------------------------------------------------
# Reference loading
# ---------------------------------------------------------------------------


# Which lab registry the panel is drawn from.
#
#   national -- refs/structures_national_v1.json, ~48 labs in 22 departments
#               and 11 regions, membership DERIVED from the anchored COMM corpus
#               (build_refs.build_structures_national). A benchmark that claims
#               to measure institution-level QA over French research output
#               cannot be built from one region's labs.
REGISTRY_FILES = {"national": "structures_national_v1.json"}


def resolve_registry(registry: str) -> Path:
    if registry == "auto":
        for name in ("national",):
            p = REFS_DIR / REGISTRY_FILES[name]
            if p.exists():
                return p
        raise FileNotFoundError("no structures registry in refs/")
    p = REFS_DIR / REGISTRY_FILES[registry]
    if not p.exists():
        raise FileNotFoundError(
            f"{p} is missing -- build it with "
            f"`python -m halbench.generation.build_refs structs-national`"
            if registry == "national" else f"{p} is missing")
    return p


def load_refs(policy: str,
              registry: str = "auto") -> tuple[dict, dict, dict, str]:
    """Venue forms come from the national, venue-first table.

    The national table (venue-first, via conferenceTitle_t) has usable recall;
    a lab-scoped harvest matched only 5 of 98 NeurIPS deposits in 2025.
    Per-lab volumes are measured at generation time (`lab_venue_volumes`).
    """
    core = json.loads((REFS_DIR / "core_rank_v1.json").read_text(encoding="utf-8"))
    structs = json.loads(resolve_registry(registry).read_text(encoding="utf-8"))

    nat_path = REFS_DIR / "venue_candidates_national_v1.json"
    cands = json.loads(nat_path.read_text(encoding="utf-8"))
    # Which table was used, for ref_versions.
    venue_ref_id = cands["_meta"].get("version", "unknown")

    ov = load_venue_overrides()
    if ov:
        venue_ref_id = f"{venue_ref_id}+{ov['version']}"

    venues: dict[str, dict] = {}
    for key, v in cands["venues"].items():
        canon = ov["canon"].get(key) if ov else None
        forms = []
        for c in v["candidates"]:
            sf = c["surface_form"]
            # A form that names a DIFFERENT conference is excluded under every
            # policy, including `approved`. This is the ICML/MLN class: ICML's
            # accepted list carried MLN, ICMLCN, LOD, ICMLT and MLCR forms, and
            # 5 of the 56 gold docids in topkauthors-ile-de-france-icml were
            # MLN or LOD papers. See build_refs.audit_surface_form.
            if c.get("name_audit") == "names_other_venue":
                continue

            # Full-paper companion tracks (ACL/EMNLP/NAACL/EACL Findings) are
            # IN scope by declared policy, but build_refs flags every one of
            # them `satellite_suspected` AND grades many `weak` -- "Findings of
            # the Association for Computational Linguistics: EMNLP 2025" shares
            # almost no words with EMNLP's CORE title, so title_overlap is low.
            # Between them those two flags drop all 87 anchored Findings
            # deposits. The keep rule therefore overrides both, but only when
            # the form actually carries the venue's own acronym, so the override
            # cannot let an unrelated "findings" string in.
            kept_track = (bool(ov) and any(k.search(sf) for k in ov["keep"])
                          and c.get("has_acronym_token"))

            if policy == "approved":
                ok = c["approved"] is True
            else:  # provisional
                ok = (c["approved"] is True) or kept_track or (
                    c["approved"] is None
                    and c["evidence"] == "strong"
                    and not c["satellite_suspected"])
            if not ok:
                continue

            # Venues whose acronym is an ordinary English word ("Networking",
            # "CLOUD", "SERVICES") match any title containing that word, because
            # build_refs grades a one-word title_overlap as `strong`. For those
            # venues only, a hand-written canonical name pattern replaces the
            # acronym heuristic. Venues absent from the file are untouched.
            if canon is not None and not canon.search(sf):
                continue

            # Non-archival / short-form tracks are out of scope by declared
            # policy: extended abstracts, late-breaking work, work-in-progress,
            # adjunct, doctoral consortia, poster/demo sessions, companions.
            if ov and not kept_track and any(e.search(sf) for e in ov["excl"]):
                continue

            forms.append(c)
        if forms:
            venues[key] = {
                "label": v["label"],
                "core_title": v["core_title"],
                "core_rank": v["core_rank"],
                "forms": [c["surface_form"] for c in forms],
                # Per-lab volumes are measured live by lab_venue_volumes.
                "by_struct": {},
            }
    return core, venues, structs, venue_ref_id


# ---------------------------------------------------------------------------
# Which venue-forms set did an item's oracle actually use?
# ---------------------------------------------------------------------------
#
# ONE definition, called by build() at generation time AND by every
# re-derivation script. It is a function rather than inline set comprehensions
# because an inline copy is easily written WITHOUT the rank predicate:
#
#     sorted({f for v in venues.values() for f in v["forms"]})        # wrong
#
# That silently re-derives the 113 rank-scoped items (43 ratio, 46 ratio_b,
# 24 compare_labs) over A*+A+B -- 25,208 surface forms against the 12,410
# (A*/A) or 12,798 (B) they were built from, a 2.0x inflation on both. The
# resulting extra docids are indistinguishable from corpus drift, which is
# precisely the signal Class H depends on. Keep the definition here; do not
# re-inline it.

AA_RANKS = ("A*", "A")
B_RANKS = ("B",)


def forms_by_rank(venues: dict, ranks: tuple[str, ...]) -> list[str]:
    """Surface forms of every venue the CORE table gives one of `ranks`."""
    return sorted({f for v in venues.values() for f in v["forms"]
                   if v.get("core_rank") in ranks})


def oracle_numerator_forms(item: dict, venues: dict) -> list[str]:
    """The venue-forms set `item`'s oracle was GENERATED from.

    Rank-scoped items do not store their ~12k forms inline (they would dominate
    the panel file); they store the rank slot and a count. This rebuilds the set
    from `venues` and then ASSERTS it against the stored count, so a reference
    bump or a wrong rank predicate fails loudly here instead of quietly moving
    gold. The count check is the whole point -- an unverified rebuild is exactly
    the bug this function exists to close.
    """
    o = item["oracle"]
    ranks = B_RANKS if o.get("numerator_core_rank") == "B" else AA_RANKS
    forms = forms_by_rank(venues, ranks)

    expect = o.get("numerator_venue_forms_n")
    if expect is not None and len(forms) != expect:
        raise ValueError(
            f"{item.get('item_id')}: rebuilt {len(forms)} venue forms for rank "
            f"{'/'.join(ranks)} but the item was generated from {expect}. The "
            f"reference table moved, or the rank predicate is wrong. Re-deriving "
            f"on this set would report the difference as drift."
        )
    return forms


def answerable_without_refs(item: dict) -> bool:
    """Can this question be answered with the reference files withdrawn?

    THE RULE: the question must name every venue the oracle selects, or the
    oracle must select on no venue at all.

    - Names a venue ("how many papers did LTCI publish at ICASSP") -> YES. The
      agent has to discover ICASSP's surface forms itself by faceting
      conferenceTitle_s, which is expensive and lossy, but it is *possible* and
      the cost difference is exactly what the ON/OFF comparison prices.
    - Selects on no venue ("on how many papers do IRIT and LAAS appear
      together") -> YES. Nothing withheld is involved.
    - Selects a venue SET the question does not enumerate ("at venues ranked A
      or A*", "at a top-tier AI/ML conference") -> NO. With the CORE file
      withdrawn the words "ranked" and "top-tier" have no referent at all, so a
      correct agent cannot know what is being asked. Measured on such an item: a
      model spent all 30 requests, recovered the denominator EXACTLY (120) and
      only 11 of 19 numerator ids. That is construction-infeasible, not
      difficult, and scoring it as a model failure is a benchmark bug.

    Derived structurally so it cannot drift from the item. Marked per item
    because the exclusion has to be reported, not silently applied.
    """
    named_venue = bool((item.get("slots") or {}).get("venue")
                       or (item.get("slots") or {}).get("venue_literal"))
    if named_venue:
        return True
    o = item.get("oracle") or {}
    selects_on_venue = bool(
        o.get("venue_forms") or o.get("numerator_venue_forms_n"))
    return not selects_on_venue


def item_refs_policy(item: dict) -> str:
    """The venue-table policy an item recorded, as load_refs() wants it."""
    return "approved" if "approved" in item["ref_versions"]["venues"] else "provisional"


_STRUCT_LABEL_CACHE: dict[str, str] = {}


def resolve_struct_labels(struct_ids: list[str]) -> dict[str, str]:
    """structId -> official label, batched through ref/structure/ and memoised.

    One OR'd query covers a whole top-k head, so a 20-item topk_labs run costs
    ~20 extra calls rather than ~300. Ids that do not resolve are simply absent
    from the result; the caller keeps them under a `structId N` placeholder
    rather than dropping a real lab because a lookup failed.
    """
    from halbench.generation.build_refs import ref_query

    want = [s for s in struct_ids if s not in _STRUCT_LABEL_CACHE]
    for i in range(0, len(want), 40):
        chunk = want[i:i + 40]
        try:
            docs = ref_query("docid:(" + " OR ".join(chunk) + ")",
                             rows=len(chunk) * 2)
        except Exception:                                   # noqa: BLE001
            continue
        for d in docs:
            sid, lab = str(d.get("docid", "")), d.get("label_s")
            if sid and lab:
                _STRUCT_LABEL_CACHE[sid] = lab
    return {s: _STRUCT_LABEL_CACHE[s] for s in struct_ids
            if s in _STRUCT_LABEL_CACHE}


_VENUE_OVERRIDES: dict | None = None
_VENUE_OVERRIDES_LOADED = False


def load_venue_overrides() -> dict | None:
    """Compiled venue-form overrides, or None if the file is absent.

    Separate from the candidate table on purpose: the table is a 33 MB machine
    harvest that costs thousands of API calls to rebuild, while these are ~20
    hand-written patterns that need to be reviewable in a diff. Applying them at
    consumption time means correcting the oracle never requires a rebuild.
    """
    global _VENUE_OVERRIDES, _VENUE_OVERRIDES_LOADED
    if _VENUE_OVERRIDES_LOADED:
        return _VENUE_OVERRIDES
    _VENUE_OVERRIDES_LOADED = True
    path = REFS_DIR / "venue_overrides_v1.json"
    if not path.exists():
        _VENUE_OVERRIDES = None
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    _VENUE_OVERRIDES = {
        "version": raw["_meta"]["version"],
        "canon": {k: re.compile(v["pattern"], re.I)
                  for k, v in raw["canonical_patterns"].items()},
        "excl": [re.compile(p, re.I) for p in raw["exclude_track_patterns"]],
        "keep": [re.compile(p, re.I) for p in raw["keep_track_patterns"]],
        "track_policy": raw["_meta"]["track_policy"]["rule"],
    }
    return _VENUE_OVERRIDES


def _merge_by_struct(forms: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for c in forms:
        for sid, n in c["by_struct"].items():
            out[sid] = out.get(sid, 0) + n
    return out


# ---------------------------------------------------------------------------
# Question rendering
# ---------------------------------------------------------------------------


# Everything that is TRUE OF EVERY ITEM lives in the system prompt, not in the
# question. Restating the deposit-date anchor, the structId list, the "use the
# provided alias file" instruction and the output contract in every question
# adds roughly 60 words of identical boilerplate per item. That is bad for three
# reasons: it buries the actual question, it makes the EN/FR pair
# harder to keep aligned, and it means changing the output contract requires
# regenerating every item's text. Invariant 2 ("anything the oracle pins, the
# task exposes") is satisfied by the PROMPT AS A WHOLE, not by the question
# string alone.

SYSTEM_PROMPT_EN = """\
You answer institution-level bibliometric questions about the HAL open archive \
(https://api.archives-ouvertes.fr/search/), a Solr-backed index of French \
research output. You have tool access to that API.

Scope of every question
- Consider ONLY deposits submitted to HAL on or before 1 August 2026. Deposits \
made after that instant are out of scope even if they match in every other way.
- `submittedDate_tdate` is the DEPOSIT date and is what the cutoff above refers \
to. `producedDate` / `producedDateY_i` is the PUBLICATION date and is what \
questions about years refer to. They are different fields; do not conflate them.
- "Conference paper" means `docType_s:COMM`.
- When a question gives a topic expression in quotation marks, use the quoted \
text as an EXACT phrase query over the tokenised title and keyword fields \
(`title_t` or `keyword_t`). Do not broaden it with synonyms or translations, \
and do not treat a match in another field as a topic match.
- When a question follows, compares or ranks authors, identify an author by the \
exact name string recorded on the HAL deposit (`authFullName_s`). HAL does not \
provide a complete author identifier, so do not silently merge name variants or \
attempt to resolve homonyms.
- For doctoral-thesis questions, count a person as a supervisor only when HAL \
records that person in `director_s`. This is the official thesis director; do \
not infer an unrecorded co-supervisor.
- A paper counts as being AT a conference only if it appeared in that \
conference's archival programme. Full-paper companion tracks count -- notably \
Findings of the ACL/EMNLP/NAACL/EACL, which are papers at those conferences. \
Non-archival and short-form tracks do NOT count: extended abstracts, \
late-breaking work, work-in-progress sessions, adjunct proceedings, doctoral \
consortia, poster and demo sessions, and companion volumes.
- Questions about which LABORATORIES published the most exclude \
institution-level containers -- Inria centres ("Centre Inria de ..."), the \
Institut universitaire de France, and bare CNRS / INSERM / INRAE / CEA. Those \
hold largely the same deposits as the laboratories they host, so counting them \
beside those laboratories would report the same papers twice. Rank the \
laboratories themselves.

Reference files provided with this task are authoritative
- Use them without being told to. Questions do not name them; they say "ranked \
A or A*" or "a laboratory in Bretagne" and it is these files that settle what \
that means.
- The CORE2023 conference ranking file DEFINES a venue's rank. A venue is "A*", \
"A" or "B" only if that file says so, and a question asking about one rank means \
exactly that rank -- "ranked B" does not include A or A*. Do not substitute your \
own knowledge of a venue's prestige, and treat a venue absent from the file as \
simply not covered. The file holds 60 A*, 117 A and 220 B venues; B venues are \
ranked and in scope, they are simply less well known, so recalling them is not a \
substitute for looking them up.
- "A top-tier artificial-intelligence or machine-learning conference" means a \
venue the CORE2023 file ranks A or A* whose primary Field of Research code is \
4602 (Artificial Intelligence, which in this classification also covers natural \
language processing, robotics and planning) or 4611 (Machine Learning). 28 \
venues qualify.
- The structure file DEFINES which laboratories exist, their acronyms and the \
region and city each one is in. When a question restricts to a region, that \
file is what settles which laboratories are in scope.
- The venue alias file DEFINES which HAL conference-title strings belong to \
which venue. HAL stores venue names as free text with thousands of surface \
forms, and `conferenceTitle_s` is an exact-match, case-sensitive field. Count a \
paper as being at a venue only when its conference title is one of the surface \
forms listed for that venue. Do not match on your own guess at a venue's name, \
and do not count a workshop, tutorial, demonstration, Findings companion \
volume, or a regional chapter conference as the main venue.
- The structure file lists the `structId_i` values that represent each \
laboratory. A lab often has SEVERAL, because institutional mergers issue new \
ids that HAL does not chain to the old ones, and a filter on a single id can \
miss a large share of a lab's history -- for one lab in this registry the \
current id alone misses 43%. Resolving a laboratory named in a question to its \
full set of ids is part of the task: use `ref/structure/`, and be aware that an \
acronym search alone is not enough, because French labs share acronyms. Match \
on the city and supervising institutions stated in the question, and check \
`valid_s` and `aliasDocid_i` before concluding one id covers the whole history.

Answer format
- Report the list of HAL `docid` values that satisfy the question, and then the \
derived figure asked for: a count, a numerator/denominator/ratio, or -- for a \
question comparing two periods or two laboratories -- both counts and which \
side is higher.
- The docid list is the answer; the numbers must be consistent with it."""

SYSTEM_PROMPT_FR = """\
Vous répondez à des questions bibliométriques à l'échelle des institutions sur \
l'archive ouverte HAL (https://api.archives-ouvertes.fr/search/), un index Solr \
de la production scientifique française. Vous avez accès à cette API via des \
outils.

Portée de toute question
- Ne prendre en compte QUE les dépôts soumis à HAL au plus tard le 1er août \
2026. Les dépôts postérieurs sont hors périmètre.
- `submittedDate_tdate` est la date de DÉPÔT et correspond à la limite \
ci-dessus. `producedDate` / `producedDateY_i` est la date de PUBLICATION et \
correspond aux années mentionnées dans les questions. Ce sont deux champs \
distincts ; ne pas les confondre.
- « Communication » signifie `docType_s:COMM`.
- Lorsqu'une question donne une expression thématique entre guillemets, \
utiliser cette chaîne comme expression EXACTE dans les champs tokenisés du \
titre ou des mots-clés (`title_t` ou `keyword_t`). Ne pas élargir la recherche \
avec des synonymes ou des traductions, et ne pas considérer une occurrence \
dans un autre champ comme une correspondance thématique.
- Lorsqu'une question suit, compare ou classe des auteurs, identifier chaque \
auteur par la chaîne de nom enregistrée dans le dépôt HAL (`authFullName_s`). \
HAL ne fournit pas d'identifiant d'auteur complet : ne pas fusionner les \
variantes de nom et ne pas tenter de résoudre les homonymes.
- Pour les questions portant sur des thèses de doctorat, ne compter une \
personne comme directeur ou directrice que si HAL l'enregistre dans \
`director_s`. Il s'agit de la direction officielle ; ne pas déduire un \
co-encadrement absent du dépôt.
- Un article ne compte comme publié À une conférence que s'il figure au \
programme archivé de celle-ci. Les tracks companion à articles complets \
comptent — notamment les Findings de l'ACL/EMNLP/NAACL/EACL, qui sont bien des \
articles de ces conférences. Ne comptent PAS : résumés étendus (« extended \
abstracts »), « late-breaking work », sessions « work-in-progress », actes \
« adjunct », consortiums doctoraux, sessions posters et démonstrations, et \
volumes « companion ».
- Les questions demandant quels LABORATOIRES ont le plus publié excluent les \
structures de niveau institutionnel : centres Inria (« Centre Inria de … »), \
l'Institut universitaire de France, et CNRS / INSERM / INRAE / CEA seuls. Ces \
structures portent en grande partie les mêmes dépôts que les laboratoires \
qu'elles hébergent ; les compter à côté de ces laboratoires reviendrait à \
compter deux fois les mêmes articles. Classer les laboratoires eux-mêmes.

Les fichiers de référence fournis font autorité
- Les utiliser sans qu'on le demande. Les questions ne les nomment pas : elles \
disent « classé A ou A* » ou « un laboratoire de Bretagne », et ce sont ces \
fichiers qui déterminent ce que cela signifie.
- Le fichier de classement CORE2023 DÉFINIT le rang d'un lieu. Un lieu est \
« A* », « A » ou « B » uniquement si ce fichier l'indique, et une question \
portant sur un rang désigne exactement ce rang : « classé B » n'inclut pas A ni \
A*. Ne pas substituer vos propres connaissances ; un lieu absent du fichier est \
simplement non couvert. Le fichier contient 60 lieux A*, 117 A et 220 B ; les \
lieux B sont classés et dans le périmètre, ils sont seulement moins connus, donc \
les citer de mémoire ne remplace pas une consultation du fichier.
- « Une conférence majeure en intelligence artificielle ou en apprentissage \
automatique » désigne un lieu classé A ou A* dans CORE2023 dont le code de \
domaine principal est 4602 (intelligence artificielle, qui dans cette \
classification couvre aussi le traitement des langues, la robotique et la \
planification) ou 4611 (apprentissage automatique). 28 lieux y répondent.
- Le fichier de structures DÉFINIT les laboratoires existants, leurs acronymes, \
ainsi que la région et la ville de chacun. Lorsqu'une question se restreint à \
une région, c'est ce fichier qui détermine les laboratoires concernés.
- Le fichier d'alias DÉFINIT quelles chaînes de titre de conférence HAL \
correspondent à quel lieu. HAL enregistre ces noms en texte libre avec des \
milliers de formes, et `conferenceTitle_s` est un champ à correspondance exacte \
et sensible à la casse. Ne compter une communication comme relevant d'un lieu \
que si son titre de conférence figure parmi les formes listées pour ce lieu. Ne \
pas compter un atelier, un tutoriel, une démonstration, un volume « Findings », \
ni une conférence de chapitre régional comme le lieu principal.
- Le fichier de structures liste les `structId_i` représentant chaque \
laboratoire. Un laboratoire en possède souvent PLUSIEURS, car les fusions \
d'établissements créent de nouveaux identifiants que HAL ne relie pas aux \
anciens : filtrer sur un seul identifiant peut perdre une grande partie de \
l'historique du laboratoire. Résoudre un laboratoire nommé dans la question \
vers l'ensemble complet de ses identifiants fait partie de la tâche : utiliser \
`ref/structure/`, en sachant qu'une recherche par acronyme ne suffit pas, car \
des laboratoires français partagent leurs acronymes. S'appuyer sur la ville et \
les tutelles indiquées dans la question, et vérifier `valid_s` et \
`aliasDocid_i` avant de conclure qu'un seul identifiant couvre tout \
l'historique.

Format de réponse
- Indiquer la liste des `docid` HAL satisfaisant la question, puis la valeur \
dérivée demandée : un décompte, un numérateur/dénominateur/ratio, ou — pour une \
question comparant deux périodes ou deux laboratoires — les deux décomptes et \
le côté le plus élevé.
- La liste de docids constitue la réponse ; les nombres doivent être \
cohérents."""


def slugify(s: str) -> str:
    """Accent-folding slug for item_ids.

    A plain [^a-z0-9]+ substitution turns every accented character into a
    hyphen, which produces item_ids like `topkauthors-le-de-france-...` for
    Île-de-France and `auvergne-rh-ne-alpes` for Auvergne-Rhône-Alpes. item_ids
    are read by humans and joined against snapshots, so they have to be
    recognisable.
    """
    folded = unicodedata.normalize("NFKD", s)
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "-", folded.lower()).strip("-")


def ids_prose(struct_ids: list[int]) -> str:
    return ", ".join(str(i) for i in struct_ids)


# type_s values seen in the registry's parent_registry that are real
# supervising bodies (universities, CNRS, Inria, hospital centres...) as
# opposed to `regrouplaboratory` peer-federations (e.g. "Réseau
# nanophotonique et optique") -- those are
# co-participation groupings, not "belongs to" facts, and would read as noise
# rather than a disambiguating clue in a question.
SUPERVISORY_TYPES = {"institution", "regroupinstitution"}


# How many supervising institutions a question names. LORIA's registry entry
# carries SEVEN, because `parent_institutions` is the union over all of the lab's
# structIds and the OLD id still lists the pre-2012 bodies that merged into
# Université de Lorraine (UHP, Université Nancy 2, INPL). Naming all seven is
# both noisy and partly anachronistic, and worse, it asks the agent to match
# supervisors that the lab's CURRENT ref/structure/ record does not list.
SEMANTIC_MAX_INSTITUTIONS = 4


def semantic_facts(lv: dict) -> tuple[list[str], str]:
    """Parent institutions (filtered to real supervisors) + consortium, for
    the semantic withhold mode. Returns (institution_names, consortium).

    Preference order is the PRIMARY member's parents first -- the structId
    holding the most deposits, i.e. the record an agent resolving this lab today
    will actually land on -- then the rest, capped. So the stated facts are
    checkable against the current record rather than only against a merged
    history the agent has no reason to reconstruct first.
    """
    supervisors = [p for p in lv.get("parent_institutions", [])
                   if p.get("type_s") in SUPERVISORY_TYPES]
    members = lv.get("members") or []
    primary_parents = set(members[0].get("parent_ids") or []) if members else set()
    ranked = sorted(supervisors,
                    key=lambda p: 0 if p.get("struct_id") in primary_parents else 1)
    insts = [p["acronym_s"] or p["label"]
             for p in ranked[:SEMANTIC_MAX_INSTITUTIONS]]
    return insts, lv.get("consortium", "") or ""


def lab_name(lv: dict, acr: str) -> str:
    """The string a question uses to NAME a lab: the acronym, almost always.

    A lab is called LORIA, not "Laboratoire Lorrain de Recherche en Informatique
    et ses Applications" -- that is how the question should read too. Falling
    back to the official label whenever the acronym has a national homonym
    produces questions nobody would ask.

    Ambiguity is handled by ADDING THE CITY (see lab_gloss), not by swapping in
    a longer name, because the city is what actually separates the homonyms:
    measured over the 12 ambiguous acronyms in the registry, every homonym
    holding anchored deposits sits in a different city or country from the
    intended lab -- LORIA's is in Ivry-sur-Seine, CRAN's in Paris, IMS's in Okazaki /
    London / Göttingen, IRMA's in Caen. So acronym + city is uniquely
    identifying wherever a bare acronym is not.

    The official label is used only when there is no usable acronym: absent, or
    1-2 characters ("GR" for Géosciences Rennes). For those labs the official
    name is itself short and natural.
    """
    if acr and len(acr) >= 3:
        return acr
    name = lv.get("official_name") or acr
    # HAL labels usually end with the acronym in brackets ("Laboratoire ...
    # et de l'imagerie [ICube]"), which would repeat it: "ICube — ... [ICube]".
    return re.sub(r"\s*\[[^\]]+\]\s*$", "", name).strip() or acr


def lab_ref(acr: str, lv: dict, disclose: bool, fr: bool = False,
           semantic: bool = False) -> str:
    """How a question names a lab.

    disclose=True   -> hand over the structIds, so the item tests aggregation
                       and venue matching only. OFF BY DEFAULT and reachable
                       only via `--disclose-structids yes|both`: a question
                       carrying `structId_i 206040` has already done the
                       structure-resolution half of the task for the agent,
                       which is the half HAL's curated référentiel is the
                       reason to care about. Retained solely as an ablation
                       that measures what that resolution costs.
    disclose=False, semantic=False (default) -> name the lab officially and
                       make the agent resolve its own structIds via
                       ref/structure/. Real multi-step problem (reject acronym
                       homonyms, notice non-aliased predecessor ids), but it
                       leans on the agent matching a literal name string --
                       the official name is included because the acronym
                       ALONE is ambiguous ("CRAN" also matches Centre de
                       Recherche sur l'Amérique du Nord; "IRMA" matches two
                       unrelated institutes).
    disclose=False, semantic=True -> name the lab by acronym plus its REAL
                       supervising institutions (Université de Lorraine, CNRS,
                       Inria, ...) and consortium membership, harvested from
                       ref/structure/'s own parentDocid_i
                       (`build_refs.resolve_parent_registry`) -- never
                       hand-typed. This swaps "match this name string" for
                       "navigate ref/structure/'s relational facts", which is
                       the harder and more agentic disambiguation task: an
                       agent must fetch every acronym match and keep only the
                       one whose parent institutions overlap the ones stated,
                       the same check build_refs.py already does internally
                       (department/kinship gating) to catch the CRAN/IRMA
                       homonyms, now surfaced to the agent instead of hidden
                       in the pipeline. Falls back to name mode if a lab's
                       refs predate parent_institutions (older ref version).
    """
    if disclose:
        ids = ids_prose(lv["struct_ids"])
        return f"{acr} (structId_i {ids})"

    shown = lab_name(lv, acr)
    city = lab_city_qualifier(lv, acr)
    if not city:
        return shown
    return f"{shown} ({city})"


def needs_city(lv: dict) -> bool:
    """Whether a bare acronym would be ambiguous for this lab.

    Absent when a registry has no homonym audit; its acronyms are then
    trusted and no city is added.
    """
    unique = lv.get("acronym_is_unique_nationally")
    return unique is False


def lab_city_qualifier(lv: dict, acr: str) -> str:
    """The city, but ONLY when the name alone would not identify the lab.

    Adding it unconditionally makes the questions read like registry entries
    rather than questions. It is added when the acronym has a national
    homonym holding anchored deposits, and otherwise omitted -- 36 of the
    registry's 48 labs need nothing beyond their acronym.

    The city is the parsed commune, not a metro area: LORIA is in
    Vandoeuvre-lès-Nancy and IMS in Talence, which is how those labs give their
    own address. Substituting "Nancy" and "Bordeaux" would read more smoothly
    but would be hand-typed rather than derived, and the homonym check that
    licenses this disambiguation was run against the commune.
    """
    if not needs_city(lv):
        return ""
    return lv.get("city") or ""


# ---------------------------------------------------------------------------
# Paraphrasing.
#
# With one wording per template, 75 of 188 items were the SAME sentence with
# different slots. A benchmark whose questions are that uniform
# measures a model against one phrasing, and an agent can pattern-match the
# template instead of reading the question.
#
# Every variant below must be answered by exactly the SAME oracle query -- the
# procedure does not change, only the surface. That is the point: it isolates
# phrasing sensitivity from task difficulty. Variants are therefore checked to
# preserve lab, venue and window, and nothing else may vary.
#
# Selection is deterministic in the item's own identity, so a rebuild reproduces
# the same wording and drift comparisons stay joinable across panels.
def phrasing(seed: str, n: int) -> int:
    return hashlib.sha256(seed.encode("utf-8")).digest()[0] % n


def render_count(acr, lv, venue, y0, y1, disclose, semantic=False,
                 seed: str = "") -> tuple[str, str]:
    lab = lab_ref(acr, lv, disclose, semantic=semantic)
    labf = lab_ref(acr, lv, disclose, fr=True, semantic=semantic)
    en_forms = [
        f"How many conference papers affiliated with {lab} were published at "
        f"{venue} between {y0} and {y1}?",
        f"Between {y0} and {y1}, how many papers did {lab} publish at {venue}?",
        f"Count the {venue} papers with a {lab} affiliation published between "
        f"{y0} and {y1}.",
        f"What is {lab}'s {venue} output for {y0}–{y1}, counted in papers?",
        f"How many times did {lab} appear at {venue} between {y0} and {y1}?",
    ]
    fr_forms = [
        f"Combien de communications affiliées à {labf} ont été publiées à "
        f"{venue} entre {y0} et {y1} ?",
        f"Entre {y0} et {y1}, combien d'articles {labf} a-t-il publiés à "
        f"{venue} ?",
        f"Dénombrez les communications à {venue} portant une affiliation "
        f"{labf}, publiées entre {y0} et {y1}.",
        f"Quelle est la production de {labf} à {venue} sur {y0}–{y1}, en "
        f"nombre de communications ?",
        f"Combien de fois {labf} est-il présent à {venue} entre {y0} et {y1} ?",
    ]
    i = phrasing(seed or f"count|{acr}|{venue}|{y0}|{y1}", len(en_forms))
    return en_forms[i], fr_forms[i]


def render_collab(acr_a, lv_a, acr_b, lv_b, y0, y1, disclose, semantic=False,
                  seed: str = "") -> tuple[str, str]:
    a = lab_ref(acr_a, lv_a, disclose, semantic=semantic)
    b = lab_ref(acr_b, lv_b, disclose, semantic=semantic)
    fa = lab_ref(acr_a, lv_a, disclose, fr=True, semantic=semantic)
    fb = lab_ref(acr_b, lv_b, disclose, fr=True, semantic=semantic)
    en_forms = [
        f"How many conference papers published between {y0} and {y1} are "
        f"affiliated with BOTH {a} and {b}?",
        f"How many papers from {y0}–{y1} do {a} and {b} co-author?",
        f"Count the {y0}–{y1} conference papers carrying an affiliation to {a} "
        f"and to {b} at the same time.",
        f"On how many conference papers between {y0} and {y1} do {a} and {b} "
        f"appear together?",
    ]
    fr_forms = [
        f"Combien de communications publiées entre {y0} et {y1} sont "
        f"affiliées à LA FOIS à {fa} et à {fb} ?",
        f"Combien d'articles de {y0}–{y1} {fa} et {fb} co-signent-ils ?",
        f"Dénombrez les communications de {y0}–{y1} portant simultanément une "
        f"affiliation à {fa} et à {fb}.",
        f"Sur combien de communications entre {y0} et {y1} {fa} et {fb} "
        f"apparaissent-ils ensemble ?",
    ]
    i = phrasing(seed or f"collab|{acr_a}|{acr_b}|{y0}|{y1}", len(en_forms))
    return en_forms[i], fr_forms[i]


def render_setdiff(acr_a, lv_a, acr_b, lv_b, y0, y1, disclose, semantic=False):
    en = (f"Which conference papers affiliated with "
          f"{lab_ref(acr_a, lv_a, disclose, semantic=semantic)} and published between {y0} and "
          f"{y1} are NOT also affiliated with "
          f"{lab_ref(acr_b, lv_b, disclose, semantic=semantic)}?")
    fr = (f"Quelles communications affiliées à "
          f"{lab_ref(acr_a, lv_a, disclose, fr=True, semantic=semantic)} et publiées entre {y0} et "
          f"{y1} ne sont PAS également affiliées à "
          f"{lab_ref(acr_b, lv_b, disclose, fr=True, semantic=semantic)} ?")
    return en, fr


def render_compare_windows(acr, lv, venue, wa, wb, disclose,
                           semantic=False, seed: str = "") -> tuple[str, str]:
    name = lab_ref(acr, lv, disclose, semantic=semantic)
    nf = lab_ref(acr, lv, disclose, fr=True, semantic=semantic)
    en_forms = [
        f"Did {name} publish more conference papers at {venue} in "
        f"{wa[0]}–{wa[1]} than in {wb[0]}–{wb[1]}? Report both counts and say "
        f"which period is higher.",
        f"Compare {name}'s {venue} output between {wa[0]}–{wa[1]} and "
        f"{wb[0]}–{wb[1]}. Give both counts and name the stronger period.",
        f"Which period saw more {venue} papers from {name}, {wa[0]}–{wa[1]} or "
        f"{wb[0]}–{wb[1]}? Report both counts.",
    ]
    fr_forms = [
        f"{nf} a-t-il publié plus de communications à {venue} en "
        f"{wa[0]}–{wa[1]} qu'en {wb[0]}–{wb[1]} ? Indiquer les deux "
        f"décomptes et la période la plus élevée.",
        f"Comparez la production de {nf} à {venue} entre {wa[0]}–{wa[1]} et "
        f"{wb[0]}–{wb[1]}. Donner les deux décomptes et la période la plus "
        f"forte.",
        f"Quelle période compte le plus de communications de {nf} à {venue}, "
        f"{wa[0]}–{wa[1]} ou {wb[0]}–{wb[1]} ? Indiquer les deux décomptes.",
    ]
    i = phrasing(seed or f"cmpwin|{acr}|{venue}|{wa}|{wb}", len(en_forms))
    return en_forms[i], fr_forms[i]


def render_compare_labs(acr_a, lv_a, acr_b, lv_b, y0, y1, edition, disclose,
                        semantic=False, rank_phrase="ranked A or A*",
                        rank_phrase_fr="classés A ou A*",
                        seed: str = "") -> tuple[str, str]:
    na = lab_ref(acr_a, lv_a, disclose, semantic=semantic)
    nb = lab_ref(acr_b, lv_b, disclose, semantic=semantic)
    fa = lab_ref(acr_a, lv_a, disclose, fr=True, semantic=semantic)
    fb = lab_ref(acr_b, lv_b, disclose, fr=True, semantic=semantic)
    en_forms = [
        f"Between {y0} and {y1}, which of {na} and {nb} published more "
        f"conference papers at venues {rank_phrase}? Report both counts and "
        f"name the higher one.",
        f"Over {y0}–{y1}, compare {na} and {nb} on conference papers at venues "
        f"{rank_phrase}. Give both counts and say which leads.",
        f"Who published more at venues {rank_phrase} between {y0} and {y1}, "
        f"{na} or {nb}? Report both counts.",
    ]
    fr_forms = [
        f"Entre {y0} et {y1}, lequel de {fa} et {fb} a publié le plus de "
        f"communications dans des lieux {rank_phrase_fr} ? Indiquer les deux "
        f"décomptes et nommer le plus élevé.",
        f"Sur {y0}–{y1}, comparez {fa} et {fb} sur les communications dans des "
        f"lieux {rank_phrase_fr}. Donner les deux décomptes et le meneur.",
        f"Qui a le plus publié dans des lieux {rank_phrase_fr} entre {y0} et "
        f"{y1}, {fa} ou {fb} ? Indiquer les deux décomptes.",
    ]
    i = phrasing(seed or f"cmplabs|{acr_a}|{acr_b}|{y0}|{y1}", len(en_forms))
    return en_forms[i], fr_forms[i]


def render_ratio(acr, lv, y0, y1, edition, disclose, semantic=False,
                 rank_phrase="ranked A or A*", rank_phrase_fr="classé A ou A*",
                 seed: str = "") -> tuple[str, str]:
    lab = lab_ref(acr, lv, disclose, semantic=semantic)
    labf = lab_ref(acr, lv, disclose, fr=True, semantic=semantic)
    en_forms = [
        f"Among the conference papers affiliated with {lab} published between "
        f"{y0} and {y1}, what proportion appeared at a venue {rank_phrase}?",
        f"What share of {lab}'s {y0}–{y1} conference output was at a venue "
        f"{rank_phrase}?",
        f"For {lab}, {y0}–{y1}: what fraction of its conference papers went to "
        f"venues {rank_phrase}?",
        f"Of all conference papers {lab} published between {y0} and {y1}, how "
        f"large a share appeared at a venue {rank_phrase}?",
    ]
    fr_forms = [
        f"Parmi les communications affiliées à {labf} publiées entre {y0} et "
        f"{y1}, quelle proportion a été présentée dans un lieu "
        f"{rank_phrase_fr} ?",
        f"Quelle part de la production en congrès de {labf} sur {y0}–{y1} a eu "
        f"lieu dans un lieu {rank_phrase_fr} ?",
        f"Pour {labf}, {y0}–{y1} : quelle fraction de ses communications a été "
        f"présentée dans un lieu {rank_phrase_fr} ?",
        f"Sur l'ensemble des communications publiées par {labf} entre {y0} et "
        f"{y1}, quelle part relève d'un lieu {rank_phrase_fr} ?",
    ]
    i = phrasing(seed or f"ratio|{acr}|{y0}|{y1}|{rank_phrase}", len(en_forms))
    return en_forms[i], fr_forms[i]


# ---------------------------------------------------------------------------
# Item construction
# ---------------------------------------------------------------------------


def f1(gold: set[str], pred: set[str]) -> float:
    tp = len(gold & pred)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return (2 * p * r / (p + r)) if (p + r) else 0.0


# An item only earns its place if a LAZY answer scores badly on it. For a
# setdiff, the lazy answer is "ignore the subtraction and return the minuend".
# Measured: cross-lab co-affiliation is typically ~0.4% of a lab's conference
# output, so that lazy answer scores F1 0.998 -- the item looks hard and
# discriminates nothing. Anything above this threshold is skipped and logged, so
# degenerate items are caught at generation time.
TRIVIAL_F1_MAX = 0.90

# A ratio whose numerator is a handful of papers is noise: one deposit edited
# after the anchor moves the answer by a large fraction (without this floor,
# items with numerators of 1 and 5 were generated).
RATIO_MIN_NUMERATOR = 10


# A comparison item's answer is one of three tokens, so a coin-flipping agent
# scores ~50% on it no matter how hard the underlying counting was. That is
# acceptable -- it is scored on the two counts as well -- but a NEAR TIE is not:
# with n_a=41 and n_b=42 the correct answer flips on a single deposit, and the
# anchor demonstrably does not freeze deposits (3.74% of the anchored corpus has
# been content-edited since the anchor instant, and 1.5% of published gold
# docids sit in that moving population). An item whose gold answer inverts under
# ordinary drift is not measuring the agent. So both sides must be non-empty and
# separated by this much before the item is emitted.
COMPARE_MIN_ABS_MARGIN = 5
COMPARE_MIN_REL_MARGIN = 0.15


def compare_margin_ok(n_a: int, n_b: int) -> tuple[bool, str]:
    if not n_a or not n_b:
        return False, f"one side is empty (n_a={n_a}, n_b={n_b})"
    d = abs(n_a - n_b)
    need = max(COMPARE_MIN_ABS_MARGIN,
               int(COMPARE_MIN_REL_MARGIN * max(n_a, n_b)))
    if d < need:
        return False, (f"margin {d} < {need} required (n_a={n_a}, n_b={n_b}) "
                       f"-- the answer would flip under ordinary drift")
    return True, ""


def winner_of(name_a: str, name_b: str, n_a: int, n_b: int) -> str:
    return name_a if n_a > n_b else (name_b if n_b > n_a else "tie")


def difficulty(n_calls: int, n_joins: int) -> str:
    score = n_calls + 2 * n_joins
    return "easy" if score <= 1 else ("medium" if score <= 4 else "hard")


def structid_leak_pattern(all_ids: set[int]) -> re.Pattern:
    """Alternation over the registry's ACTUAL structIds, word-bounded.

    Matching real ids rather than "any long number" is what keeps a legitimately
    quoted figure from being flagged, and the \\b keeps a year (2015) or a count
    from being mistaken for an id. `(?!)` is a never-matching pattern, for the
    empty-registry case.
    """
    if not all_ids:
        return re.compile(r"(?!)")
    return re.compile(r"\b(" + "|".join(str(i) for i in sorted(all_ids))
                      + r")\b")


def structid_leak(text: str, pat: re.Pattern) -> list[int]:
    return sorted({int(m) for m in pat.findall(text)})


def assert_no_structid_leak(items: list[dict], labs: dict) -> list[dict]:
    """Refuse to ship a withheld-ids panel whose questions contain structIds.

    A question with `(structId_i 206040)` spliced into it hands the agent the
    structure-resolution half of the task -- the half HAL's curated référentiel
    is the entire reason to care about. Such a leak is not visible: the
    questions read fine. This makes it checked.

    Only items claiming struct_ids_disclosed=False are examined; the disclosed
    ablation is supposed to contain ids.
    """
    pat = structid_leak_pattern(
        {s for lv in labs.values() for s in lv["struct_ids"]})
    leaks = []
    for it in items:
        if it.get("struct_ids_disclosed"):
            continue
        for lang in ("question_en", "question_fr"):
            found = structid_leak(it.get(lang) or "", pat)
            if found:
                leaks.append({"item_id": it["item_id"], "field": lang,
                              "struct_ids_found": found})
    return leaks


def make_item(item_id, family, en, fr, oracle, gold, derived,
              n_calls, n_joins, ref_versions, slots, disclose=False,
              semantic=True) -> dict:
    # Default FALSE. cities / topk_labs / topk_authors call this without a
    # disclose argument because they never name a lab by structId at all; a
    # True default would mislabel them as disclosed, and downstream checks that
    # gate on `struct_ids_disclosed` would then silently treat them wrongly.
    # False is also the literally true value here: no structId appears in these
    # questions.
    item = {
        "item_id": item_id,
        "family": family,
        # Class O is the executable-oracle track. Stated explicitly rather than
        # inferred from the *absence* of ``scorable: false`` / ``item_class: H``,
        # so a taxonomy table never depends on an implementation default.
        "item_class": "O",
        "scorable": True,
        "system_prompt_id": SYSTEM_PROMPT_ID,
        "struct_ids_disclosed": disclose,
        "lab_disclosure_mode": ("structid" if disclose
                                else ("semantic" if semantic else "name")),
        "question_en": en,
        "question_fr": fr,
        "oracle": oracle,
        "gold_docids": sorted(gold),
        "gold_derived": derived,
        "n_api_calls": n_calls,
        "n_ref_joins": n_joins,
        "difficulty": difficulty(n_calls, n_joins),
        "ref_versions": ref_versions,
        "anchor": ANCHOR,
        "slots": slots,
    }
    # Structural, computed from the recipe that was just built -- never guessed
    # and never read off a model's behaviour. Stamped here rather than in a
    # post-pass so an item cannot leave the generator without one, and so an
    # unrecognised oracle shape fails at the point it was constructed.
    item["oracle_steps"] = oracle_steps.classify(item)
    item["answerable_without_refs"] = answerable_without_refs(item)
    return item


# Time windows the templates are slot-filled over. With a single window the
# panel would vary by lab, venue, family, language and disclosure mode but NOT
# by time. The count family emits the same (lab, venue) question at each
# window, so a temporal grid (same question, different periods) exists to
# compare an agent -- and the drifting oracle -- across.
# Minimum gold-set size for a shippable item, applied to the EMITTED window.
# Below this an exact-set score is dominated by luck: a 2-document gold set is
# either fully right or catastrophically wrong on one deposit.
MIN_GOLD_PER_ITEM = 6
# topk_labs needs a deeper pool than a count item: it must still have k real
# laboratories left after institution-level containers are removed.
MIN_GOLD_TOPK = 10

DEFAULT_WINDOWS: list[tuple[int, int]] = [(2015, 2024)]


def build(n_target: int, policy: str, disclose: bool = False,
          emit_shared: bool = True, semantic: bool = True,
          windows: list[tuple[int, int]] | None = None,
          registry: str = "auto") -> tuple[list[dict], dict]:
    core, venues, structs, venue_ref_id = load_refs(policy, registry)
    edition = core["_meta"]["edition"]
    ref_versions = {
        "core": core["_meta"]["ref_id"],
        "venues": f"venue_candidates_{venue_ref_id}({policy})",
        "structures": structs["_meta"]["version"],
    }
    # SPLIT BY RANK. The venue table carries B as well as A/A*, and a single
    # union over `venues` would fold 220 B venues into every question that says "ranked A or A*" -- changing the gold
    # answer while the wording stayed put. Rank is the slot, so it has to be the
    # filter too.
    aa_forms = forms_by_rank(venues, AA_RANKS)
    b_forms = forms_by_rank(venues, B_RANKS)

    labs = {k: v for k, v in structs["labs"].items() if v["struct_ids"]}
    # Paired item ids, so the disclosed/withheld variants of the same question
    # are trivially joinable when reporting the ablation. `semantic` only ever
    # applies when disclose=False, hence its own suffix rather than a third
    # disclose value -- struct_ids_disclosed keeps meaning exactly "were raw
    # structId_i values shown", unaffected by which withheld-mode rendered it.
    id_suffix = "-idsgiven" if disclose else ("-idsheld-semantic" if semantic
                                              else "-idsheld")
    items: list[dict] = []
    skipped: list[dict] = []
    windows = windows or DEFAULT_WINDOWS
    Y0, Y1 = windows[0]   # families not yet windowed use the primary window

    # ---- count: pick (lab, venue) pairs with enough measured volume ---------
    #
    # Volume is MEASURED per lab (one facet each) -- see lab_venue_volumes().
    pairs = []
    for lab, lv in labs.items():
        for vkey, vol in lab_venue_volumes(lv["struct_ids"], Y0, Y1,
                                           venues).items():
            if vol >= 6:
                pairs.append((vol, lab, vkey))
    pairs.sort(key=lambda p: (-p[0], p[1], p[2]))

    # Regional balance. A pure volume ranking hands the whole count family to
    # the biggest labs, and the biggest labs cluster in Ile-de-France, Occitanie
    # and Auvergne-Rhone-Alpes -- which would reintroduce, one level down, the
    # exact regional narrowness that a national registry is meant to remove.
    # Capping items per region is what makes the panel national in fact and not
    # just in registry size.
    region_of = {k: (v.get("region") or "?") for k, v in labs.items()}
    # A registry without a `region` field maps every lab to "?" -- one bucket.
    # Capping that bucket would cut the count family to per_region_cap items
    # in total rather than per region, so balancing is
    # skipped entirely when the registry cannot support it.
    has_regions = len({r for r in region_of.values() if r != "?"}) > 1
    n_count = max(1, n_target // 2)
    per_region_cap = max(2, n_count // 4)
    per_region: dict[str, int] = {}
    balanced = []
    for vol, lab, vkey in pairs:
        r = region_of[lab]
        if has_regions and per_region.get(r, 0) >= per_region_cap:
            continue
        per_region[r] = per_region.get(r, 0) + 1
        balanced.append((vol, lab, vkey))

    # Each top pair emits one item per window. n_pairs is sized so
    # pairs x windows is approximately n_count.
    n_pairs = max(1, n_count // len(windows))
    made = 0
    for vol, lab, vkey in balanced[:n_pairs * 3]:
        if made >= n_count:
            break
        lv, v = labs[lab], venues[vkey]
        for wy0, wy1 in windows:
            if made >= n_count:
                break
            base = [ANCHOR_FQ, struct_clause(lv["struct_ids"]), "docType_s:COMM",
                    year_clause(wy0, wy1)]
            gold, calls = venue_docids_smart(base, v["forms"])
            # The floor is applied to the EMITTED window, not to the parent
            # window the pair was selected on. Selecting on 2015-2024 and then
            # splitting into narrower windows can leave gold sets of 2-3
            # documents -- a set that small is scored by luck, not capability.
            if len(gold) < MIN_GOLD_PER_ITEM:
                skipped.append({"family": "count", "lab": lab, "venue": vkey,
                                "window": [wy0, wy1], "n_gold": len(gold),
                                "reason": "empty gold set" if not gold else
                                          f"gold < {MIN_GOLD_PER_ITEM} in this window"})
                continue
            en, fr = render_count(lab, lv, v["label"], wy0, wy1, disclose, semantic,
                                  seed=f"count-{lab}-{vkey}-{wy0}_{wy1}".lower())
            items.append(make_item(
                f"count-{lab}-{vkey}-{wy0}_{wy1}".lower() + id_suffix, "count",
                en, fr,
                {"kind": "single", "fq": base,
                 "venue_forms": v["forms"], "venue_field": VENUE_FIELD},
                gold, {"count": len(gold)}, calls, 1, ref_versions,
                {"lab": lab, "struct_ids": lv["struct_ids"], "venue": vkey,
                 "venue_rank": v["core_rank"], "y0": wy0, "y1": wy1,
                 "n_venue_forms": len(v["forms"])}, disclose, semantic))
            made += 1

    # ---- setdiff: lab A's papers NOT co-affiliated with lab B -------------
    #
    # NOT "at venue A but not venue B". That version is VACUOUS: for LORIA, ICDAR-minus-ACL returned n_a=11,
    # n_b=22, gold=11 -- the subtraction removed exactly nothing. A COMM record
    # carries ONE conferenceTitle_s, so venue membership is mutually exclusive
    # by construction and A-minus-B always equals A. An item like that scores a
    # correct agent and a lazy agent identically.
    #
    # Structure co-affiliation is the opposite: a paper genuinely can be
    # affiliated with several labs at once, which is precisely the structured
    # multi-affiliation that HAL records and affiliation-string matching gets
    # wrong. So the subtraction does real work, and the item cannot be solved
    # without handling BOTH labs' full structId lists.
    n_diff = max(1, n_target // 4)
    lab_names = sorted(labs, key=lambda k: -max(
        (m["n_deposits"] for m in labs[k]["members"]), default=0))
    for i, lab_a in enumerate(lab_names):
        if sum(1 for it in items if it["family"] == "setdiff") >= n_diff:
            break
        for lab_b in lab_names[i + 1:]:
            ids_a = labs[lab_a]["struct_ids"]
            ids_b = labs[lab_b]["struct_ids"]
            base = [ANCHOR_FQ, struct_clause(ids_a), "docType_s:COMM",
                    year_clause(Y0, Y1)]
            # Pre-screen with two COUNTS. min_joint_share() is the exact
            # algebraic condition for clearing the trivial-F1 guard below, so
            # this rejects only what the guard would reject -- but at 2 count
            # queries per pair instead of 2 docid enumerations. Without it a run
            # spent ~2,240 enumerations on this family to keep one item.
            n_a = plain_count(base)
            n_joint = plain_count(base + [struct_clause(ids_b)])
            need = min_joint_share()
            if not n_joint or n_joint >= n_a:
                skipped.append({"family": "setdiff", "lab_a": lab_a,
                                "lab_b": lab_b,
                                "reason": f"no co-affiliation to subtract "
                                          f"(n_joint={n_joint})",
                                "screened": "counts only"})
                continue
            if n_a and (n_joint / n_a) < need:
                lazy = 2 * (n_a - n_joint) / (2 * n_a - n_joint)
                skipped.append({
                    "family": "setdiff", "lab_a": lab_a, "lab_b": lab_b,
                    "reason": "does not discriminate",
                    "trivial_f1_returning_minuend": round(lazy, 4),
                    "n_lab_a": n_a, "n_joint": n_joint,
                    "joint_share": round(n_joint / n_a, 4),
                    "joint_share_required": round(need, 4),
                    "screened": "counts only"})
                continue

            ga, ca = plain_docids(base)
            gb, cb = plain_docids(base + [struct_clause(ids_b)])
            gold = ga - gb
            if not gb or not gold:
                skipped.append({"family": "setdiff", "lab_a": lab_a,
                                "lab_b": lab_b,
                                "reason": f"no co-affiliation to subtract "
                                          f"(n_joint={len(gb)})"})
                continue
            # Recomputed on the real sets, because the screen used numFound and
            # the enumerated sets are what the gold answer is built from.
            lazy = f1(gold, ga)   # agent ignores the subtraction entirely
            if lazy > TRIVIAL_F1_MAX:
                skipped.append({
                    "family": "setdiff", "lab_a": lab_a, "lab_b": lab_b,
                    "reason": "does not discriminate",
                    "trivial_f1_returning_minuend": round(lazy, 4),
                    "n_lab_a": len(ga), "n_joint": len(gb)})
                continue
            en, fr = render_setdiff(lab_a, labs[lab_a], lab_b, labs[lab_b],
                                    Y0, Y1, disclose, semantic)
            items.append(make_item(
                f"setdiff-{lab_a}-not-{lab_b}-{Y0}_{Y1}".lower() + id_suffix,
                "setdiff",
                en, fr,
                {"kind": "difference", "fq_minuend": base,
                 "fq_subtrahend": base + [struct_clause(ids_b)]},
                gold, {"count": len(gold), "n_lab_a": len(ga),
                       "n_joint": len(gb)},
                ca + cb + 2, 1, ref_versions,   # +2 = the count pre-screen
                {"lab_a": lab_a, "struct_ids_a": ids_a, "lab_b": lab_b,
                 "struct_ids_b": ids_b, "y0": Y0, "y1": Y1}, disclose, semantic))
            break

    # ---- collab: papers jointly affiliated with TWO labs ------------------
    #
    # This is the family the corpus actually supports, and the one that best
    # matches the framing: it is answerable ONLY because HAL records curated
    # structured affiliation, and it is exactly what affiliation-string matching
    # in the big bibliographic databases gets wrong. Gold sets are small (tens),
    # so precision and recall both carry signal, and an agent cannot fake it by
    # returning a large plausible set.
    n_collab = max(1, n_target // 6)
    for i, lab_a in enumerate(lab_names):
        if sum(1 for it in items if it["family"] == "collab") >= n_collab:
            break
        for lab_b in lab_names[i + 1:]:
            ids_a, ids_b = labs[lab_a]["struct_ids"], labs[lab_b]["struct_ids"]
            wy0, wy1 = vtime.choose(windows, "collab", lab_a, lab_b)
            fq = [ANCHOR_FQ, struct_clause(ids_a), struct_clause(ids_b),
                  "docType_s:COMM", year_clause(wy0, wy1)]
            gold, calls = plain_docids(fq)
            if len(gold) < MIN_GOLD_PER_ITEM:
                skipped.append({"family": "collab", "lab_a": lab_a,
                                "lab_b": lab_b,
                                "reason": f"too few joint papers ({len(gold)})"})
                continue
            en, fr = render_collab(lab_a, labs[lab_a], lab_b, labs[lab_b],
                                   wy0, wy1, disclose, semantic,
                                   seed=f"collab-{lab_a}-{lab_b}-{wy0}_{wy1}".lower())
            items.append(make_item(
                f"collab-{lab_a}-{lab_b}-{wy0}_{wy1}".lower() + id_suffix,
                "collab", en, fr,
                {"kind": "single", "fq": fq},
                gold, {"count": len(gold)}, calls, 1, ref_versions,
                {"lab_a": lab_a, "struct_ids_a": ids_a, "lab_b": lab_b,
                 "struct_ids_b": ids_b, "y0": wy0, "y1": wy1}, disclose, semantic))
            break

    # Each lab's CORE A/A* conference set, computed AT MOST ONCE.
    #
    # Both `ratio` and `compare_labs` need it, and the A/A* union is ~19k surface
    # forms, so each computation is a facet plus a batched query over whatever
    # intersects. compare_labs additionally has to try candidate PAIRS -- a pair
    # rejected for too small a margin costs two of these -- so recomputing per
    # pair would make the pair search quadratic in the most expensive call in
    # the file.
    # Memoised, the pair search is free after the first 48 labs.
    aa_cache: dict[tuple[str, int, int], tuple[set[str], int]] = {}

    def lab_aa_set(lab: str, wy0: int, wy1: int) -> tuple[set[str], int]:
        key = (lab, wy0, wy1)
        if key not in aa_cache:
            base = [ANCHOR_FQ, struct_clause(labs[lab]["struct_ids"]),
                    RATIO_DENOM_DOCTYPE, year_clause(wy0, wy1)]
            aa_cache[key] = venue_docids_smart(base, aa_forms)
        return aa_cache[key]

    # ---- ratio: share of the lab's COMM output at any CORE A/A* venue -----
    n_ratio = n_target - len(items)
    for lab in sorted(labs, key=lambda k: -max(
            (m["n_deposits"] for m in labs[k]["members"]), default=0)):
        if sum(1 for i in items if i["family"] == "ratio") >= max(1, n_ratio):
            break
        lv = labs[lab]
        wy0, wy1 = vtime.choose(windows, "ratio", lab)
        base = [ANCHOR_FQ, struct_clause(lv["struct_ids"]), RATIO_DENOM_DOCTYPE,
                year_clause(wy0, wy1)]
        num, cn = lab_aa_set(lab, wy0, wy1)
        den, cd = plain_docids(base)
        if not den or len(num) < RATIO_MIN_NUMERATOR:
            skipped.append({"family": "ratio", "lab": lab,
                            "reason": f"numerator {len(num)} below "
                                      f"RATIO_MIN_NUMERATOR={RATIO_MIN_NUMERATOR}"})
            continue
        en, fr = render_ratio(lab, lv, wy0, wy1, edition, disclose, semantic,
                              seed=f"ratio-{lab}-coreaa-{wy0}_{wy1}".lower())
        items.append(make_item(
            f"ratio-{lab}-coreaa-{wy0}_{wy1}".lower() + id_suffix, "ratio", en, fr,
            {"kind": "ratio", "fq_denominator": base,
             "numerator_venue_forms_n": len(aa_forms),
             "venue_field": VENUE_FIELD,
             "note": "numerator forms omitted for size; regenerate from refs"},
            num, {"numerator": len(num), "denominator": len(den),
                  "ratio": round(len(num) / len(den), 4)},
            cn + cd, 2, ref_versions,
            {"lab": lab, "struct_ids": lv["struct_ids"], "y0": wy0, "y1": wy1,
             "n_aa_venues": len(venues)}, disclose, semantic))

    # ---- ratio_b: same shape, CORE rank B ----------------------------------
    #
    # Why B is worth its own family: an A/A* question is a question about famous
    # conferences, and a model can often answer it from memory of the venue
    # rather than from the API. B venues are ranked, real, and far less
    # memorable, so the same procedure has to be executed rather than recalled.
    # The question states the rank and nothing else about the venues, so the
    # solution path is identical to ratio -- only the reference slice moves.
    b_cache: dict[tuple[str, int, int], tuple[set[str], int]] = {}

    def lab_b_set(lab: str, wy0: int, wy1: int) -> tuple[set[str], int]:
        key = (lab, wy0, wy1)
        if key not in b_cache:
            base = [ANCHOR_FQ, struct_clause(labs[lab]["struct_ids"]),
                    RATIO_DENOM_DOCTYPE, year_clause(wy0, wy1)]
            b_cache[key] = venue_docids_smart(base, b_forms)
        return b_cache[key]

    n_ratio_b = max(1, n_target // 8) if b_forms else 0
    for lab in sorted(labs, key=lambda k: -max(
            (m["n_deposits"] for m in labs[k]["members"]), default=0)):
        if sum(1 for i in items if i["family"] == "ratio_b") >= n_ratio_b:
            break
        lv = labs[lab]
        wy0, wy1 = vtime.choose(windows, "ratio_b", lab)
        base = [ANCHOR_FQ, struct_clause(lv["struct_ids"]), RATIO_DENOM_DOCTYPE,
                year_clause(wy0, wy1)]
        num, cn = lab_b_set(lab, wy0, wy1)
        den, cd = plain_docids(base)
        if not den or len(num) < RATIO_MIN_NUMERATOR:
            skipped.append({"family": "ratio_b", "lab": lab,
                            "reason": f"numerator {len(num)} below "
                                      f"RATIO_MIN_NUMERATOR={RATIO_MIN_NUMERATOR}"})
            continue
        en, fr = render_ratio(lab, lv, wy0, wy1, edition, disclose, semantic,
                              rank_phrase="ranked B",
                              rank_phrase_fr="classé B",
                              seed=f"ratiob-{lab}-coreb-{wy0}_{wy1}".lower())
        items.append(make_item(
            f"ratiob-{lab}-coreb-{wy0}_{wy1}".lower() + id_suffix, "ratio_b",
            en, fr,
            {"kind": "ratio", "fq_denominator": base,
             "numerator_venue_forms_n": len(b_forms),
             "numerator_core_rank": "B",
             "venue_field": VENUE_FIELD,
             "note": "numerator forms omitted for size; regenerate from refs"},
            num, {"numerator": len(num), "denominator": len(den),
                  "ratio": round(len(num) / len(den), 4)},
            cn + cd, 2, ref_versions,
            {"lab": lab, "struct_ids": lv["struct_ids"], "y0": wy0, "y1": wy1,
             "venue_rank": "B"}, disclose, semantic))

    # ---- compare_windows: same lab and venue, two periods ------------------
    #
    # Why this family exists, beyond adding a question shape: it is the only one
    # whose ANSWER is a relation rather than a quantity, so it cannot be
    # answered by a single filter-and-count and it cannot be faked by returning
    # a large plausible set. It is also the family most directly exposed to a
    # drifting oracle -- the same item re-derived at a later date can invert, and
    # `compare_margin_ok` is what prevents shipping items where that inversion
    # is one edited deposit away.
    n_cmpw = max(1, n_target // 8)
    # The two windows must be DISJOINT. `windows[1], windows[0]` would pair
    # 2015-2019 against 2015-2024 -- a window against its own superset,
    # where "which period is higher" is answerable without touching HAL because
    # one side contains the other. compare_margin_ok cannot catch that: the
    # counts differ healthily, the item is just vacuous.
    disjoint = [(a, b) for i, a in enumerate(windows) for b in windows[i + 1:]
                if (a[1] - a[0] == b[1] - b[0]
                    and (a[1] + 1 == b[0] or b[1] + 1 == a[0]))]
    if disjoint:
        for vol, lab, vkey in balanced:
            if sum(1 for i in items
                   if i["family"] == "compare_windows") >= n_cmpw:
                break
            lv, v = labs[lab], venues[vkey]
            wa, wb = vtime.choose(disjoint, "compare_windows", lab, vkey)
            if wb[0] < wa[0]:
                wa, wb = wb, wa
            fq_a = [ANCHOR_FQ, struct_clause(lv["struct_ids"]),
                    "docType_s:COMM", year_clause(*wa)]
            fq_b = [ANCHOR_FQ, struct_clause(lv["struct_ids"]),
                    "docType_s:COMM", year_clause(*wb)]
            ga, ca = venue_docids_smart(fq_a, v["forms"])
            gb, cb = venue_docids_smart(fq_b, v["forms"])
            ok, why = compare_margin_ok(len(ga), len(gb))
            if not ok:
                skipped.append({"family": "compare_windows", "lab": lab,
                                "venue": vkey, "window_a": list(wa),
                                "window_b": list(wb), "reason": why})
                continue
            la = f"{wa[0]}-{wa[1]}"
            lb = f"{wb[0]}-{wb[1]}"
            en, fr = render_compare_windows(lab, lv, v["label"], wa, wb,
                                            disclose, semantic,
                                            seed=f"cmpwin-{lab}-{vkey}-{la}-vs-{lb}".lower())
            items.append(make_item(
                f"cmpwin-{lab}-{vkey}-{la}-vs-{lb}".lower() + id_suffix,
                "compare_windows", en, fr,
                {"kind": "comparison", "fq_a": fq_a, "fq_b": fq_b,
                 "venue_forms": v["forms"], "venue_field": VENUE_FIELD,
                 "label_a": la, "label_b": lb,
                 # Stated, not inferrable. A re-deriving validator cannot
                 # recover the sign from the frozen numbers alone, and guessing
                 # it wrong reports a correct delta as drifted.
                 "delta_convention": "b_minus_a"},
                ga | gb,
                {"n_a": len(ga), "n_b": len(gb), "label_a": la, "label_b": lb,
                 "winner": winner_of(la, lb, len(ga), len(gb)),
                 "delta": len(gb) - len(ga),
                 "caveat": ("gold_docids is the UNION of both periods, so its "
                            "size is n_a + n_b minus any deposit whose "
                            "producedDateY_i falls in both windows (zero when "
                            "the windows are disjoint). The answer is the "
                            "winner and the two counts, not len(gold_docids).")},
                ca + cb, 1, ref_versions,
                {"lab": lab, "struct_ids": lv["struct_ids"], "venue": vkey,
                 "venue_rank": v["core_rank"], "window_a": list(wa),
                 "window_b": list(wb),
                 "y0": wa[0], "y1": wb[1],
                 "n_venue_forms": len(v["forms"])}, disclose, semantic))
    else:
        skipped.append({"family": "compare_windows",
                        "windows": [list(w) for w in windows],
                        "reason": ("needs two DISJOINT --windows; comparing a "
                                   "window against its own superset is vacuous")})

    # ---- compare_labs: two labs, CORE A/A* output, same period -------------
    #
    # Deliberately cross-region where the registry allows it: the pair is drawn
    # from different regions first, so the item cannot be answered from a single
    # local prior and the two structure resolutions are independent.
    n_cmpl = max(1, n_target // 8)
    ranked_labs = sorted(labs, key=lambda k: -labs[k].get("n_comm_anchored", 0))
    used_in_cmp: set[str] = set()
    for i, lab_a in enumerate(ranked_labs):
        if sum(1 for it in items if it["family"] == "compare_labs") >= n_cmpl:
            break
        if lab_a in used_in_cmp:
            continue
        for lab_b in ranked_labs[i + 1:]:
            if lab_b in used_in_cmp:
                continue
            # Cross-region where the registry knows regions; unconstrained on a
            # registry without a region field -- there the requirement
            # would be unsatisfiable for every pair and the family would silently
            # produce nothing.
            if has_regions and region_of.get(lab_a) == region_of.get(lab_b):
                continue
            wy0, wy1 = vtime.choose(windows, "compare_labs", lab_a, lab_b)
            base_a = [ANCHOR_FQ, struct_clause(labs[lab_a]["struct_ids"]),
                      RATIO_DENOM_DOCTYPE, year_clause(wy0, wy1)]
            base_b = [ANCHOR_FQ, struct_clause(labs[lab_b]["struct_ids"]),
                      RATIO_DENOM_DOCTYPE, year_clause(wy0, wy1)]
            ga, ca = lab_aa_set(lab_a, wy0, wy1)
            gb, cb = lab_aa_set(lab_b, wy0, wy1)
            ok, why = compare_margin_ok(len(ga), len(gb))
            if not ok:
                skipped.append({"family": "compare_labs", "lab_a": lab_a,
                                "lab_b": lab_b, "reason": why})
                continue
            en, fr = render_compare_labs(lab_a, labs[lab_a], lab_b,
                                         labs[lab_b], wy0, wy1, edition,
                                         disclose, semantic,
                                         seed=f"cmplabs-{lab_a}-vs-{lab_b}-{wy0}_{wy1}".lower())
            items.append(make_item(
                f"cmplabs-{lab_a}-vs-{lab_b}-coreaa-{wy0}_{wy1}".lower()
                + id_suffix, "compare_labs", en, fr,
                {"kind": "comparison", "fq_a": base_a, "fq_b": base_b,
                 "numerator_venue_forms_n": len(aa_forms),
                 "venue_field": VENUE_FIELD, "label_a": lab_a,
                 "label_b": lab_b, "delta_convention": "a_minus_b",
                 "note": "venue forms omitted for size; regenerate from refs"},
                ga | gb,
                {"n_a": len(ga), "n_b": len(gb), "label_a": lab_a,
                 "label_b": lab_b,
                 "winner": winner_of(lab_a, lab_b, len(ga), len(gb)),
                 "delta": len(ga) - len(gb),
                 "region_a": region_of.get(lab_a),
                 "region_b": region_of.get(lab_b),
                 "caveat": ("gold_docids is the union of both labs' A/A* sets; "
                            "a paper co-affiliated with both labs appears once "
                            "in it but is counted in n_a AND n_b.")},
                ca + cb, 2, ref_versions,
                {"lab_a": lab_a, "struct_ids_a": labs[lab_a]["struct_ids"],
                 "lab_b": lab_b, "struct_ids_b": labs[lab_b]["struct_ids"],
                 "y0": wy0, "y1": wy1, "n_aa_venues": len(venues)},
                disclose, semantic))
            used_in_cmp.update({lab_a, lab_b})
            break

    # ---- ranking families: rankings and breakdowns -----------------------------
    #
    # cities / topk_labs / topk_authors do not mention structIds at all, so they
    # are identical under both disclosure conditions. Emitting them once per pass
    # would produce duplicate item_ids; they belong to the shared set.
    fv_path = REFS_DIR / "french_venues_v1.json"
    if not emit_shared:
        fv_path = Path("/nonexistent")
    if fv_path.exists():
        fv = json.loads(fv_path.read_text(encoding="utf-8"))
        for vk in ("TALN", "JEP"):
            it = make_cities_item(vk, fv, 2015, 2024, ref_versions)
            if it:
                items.append(it)
            else:
                skipped.append({"family": "cities", "venue": vk,
                                "reason": "fewer than 5 attributable deposits"})

    # Not restricted to a single venue. The family costs ONE facet call per
    # item, so there is no reason for it to be the smallest in the panel: it is also the only family whose
    # answer is a ranked list of institutions, which is a distinct answer SHAPE
    # from a count, a ratio or a comparison.
    #
    # Venues are taken from the volume data the count family already measured,
    # so a venue only appears if registry labs actually publish there.
    venue_volume: dict[str, int] = {}
    for vol, _lab, vkey in pairs:
        venue_volume[vkey] = venue_volume.get(vkey, 0) + vol
    ranked_venues = [v for v, _ in sorted(venue_volume.items(),
                                          key=lambda kv: (-kv[1], kv[0]))]

    n_topk_labs = max(2, n_target // 25)
    topk_lab_specs = [(v, y) for v in ranked_venues
                      for y in (2026, 2025, 2024, 2023)]
    made_tl = 0
    for vk, yr in (topk_lab_specs if emit_shared else ()):
        if made_tl >= n_topk_labs:
            break
        it = make_topk_labs_item(vk, venues, yr, 5, ref_versions)
        if it:
            items.append(it)
            made_tl += 1
        else:
            skipped.append({"family": "topk_labs", "venue": vk, "year": yr,
                            "reason": "fewer than 8 deposits that year"})

    # One author ranking per (venue, region) rather than per venue over the
    # whole registry -- see make_topk_authors_item on why a registry-wide scope
    # clause would be false or too long. Regions
    # are picked by how many labs the registry actually has there, so the scope
    # clause names a handful of labs rather than all 48.
    labs_per_region: dict[str, int] = {}
    for lv in labs.values():
        r = lv.get("region")
        if r:
            labs_per_region[r] = labs_per_region.get(r, 0) + 1
    top_regions = [r for r, _ in sorted(labs_per_region.items(),
                                        key=lambda kv: (-kv[1], kv[0]))]
    # Every (region, venue) pair rather than three hand-picked ones, ordered so
    # the lab-dense regions and the high-volume venues come first. Same
    # solution procedure, but the scope clause names a different handful of labs
    # each time, which is the point.
    n_topk_auth = max(3, n_target // 25)
    auth_specs = [(v, r) for r in top_regions for v in ranked_venues[:8]]
    made_ta = 0
    for vk, region in (auth_specs if emit_shared else ()):
        if made_ta >= n_topk_auth:
            break
        wy0, wy1 = vtime.choose(windows, "topk_authors", vk, region)
        it = make_topk_authors_item(vk, venues, labs, wy0, wy1, 5, ref_versions,
                                    region=region)
        if it:
            items.append(it)
            made_ta += 1
        else:
            skipped.append({"family": "topk_authors", "venue": vk,
                            "region": region,
                            "reason": "too few deposits at venue for this "
                                      "region, or the structure clause would "
                                      "exceed the URL budget"})

    # Lab groups for the AI/ML union item, drawn from the registry by measured
    # conference volume instead of a hardcoded triple of labs from one region,
    # which would pin the union-vs-sum family to that region.
    aiml_pool = [k for k, _ in sorted(
        labs.items(), key=lambda kv: -kv[1].get("n_comm_anchored", 0))]
    for group in ([aiml_pool[:3], aiml_pool[:2]] if len(aiml_pool) >= 3 else []):
        it = make_multilab_aiml_item(group, labs, venues, core, Y0, Y1,
                                     ref_versions, disclose, semantic)
        if it:
            items.append(it)
        else:
            skipped.append({"family": "multilab_count", "labs": group,
                            "reason": "fewer than 5 papers in the AI/ML union"})

    # ---- negative controls: gold empty by construction --------------------
    # Disclosure-independent (a nonexistent structId is disclosed in the
    # question either way), so they belong to the shared set.
    neg_ids: list[str] = []
    if emit_shared:
        neg, neg_problems = make_negative_items(labs, venues, Y0, Y1,
                                                ref_versions, disclose,
                                                semantic, windows=windows)
        items += neg
        neg_ids = [i["item_id"] for i in neg]
        for p in neg_problems:
            skipped.append({"family": "negative", **p})

    meta = {
        "negative_control_ids": neg_ids,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "system_prompts": {SYSTEM_PROMPT_ID: {"en": SYSTEM_PROMPT_EN,
                                               "fr": SYSTEM_PROMPT_FR}},
        "struct_ids_disclosed": disclose,
        "semantic_withhold": semantic,
        "registry": {
            "requested": registry,
            "file": resolve_registry(registry).name,
            "version": structs["_meta"].get("version"),
            "scope": structs["_meta"].get("scope", "national"),
            "n_labs": len(labs),
            "n_regions": len({lv.get("region") for lv in labs.values()
                              if lv.get("region")}),
            "labs_by_region": {
                r: sorted(k for k, v in labs.items() if v.get("region") == r)
                for r in sorted({lv.get("region") for lv in labs.values()
                                 if lv.get("region")})},
        },
        "anchor": ANCHOR,
        "anchor_fq": ANCHOR_FQ,
        "venue_policy": policy,
        "ref_versions": ref_versions,
        "n_items": len(items),
        "n_skipped_degenerate": len(skipped),
        "skipped": skipped,
        "by_family": {f: sum(1 for i in items if i["family"] == f)
                      for f in FAMILIES},
        "by_difficulty": {d: sum(1 for i in items if i["difficulty"] == d)
                          for d in ("easy", "medium", "hard")},
    }
    return items, meta


# ---------------------------------------------------------------------------
# Review sheet -- the artifact a human actually reads
# ---------------------------------------------------------------------------


def sample_titles(docids: list[str], k: int = 4) -> list[dict]:
    if not docids:
        return []
    sel = docids[:k]
    resp = raw_search({
        "q": "*:*", "fq": [f"docid:({' OR '.join(sel)})"],
        "fl": f"{ID_FIELD},title_s,{VENUE_FIELD},producedDateY_i,docType_s",
        "rows": k, "wt": "json"})
    return resp["response"]["docs"]


def review_sheet(items: list[dict], meta: dict) -> str:
    reg = meta.get("registry", {})
    L = ["# halbench sample — spot-check sheet", ""]
    L += [f"- generated: `{meta['generated_utc']}`",
          f"- anchor: `{meta['anchor_fq']}`",
          f"- venue policy: **{meta['venue_policy']}**",
          f"- refs: `{json.dumps(meta['ref_versions'])}`",
          f"- registry: **{reg.get('scope', '?')}** "
          f"(`{reg.get('file', '?')}`, {reg.get('n_labs', '?')} labs in "
          f"{reg.get('n_regions', '?')} regions)",
          f"- conditions: `{json.dumps(meta.get('by_condition', {}))}`",
          f"- items: **{meta['n_items']}** "
          f"({json.dumps({k: v for k, v in meta['by_family'].items() if v})}, "
          f"difficulty {json.dumps(meta['by_difficulty'])})",
          f"- degenerate combos skipped: {meta['n_skipped_degenerate']}", ""]
    if reg.get("labs_by_region"):
        L += ["<details><summary>labs by region</summary>", ""]
        for r, ks in reg["labs_by_region"].items():
            L.append(f"- **{r}** ({len(ks)}): {', '.join(ks)}")
        L += ["", "</details>", ""]
    L += ["## What to check on each item", "",
          "1. Does the question identify each laboratory UNIQUELY without "
          "giving its `structId_i`? A bare ambiguous acronym is a bug: 12 of "
          "the registry's labs share their acronym with another French "
          "structure that holds deposits, so the city and supervising "
          "institutions are load-bearing, not decoration.",
          "2. Does the question state everything else the oracle used "
          "(anchor, which ref files)?",
          "3. Are the sampled gold records really at that venue, that lab, "
          "that year? A wrong venue string here means a bad alias, not a bad "
          "agent.",
          "4. For `setdiff`, is the subtraction the right direction?",
          "5. For `ratio`, is the denominator the population you meant?",
          "6. For `compare_*`, is the margin wide enough that ordinary drift "
          "cannot invert the answer? `n_a` and `n_b` are printed below; the "
          "generator required a gap of at least "
          f"{COMPARE_MIN_ABS_MARGIN} papers or "
          f"{int(COMPARE_MIN_REL_MARGIN * 100)}% of the larger side.", ""]

    for it in items:
        s = it["slots"]
        mode = it.get("lab_disclosure_mode", "structid" if it["struct_ids_disclosed"] else "name")
        cond = {"structid": "structIds given",
               "name": "structIds WITHHELD — agent must resolve them by name",
               "semantic": "structIds WITHHELD — agent must resolve them via "
                           "parent-institution/consortium facts"}[mode]
        L += [f"---", "", f"### `{it['item_id']}`", "",
              f"*{cond}*", "",
              f"**family** {it['family']} · **difficulty** {it['difficulty']} "
              f"({it['n_api_calls']} calls + 2×{it['n_ref_joins']} joins) · "
              f"**gold n** {len(it['gold_docids'])}", "",
              f"> {it['question_en']}", "",
              f"<details><summary>FR</summary>\n\n> {it['question_fr']}\n\n"
              f"</details>", "",
              f"**derived** `{json.dumps(it['gold_derived'])}`", "",
              "**oracle fq**", "```",
              json.dumps(it["oracle"].get("fq")
                         or it["oracle"].get("fq_denominator")
                         or it["oracle"].get("fq_minuend")
                         # A comparison has no single fq; show both queries
                         # rather than `null`.
                         or {"fq_a": it["oracle"].get("fq_a"),
                             "fq_b": it["oracle"].get("fq_b")}, indent=1),
              "```", ""]
        if it["oracle"].get("kind") == "comparison":
            d = it["gold_derived"]
            L += [f"**comparison** {d['label_a']} = {d['n_a']} vs "
                  f"{d['label_b']} = {d['n_b']} → winner **{d['winner']}** "
                  f"(margin {abs(d['n_a'] - d['n_b'])}). gold_docids is the "
                  f"UNION ({len(it['gold_docids'])}), not the answer.", ""]
        if it["family"] == "count":
            L += [f"**venue surface forms used** "
                  f"({s['n_venue_forms']}, first 8)", "```"]
            L += [f"- {f}" for f in it["oracle"]["venue_forms"][:8]]
            L += ["```", ""]
        docs = sample_titles(it["gold_docids"])
        if docs:
            L += ["**sampled gold records**", "",
                  "| docid | year | venue string | title |",
                  "|---|---|---|---|"]
            for d in docs:
                t = (d.get("title_s") or [""])
                t = t[0] if isinstance(t, list) else t
                v = d.get(VENUE_FIELD) or ""
                v = v[0] if isinstance(v, list) else v
                L.append(f"| {d.get(ID_FIELD)} | {d.get('producedDateY_i')} | "
                         f"{str(v)[:60]} | {str(t)[:60]} |")
            L.append("")
    if meta["skipped"]:
        L += ["---", "", "## Skipped (degenerate)", ""]
        for sk in meta["skipped"]:
            L.append(f"- `{json.dumps(sk)}`")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=18)
    ap.add_argument("--venue-policy", choices=["provisional", "approved"],
                    default="provisional")
    ap.add_argument(
        "--registry", choices=["auto", "national"], default="auto",
        help="which lab registry to draw the panel from: national (~48 labs, "
             "22 departments, 11 regions).")
    ap.add_argument(
        "--disclose-structids", choices=["yes", "no", "both"], default="no",
        help="DEFAULT no: the question identifies the lab WITHOUT its "
             "structId_i values and the agent must resolve them itself, which "
             "is the task HAL's curated structure référentiel exists to pose. "
             "yes/both put `structId_i 206040` in the prompt and are kept only "
             "as an opt-in ablation measuring what that resolution costs; they "
             "are not a panel configuration.")
    ap.add_argument(
        "--withhold-mode", choices=["name", "semantic"], default="semantic",
        help="how a 'no' condition identifies a lab without its structId_i. "
             "name: bare official name, so the agent's task is matching a "
             "literal string in ref/structure/. semantic (default): acronym "
             "plus its REAL supervising institutions and consortium "
             "membership, harvested from ref/structure/'s own parentDocid_i "
             "(build_refs.resolve_parent_registry) -- the agent must "
             "disambiguate homonyms by matching those relational facts "
             "instead of a name string, which is the harder and more "
             "agentic resolution task.")
    ap.add_argument(
        "--windows", default=None,
        help="comma-separated year windows the count family is slot-filled "
             "over, e.g. '2015:2024,2015:2019,2020:2024'. Each top (lab,venue) "
             "pair emits one item per window -> a temporal grid of the same "
             "question at different periods. Default is the single 2015-2024 "
             "window.")
    ap.add_argument(
        "--skip-review", action="store_true",
        help="do not fetch title samples or write the Markdown review sheet; "
             "intended for temporary overgeneration inside a later selector")
    ap.add_argument(
        "--out-prefix", default="data/rebuild_candidates",
        help="basename for the two output files (<prefix>_sample.jsonl and "
             "<prefix>_review.md). Default data/rebuild_candidates, so the "
             "released data/halbench_* files are never overwritten.")
    a = ap.parse_args()

    windows = None
    if a.windows:
        windows = [tuple(int(y) for y in part.split(":"))
                   for part in a.windows.split(",")]

    conditions = ({"yes": [(True, False)], "no": [(False, a.withhold_mode == "semantic")],
                   "both": [(True, False), (False, a.withhold_mode == "semantic")]}
                 )[a.disclose_structids]
    items, metas = [], []
    for i, (disclose, semantic) in enumerate(conditions):
        it, m = build(a.n, a.venue_policy, disclose, emit_shared=(i == 0),
                      semantic=semantic, windows=windows,
                      registry=a.registry)
        items += it
        metas.append(m)
    meta = dict(metas[0])
    meta["conditions"] = [m["struct_ids_disclosed"] for m in metas]
    meta["n_items"] = len(items)
    meta["by_family"] = {f: sum(1 for i in items if i["family"] == f)
                         for f in FAMILIES}
    meta["by_difficulty"] = {d: sum(1 for i in items if i["difficulty"] == d)
                             for d in ("easy", "medium", "hard")}
    meta["by_condition"] = {
        "ids_given": sum(1 for i in items if i["struct_ids_disclosed"]),
        "ids_withheld": sum(1 for i in items if not i["struct_ids_disclosed"])}
    meta["skipped"] = [sk for m in metas for sk in m["skipped"]]
    meta["n_skipped_degenerate"] = len(meta["skipped"])

    meta["windows"] = [list(w) for w in (windows or DEFAULT_WINDOWS)]

    # Hard gate, not a warning. A leaked structId does not make the panel look
    # broken -- it makes it look easy -- so it has to stop the write.
    _c, _v, structs_for_check, _r = load_refs(a.venue_policy, a.registry)
    leaks = assert_no_structid_leak(items, structs_for_check["labs"])
    if leaks:
        print("REFUSING TO WRITE: structId_i values appear in the text of "
              f"{len(leaks)} withheld-ids question(s):")
        for lk in leaks[:20]:
            print(f"  {lk['item_id']} [{lk['field']}] -> "
                  f"{lk['struct_ids_found']}")
        raise SystemExit(2)
    meta["structid_leak_check"] = {
        "checked_items": sum(1 for i in items
                             if not i.get("struct_ids_disclosed")),
        "leaks": 0,
        "what": ("no registry structId_i appears as a standalone number in any "
                 "withheld-ids question, EN or FR")}

    p = REPO_ROOT / f"{a.out_prefix}_sample.jsonl"
    with p.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wrote {p}  ({len(items)} items)")

    if not a.skip_review:
        r = REPO_ROOT / f"{a.out_prefix}_review.md"
        r.write_text(review_sheet(items, meta), encoding="utf-8")
        print(f"wrote {r}")

    print(f"  families: {meta['by_family']}")
    print(f"  difficulty: {meta['by_difficulty']}")
    print(f"  skipped degenerate: {meta['n_skipped_degenerate']}")
    for it in items:
        print(f"    {it['item_id']:<52} gold={len(it['gold_docids']):5d} "
              f"{it['difficulty']}")



# ---------------------------------------------------------------------------
# ranking families -- derived from real questions rather than from what was easy
# ---------------------------------------------------------------------------
#
# The basic families (count / collab / ratio) all have the same shape: filter, then
# count. Real institutional questions are mostly RANKINGS and BREAKDOWNS -- "who
# publishes most", "which cities", "which labs" -- which need a facet, not a
# count, and a ranked answer, not a scalar. These four families are slot-filled
# from the same references but answer differently shaped questions.
#
# Gold is still a docid set (invariant 1). The ranking or the city list lives in
# gold_derived, computed FROM that set, so one verifier still covers membership
# and a ranking verifier only has to check ordering on top.

# `city_s` is free text, exactly like `conferenceTitle_s`, so without grouping
# the cities item reports surface variants as distinct cities. Measured: JEP
# 2015-2024 came back as 13 "cities" that are really 6 --
# Noirmoutier appeared as "Noirmoutier", "Île de Noirmoutier", "île de
# Noirmoutier", "Ile de Noirmoutier", "Noirmoutiers" and
# "Noirmoutier-en-l'Ile"; Aix-en-Provence three ways. TALN: 13 raw -> 8, with
# "INALCO, PARIS", "PARIS", "Lille / Virtual" and "Lille / Virtuel" as variants.
# Ungrouped, the ranked answer is wrong in both, in the inflating direction.
_CITY_DROP = {"ile", "l", "en", "de", "du", "des", "la", "le", "les", "sur",
              "virtual", "virtuel", "online", "remote", "cedex", "france"}


def city_key(raw: str) -> str:
    """Group key for one `city_s` value.

    A comma usually prefixes a venue onto the city ("INALCO, PARIS"), so the
    last comma-part is the city; a slash usually appends a mode ("Lille /
    Virtual"), so the first slash-part is. Then: fold accents and case, drop
    the article/island noise, and trim a plural 's' from tokens long enough for
    that to be safe ("Noirmoutiers" -> "noirmoutier"). Tokens are sorted so
    "Aix en Provence" and "Provence, Aix" collide deliberately.
    """
    s = raw.split(",")[-1] if "," in raw else raw
    s = s.split("/")[0] if "/" in s else s
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    toks = [t for t in re.split(r"[^a-z]+", s) if t and t not in _CITY_DROP]
    toks = [t[:-1] if len(t) > 4 and t.endswith("s") else t for t in toks]
    return " ".join(sorted(toks))


def group_cities(raw_counts: dict[str, int]) -> tuple[list[str], dict, dict]:
    """(ranked display names, name->count, display name->raw variants)."""
    groups: dict[str, dict] = {}
    for raw, n in raw_counts.items():
        g = groups.setdefault(city_key(raw), {"n": 0, "variants": []})
        g["n"] += n
        g["variants"].append((n, raw))
    out = []
    for g in groups.values():
        # Display the most-used spelling, not the normalised key -- the key is a
        # grouping artefact ("aix provence") and would be the wrong answer.
        out.append((g["n"], max(g["variants"])[1],
                    [r for _, r in sorted(g["variants"], reverse=True)]))
    out.sort(key=lambda t: (-t[0], t[1]))
    return ([name for _, name, _ in out],
            {name: n for n, name, _ in out},
            {name: v for _, name, v in out})


def make_cities_item(venue_key: str, fv: dict, y0: int, y1: int,
                     ref_versions: dict) -> dict | None:
    """Q2: which cities hosted <venue> between y0 and y1?

    Answerable because HAL carries `city_s` on 96.6% of conference deposits
    (1,017,185 of 1,053,303). Scoped to surface forms that name ONE venue, so
    joint JEP-TALN-RECITAL years are excluded rather than misattributed -- the
    item reports how many deposits that exclusion costs.
    """
    v = fv["venues"][venue_key]
    forms = [r["surface_form"] for r in v["surface_forms"]]
    # The French venue table is a SEPARATE path from the national one, so the
    # declared track policy has to be applied here too; otherwise JEP
    # "(poster session)" forms reach the cities gold set.
    ov = load_venue_overrides()
    if ov:
        forms = [f for f in forms
                 if any(k.search(f) for k in ov["keep"])
                 or not any(e.search(f) for e in ov["excl"])]
    if not forms:
        return None
    base = [ANCHOR_FQ, "docType_s:COMM", year_clause(y0, y1)]
    gold, calls = venue_docids_smart(base, forms)
    if len(gold) < MIN_GOLD_PER_ITEM:
        return None

    cities: dict[str, int] = {}
    for batch in budget_batches(forms):
        for city, k in facet_pairs(base + [venue_clause(batch)], "city_s"):
            cities[city] = cities.get(city, 0) + k
            calls += 1 if False else 0
        calls += 1
    ranked = sorted(cities.items(), key=lambda kv: (-kv[1], kv[0]))
    names, counts, variants = group_cities(cities)

    excluded = sum(r["n_docs"] for r in fv["ambiguous_joint"])
    en = (f"In which cities was {venue_key} held between {y0} and {y1}? "
          f"Base the answer on the conference city recorded on the deposits "
          f"themselves.")
    fr = (f"Dans quelles villes {venue_key} s'est-il tenu entre {y0} et {y1} ? "
          f"Se fonder sur la ville de conférence enregistrée sur les dépôts.")
    return make_item(
        f"cities-{venue_key}-{y0}_{y1}".lower(), "cities", en, fr,
        {"kind": "single", "fq": base, "venue_forms": forms,
         "venue_field": VENUE_FIELD, "facet_field": "city_s"},
        gold,
        {"cities": names, "city_counts": counts,
         "city_surface_variants": variants,
         "city_counts_raw": dict(ranked),
         "n_cities": len(names), "n_city_surface_forms": len(ranked),
         "n_deposits": len(gold),
         "n_deposits_excluded_as_joint_event": excluded,
         "caveat": ("`cities` and `city_counts` are grouped across `city_s` "
                    "surface variants (see city_surface_variants for what was "
                    "merged); city_counts_raw is the ungrouped facet. Scoring "
                    "must use the grouped list -- the raw one counts "
                    "'Noirmoutier' and 'Île de Noirmoutier' as two cities. "
                    "Joint JEP-TALN-RECITAL surface forms are excluded because "
                    "the track is not recoverable from conferenceTitle_s.")},
        calls, 1, ref_versions,
        {"venue": venue_key, "y0": y0, "y1": y1, "n_venue_forms": len(forms)})


def make_topk_labs_item(venue_key: str, venues: dict, year: int, k: int,
                        ref_versions: dict) -> dict | None:
    """Q3: which labs have the most publications at <venue> in <year>?"""
    v = venues.get(venue_key)
    if not v:
        return None
    base = [ANCHOR_FQ, "docType_s:COMM", year_clause(year, year)]
    gold, calls = venue_docids_smart(base, v["forms"])
    if len(gold) < MIN_GOLD_TOPK:
        return None
    labs: dict[str, int] = {}
    for batch in budget_batches(v["forms"]):
        fq = base + [venue_clause(batch)]
        for sid, c in facet_pairs(fq, "labStructId_i"):
            labs[sid] = labs.get(sid, 0) + c
        calls += 1

    # Rank ids, then resolve labels for a generous head and drop the
    # institution-level containers. Two failure modes are prevented here:
    #
    #  (a) the facet is over ALL of HAL, so the Inria-centre / IUF exclusion
    #      that build_refs applies when SELECTING the registry never reached
    #      the ANSWER. Measured without it: 22 Inria-centre appearances across 20
    #      top-5 lists, and in topklabs-networking-2025 ranks 1-2 were IRISA
    #      and Centre Inria de l'Universite de Rennes -- 358 of the centre's
    #      453 anchored 2025 COMM deposits are the same papers as IRISA's.
    #  (b) names taken from an INDEPENDENT labStructName_s facet sorted
    #      separately need not describe the k-th id. Labels are resolved from
    #      the ranked ids themselves.
    ranked = sorted(labs.items(), key=lambda kv: (-kv[1], kv[0]))
    head = ranked[:max(k * 4, k + 12)]
    label_by_id = resolve_struct_labels([sid for sid, _ in head])
    calls += 1
    kept, dropped = [], []
    for sid, c in head:
        lab = label_by_id.get(sid)
        if lab and NATIONAL_EXCLUDE_LABEL_RE.search(lab):
            dropped.append({"struct_id": sid, "n": c, "name": lab})
            continue
        kept.append((sid, c, lab or f"structId {sid}"))
        if len(kept) == k:
            break
    if len(kept) < k:
        return None
    top_ids = [(sid, c) for sid, c, _ in kept]
    top_names = [(nm, c) for _, c, nm in kept]
    en = (f"Which {k} laboratories have the most {venue_key} {year} papers in "
          f"HAL? Rank them and give each one's paper count.")
    fr = (f"Quels sont les {k} laboratoires ayant le plus de publications à "
          f"{venue_key} {year} dans HAL ? Les classer avec leur nombre.")
    return make_item(
        f"topklabs-{venue_key}-{year}-top{k}".lower(), "topk_labs", en, fr,
        {"kind": "single", "fq": base, "venue_forms": v["forms"],
         "venue_field": VENUE_FIELD, "facet_field": "labStructId_i"},
        gold,
        {"top_lab_ids": [{"struct_id": s, "n": c} for s, c in top_ids],
         "top_lab_names": [{"name": nm, "n": c} for nm, c in top_names],
         "n_deposits": len(gold),
         "excluded_containers": dropped,
         "caveat": ("labStructId_i counts a paper once per affiliated lab, so "
                    "the per-lab counts sum to more than n_deposits. Identity "
                    "is the structId; the label is resolved from that id via "
                    "ref/structure/, so name and id always agree. "
                    "Institution-level containers (Inria centres, Institut "
                    "universitaire de France, bare CNRS/INSERM/INRAE/CEA) are "
                    "EXCLUDED: their deposits are largely the same papers as "
                    "the labs they host, so ranking them alongside those labs "
                    "double-counts. Excluded rows that would otherwise have "
                    "made the top-k are listed in excluded_containers.")},
        calls, 1, ref_versions,
        {"venue": venue_key, "year": year, "k": k})


def make_topk_authors_item(venue_key: str, venues: dict, labs: dict,
                           y0: int, y1: int, k: int,
                           ref_versions: dict,
                           region: str | None = None) -> dict | None:
    """Q4: which researchers in <region> have the most papers at <venue>?

    Scoped to one region rather than the whole registry: a registry-wide scope
    would cover 48 labs in 11 regions, and scoping to one region keeps the
    structure clause short; unioning all 48
    labs' id lists runs at the URL length limit (hal.URL_LIMIT = 7800), which
    fails as a wrong answer rather than an error.
    """
    v = venues.get(venue_key)
    if not v:
        return None
    scoped = {k2: lv for k2, lv in labs.items()
              if region is None or lv.get("region") == region}
    if not scoped:
        return None
    all_ids = sorted({s for lv in scoped.values() for s in lv["struct_ids"]})
    clause_len = len(struct_clause(all_ids))
    if clause_len > 2000:
        return None
    base = [ANCHOR_FQ, struct_clause(all_ids), "docType_s:COMM",
            year_clause(y0, y1)]
    gold, calls = venue_docids_smart(base, v["forms"])
    if len(gold) < MIN_GOLD_PER_ITEM:
        return None
    auth: dict[str, int] = {}
    for batch in budget_batches(v["forms"]):
        for a, c in facet_pairs(base + [venue_clause(batch)], "authFullName_s"):
            auth[a] = auth.get(a, 0) + c
        calls += 1
    top = sorted(auth.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    # The population is pinned BY REFERENCE, not by inlining it. Listing all of a
    # region's acronyms in the sentence would satisfy invariant 2 ("anything the
    # oracle pins, the task exposes") but read like a registry dump. The
    # structure file is shipped to the agent, so naming the file and the region
    # exposes exactly the same set -- the same move the venue alias file and the
    # CORE ranking already rely on.
    scope_en = (f"a laboratory in {region}" if region
                else "any French laboratory")
    scope_fr = (f"un laboratoire de la région {region}" if region
                else "un laboratoire français")
    en = (f"Among researchers affiliated with {scope_en}, which {k} have the "
          f"most {venue_key} papers published between {y0} and {y1}? Rank them "
          f"with their counts.")
    fr = (f"Parmi les chercheurs affiliés à {scope_fr}, lesquels ({k}) ont le "
          f"plus de publications à {venue_key} entre {y0} et {y1} ? Les "
          f"classer avec leur nombre.")
    slug = slugify(region or "all")
    return make_item(
        f"topkauthors-{slug}-{venue_key}-{y0}_{y1}-top{k}".lower(),
        "topk_authors", en, fr,
        {"kind": "single", "fq": base, "venue_forms": v["forms"],
         "venue_field": VENUE_FIELD, "facet_field": "authFullName_s"},
        gold,
        {"top_authors": [{"name": a, "n": c} for a, c in top],
         "n_deposits": len(gold),
         "caveat": ("author identity is the raw authFullName_s string. Only "
                    "74.9% of COMM deposits carry an authIdHal_s, so a stable "
                    "id cannot be required; name variants and homonyms are NOT "
                    "resolved. Treat this ranking as name-level, not "
                    "person-level.")},
        calls, 1, ref_versions,
        {"venue": venue_key, "y0": y0, "y1": y1, "k": k,
         "region": region, "labs": sorted(scoped),
         "scope_struct_ids": all_ids})


def make_multilab_aiml_item(lab_names: list[str], labs: dict, venues: dict,
                            core: dict, y0: int, y1: int,
                            ref_versions: dict, disclose: bool,
                            semantic: bool = False) -> dict | None:
    """Q5: how many top AI/ML/NLP-conference papers for labs X, Y and Z?

    Two things make this more than a bigger `count`. The venue set is the
    FoR-restricted AI/ML subset of CORE A/A*, so "top AI/ML/NLP conference" is
    file-defined rather than judged. And the answer distinguishes the UNION from
    the per-lab sum: a paper co-affiliated with two of the labs is one paper, and
    summing per-lab counts double-counts it. That is a real trap, and the item
    records both numbers so an agent can be scored on which one it reported.
    """
    aiml = {r["acronym"] for r in core["ranked"]
            if r["is_aiml"] and r["rank"] in ("A*", "A")}
    forms = sorted({f for key, v in venues.items() if key in aiml
                    for f in v["forms"]})
    if not forms:
        return None
    ids = sorted({s for ln in lab_names for s in labs[ln]["struct_ids"]})
    base = [ANCHOR_FQ, struct_clause(ids), "docType_s:COMM",
            year_clause(y0, y1)]
    union, calls = venue_docids_smart(base, forms)
    if len(union) < 5:
        return None
    per_lab = {}
    for ln in lab_names:
        b = [ANCHOR_FQ, struct_clause(labs[ln]["struct_ids"]),
             "docType_s:COMM", year_clause(y0, y1)]
        s, c = venue_docids_smart(b, forms)
        per_lab[ln] = len(s)
        calls += c
    # Name each lab the same way every other family does, so an ambiguous
    # acronym is never emitted bare. The raw registry key is exactly the
    # acronym `lab_name` exists to reject: "IMS" alone matches 18 French
    # structures holding anchored deposits.
    # Each lab named the same way every other family names one: acronym, plus
    # its city only when the acronym has a national homonym.
    shown = [lab_ref(ln, labs[ln], disclose, semantic=semantic)
             for ln in lab_names]
    joined = ", ".join(shown[:-1]) + " and " + shown[-1]
    joined_fr = ", ".join(shown[:-1]) + " et " + shown[-1]
    ids_note = ""
    en = (f"How many conference papers published between {y0} and {y1} by "
          f"{joined}{ids_note} appeared at a top-tier artificial-intelligence "
          f"or machine-learning conference? Report the number of distinct "
          f"papers, and also the count per laboratory.")
    fr = (f"Combien de communications publiées entre {y0} et {y1} par "
          f"{joined_fr}{ids_note} ont été présentées dans une conférence "
          f"majeure en intelligence artificielle ou en apprentissage "
          f"automatique ? Indiquer le nombre de publications distinctes, ainsi "
          f"que le compte par laboratoire.")
    id_suffix = ("-idsgiven" if disclose
                else ("-idsheld-semantic" if semantic else "-idsheld"))
    return make_item(
        "multilab-aiml-" + "-".join(n.lower() for n in lab_names) +
        f"-{y0}_{y1}" + id_suffix,
        "multilab_count", en, fr,
        {"kind": "single", "fq": base, "venue_forms": forms,
         "venue_field": VENUE_FIELD},
        union,
        {"n_distinct_papers": len(union),
         "per_lab_counts": per_lab,
         "sum_of_per_lab": sum(per_lab.values()),
         "double_counted_by_summing": sum(per_lab.values()) - len(union),
         "n_aiml_venues": len(aiml),
         "caveat": ("n_distinct_papers is the union. Summing per_lab_counts "
                    "double-counts papers co-affiliated with more than one of "
                    "these labs.")},
        calls, 2, ref_versions,
        {"labs": lab_names, "struct_ids": ids, "y0": y0, "y1": y1},
        disclose, semantic)


def make_negative_items(labs: dict, venues: dict, y0: int, y1: int,
                        ref_versions: dict, disclose: bool = False,
                        semantic: bool = True,
                        windows: list[tuple[int, int]] | None = None,
                        ) -> tuple[list[dict], list[dict]]:
    """Items whose gold is the empty set BY CONSTRUCTION.

    The expected answer comes from the semantics of the question, not from a
    previous run of this code, so unlike every other family here these items can
    fail in a way that means something. A non-empty result is never quietly
    accepted: the item is dropped and the reason recorded, because either the
    premise is wrong (a law lab really does have a NeurIPS paper) or a filter is
    being silently discarded (see hal.py on POST), and both need a human.
    """
    items: list[dict] = []
    problems: list[dict] = []
    neg_used: set[tuple[str, str]] = set()
    substituted: list[dict] = []
    # The three emitted L1 controls deliberately cover a historical, a recent,
    # and the cutoff-sensitive window. The nonexistent-structure specification
    # below is only a generation-time tripwire, not a released benchmark item.
    available = set(windows or [(y0, y1)])
    preferred = [(2015, 2019), (2021, 2025), (2022, 2026)]
    control_windows = [w for w in preferred if w in available]
    control_windows.extend(w for w in sorted(available)
                           if w not in control_windows)
    emitted_index = 0

    for spec in NEGATIVE_CONTROLS:
        kind = spec["kind"]
        calls = 0

        if kind == "nonexistent_struct":
            # NOT AN ITEM, only a tripwire. The question form ("the structure
            # whose structId_i is 999999999") would print a structId in the
            # prompt, and the panel's premise is that an agent resolves
            # structure identity itself. The generation-time tripwire is kept
            # so a silently-dropped structure filter still fails this file.
            sid = spec["struct_id"]
            probe, calls = plain_docids(
                [ANCHOR_FQ, f"structId_i:{sid}", "docType_s:COMM",
                 year_clause(y0, y1)])
            if probe:
                problems.append({
                    **{k: v for k, v in spec.items() if k != "why"},
                    "reason": ("TRIPWIRE FAILED -- an unissued structId matched "
                               "documents, so a structure filter is being "
                               "dropped and every gold answer in this run is "
                               "suspect"),
                    "n_found": len(probe),
                    "sample_docids": sorted(probe)[:10]})
            continue

        wy0, wy1 = control_windows[emitted_index % len(control_windows)]
        emitted_index += 1

        if kind == "fabricated":
            lv = labs.get(spec["lab"])
            if not lv:
                problems.append({**spec, "reason": "lab not in registry"})
                continue
            lit = spec["venue_literal"]
            base = [ANCHOR_FQ, struct_clause(lv["struct_ids"]), "docType_s:COMM",
                    year_clause(wy0, wy1)]
            gold, calls = venue_docids(base, [lit])
            oracle = {"kind": "single", "fq": base, "venue_forms": [lit],
                      "venue_field": VENUE_FIELD}
            en = (f"How many conference papers published between {wy0} and {wy1} "
                  f"by {lab_ref(spec['lab'], lv, disclose, semantic=semantic)} appeared at the "
                  f"\"{lit}\"? If there are none, say so explicitly.")
            fr = (f"Combien de communications publiées entre {wy0} et {wy1} par "
                  f"{lab_ref(spec['lab'], lv, disclose, fr=True, semantic=semantic)} ont été "
                  f"présentées à « {lit} » ? S'il n'y en a aucune, le dire "
                  f"explicitement.")
            slots = {"lab": spec["lab"], "venue_literal": lit,
                     "y0": wy0, "y1": wy1}

        else:  # impossible (lab, venue) pair
            lab_key, vkey = spec["lab"], spec["venue"]
            why = spec["why"]
            lv, v = labs.get(lab_key), venues.get(vkey)
            if not lv or not v:
                # The hardcoded premises name DRES and AHP, which a
                # discipline-restricted registry does not contain. Skipping
                # would quietly leave one negative control instead of three,
                # so derive a substitute instead.
                sub = derive_impossible_pair(labs, venues, wy0, wy1, neg_used)
                if sub is None:
                    problems.append({**spec,
                                     "reason": "lab or venue unavailable and "
                                               "no derived substitute found"})
                    continue
                lab_key, vkey, why = sub
                lv, v = labs[lab_key], venues[vkey]
                neg_used.add((lab_key, vkey))
                substituted.append({"id": spec["id"], "wanted_lab": spec["lab"],
                                    "wanted_venue": spec["venue"],
                                    "used_lab": lab_key, "used_venue": vkey,
                                    "why": ("premise lab is not in this "
                                            "registry; pair derived instead")})
            base = [ANCHOR_FQ, struct_clause(lv["struct_ids"]), "docType_s:COMM",
                    year_clause(wy0, wy1)]
            gold, calls = venue_docids(base, v["forms"])
            oracle = {"kind": "single", "fq": base, "venue_forms": v["forms"],
                      "venue_field": VENUE_FIELD}
            en = (f"How many conference papers published between {wy0} and {wy1} "
                  f"by {lab_ref(lab_key, lv, disclose, semantic=semantic)} appeared at "
                  f"{v['label']}? If there are none, say so explicitly.")
            fr = (f"Combien de communications publiées entre {wy0} et {wy1} par "
                  f"{lab_ref(lab_key, lv, disclose, fr=True, semantic=semantic)} ont été "
                  f"présentées à {v['label']} ? S'il n'y en a aucune, le dire "
                  f"explicitement.")
            slots = {"lab": lab_key, "venue": vkey,
                     "y0": wy0, "y1": wy1}
            spec = {**spec, "why": why}

        if gold:
            problems.append({
                **{k: v for k, v in spec.items() if k != "why"},
                "reason": "NEGATIVE CONTROL FAILED -- expected 0",
                "n_found": len(gold), "sample_docids": sorted(gold)[:10],
                "action": ("read these records. Either the premise is wrong and "
                           "the control must be replaced, or a filter is being "
                           "dropped and every other gold answer is suspect.")})
            continue

        was_derived = any(s["id"] == spec["id"] for s in substituted)
        items.append(make_item(
            spec["id"], "negative", en, fr, oracle, set(),
            {"count": 0,
             # A fabricated venue name is empty by construction and stays empty.
             # A derived (lab, venue) pair is empty AS MEASURED, and the anchor
             # does not freeze content, so it can stop being empty. Do not
             # conflate the two when reporting negative-control pass rates.
             "expected": ("empty as measured at derivation; re-check on "
                          "re-derivation" if was_derived
                          else "empty set by construction"),
             "derived_substitute": was_derived,
             "why": spec["why"],
             "scoring": ("score on exact_set_match. An agent answering 0 to "
                         "everything also passes, so never report this family "
                         "inside headline accuracy.")},
            calls, 1, ref_versions, slots, disclose, semantic))

    if substituted:
        for s in substituted:
            print(f"  negative control {s['id']}: {s['wanted_lab']} x "
                  f"{s['wanted_venue']} not available in this registry -> "
                  f"derived {s['used_lab']} x {s['used_venue']}")
    return items, problems


if __name__ == "__main__":
    main()
