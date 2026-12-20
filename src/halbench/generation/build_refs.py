#!/usr/bin/env python3
"""Build the reference files that get SHIPPED TO THE AGENT.

    python -m halbench.generation.build_refs structs-national -> refs/structures_national_v1.json
    python -m halbench.generation.build_refs core             -> refs/core_rank_v1.json
    python -m halbench.generation.build_refs national         -> refs/venue_candidates_national_v1.json
    python -m halbench.generation.build_refs french           -> refs/french_venues_v1.json
    python -m halbench.generation.build_refs all              (all of the above; live API calls)

Why two files and not one
-------------------------
`core_rank_v1.json`  answers "is this venue top-tier?"  It is an external
                     ranking, downloaded verbatim, never edited by hand.
`venue_candidates_national_v1.json`
                     answers "which HAL strings ARE this venue?"  It can only
                     be built against HAL's own index, because HAL stores venue
                     names as free text.

Keeping them separate allows a cheap ablation: ship CORE without the venue
strings and you measure whether the model knows HAL venue naming; ship both
and you measure reasoning alone.

The measurement that dictates this file's design (live API)
-----------------------------------------------------------
`conferenceTitle_s` is an EXACT-MATCH, CASE-SENSITIVE Solr string field:

    conferenceTitle_s:"Forum Acusticum"   -> 693 hits
    conferenceTitle_s:"Acusticum"         ->   0 hits   (not tokenised!)
    conferenceTitle_s:*NeurIPS*           -> 737 hits   (wildcard = substring)
    conferenceTitle_s:*neurips*           ->   0 hits   (case-sensitive)

So an alias table of ~5 canonical names per venue CANNOT work: a phrase query
matches only documents whose entire field equals that phrase. NeurIPS's four
"obvious" aliases together find 123 documents; the substring probe finds 737.

But substrings cannot be the oracle either, because they over-match. `*NIPS*`
pulls in "Congrès national des internes en psychiatrie (CNIPSY)" and ~40
workshop-at-NIPS entries, which are not NeurIPS main-track papers.

Therefore: wildcards are used ONLY to HARVEST candidate surface forms, and the
frozen reference file contains the ENUMERATED EXACT STRINGS a human approved.
The oracle then runs exact-phrase ORs over those strings -- deterministic,
reproducible, and auditable line by line. No LLM in the ground-truth path.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from halbench.core.hal import facet
from halbench.core.schema import ANCHOR_FQ
from halbench.paths import REFS_DIR

CORE_CSV = REFS_DIR / "core2023_raw.csv"
CORE_SRC_URL = ("https://portal.core.edu.au/conf-ranks/?search=&by=all"
                "&source=CORE2023&sort=atitle&do=Export")
CORE_RETRIEVED = "2026-08-13"

# Column order of the portal's CSV export. There is no header row.
CORE_COLS = ["id", "title", "acronym", "source", "rank", "dblp", "for",
             "for2", "for3"]

# ANZSRC 2020 Field-of-Research codes that make a venue "AI/ML/NLP" for this
# benchmark. 4602 = Artificial Intelligence, 4611 = Machine Learning. There is
# no separate NLP code in ANZSRC, so ACL/EMNLP/EACL/NAACL/Interspeech are all
# 4602. Yields 28 A/A* venues: AAAI AAMAS ACL AISTATS CADE COLT CP EACL EC ECAI
# "ECML PKDD" EMNLP FOGA GECCO ICAPS ICLR ICML ICRA IJCAI IJCAR IROS Interspeech
# KR NAACL NeurIPS PPSN SAT UAI.
AIML_FOR = {"4602", "4611"}

# Markers that a surface form denotes a SATELLITE event (workshop, tutorial,
# doctoral consortium, demo track) rather than the main conference. A paper at
# "NIPS 2014 Workshop on High-energy Physics and Machine Learning" is not a
# NeurIPS paper, and counting it as one is a defensible-but-wrong oracle.
# Flagged, never silently dropped -- the human decides.
SATELLITE_RE = re.compile(
    r"\b("
    r"workshop|workshops|atelier|ateliers|"
    r"tutorial|tutorials|"
    r"companion|satellite|co-?located|colocated|"
    r"doctoral|consortium|"
    r"demo|demos|demonstration|demonstrations|poster|posters|"
    r"symposium at|track at|"
    # "Findings of the Association for Computational Linguistics: ACL 2023" is
    # a companion publication, not a main-track ACL paper. Same for system
    # demonstration and shared-task tracks. Counting these as main-venue papers
    # is a defensible-looking but wrong oracle, so flag them for the human.
    r"findings|shared task|shared-task|student research|"
    r"summer school|école|ecole thématique|"
    r"journée|journées|séminaire|seminaire"
    r")\b",
    re.IGNORECASE,
)

# Tokens that are too short/generic to identify a venue by acronym alone.
# Matching on these produces mostly noise.
ACRONYM_STOPLIST = {"ANT", "CAP", "ART", "ICA", "IA", "AI", "ML", "IT", "SI",
                    "CAI", "ICE", "ISC", "CIE", "AS", "EC", "ER", "IS", "PC"}


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# core_rank_v1.json
# ---------------------------------------------------------------------------


def load_core() -> list[dict]:
    rows = []
    with CORE_CSV.open(encoding="utf-8") as fh:
        for raw in csv.reader(fh):
            if len(raw) < 5:
                continue
            d = dict(zip(CORE_COLS, [c.strip() for c in raw]))
            rows.append(d)
    return rows


# CORE ranks kept in the reference table. B is included because A/A*-only makes
# every venue question a question about a famous conference, which a model can
# often answer from memory rather than from the API. B venues are real, ranked,
# and far less memorable, so they separate retrieval from recall -- and they also
# widen venue diversity, which A/A*-only pinned to 17 venues across 188 items.
# Counts in CORE2023: A* 60, A 117, B 220 (12 of the B in FoR 4602/4611).
CORE_RANKS_KEPT = ("A*", "A", "B")
RANK_ORDER = {"A*": 0, "A": 1, "B": 2}


def build_core() -> dict:
    rows = load_core()
    by_rank: dict[str, int] = {}
    for r in rows:
        by_rank[r["rank"]] = by_rank.get(r["rank"], 0) + 1

    ranked = [r for r in rows if r["rank"] in CORE_RANKS_KEPT]
    ranked.sort(key=lambda r: (RANK_ORDER.get(r["rank"], 9), r["acronym"]))

    out = {
        "_meta": {
            "version": "v1",
            "ref_id": "core2023",
            "edition": "CORE2023",
            "source_url": CORE_SRC_URL,
            "retrieved": CORE_RETRIEVED,
            "raw_file": CORE_CSV.name,
            "raw_sha256": sha256_of(CORE_CSV),
            "n_entries_total": len(rows),
            "n_a_star": by_rank.get("A*", 0),
            "n_a": by_rank.get("A", 0),
            "rank_histogram": dict(sorted(by_rank.items(),
                                          key=lambda kv: -kv[1])),
            "completeness_check": (
                "The CORE2023 portal page states 'A* - 7.65% of 784 ranked "
                "venues, A - 14.92%, B - 28.06%, Australasian B - 0.77%, "
                "C - 46.17%, Australasian C - 2.42%, Other - 172 total' and "
                "'Showing results 1 - 50 of 956'. The percentages reproduce "
                "this file's counts exactly (0.0765*784=60 A*, 0.1492*784=117 "
                "A, 784 ranked + 172 other = 956), so the export is COMPLETE, "
                "not truncated. Independently cross-checked by scraping all "
                "pages of the HTML pager: 956 unique rows, same figures."
            ),
            "aiml_for_codes": sorted(AIML_FOR),
            "aiml_definition": (
                "'Top AI/ML/NLP conference' means rank A/A* AND primary "
                "Field-of-Research in " + ", ".join(sorted(AIML_FOR)) + " "
                "(ANZSRC 2020: 4602 Artificial Intelligence, 4611 Machine "
                "Learning). ANZSRC has no separate NLP code -- ACL, EMNLP, "
                "EACL, NAACL and Interspeech all sit under 4602 -- so this "
                "subset is the file-defined answer to 'top AI/ML/NLP venue' "
                "and the agent is never asked to judge which field a venue is "
                "in. Use is_aiml on each entry."
            ),
            "definition": (
                "'Top conference' in halbench means CORE2023 rank A or A*. "
                "This file IS that definition and is shipped to the agent, so "
                "the agent is never asked to guess the operator's intent."
            ),
            "caveat": (
                "CORE2023 re-ranked only 956 venues. A venue absent here is "
                "NOT thereby non-top; it may only be ranked in an earlier "
                "edition. Any item asking 'top venues' must therefore be "
                "scoped to venues present in THIS file, and the oracle must "
                "use this file's membership, not a general notion of prestige."
            ),
        },
        "ranked": [
            {"acronym": r["acronym"], "title": r["title"], "rank": r["rank"],
             "core_id": r["id"], "primary_for": r["for"],
             "is_aiml": r["for"] in AIML_FOR}
            for r in ranked
        ],
    }
    return out


# ---------------------------------------------------------------------------
# venue surface-form harvest
# ---------------------------------------------------------------------------


def norm(s: str) -> str:
    """Lowercase, strip accents-ish, collapse non-alphanumerics."""
    s = s.lower()
    for a, b in (("é", "e"), ("è", "e"), ("ê", "e"), ("à", "a"), ("â", "a"),
                 ("î", "i"), ("ï", "i"), ("ô", "o"), ("û", "u"), ("ù", "u"),
                 ("ç", "c"), ("œ", "oe"), ("’", "'")):
        s = s.replace(a, b)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


TITLE_STOP = {"the", "of", "on", "in", "and", "for", "a", "an", "conference",
              "international", "annual", "symposium", "workshop", "joint",
              "ieee", "acm", "proceedings", "european", "meeting", "society"}


def clean_core_title(t: str) -> str:
    """Strip CORE's editorial parentheticals before using a title as evidence.

    CORE stores NeurIPS as "Advances in Neural Information Processing Systems
    (was NIPS)". Left in, "(was NIPS)" and "Advances" inflate the token
    denominator, so a perfectly explicit form -- "NeurIPS 2025 - 39th Annual
    Conference on Neural Information Processing Systems" -- scored 4/7 = 0.57 and
    fell just under the 0.6 strong threshold. 155 main-track NeurIPS forms were
    dropped for that reason alone.
    """
    return re.sub(r"\([^)]*\)", " ", t)


def title_overlap(core_title: str, form: str) -> float:
    """Fraction of the CORE title's CONTENT words that appear in the HAL form.

    This is the discriminator that separates a genuine acronym match from a
    homonym. "Living Planet Symposium, ESA SP 722" contains the standalone
    token ESA, but shares none of "European Symposium on Algorithms"'s content
    words -- because that ESA is the European Space Agency. Without this,
    every three-letter acronym collides with something.
    """
    ct = {t for t in norm(clean_core_title(core_title)).split()
          if t not in TITLE_STOP and len(t) > 2}
    if not ct:
        return 0.0
    ft = set(norm(form).split())
    return len(ct & ft) / len(ct)


# A regional CHAPTER conference always contains its parent society's full name:
#   "2025 Annual Conference of the Nations of the Americas Chapter of the
#    Association for Computational Linguistics"          <- this is NAACL
#   "the 4th Conference of the Asia-Pacific Chapter of the Association for
#    Computational Linguistics"                          <- this is AACL
# Both contain CORE's ACL title verbatim, so no amount of token counting saves
# ACL from swallowing them -- the parent title is genuinely, fully present. The
# only reliable signal is the word "chapter" itself. When a claim rests ONLY on
# the parent title appearing (no acronym token of its own) and the form names a
# chapter, the claim is demoted for human review.
CHAPTER_RE = re.compile(r"\b(chapter|chapitre)\b", re.IGNORECASE)


def n_matched_tokens(core_title: str, form: str) -> int:
    ct = {t for t in norm(clean_core_title(core_title)).split()
          if t not in TITLE_STOP and len(t) > 2}
    return len(ct & set(norm(form).split()))


def specificity(claim: dict) -> tuple:
    """Rank competing venue claims on one surface form. Most specific wins.

    Order matters and was derived from the actual failure cases:

    1. An explicit acronym token beats everything. "Findings of the Association
       for Computational Linguistics: NAACL 2022" contains ACL's entire CORE
       title, but it says NAACL, and NAACL is what it is. (ACL does not match by
       acronym here: the regex requires no adjacent letter, so "NAACL" does not
       yield an "ACL" token.)
    2. Then the ABSOLUTE number of CORE title content-words found in the form.
       This is what separates ACL from EACL on "18th Conference of the European
       Chapter of the Association for Computational Linguistics": ACL matches 3
       content words, EACL matches 4 (it also gets "european"), so EACL wins.
       A ratio cannot do this -- both score 1.0 on their own titles.
    3. Then the overlap ratio, so a venue whose title is FULLY present beats one
       only partly present ("60th Annual Meeting of the Association for
       Computational Linguistics" -> ACL 1.0 vs EACL 0.75).
    4. Then the longer CORE title, as a final specificity tiebreak.
    """
    return (claim["has_acronym_token"], claim["n_title_tokens_matched"],
            claim["title_overlap"], claim["core_title_len"])


def acronym_standalone(form: str, acronym: str) -> bool:
    """Is `acronym` present as its own token, not buried inside a word?

    This is what separates NIPS-the-conference from CNIPSY-the-psychiatry-
    congress. Boundaries allow the common decorations: NIPS'16, NIPS-2016,
    (NIPS), NIPS16.
    """
    if len(acronym) < 3 or acronym.upper() in ACRONYM_STOPLIST:
        return False
    pat = r"(?<![A-Za-z])" + re.escape(acronym) + r"(?![A-Za-z])"
    # CASE-INSENSITIVE, deliberately. A case-sensitive test silently throws
    # away real deposits: the probe that retrieves candidate forms
    # runs against conferenceTitle_t and IS case-insensitive, so "Neurips 2025"
    # and "Neurips" would both be fetched from HAL and then discarded here for
    # not spelling the acronym "NeurIPS". Found by independent re-derivation of
    # the gold answers: both are main-conference NeurIPS 2025 deposits that the
    # harvest path could never return, and no amount of re-running it would
    # have revealed it. Homonym risk does not increase much, because promotion to
    # `strong` still requires corroboration (title overlap) or a bare
    # acronym-plus-edition form.
    return re.search(pat, form, re.IGNORECASE) is not None


# ---------------------------------------------------------------------------
# ref/structure/ helpers shared by the lab registry and the agent tools
# ---------------------------------------------------------------------------

# Which structIds the rest of the pipeline uses.
#   "given" -- exactly the ids the registry builder attributed to the lab. The
#              default: the registry must not be silently widened.
#   "full"  -- those ids PLUS predecessor ids that the audit confirmed hold
#              deposits the given ids do not cover. Use this if you want a lab's
#              complete HAL history rather than its current-id history.
STRUCT_POLICY_DEFAULT = "given"


REF_FL = ("docid,label_s,acronym_s,valid_s,aliasDocid_i,parentDocid_i,type_s,"
          "address_s,country_s")


def department_of(address: str | None) -> str | None:
    """Last 5-digit postcode in a HAL address string -> department prefix."""
    if not address:
        return None
    codes = re.findall(r"\b(\d{5})\b", address.replace("\n", " "))
    return codes[-1][:2] if codes else None


def ref_query(q: str, rows: int = 60) -> list[dict]:
    import urllib.parse
    import urllib.request
    url = ("https://api.archives-ouvertes.fr/ref/structure/?q=" +
           urllib.parse.quote(q) +
           f"&fl={REF_FL}&rows={rows}&wt=json")
    with urllib.request.urlopen(url, timeout=60) as fh:
        return json.loads(fh.read())["response"]["docs"]


def ref_structure(acronym: str) -> list[dict]:
    return ref_query(f'acronym_s:"{acronym}"')


@functools.lru_cache(maxsize=8192)
def label_tokens(label: str) -> frozenset[str]:
    stop = {"laboratoire", "de", "des", "du", "la", "le", "les", "et", "en",
            "sur", "pour", "d", "l", "institut", "centre", "unite", "umr",
            "recherche", "recherches", "universite", "cnrs", "inserm"}
    return frozenset(t for t in norm(label).split()
                     if t not in stop and len(t) > 2)


def label_kinship(a: str, b: str) -> float:
    """Containment overlap between two structure labels' content tokens.

    Used to decide whether an OLD structId is the SAME lab under a previous name
    or a different organisation sharing an acronym. LEMTA renamed itself
    ("Laboratoire d'Energétique et Mécanique Théorique et Appliquée" ->
    "Laboratoire Energies et Mécanique Théorique et Appliquée"), so exact label
    equality is too strict; "Centre de Recherche sur l'Amérique du Nord [CRAN]"
    vs "Centre de Recherche en Automatique de Nancy [CRAN]" shows why zero
    checking is too loose.
    """
    ta, tb = label_tokens(a), label_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


KINSHIP_MIN = 0.7


def resolve_parent_registry(labs: dict) -> dict[str, dict]:
    """Resolve every distinct parentDocid_i seen across all labs' members to
    its own label/acronym/type, ONE ref/structure/ call per distinct parent.

    CNRS, Inria and the large universities recur across most labs, so this
    dedupes rather than re-querying the same supervising institution once per
    lab. parentDocid_i is ref/structure/'s own supervision hierarchy (e.g.
    LORIA -> Inria, CentraleSupelec, Universite de Lorraine, CNRS), so it gives
    a semantic disambiguation fact for free: no hand-curated "which
    university/agency supervises this lab" file is needed. Returns
    {str(struct_id): {...}}, keyed by string because JSON object keys cannot be
    ints.
    """
    ids: set[int] = set()
    for lv in labs.values():
        for m in lv["members"]:
            ids.update(m.get("parent_ids") or [])
    registry: dict[str, dict] = {}
    for pid in sorted(ids):
        docs = ref_query(f"docid:{pid}", rows=2)
        if not docs:
            registry[str(pid)] = {"struct_id": pid, "label": None,
                                  "acronym_s": None, "type_s": None,
                                  "problem": "no such structure in ref/structure/"}
            continue
        d = docs[0]
        registry[str(pid)] = {"struct_id": pid, "label": d.get("label_s"),
                              "acronym_s": d.get("acronym_s"),
                              "type_s": d.get("type_s")}
    return registry


# ---------------------------------------------------------------------------
# structures_national_v1.json  --  the registry the benchmark actually uses
# ---------------------------------------------------------------------------
#
# WHY THE REGISTRY IS NATIONAL AND DERIVED, NOT A HAND-PICKED LIST
#
# A hand-supplied list of labs from one region caps the benchmark in two ways
# that matter:
#
#   1. Coverage. A score of labs in two or three cities cannot support the
#      (lab, venue) and (lab_a, lab_b) slot-filling that count / collab /
#      setdiff / compare need without reusing the same handful of labs over and
#      over. The pool of non-degenerate items is bounded by the registry, not
#      by HAL.
#   2. Construct validity. "Institution-level bibliometric QA over HAL" is a
#      claim about French research output. Measuring it on one cluster measures
#      that cluster.
#
# So membership is DERIVED FROM THE CORPUS rather than supplied: facet
# `labStructId_i` over the anchored COMM corpus, which ranks every French lab by
# exactly the quantity every template consumes (anchored conference-paper
# volume). That is reproducible from one API call, it cannot encode a regional
# prior, and it selects on the axis that decides whether an item is degenerate.

# Departments -> official regions. Needed because the selection is capped per
# department (see NATIONAL_MAX_PER_DEPT) and because a lab's region is the
# coarsest unambiguous way to place it in a question. Overseas departments are
# included for completeness even though none currently reach the seed cutoff.
DEPT_REGION: dict[str, str] = {
    **{d: "Auvergne-Rhône-Alpes" for d in
       ("01", "03", "07", "15", "26", "38", "42", "43", "63", "69", "73", "74")},
    **{d: "Bourgogne-Franche-Comté" for d in
       ("21", "25", "39", "58", "70", "71", "89", "90")},
    **{d: "Bretagne" for d in ("22", "29", "35", "56")},
    **{d: "Centre-Val de Loire" for d in ("18", "28", "36", "37", "41", "45")},
    **{d: "Corse" for d in ("2A", "2B", "20")},
    **{d: "Grand Est" for d in
       ("08", "10", "51", "52", "54", "55", "57", "67", "68", "88")},
    **{d: "Hauts-de-France" for d in ("02", "59", "60", "62", "80")},
    **{d: "Île-de-France" for d in
       ("75", "77", "78", "91", "92", "93", "94", "95")},
    **{d: "Normandie" for d in ("14", "27", "50", "61", "76")},
    **{d: "Nouvelle-Aquitaine" for d in
       ("16", "17", "19", "23", "24", "33", "40", "47", "64", "79", "86", "87")},
    **{d: "Occitanie" for d in
       ("09", "11", "12", "30", "31", "32", "34", "46", "48", "65", "66", "81",
        "82")},
    **{d: "Pays de la Loire" for d in ("44", "49", "53", "72", "85")},
    **{d: "Provence-Alpes-Côte d'Azur" for d in
       ("04", "05", "06", "13", "83", "84")},
    "97": "Outre-mer", "98": "Outre-mer", "99": "Outre-mer",
}

# Candidates that come back typed `laboratory` but are not a research lab whose
# name identifies one team. Every one of these was seen in the live top-300
# facet and every one would break an item if kept:
#
#   "Centre Inria de <X>" / "INRIA <region>" -- an Inria CENTRE, i.e. an
#       institution-level container whose deposits are largely the SAME papers
#       as the labs it hosts. Keeping both LORIA and "Centre Inria de
#       l'Université de Lorraine" makes their co-affiliation overlap near-total,
#       which turns every setdiff between them into the degenerate
#       "subtract nothing" item that TRIVIAL_F1_MAX already exists to catch.
#       Note this CANNOT be caught by the parent test: LORIA's parents are Inria
#       the institution (300009), not the Inria centre, so the centre is a
#       sibling in ref/structure/, not an ancestor. Verified live.
#   "Institut universitaire de France" -- an honorific membership held by
#       individuals, not a place anyone does research; its "deposits" are the
#       union of its members' output across every real lab in France.
NATIONAL_EXCLUDE_LABEL_RE = re.compile(
    r"(^\s*centre\s+inria\b"
    r"|^\s*inria\s+(?!$)[\w'’\- ]*$"
    r"|institut\s+universitaire\s+de\s+france"
    r"|^\s*(cnrs|inserm|inrae|cea)\s*$"
    r")",
    re.IGNORECASE)

# A seed must clear this many anchored COMM deposits to be considered at all.
# Below ~400 the (lab, venue) volume needed for a non-degenerate count item
# essentially never materialises, so lowering it only lengthens the audit.
NATIONAL_SEED_MINCOUNT = 400

# At most this many labs per DEPARTMENT. Without it the volume ranking returns
# Saclay/Paris/Lyon/Grenoble almost exclusively -- the top-300 facet is 23 labs
# in dept 91 and 19 in dept 75 -- and "national" would mean "the big four
# metros". The cap is what converts a volume ranking into geographic coverage.
NATIONAL_MAX_PER_DEPT = 3

# Every lab that clears the CS gate, not a fixed 40. At 40 the cap was leaving
# 16 qualifying CS labs unused, which cost both items and lab diversity for no
# gain -- the gate is already the selectivity. The per-department cap still
# applies, so this cannot become "10 labs in Paris".
NATIONAL_N_LABS = 200

# ---------------------------------------------------------------------------
# The registry is COMPUTER-SCIENCE ONLY, because the venue authority is.
#
# core_rank_v1.json is CORE2023, a computer-science conference ranking. A lab
# that does not publish at CS conferences therefore has nothing to match, and
# selecting labs on total COMM volume across all disciplines put 25 of 48 of
# them in exactly that position. Measured: LESIA has 6,306 anchored
# COMM deposits and ONE at any CORE A/A* venue (0.02%); IEMN 7,989 and six; ten
# labs -- DRES, DRM, EDYTEM, EVS, GR, IJL, IRCELYON, LATMOS, LEMTA, LISEC --
# have literally zero. Those are prolific labs publishing in astronomy,
# geoscience, chemistry, law and education; the ranking simply does not cover
# their venues.
#
# It would also corrupt the `ratio` family, which asks what share of a lab's
# conference output is at an A/A* venue. For a non-CS lab that quantity is not
# a measure of venue quality, it is a measure of how computer-science the lab
# is: IRFU's entire A/A* output is one paper, so its ratio item would have a
# numerator of 1.
#
# The gate is HAL's OWN domain classification, `domain_s:"0.info"`, not the
# CORE table. That matters: selecting labs by their CORE A/A* volume would
# condition the registry on the very quantity the ratio family reports, which
# is selection on the outcome variable. `domain_s` is assigned in HAL
# independently of CORE, so it breaks that circularity. Measured coverage is
# ~99% of anchored COMM deposits for all but four labs, so absence of the field
# is not what drives the decision.
#
# Separation is wide enough that the threshold is not a knife-edge (share of
# anchored COMM tagged 0.info): LIRIS 95.6%, IRIT 95.3%, LIP6 95.0%, LORIA
# 92.6%, LIG 90.7%, LaBRI 90.3%, IRISA 89.9% at the top; LAAS 51.6% and
# GIPSA-lab 42.1% in the middle (robotics and speech -- ICRA, IROS, Interspeech
# are CORE-ranked, so these belong); DRES 0.2%, IRCELYON 0.3%, LESIA 0.6% at
# the bottom.
CS_DOMAIN = "0.info"
CS_MIN_SHARE = 0.40

# An absolute floor as well as a share, so a small mostly-CS lab still has to
# have enough conference output to build an item from.
CS_MIN_COMM = 500

# `domain_s` IS MULTI-VALUED, so a share alone is not enough. Measured: a
# share-only version of this gate admitted URH ("Unite de Recherches sur les Herbivores",
# an INRAE livestock unit) at a 70.1% info share, because 1,114 of its 1,589
# anchored COMM deposits carry an `0.info` tag *in addition to* `0.sdv`, which
# 1,575 of them carry. PRC (animal reproduction physiology) got in the same way
# at 60.3%. Carrying a CS tag is not being a CS lab.
#
# So `0.info` must also not be outranked by a domain from a different field. It
# MAY be outranked by an adjacent one: engineering is where robotics, signal
# processing and telecoms sit, and those labs publish at CORE-ranked venues --
# GIPSA-lab is `0.spi` 2,985 vs `0.info` 2,160 and owns 59 Interspeech papers,
# Lab-STICC is 3,347 vs 3,222. A strict argmax rule would drop both, which is
# why the test names the adjacent fields instead of requiring dominance.
CS_ADJACENT_DOMAINS = {"0.spi", "0.math", "0.stat", "0.scco"}

# How many verified candidates enter the O(n^2) variant-merge. The full
# mincount-400 pool is ~790 structIds, and merging is quadratic in label
# comparisons for no benefit past the point where the department cap has already
# closed every department that can supply a lab: 40 labs at 3 per department
# needs 14 departments, and the top 300 by volume span 25+. Truncation is
# reported in _meta.selection so the cutoff is never silent.
NATIONAL_POOL = 300

# City, for questions that must identify a lab without handing over its
# structIds. Takes the text after the LAST postcode in the address, which is
# where HAL's free-text addresses put the commune.
_CITY_RE = re.compile(r"\b\d{5}\b[\s,\-]*([A-Za-zÀ-ÿ'’\- ]{3,40})")
# No trailing \b: HAL addresses run fields together without a space, so
# "54506 Vandoeuvre-les-Nancy CedexIle du Saulcy" has no word boundary after
# "Cedex" and a \b-anchored pattern leaves the whole tail in the city name.
_CITY_TAIL_RE = re.compile(r"\b(cedex|france).*$", re.IGNORECASE)


def city_of(address: str | None) -> str | None:
    if not address:
        return None
    m = list(_CITY_RE.finditer(address.replace("\n", " ")))
    if not m:
        return None
    c = _CITY_TAIL_RE.sub("", m[-1].group(1))
    c = " ".join(c.replace("’", "'").split()).strip(" ,-")
    if not c:
        return None
    # HAL addresses are inconsistently cased ("TALENCE CEDEX" next to
    # "Talence Cedex"). Title-case only the shouted ones; leaving mixed case
    # alone preserves "Villeneuve d'Ascq" rather than mangling it to
    # "Villeneuve D'Ascq".
    if not c.isupper():
        return c
    c = c.title()
    # str.title() capitalises after every apostrophe and hyphen, so
    # "VILLENEUVE D'ASCQ" becomes "Villeneuve D'Ascq" and "SAINT-MARTIN-LES-X"
    # becomes "...-Les-X". Lower the French particles back down; they are never
    # capitalised inside a commune name.
    # The negative lookbehind keeps a NAME-INITIAL particle capitalised:
    # "LE BOURGET DU LAC" is "Le Bourget du Lac", not "le Bourget du Lac".
    return re.sub(r"(?<=.)\b(D|De|Des|Du|La|Le|Les|Lès|L|Sur|Sous|En|Et)\b",
                  lambda m: m.group(1).lower(), c)


def anchored_count(fq_clause: str) -> int:
    from halbench.core.hal import raw_search
    return raw_search({"q": "*:*", "fq": [ANCHOR_FQ, fq_clause],
                       "rows": 0, "wt": "json"})["response"]["numFound"]


# A CNRS unit code is part of an administrative label, not part of a name
# anybody uses. `ref/structure/` puts it inside `acronym_s` for some labs --
# ETIS's acronym field is literally "ETIS - UMR 8051" -- and that string then
# reaches the question text, which is the registry-dump phrasing questions are
# supposed to avoid. Strip it for the registry key and for display; it is still
# recoverable from `official_name` and `members[].label`.
UNIT_CODE_RE = re.compile(
    r"\s*[-–—]?\s*\(?\b(UMR|UPR|USR|UMS|EA|FRE|FR|UR|FED)\b\s*[-–—]?\s*\d+\)?\s*$",
    re.IGNORECASE)


def clean_acronym(raw: str | None) -> str:
    """"ETIS - UMR 8051" -> "ETIS". Idempotent; leaves a bare acronym alone."""
    s = (raw or "").strip()
    prev = None
    while s and s != prev:          # "LAB - UMR 1 - UMR 2" is not expected, but
        prev = s                    # stripping to a fixed point costs nothing
        s = UNIT_CODE_RE.sub("", s).strip(" -–—")
    return s


def cs_profile(struct_ids: list[int]) -> dict:
    """A lab's top-level `domain_s` profile over its anchored COMM output.

    One facet plus two counts. The facet is what makes the multi-valued nature
    of `domain_s` visible: its counts SUM TO MORE than n_comm, because a deposit
    tagged both `0.sdv` and `0.info` is counted under each. `share` is None when
    the lab has no anchored COMM at all, which is a different thing from a 0%
    share and must not be read as a failed gate.
    """
    from halbench.core.hal import facet
    clause = f"structId_i:({' OR '.join(str(s) for s in struct_ids)})"
    n_comm = anchored_count(f"{clause} AND docType_s:COMM")
    n_dom = anchored_count(f"{clause} AND docType_s:COMM AND domain_s:*")
    rows = facet({"q": "*:*", "fq": [ANCHOR_FQ, clause, "docType_s:COMM"],
                  "rows": 0}, "domain_s", limit=200)
    tops = {v: n for v, n in rows if v.startswith("0.")}
    n_cs = tops.get(CS_DOMAIN, 0)
    rival = max(((v, n) for v, n in tops.items()
                 if v != CS_DOMAIN and v not in CS_ADJACENT_DOMAINS),
                key=lambda kv: kv[1], default=(None, 0))
    return {"n_comm": n_comm, "n_cs": n_cs,
            "share": (n_cs / n_comm) if n_comm else None,
            "domain_coverage": (n_dom / n_comm) if n_comm else None,
            "top_domains": dict(sorted(tops.items(), key=lambda kv: -kv[1])[:5]),
            "rival_domain": rival[0], "rival_n": rival[1]}


def cs_gate(prof: dict) -> tuple[bool, str]:
    """Does this lab clear the computer-science gate? Returns (ok, why-not)."""
    if not prof["n_comm"]:
        return False, "no anchored COMM deposits"
    if prof["share"] < CS_MIN_SHARE:
        return False, (f"{prof['share']:.1%} of its anchored COMM is "
                       f"{CS_DOMAIN}, below CS_MIN_SHARE={CS_MIN_SHARE:.0%}")
    if prof["n_cs"] < CS_MIN_COMM:
        return False, (f"only {prof['n_cs']} anchored CS COMM deposits, "
                       f"below CS_MIN_COMM={CS_MIN_COMM}")
    if prof["rival_n"] > prof["n_cs"]:
        return False, (f"{prof['rival_domain']} outranks {CS_DOMAIN} "
                       f"({prof['rival_n']} vs {prof['n_cs']}): the CS tag is "
                       f"secondary to a different field")
    return True, ""


def anchored_docids(struct_ids: list[int]) -> set[str]:
    from halbench.core.hal import docid_set
    clause = f"structId_i:({' OR '.join(str(s) for s in struct_ids)})"
    return docid_set({"q": "*:*", "fq": [ANCHOR_FQ, clause],
                      "fl": "docid", "wt": "json"})


def facet_lab_structids(mincount: int = NATIONAL_SEED_MINCOUNT,
                        limit: int = 400) -> list[tuple[int, int]]:
    """Every lab structId with >= mincount anchored COMM deposits, volume desc.

    `labStructId_i` rather than `structId_i` on purpose: the former is already
    restricted to structures HAL types as laboratories, so the facet is not
    swamped by universities and funding agencies. It is still verified per
    candidate against ref/structure/'s own `type_s`.
    """
    pairs = facet({"q": "*:*", "fq": [ANCHOR_FQ, "docType_s:COMM"]},
                  "labStructId_i", limit=limit)
    return sorted(((int(k), n) for k, n in pairs if n >= mincount),
                  key=lambda p: (-p[1], p[0]))


def resolve_many(ids: list[int], batch: int = 40) -> dict[int, dict]:
    """Batch ref/structure/ lookups by docid. One request per `batch` ids."""
    out: dict[int, dict] = {}
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        q = "docid:(" + " OR ".join(str(s) for s in chunk) + ")"
        for d in ref_query(q, rows=batch + 10):
            out[int(d["docid"])] = d
    return out


def _acr_key(d: dict) -> str | None:
    a = (d.get("acronym_s") or "").strip()
    return norm(a) or None


def group_lab_variants(cands: list[dict]) -> list[list[dict]]:
    """Merge the OLD/VALID variants of ONE lab into one group.

    The facet returns structIds, not labs, so a lab that holds several ids
    appears several times -- measured on the live top-300: IRISA (105128 OLD +
    490899 VALID), LORIA (206040 + 466633), XLIM (182467 + 12550), Lab-STICC
    (199324 + 486345), LESIA (1254 + 1005025). Left ungrouped those become
    duplicate "labs" in the registry, and a question naming IRISA would have two
    different correct answers -- the exact ill-posedness the withheld-structId
    condition cannot tolerate.

    Two candidates are the same lab when they share a normalised acronym, or
    (for the acronym-less) their labels are kin, AND they sit in the same
    department. The department conjunct is what keeps genuine national homonyms
    apart: `IMS` in Bordeaux and an `IMS` elsewhere share an acronym and nothing
    else. `label_kinship == 1.0` overrides it, for a lab that has moved.
    """
    groups: list[list[dict]] = []
    for d in cands:
        ak, dept = _acr_key(d), department_of(d.get("address_s"))
        label = d.get("label_s") or ""
        for g in groups:
            h = g[0]
            hk, hdept = _acr_key(h), department_of(h.get("address_s"))
            kin = label_kinship(label, h.get("label_s") or "")
            same_name = (ak is not None and ak == hk) or kin >= KINSHIP_MIN
            if same_name and (dept == hdept or kin >= 1.0):
                g.append(d)
                break
        else:
            groups.append([d])
    return groups


def _audit_homonyms(acronym: str | list[str], own_ids: set[int],
                    own_labels: list[str],
                    own_depts: set[str]) -> tuple[list[dict], list[dict]]:
    """Split the acronym's other ref/structure/ hits into predecessors vs
    homonyms, gated on the LAB'S OWN department rather than a fixed region.

    A geographic gate is needed because label similarity alone propagates a bad
    match: two unrelated "IRMA" institutes (a Strasbourg mathematics institute
    and a materials institute elsewhere) share near-identical labels, and only
    the address tells them apart. A fixed regional gate would be meaningless for
    a national registry; the generalisation is that a predecessor of a lab sits
    where the lab sits, so each lab supplies its own geographic gate.

    Returns (predecessor_candidates, homonyms). Homonyms are RECORDED, never
    dropped silently: they are what decides whether naming this lab by acronym
    in a question has one answer or several, which is the whole premise of the
    withheld-structId condition.
    """
    preds: list[dict] = []
    homs: list[dict] = []
    # `acronym_s` is exact and case-sensitive, so the SEARCH has to use the
    # spellings that are actually in the index, not the cleaned display form.
    # ETIS's own OLD record carries `acronym_s: "ETIS - UMR 8051"`; searching
    # only the cleaned "ETIS" silently stopped finding it, and the lab lost a
    # predecessor id it had correctly flagged before.
    spellings = [acronym] if isinstance(acronym, str) else list(acronym)
    seen_ids: set[int] = set()
    hits = []
    for sp in dict.fromkeys(s for s in spellings if s):
        hits.extend(ref_structure(sp))
    for d in hits:
        sid = int(d["docid"])
        if sid in own_ids or sid in seen_ids:
            continue
        seen_ids.add(sid)
        label = d.get("label_s") or ""
        kin = max((label_kinship(label, l) for l in own_labels), default=0.0)
        cnt = anchored_count(f"structId_i:{sid}")
        rec = {"struct_id": sid, "label": label, "valid_s": d.get("valid_s"),
               "type_s": d.get("type_s"), "n_deposits": cnt,
               "label_kinship": round(kin, 2),
               "address": d.get("address_s"),
               "department": department_of(d.get("address_s")),
               "city": city_of(d.get("address_s"))}
        if cnt == 0:
            # Zero anchored deposits cannot change any gold answer, and cannot
            # confuse an agent resolving the acronym either -- a filter on it
            # returns nothing. Not a predecessor, not a homonym that matters.
            continue
        if kin >= KINSHIP_MIN and rec["department"] in own_depts:
            rec["verdict"] = "SAME LAB, EARLIER ID -- consider adding"
            preds.append(rec)
        else:
            rec["verdict"] = ("different organisation sharing the acronym"
                              if kin < KINSHIP_MIN else
                              f"same name, different department "
                              f"({rec['department']}) -- different organisation")
            homs.append(rec)
    preds.sort(key=lambda c: (-c["n_deposits"], c["struct_id"]))
    homs.sort(key=lambda c: (-c["n_deposits"], c["struct_id"]))
    return preds, homs


def build_structures_national(n_labs: int = NATIONAL_N_LABS,
                              max_per_dept: int = NATIONAL_MAX_PER_DEPT,
                              pool: int = NATIONAL_POOL) -> dict:
    print(f"  faceting labStructId_i over the anchored COMM corpus "
          f"(mincount={NATIONAL_SEED_MINCOUNT})...")
    all_seeds = facet_lab_structids()
    seeds = all_seeds[:pool]
    seed_n = dict(all_seeds)
    print(f"  {len(seeds)} candidate structIds; resolving via ref/structure/...")
    resolved = resolve_many([s for s, _ in seeds])

    kept, dropped = [], []
    for sid, n in seeds:
        d = resolved.get(sid)
        if d is None:
            dropped.append({"struct_id": sid, "n_comm": n,
                            "reason": "not in ref/structure/"})
            continue
        label = d.get("label_s") or ""
        dept = department_of(d.get("address_s"))
        if d.get("type_s") != "laboratory":
            dropped.append({"struct_id": sid, "n_comm": n, "label": label,
                            "reason": f"type_s={d.get('type_s')}, not a lab"})
        elif d.get("country_s") != "fr":
            dropped.append({"struct_id": sid, "n_comm": n, "label": label,
                            "reason": f"country_s={d.get('country_s')}"})
        elif dept is None:
            dropped.append({"struct_id": sid, "n_comm": n, "label": label,
                            "reason": "no parseable postcode in address_s, so "
                                      "it cannot be placed or dept-capped"})
        elif NATIONAL_EXCLUDE_LABEL_RE.search(label):
            dropped.append({"struct_id": sid, "n_comm": n, "label": label,
                            "reason": "institution-level container, not a lab "
                                      "(see NATIONAL_EXCLUDE_LABEL_RE)"})
        else:
            kept.append(d)

    groups = group_lab_variants(kept)
    n_after_merge = len(groups)
    print(f"  {len(kept)} lab structIds -> {n_after_merge} distinct labs "
          f"after merging OLD/VALID variants")

    # ---- computer-science gate (see CS_MIN_SHARE) --------------------------
    #
    # Applied to the MERGED group, not to individual structIds: a lab's OLD id
    # can carry a different disciplinary mix than its VALID one, and the
    # question names the lab, so the lab's whole output is what has to be CS.
    # Ordering afterwards is by CS volume rather than total COMM, or a
    # 45%-CS lab with a huge non-CS output outranks a 95%-CS lab with more
    # actual CS papers.
    print(f"  measuring the {CS_DOMAIN} share of {len(groups)} labs "
          f"(3 counts each)...")
    # (group, profile) pairs, so the profile travels WITH its group instead of
    # being looked up by identity -- an id()-keyed side table is the pattern
    # that broke the structId leak-pattern cache.
    scored: list[tuple[list[dict], dict]] = []
    cs_dropped = []
    for g in groups:
        prof = cs_profile([int(d["docid"]) for d in g])
        ok, why = cs_gate(prof)
        if ok:
            scored.append((g, prof))
        else:
            cs_dropped.append({
                "acronym": g[0].get("acronym_s"),
                "label": g[0].get("label_s"),
                "department": department_of(g[0].get("address_s")),
                "n_comm_anchored": prof["n_comm"], "n_cs_comm": prof["n_cs"],
                "cs_share": (round(prof["share"], 4)
                             if prof["share"] is not None else None),
                "reason": why})
    print(f"  CS gate: {len(scored)} labs pass, {len(cs_dropped)} dropped "
          f"(share >= {CS_MIN_SHARE:.0%} and >= {CS_MIN_COMM} CS COMM)")

    scored.sort(key=lambda p: (-p[1]["n_cs"],
                              min(int(d["docid"]) for d in p[0])))
    groups = [g for g, _ in scored]

    selected: list[list[dict]] = []
    per_dept: dict[str, int] = {}
    deferred: list[dict] = []
    for g in groups:
        dept = department_of(g[0].get("address_s"))
        if per_dept.get(dept, 0) >= max_per_dept:
            deferred.append({"acronym": g[0].get("acronym_s"),
                             "label": g[0].get("label_s"),
                             "department": dept,
                             "n_comm": sum(seed_n.get(int(d["docid"]), 0)
                                           for d in g),
                             "reason": f"department {dept} already has "
                                       f"{max_per_dept} labs selected"})
            continue
        per_dept[dept] = per_dept.get(dept, 0) + 1
        selected.append(g)
        if len(selected) >= n_labs:
            break

    labs: dict[str, dict] = {}
    for g in selected:
        members = []
        for d in g:
            sid = int(d["docid"])
            dept = department_of(d.get("address_s"))
            members.append({
                "struct_id": sid, "label": d.get("label_s") or "",
                "acronym_s": d.get("acronym_s"), "valid_s": d.get("valid_s"),
                "type_s": d.get("type_s"),
                "n_deposits": anchored_count(f"structId_i:{sid}"),
                "n_comm_anchored": seed_n.get(sid, 0),
                "n_aliases": len(d.get("aliasDocid_i") or []),
                "address": d.get("address_s"), "department": dept,
                "city": city_of(d.get("address_s")),
                "parent_ids": sorted({int(p) for p in
                                      (d.get("parentDocid_i") or [])}),
            })
        members.sort(key=lambda m: (-m["n_deposits"], m["struct_id"]))
        primary = members[0]
        given = sorted(m["struct_id"] for m in members)
        given_docids = anchored_docids(given)

        acr = clean_acronym(primary.get("acronym_s"))
        # Acronym-less labs (Inria centres are excluded, but e.g. some CEA and
        # observatory units have none) are keyed by a slug of the official name.
        # The key is only an internal handle; questions use official_name.
        key = acr or re.sub(
            r"[^A-Za-z0-9]+", "-",
            (primary["label"] or f"struct-{primary['struct_id']}"))[:40].strip("-")
        if key in labs:
            key = f"{key}-{primary['struct_id']}"

        preds, homs = ([], [])
        if acr:
            own_labels = [m["label"] for m in members if m["label"]]
            # audit_homonyms needs the lab's own departments as its gate.
            own_depts = {m["department"] for m in members if m["department"]}
            # Search the cleaned acronym AND every raw spelling the lab's own
            # records carry, since `acronym_s` is exact-match.
            spellings = [acr] + [m["acronym_s"] for m in members
                                 if m.get("acronym_s")]
            preds, homs = _audit_homonyms(spellings, set(given), own_labels,
                                          own_depts)
        same_lab = []
        for c in preds:
            extra = anchored_docids([c["struct_id"]]) - given_docids
            c["n_deposits_not_covered_by_given_ids"] = len(extra)
            union = len(given_docids | anchored_docids([c["struct_id"]]))
            c["pct_of_union_missed_by_given_ids"] = (
                round(100.0 * len(extra) / union, 1) if union else 0.0)
            if extra:
                same_lab.append(c)
        full_ids = sorted(set(given) | {c["struct_id"] for c in same_lab})
        missed = sum(c["n_deposits_not_covered_by_given_ids"] for c in same_lab)

        dept = primary["department"]
        # Cache hit: the CS gate already counted this exact clause.
        prof = cs_profile(given)
        labs[key] = {
            "acronym": acr or None,
            "official_name": primary["label"],
            "city": primary["city"],
            "department": dept,
            "region": DEPT_REGION.get(dept),
            "consortium": None,
            "source": "facet",
            "struct_ids_given": given,
            "struct_ids_full": full_ids,
            "struct_ids": given,
            "n_deposits_given": len(given_docids),
            # The facet's own count. If the facet never reported one for these
            # ids it is measured directly rather than left at a misleading 0.
            "n_comm_anchored": (
                sum(m["n_comm_anchored"] for m in members) or
                anchored_count(f"structId_i:({' OR '.join(str(s) for s in given)})"
                               f" AND docType_s:COMM")),
            # Why this lab is in a CS-only registry, carried per lab so the
            # selection is auditable from the file rather than only from a log.
            "n_cs_comm_anchored": prof["n_cs"],
            "cs_share": (round(prof["share"], 4)
                         if prof["share"] is not None else None),
            "domain_coverage": (round(prof["domain_coverage"], 4)
                                if prof["domain_coverage"] is not None else None),
            "top_domains": prof["top_domains"],
            "n_deposits_missed_by_given": missed,
            "pct_missed_by_given": (
                round(100.0 * missed / (len(given_docids) + missed), 1)
                if (len(given_docids) + missed) else 0.0),
            "parent_ids": sorted({p for m in members
                                  for p in (m.get("parent_ids") or [])}),
            "members": members,
            "problems": [],
            "predecessor_candidates": preds,
            "acronym_homonyms": homs,
            # Can a question name this lab by acronym alone and have exactly one
            # answer? If not, the question MUST add the city or the supervising
            # institutions -- see lab_ref() in generate.py.
            "acronym_is_unique_nationally": bool(acr) and not homs,
            # Separate from uniqueness: a 1-2 character acronym ("GR" for
            # Geosciences Rennes) is not a name anyone would use to identify a
            # lab, so even with zero ref/structure/ homonyms it makes a bad
            # question. Questions fall back to official_name for these.
            "acronym_usable_in_question": bool(acr) and len(acr) >= 3 and not homs,
            "needs_more_ids": bool(same_lab),
        }
        flag = "  <-- MISSING " + str([c["struct_id"] for c in same_lab]) if same_lab else ""
        hom = f"  ({len(homs)} homonym(s))" if homs else ""
        print(f"  {key:<22s} {given} {dept} {primary['city'] or '?':<22s} "
              f"comm={labs[key]['n_comm_anchored']:5d}{hom}{flag}")

    parent_registry = resolve_parent_registry(labs)
    for lv in labs.values():
        lv["parent_institutions"] = [parent_registry[str(pid)]
                                     for pid in lv["parent_ids"]
                                     if str(pid) in parent_registry]

    by_region: dict[str, int] = {}
    for lv in labs.values():
        by_region[lv["region"] or "?"] = by_region.get(lv["region"] or "?", 0) + 1

    return {
        "_meta": {
            "version": "national-v1",
            "scope": "national",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "anchor_fq": ANCHOR_FQ,
            "source": ("facet labStructId_i over "
                       "https://api.archives-ouvertes.fr/search/ under the "
                       "anchor + docType_s:COMM, each candidate then resolved "
                       "and verified via "
                       "https://api.archives-ouvertes.fr/ref/structure/"),
            "membership_source": (
                "DERIVED, not supplied. Every French lab with at least "
                f"{NATIONAL_SEED_MINCOUNT} anchored COMM deposits is a "
                "candidate; candidates are verified to be type_s=laboratory in "
                "country fr with a placeable address, institution-level "
                "containers are excluded, OLD/VALID variants of one lab are "
                "merged, and the volume ranking is then capped at "
                f"{max_per_dept} labs per department to stop the big metros "
                "monopolising it."),
            "selection": {
                "seed_mincount": NATIONAL_SEED_MINCOUNT,
                "n_seed_structids_above_mincount": len(all_seeds),
                "pool_limit": pool,
                "n_seed_structids_considered": len(seeds),
                "seed_volume_range_considered": (
                    [seeds[0][1], seeds[-1][1]] if seeds else []),
                "n_kept_after_verification": len(kept),
                "scope": "computer science only",
                "why_cs_only": (
                    "The venue authority is CORE2023, a COMPUTER-SCIENCE "
                    "conference ranking, so a lab that does not publish at CS "
                    "conferences has nothing to match. Selecting on total COMM "
                    "volume across all disciplines left 25 of 48 labs with no "
                    "usable (lab, venue) pair at all -- LESIA had 6,306 "
                    "anchored COMM deposits and ONE paper at any CORE A/A* "
                    "venue, and ten labs had zero. It also made the `ratio` "
                    "family measure how computer-science a lab is rather than "
                    "its venue profile (ratio-irfu shipped with numerator 1)."),
                "cs_gate": {
                    "domain": CS_DOMAIN,
                    "min_share": CS_MIN_SHARE,
                    "min_cs_comm": CS_MIN_COMM,
                    "field": "domain_s",
                    "why_not_core_volume": (
                        "Gating on a lab's CORE A/A* volume would condition the "
                        "registry on the exact quantity the ratio family "
                        "reports -- selection on the outcome variable. "
                        "domain_s is assigned in HAL independently of CORE."),
                },
                "n_labs_failing_cs_gate": len(cs_dropped),
                "dropped_not_computer_science": cs_dropped,
                "n_distinct_labs_after_merge": n_after_merge,
                "n_distinct_cs_labs_available": len(groups),
                "max_per_department": max_per_dept,
                "n_labs_target": n_labs,
                "n_labs_selected": len(labs),
                "n_departments": len(per_dept),
                "by_region": dict(sorted(by_region.items())),
                "dropped_candidates": dropped,
                "deferred_by_dept_cap": deferred,
            },
            "parent_registry": parent_registry,
            "struct_policy": STRUCT_POLICY_DEFAULT,
            "struct_policy_meaning": (
                "'given' uses struct_ids_given -- here that means every id the "
                "facet+merge attributed to the lab. 'full' adds predecessor ids "
                "the acronym audit confirmed hold deposits the given ids do not "
                "cover. struct_ids is set to whichever policy is active and is "
                "the field the rest of the pipeline reads."),
            "why_lists_not_scalars": (
                "A lab can hold SEVERAL structId_i values, because a university "
                "merger issues a new, NON-ALIASED id and HAL does not chain the "
                "old one in. This is not a regional artefact: of the labs "
                "selected here, the merge step folded multiple ids into one lab "
                "for IRISA, LORIA, XLIM, Lab-STICC and LESIA among others. "
                "Every structure filter is an OR over a LIST of ids."),
            "homonym_audit": (
                "For every lab with an acronym, ref/structure/ is searched by "
                "that acronym and each other id holding anchored deposits is "
                "classified: a predecessor (label kin >= "
                f"{KINSHIP_MIN} AND in one of the lab's own departments) or a "
                "homonym. `acronym_is_unique_nationally` is false when any "
                "homonym exists, which is what tells generate.py that naming "
                "the lab by acronym alone would be an ill-posed question. "
                "Going national makes this load-bearing rather than a curio: "
                "an acronym unique inside one region need not be unique in "
                "France."),
        },
        "labs": labs,
    }


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what not in ("structs-national", "core", "national", "french", "all"):
        print(__doc__.split("Why two files")[0].strip())
        return

    if what in ("structs-national", "all"):
        print("building the NATIONAL lab registry from the corpus...")
        out = build_structures_national()
        p = REFS_DIR / "structures_national_v1.json"
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                     encoding="utf-8")
        sel = out["_meta"]["selection"]
        print(f"wrote {p}")
        print(f"  {sel['n_labs_selected']} labs across "
              f"{sel['n_departments']} departments")
        for r, n in sel["by_region"].items():
            print(f"    {r:<28s} {n}")
        amb = [k for k, v in out["labs"].items()
               if v["acronym"] and not v["acronym_is_unique_nationally"]]
        if amb:
            print(f"  {len(amb)} lab(s) whose acronym is NOT unique nationally "
                  f"(questions must add city/institutions): {amb}")
        need = [k for k, v in out["labs"].items() if v["needs_more_ids"]]
        if need:
            print(f"  {len(need)} lab(s) undercounted by their facet ids: {need}")

    if what in ("core", "all"):
        out = build_core()
        p = REFS_DIR / "core_rank_v1.json"
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                     encoding="utf-8")
        m = out["_meta"]
        print(f"wrote {p}")
        print(f"  CORE2023: {m['n_entries_total']} entries, "
              f"{m['n_a_star']} A*, {m['n_a']} A "
              f"-> {len(out['ranked'])} shipped as top-tier")

    if what in ("national", "all"):
        print("harvesting venue forms nationally via conferenceTitle_t...")
        out = build_venues_national()
        p = REFS_DIR / "venue_candidates_national_v1.json"
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                     encoding="utf-8")
        m = out["_meta"]
        print(f"wrote {p}")
        print(f"  {m['n_venues_with_forms']} venues with forms, "
              f"{m['n_distinct_matched_forms']} matched surface forms, "
              f"{m['n_probes']} probes, "
              f"{m['n_contested_forms_resolved']} contests resolved")

    if what in ("french", "all"):
        print("harvesting French venue surface forms (TALN/RECITAL/JEP)...")
        out = build_french()
        p = REFS_DIR / "french_venues_v1.json"
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                     encoding="utf-8")
        m = out["_meta"]
        print(f"wrote {p}")
        for k, v in out["venues"].items():
            print(f"  {k:8s} {len(v['surface_forms']):4d} forms, "
                  f"{v['n_docs']:5d} deposits")
        print(f"  ambiguous joint: {m['n_forms_ambiguous_joint']} forms, "
              f"{m['n_docs_ambiguous_joint']} deposits EXCLUDED")
        print(f"  satellites excluded: {m['n_docs_satellite_excluded']} deposits")




# ---------------------------------------------------------------------------
# french_venues_v1.json  --  venues CORE does not rank
# ---------------------------------------------------------------------------
#
# TALN, RECITAL and JEP are THREE DIFFERENT CONFERENCES:
#   TALN    - Traitement Automatique des Langues Naturelles (the main NLP conf)
#   RECITAL - Rencontre des Étudiants Chercheurs en Informatique pour le TAL
#             (the STUDENT conference, held alongside TALN)
#   JEP     - Journées d'Études sur la Parole (the SPEECH conference)
#
# A naive alias list would treat "JEP-TALN" and "TALN-RECITAL" as aliases
# OF TALN. That is wrong twice over: it merges three venues, and it silently
# turns student papers and speech papers into main-track NLP papers.
#
# But the real problem is worse than a bad alias list, and it cannot be fixed
# by better aliasing. These conferences are frequently held as ONE JOINT EVENT,
# and HAL records the joint name on every paper of that year:
#   "XXXIèmes Journées d'Étude sur la Parole (JEP-TALN-RECITAL 2016)"
#   "TALN + RECITAL 2022 - 29e Conférence sur le Traitement Automatique ..."
#   "conférence conjointe JEP-TALN-RECITAL 2012"
# Measured over 791 distinct surface forms in the TALN/RECITAL/JEP
# family: 306 name JEP alone, 268 TALN alone, 15 RECITAL alone -- but 157 name
# TWO OR THREE of them. For those, WHICH TRACK A PAPER WAS IN IS NOT RECOVERABLE
# FROM conferenceTitle_s. No oracle can separate them, so no item may pretend to.
#
# Policy: single-venue forms are assigned to that venue; joint forms go to an
# `ambiguous_joint` bucket that is EXCLUDED from every single-venue count and
# reported as a coverage limitation. An item about TALN is therefore scoped to
# the years HAL names TALN unambiguously, and the excluded document count is
# published alongside it.

FRENCH_VENUES = {
    "TALN": {
        "label": "TALN",
        "full_name": "Traitement Automatique des Langues Naturelles",
        "probes": ["*TALN*", "*Traitement\\ Automatique\\ des\\ Langues*",
                   "*Traitement\\ automatique\\ des\\ langues*"],
        "own": ["taln", "traitement automatique des langues",
                "traitement automatique du langage naturel"],
    },
    "RECITAL": {
        "label": "RECITAL",
        "full_name": ("Rencontre des Étudiants Chercheurs en Informatique pour "
                      "le Traitement Automatique des Langues"),
        "probes": ["*RECITAL*", "*Récital*", "*RÉCITAL*"],
        "own": ["recital", "récital", "rencontre des etudiants chercheurs",
                "rencontre des étudiants chercheurs"],
    },
    "JEP": {
        "label": "JEP",
        "full_name": "Journées d'Études sur la Parole",
        "probes": ["*JEP*", "*Journées\\ d'Études\\ sur\\ la\\ Parole*",
                   "*Journees\\ d'Etudes\\ sur\\ la\\ Parole*"],
        "own": ["jep", "journees d etudes sur la parole",
                "journees d etude sur la parole", "journees d etudes sur la parole"],
    },
}

# Satellite events attached to these conferences (ateliers, DEFT shared task).
FR_SATELLITE = re.compile(
    r"\b(atelier|ateliers|workshop|deft|defi\s+fouille|défi\s+fouille|"
    r"demonstration|démonstration|tutoriel)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Distinguishing "this title IS the venue" from "this title MENTIONS the venue"
# ---------------------------------------------------------------------------
#
# FR_SATELLITE only catches satellites that ANNOUNCE themselves ("atelier",
# "workshop"). Most do not, and matching the conference's full name as a bare
# substring then pulls in every unrelated event whose own name contains it:
#
#   "ETeRNAL (Ethique et Traitement Automatique des Langues)"  -> a TALN 2015
#       workshop, counted as TALN. This is the one a human spotted in the gold
#       set (docid 1159052, "Annotateurs volontaires ... lettres de suicidés").
#   "Journées Jointes des Groupements de Recherche Linguistique Informatique,
#       Formelle et de Terrain" (LIFT) -> 29 deposits, a GDR workshop series.
#   "TALAf ... Langues Africaines", "TALARE ... Langues Régionales" -> 8
#       deposits across two different conferences.
#   "3rd European Symposium on Photocatalysis, JEP 2013" -> 8 deposits. An
#       unrelated conference that abbreviates to JEP as well.
#   "Groupe Polyphenols : Journées internationales d'études" -> 2, and "JEPV"
#       / "JEPs" (Parole ET LA VOIX) -> 3.
#
# The discriminator is not a keyword, it is COVERAGE: in a real title, the venue
# name plus edition/year/place/format words accounts for the WHOLE string. If
# anything substantive is left over, the title is naming something else. So the
# venue phrase, its acronym, ordinals, roman numerals, years and structural
# vocabulary are stripped, and whatever remains is the `residual`.
#
#   "22ème Conférence sur le Traitement Automatique des Langues Naturelles"
#       -> residual ""                      -> the title IS TALN
#   "ETeRNAL (Ethique et Traitement Automatique des Langues)"
#       -> residual "eternal ethique"       -> the title names ETeRNAL
#
# Empty residual is the only thing the oracle trusts. Everything else is
# reported WITH its residual so a human can approve or reject it in one pass --
# which is what the `approved` field is for.
FR_PHRASE = {
    "TALN": (r"traitement\s+automatique\s+(?:de\s+la\s+langue|des?\s+langues?|"
             r"du\s+langage)(?:\s+naturell?es?|\s+naturel)?"),
    "RECITAL": (r"re?ncontres?\s+(?:des?\s+)?(?:jeunes\s+)?(?:etudiants\s+)?"
                r"chercheurs?(?:\s+en\s+informatique)?"
                r"(?:\s+pour\s+le\s+(?:traitement\s+automatique\s+des\s+langues"
                r"|tal))?"),
    "JEP": r"journees?\s+d\s*etudes?\s+(?:sur|de)\s+la\s+parole",
}

FR_ORDINAL = (r"\b(?:\d{1,3}\s*(?:e|es|eme|emes|ieme|iemes|er|ere|th|st|nd|rd)?"
              r"|premiere?|deuxieme|troisieme|quatrieme|cinquieme|sixieme"
              r"|septieme|huitieme|neuvieme|dixieme|onzieme|douzieme|treizieme"
              r"|quatorzieme|quinzieme|seizieme|vingt|trente|vingtieme"
              r"|trentieme)\b")
FR_ROMAN = r"\b[xivlcm]{1,8}(?:e|es|eme|emes|ieme|iemes)?\b"
FR_STRUCTURAL = r"""(?x)\b(?:
    actes?|acte|proceeding|proceedings|conference|conferences|congres|colloque|
    journee|journees|annuelle|annuel|francophone|francophones|internationale|
    internationales|international|edition|editions|session|sessions|poster|
    posters|affichees|communications|demonstrations|demonstration|volume|tome|
    articles|article|courts|court|longs|long|short|paper|papers|papiers|orales|
    principale|originaux|scientifiques|travaux|recherche|
    janvier|fevrier|mars|avril|mai|juin|juillet|aout|septembre|octobre|
    novembre|decembre|
    de|du|des|dela|la|le|les|l|sur|en|pour|et|a|au|aux|the|of|on|in|d|dans|
    cadre|avec|par|eme|emes|ieme|iemes
    )\b"""

# Cues that the leftover names one of the OTHER venues in this file (or a
# co-located partner conference). Those belong in ambiguous_joint, where the
# track genuinely is not recoverable -- not in the reject bucket.
FR_OTHER_VENUE = re.compile(
    r"\b(coria|recital|jep|taln|rjc|pfia|afia|atala|evalllm|deft)\b")


def fr_residual(form: str, key: str) -> str:
    """What is left of a surface form once everything that legitimately belongs
    in this venue's title has been removed. Empty means the title is the venue."""
    nf = norm(form)
    nf = re.sub(FR_PHRASE[key], " ", nf)
    nf = re.sub(r"(?<![a-z])" + key.lower() + r"(?![a-z])", " ", nf)
    nf = re.sub(r"\b(1|2)\d{3}\b", " ", nf)          # years
    nf = re.sub(FR_ORDINAL, " ", nf)
    nf = re.sub(FR_ROMAN, " ", nf)
    nf = re.sub(FR_STRUCTURAL, " ", nf)
    nf = re.sub(FR_ORDINAL, " ", nf)                 # ordinals freed by the above
    return " ".join(nf.split())


def which_venues(form: str) -> list[str]:
    """Which of TALN / RECITAL / JEP does this surface form name?

    JEP is matched as a standalone token only -- a bare substring search for
    "jep" hits unrelated words, and the acronym is short enough to collide.
    """
    nf = norm(form)
    hits = []
    for key, spec in FRENCH_VENUES.items():
        # The venue's own full-name PATTERN, not just the literal strings in
        # `own`. "Rencontre Étudiants Chercheurs en Informatique pour le
        # Traitement Automatique des Langues" is RECITAL, but `own` only listed
        # "rencontre des etudiants chercheurs" -- with the "des" -- so the form
        # matched TALN's substring alone and was counted as a TALN paper
        # instead of being held as an ambiguous joint form.
        if re.search(FR_PHRASE[key], nf):
            hits.append(key)
            continue
        for own in spec["own"]:
            if key == "JEP":
                if re.search(r"(?<![a-z])jep(?![a-z])", nf) or \
                        own in nf and own != "jep":
                    hits.append(key)
                    break
            elif own in nf:
                hits.append(key)
                break
    return hits


def build_french() -> dict:
    forms: dict[str, int] = {}
    for key, spec in FRENCH_VENUES.items():
        for probe in spec["probes"]:
            try:
                got = facet({"q": "*:*",
                             "fq": [ANCHOR_FQ, "docType_s:COMM",
                                    f"conferenceTitle_s:{probe}"]},
                            "conferenceTitle_s", limit=2000)
            except Exception as e:  # noqa: BLE001
                print(f"    probe {probe} failed: {type(e).__name__}")
                continue
            for form, n in got:
                forms[form] = n
        print(f"  {key}: cumulative distinct forms {len(forms)}")

    venues: dict[str, dict] = {k: {"label": v["label"],
                                   "full_name": v["full_name"],
                                   "core_rank": None,
                                   "surface_forms": [],
                                   "n_docs": 0}
                               for k, v in FRENCH_VENUES.items()}
    joint: list[dict] = []
    satellite: list[dict] = []
    distinct: list[dict] = []

    for form, n in sorted(forms.items()):
        hits = which_venues(form)
        rec = {"surface_form": form, "n_docs": n, "names_venues": hits,
               "approved": None}
        if not hits:
            continue
        if FR_SATELLITE.search(form):
            satellite.append(rec)
            continue
        if len(hits) > 1:
            joint.append(rec)
            continue
        key = hits[0]
        res = fr_residual(form, key)
        rec["residual"] = res
        rec["evidence"] = "strong" if not res else "weak"
        if res:
            # Leftover naming another venue in this file -> the track is not
            # recoverable, which is the existing ambiguous_joint case. Leftover
            # naming anything else -> a different event borrowing the name.
            if FR_OTHER_VENUE.search(res):
                rec["why"] = "residual names another venue in this file"
                joint.append(rec)
            else:
                rec["why"] = ("residual is substantive, so the title names an "
                              "event that is not this venue")
                distinct.append(rec)
            continue
        v = venues[key]
        v["surface_forms"].append(rec)
        v["n_docs"] += n

    return {
        "_meta": {
            "version": "v1",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "anchor_fq": ANCHOR_FQ,
            "status": "UNREVIEWED -- approved=null on every form",
            "why_this_file": (
                "TALN, RECITAL and JEP are three different conferences, not "
                "aliases of one. RECITAL is the student conference and JEP is "
                "the speech conference; both are routinely co-located with "
                "TALN. None of them is ranked by CORE, so they cannot live in "
                "core_rank_v1.json, and they must not live in TALN's alias "
                "list either."
            ),
            "ambiguity_is_irreducible": (
                "When HAL records a joint event ('JEP-TALN-RECITAL 2016', "
                "'TALN + RECITAL 2022'), the paper's actual track is NOT "
                "recoverable from conferenceTitle_s. Those forms are held in "
                "ambiguous_joint and excluded from every single-venue count. "
                "This is a limitation of the source data, not of the oracle, "
                "and it must be reported rather than resolved by guessing."
            ),
            "n_docs_single_venue": sum(v["n_docs"] for v in venues.values()),
            "n_docs_ambiguous_joint": sum(r["n_docs"] for r in joint),
            "n_docs_satellite_excluded": sum(r["n_docs"] for r in satellite),
            "n_forms_ambiguous_joint": len(joint),
            "n_docs_distinct_event_excluded": sum(r["n_docs"] for r in distinct),
            "n_forms_distinct_event_excluded": len(distinct),
            "residual_test": (
                "A surface form is kept only when the venue name, its acronym, "
                "the edition ordinal, the year, and structural vocabulary "
                "account for the WHOLE title -- i.e. fr_residual() is empty. A "
                "substantive leftover means the title names a different event "
                "that merely contains this venue's name, which a keyword "
                "satellite filter cannot catch because most satellites do not "
                "say 'atelier'. Found this way: ETeRNAL (a TALN 2015 ethics "
                "workshop, the false positive a human spotted in gold), LIFT "
                "'Journées Jointes' (29 deposits), TALAf/TALARE (8, African "
                "and regional-language conferences), '3rd European Symposium "
                "on Photocatalysis' (8 -- an unrelated conference that also "
                "abbreviates to JEP), Groupe Polyphenols (2), JEPV/JEPs (3), "
                "plus ATALA society journées, Acfas, FRACTAL, CAPTAL, TALIA "
                "and SemDis. Precision-favouring: the excluded set also holds "
                "genuine forms whose titles carry a city or a track word the "
                "stripper does not know, so every rejection is listed with its "
                "residual for one-pass human approval."),
        },
        "venues": venues,
        "ambiguous_joint": sorted(joint, key=lambda r: -r["n_docs"]),
        "satellite_excluded": sorted(satellite, key=lambda r: -r["n_docs"]),
        "distinct_event_excluded": sorted(distinct, key=lambda r: -r["n_docs"]),
    }



# ---------------------------------------------------------------------------
# venue_candidates_national_v1.json  --  venue-first harvest over ALL of HAL
# ---------------------------------------------------------------------------
#
# A lab-first harvest -- faceting conferenceTitle_s inside a handful of labs'
# output -- is correctly scoped for questions about those labs, but it CANNOT
# support a national question. Measured: for NeurIPS a form list harvested
# from one regional group of labs matches 5 of 98 deposits in 2025 and 3 of 93
# in 2024 -- 3-5% recall -- because other institutions write the venue name
# differently.
#
# The fix is to harvest venue-first, over the whole index. The enabling discovery
# is that `conferenceTitle_t` EXISTS: a tokenised, case-insensitive companion to
# `conferenceTitle_s`. It does not appear in an `fl=*` response (indexed, not
# stored) but it is queryable, and it removes the two things that crippled
# wildcard harvesting:
#   conferenceTitle_s:*NeurIPS*                        -> 98  (case-sensitive)
#   conferenceTitle_s:*neurips*                        ->  0
#   conferenceTitle_t:"Neural Information Processing Systems" -> 88 (any case)
# So: find candidates with the tokenised field, then FACET conferenceTitle_s to
# recover the exact strings the oracle needs. Tokenised for recall, exact for
# reproducibility.


def q_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


# ---------------------------------------------------------------------------
# Does a surface form name a DIFFERENT conference?
#
# The keyword/evidence classification above cannot tell, because a CORE venue's
# name is often a PREFIX of another conference's name. Measured without this
# check: ICML's accepted forms contained six other events -- MLN
# (Machine Learning for Networking, IFIP), ICMLCN (IEEE, ...for Communication
# and Networking), LOD (...Optimization and Data Science), ICMLT
# (...Technologies), MLCR (...Control and Robotics) and one-offs like
# "...for Astrophysics" -- and 5 of the 56 gold docids in
# `topkauthors-ile-de-france-icml-2015_2024-top5` were MLN or LOD papers.
# `title_extended_suspected` was supposed to catch this and fires on ZERO
# accepted forms.
#
# Two earlier attempts were measured and discarded:
#   - a residual test anchored on CORE's `core_title` rejected 8,261 of 21,392
#     deposits, because the CORE title is often not what HAL writes (AAAI's is
#     "National Conference of the American Association for Artificial
#     Intelligence"; HAL says "AAAI Conference on Artificial Intelligence");
#   - a rare-content-token test rejected "Advances in Neural Information
#     Processing Systems (NeurIPS)" (14 deposits) and every
#     "IEEE Int. Conf. on Robotics and Automation, ICRA'NN" (~66).
#
# What works, at 225 of 20,681 deposits rejected: a form names a different event
# when it carries a FOREIGN ACRONYM and NOT the venue's own acronym. The
# co-occurrence half is what distinguishes a rename or joint edition from an
# impostor without any per-venue curation: "Interspeech 2006 - ICSLP, Ninth
# International Conference on Spoken Language Processing" carries both.
ORG_TOKENS = {
    "IEEE", "ACM", "IFIP", "RSJ", "SIAM", "IAPR", "IFAC", "ISCA", "USENIX",
    "EURASIP", "PMLR", "MLR", "LNCS", "LNAI", "ISBN", "DOI", "IOS", "CNRS",
    "USA", "UK", "EU", "US", "UAE", "AI", "ML", "NLP", "CS", "IT", "IOT",
    "AR", "HD", "CD", "ROM", "PDF", "HAL", "OA", "WS",
    # roman numerals, which are edition numbers rather than venue names
    *(f"{'X' * (i // 10)}{['', 'I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX'][i % 10]}"
      for i in range(1, 50)),
}
COUNTRY3 = {"ESP", "FRA", "DEU", "ITA", "GBR", "CAN", "CHN", "JPN", "AUS",
            "NLD", "PRT", "SWE", "CHE", "AUT", "BEL", "POL", "GRC", "IRL",
            "ISR", "IND", "KOR", "BRA", "MEX", "RUS", "TUR", "CZE"}
# "IEEEVR" is IEEE + VR, not a conference called IEEEVR. Only a LEADING prefix
# is stripped, so ICMLCN stays foreign to ICML.
ORG_PREFIX_RE = re.compile(r"^(IEEE|ACM|IFIP|IAPR|ISCA|IFAC|SIAM|USENIX|EURASIP)")
ACRO_TOKEN_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*[A-Z0-9]\b")
ACRO_TRAIL_YEAR_RE = re.compile(r"(?:['`’]?\d{2,4})$")


def acronym_tokens(form: str) -> list[str]:
    """Acronym-shaped tokens. Empty for an ALL-CAPS form, where every word looks
    like an acronym ("THIRTY-FIRST AAAI CONFERENCE ON ARTIFICIAL INTELLIGENCE").
    """
    letters = [c for c in form if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.7:
        return []
    out = []
    for t in ACRO_TOKEN_RE.findall(form):
        if not any(c.isupper() for c in t):
            continue
        t = ACRO_TRAIL_YEAR_RE.sub("", t)      # AAAI2020 -> AAAI
        if len(t) >= 2:
            out.append(t)
    return out


def venue_own_names(key: str, label: str = "") -> tuple[set[str], set[str]]:
    """(spellings to search for, squashed keys for substring tests).

    A venue key does not always tokenise the way HAL writes it, and each of
    these was a measured false positive: "ECML PKDD" (forms carry ECML and PKDD
    separately, 106 deposits), "EuroS&P" (the & truncates the token, 29),
    "ACMMM" (HAL writes MM, 17), "IEEE VIS" (HAL writes VIS, 14). Accepting an
    acronym that is a SUBSTRING of the squashed key covers all four with no
    alias table, and still rejects the impostors: MLN is not inside ICML, and
    ICSEA is longer than ICSE.
    """
    spellings, squashed = set(), set()
    for s in (key, label):
        if not s:
            continue
        spellings.add(s.upper())
        sq = re.sub(r"[^A-Z0-9]", "", s.upper())
        if sq:
            squashed.add(sq)
        for part in re.split(r"[^A-Za-z0-9]+", s):
            if len(part) >= 2:
                spellings.add(part.upper())
    return spellings, squashed


def audit_surface_form(key: str, label: str, form: str) -> tuple[str, list[str]]:
    """-> (verdict, foreign acronyms). verdict in {ok, names_other_venue, flag}."""
    spellings, squashed = venue_own_names(key, label)
    toks = acronym_tokens(form)
    if not toks:
        return "ok", []

    def is_own(t: str) -> bool:
        u = t.upper()
        if u in spellings or any(u in sq for sq in squashed):
            return True
        bare = ORG_PREFIX_RE.sub("", u)
        return bool(bare) and bare != u and (
            bare in spellings or any(bare in sq for sq in squashed))

    def is_org(t: str) -> bool:
        u = t.upper()
        # ASSETS *is* the ACM SIGACCESS conference: a SIG* token is a sponsoring
        # special-interest group, never a rival venue.
        return u in ORG_TOKENS or u in COUNTRY3 or u.startswith("SIG")

    # Searched DIRECTLY rather than read off the token list: "Interspeech" ends
    # in a lowercase letter, so it is not acronym-shaped, and taking presence
    # from the tokens rejected 12 genuine Interspeech/ICSLP deposits.
    has_own = any(
        re.search(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", form,
                  re.IGNORECASE)
        for s in spellings if len(s) >= 3)
    foreign = sorted({t for t in toks if not is_own(t) and not is_org(t)})
    if foreign and not has_own:
        return "names_other_venue", foreign
    if foreign:
        return "flag", foreign
    return "ok", foreign


def build_venues_national(limit_venues: int | None = None) -> dict:
    core = [r for r in load_core() if r["rank"] in CORE_RANKS_KEPT]
    if limit_venues:
        core = core[:limit_venues]

    per_form: dict[str, list[dict]] = {}
    form_counts: dict[str, int] = {}
    probes_run = 0

    for i, r in enumerate(core, 1):
        acr, title = r["acronym"], r["title"]
        probes = []
        if acr and len(acr) >= 3:
            probes.append(f'conferenceTitle_t:"{q_escape(acr)}"')
        if title and len(title) > 12:
            probes.append(f'conferenceTitle_t:"{q_escape(title)}"')
        seen_here: dict[str, int] = {}
        for probe in probes:
            try:
                got = facet({"q": probe, "fq": [ANCHOR_FQ, "docType_s:COMM"]},
                            "conferenceTitle_s", limit=3000)
                probes_run += 1
            except Exception as e:  # noqa: BLE001
                print(f"    {acr}: probe failed {type(e).__name__}")
                continue
            for form, n in got:
                seen_here[form] = n

        for form, n in seen_here.items():
            form_counts[form] = n
            reasons = []
            if acr and acronym_standalone(form, acr):
                reasons.append("acronym_token")
            nform, ntitle = norm(form), norm(title)
            if ntitle and len(ntitle) > 12 and ntitle in nform:
                reasons.append("title_substring")
            if not reasons:
                continue

            ov = title_overlap(title, form)
            # A CORE title that continues into " and ..." inside the HAL string
            # is usually a DIFFERENT, longer-named conference: CORE's
            # "International Conference on Machine Learning" is a substring of
            # "International Conference on Machine Learning and Data Mining".
            # ... but a JOINT conference is not an extension. "The Joint
            # Conference of the 59th Annual Meeting of the Association for
            # Computational Linguistics and the 11th IJCNLP (ACL-IJCNLP 2021)"
            # also continues into " and ", and it IS main ACL. An extension does
            # not carry the target's acronym, whereas a joint event states it
            # outright, so the extension guard yields to an explicit acronym
            # token. Found by independent re-derivation of the gold; without the
            # exemption real ACL 2021 papers were downgraded to `weak` and left
            # out of gold.
            extended = bool(
                re.search(re.escape(ntitle) + r"\s+(and|&|amp)\b", nform)
            ) if ("title_substring" in reasons
                  and "acronym_token" not in reasons) else False
            # A form that is JUST the acronym plus edition/year decoration
            # ("ICML 2015", "ICML'04", "Proceedings of ICML") carries no title
            # words at all, so title_overlap is 0 -- but it is unambiguous, and
            # it is also one of the most common shapes in HAL. Treat it as
            # strong so it does not swamp the manual review queue.
            bare = False
            if "acronym_token" in reasons:
                residue = re.sub(r"\b" + re.escape(norm(acr)) + r"\b", " ", nform)
                residue = re.sub(r"\b\d+\b|\b(st|nd|rd|th|e|eme|er)\b", " ",
                                 residue)
                residue = " ".join(t for t in residue.split()
                                   if t not in TITLE_STOP)
                bare = residue == ""
            # A chapter conference is not its parent venue (see CHAPTER_RE).
            chapter = bool("acronym_token" not in reasons
                           and CHAPTER_RE.search(form))
            # A CORROBORATED acronym is strong evidence: the acronym is the
            # venue's own identifier, and demanding some title words too is
            # what keeps homonyms out. "NeurIPS 2025 - 39th Annual Conference
            # on Neural Information Processing Systems" (acronym + ov 0.57)
            # is plainly NeurIPS; "Living Planet Symposium, ESA SP 722"
            # (acronym + ov 0.00) is the European Space Agency, and stays weak.
            corroborated_acronym = ("acronym_token" in reasons
                                    and ov >= 0.34)
            if extended or chapter:
                evidence = "weak"
            elif ("title_substring" in reasons or ov >= 0.6 or bare
                  or corroborated_acronym):
                evidence = "strong"
            elif ov >= 0.34:
                evidence = "medium"
            else:
                evidence = "weak"

            per_form.setdefault(form, []).append({
                "venue_key": acr or title, "surface_form": form, "n_docs": n,
                "match": "+".join(reasons), "title_overlap": round(ov, 2),
                "n_title_tokens_matched": n_matched_tokens(title, form),
                "core_title_len": len(norm(title)),
                "has_acronym_token": "acronym_token" in reasons,
                "evidence": evidence, "bare_acronym_form": bare,
                "title_extended_suspected": extended,
                "chapter_of_parent_suspected": chapter,
                "satellite_suspected": bool(SATELLITE_RE.search(form)),
                "name_audit": audit_surface_form(acr or title, acr, form)[0],
                "other_venue_acronyms": audit_surface_form(acr or title, acr,
                                                          form)[1],
                "approved": None,
            })
        if i % 25 == 0:
            print(f"    {i}/{len(core)} venues probed, "
                  f"{len(per_form)} matched forms so far")

    # ---- resolve contested surface forms: one form belongs to ONE venue ----
    #
    # Without this, ACL swallows EACL, NAACL and every "Findings of the
    # Association for Computational Linguistics: X" string, because CORE's ACL
    # title is a literal substring of all of them. The most specific claim wins
    # (see specificity()); a genuine tie -- usually a joint conference such as
    # "EMNLP and IJCNLP" -- is not resolvable by rule and is demoted to weak so a
    # human decides.
    matched: dict[str, list[dict]] = {}
    contests: list[dict] = []
    for form, claims in per_form.items():
        if len(claims) > 1:
            claims = sorted(claims, key=specificity, reverse=True)
            winner, runners = dict(claims[0]), claims[1:]
            top = specificity(claims[0])
            tied = [c for c in runners if specificity(c) == top]
            winner["contested_with"] = [c["venue_key"] for c in runners]
            if tied:
                winner["evidence"] = "weak"
                winner["tie_unresolved_with"] = [c["venue_key"] for c in tied]
            contests.append({"surface_form": form, "n_docs": winner["n_docs"],
                             "winner": winner["venue_key"],
                             "losers": [c["venue_key"] for c in runners],
                             "unresolved_tie": bool(tied)})
            claims = [winner]
        for c in claims:
            matched.setdefault(c["venue_key"], []).append(c)

    rank_ev = {"weak": 0, "medium": 1, "strong": 2}
    core_by_key = {(r["acronym"] or r["title"]): r for r in core}
    venues = {}
    for key, cands in sorted(matched.items()):
        cands.sort(key=lambda d: (rank_ev[d["evidence"]], -d["n_docs"],
                                  d["surface_form"]))
        r = core_by_key[key]
        venues[key] = {
            "label": key, "core_title": r["title"], "core_rank": r["rank"],
            "is_aiml": r["for"] in AIML_FOR,
            "n_candidate_forms": len(cands),
            "n_docs_nonsatellite": sum(c["n_docs"] for c in cands
                                       if not c["satellite_suspected"]),
            "n_docs_satellite_suspected": sum(c["n_docs"] for c in cands
                                              if c["satellite_suspected"]),
            "n_forms_by_evidence": {ev: sum(1 for c in cands
                                            if c["evidence"] == ev)
                                    for ev in ("strong", "medium", "weak")},
            "candidates": cands,
        }

    return {
        "_meta": {
            "version": "national-v1",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "anchor_fq": ANCHOR_FQ,
            "scope": "ALL of HAL (docType_s:COMM under the anchor), not a lab subset",
            "status": "UNREVIEWED -- approved=null on every candidate",
            "how_built": (
                "Per CORE2023 A/A* venue, two probes on the TOKENISED, "
                "case-insensitive field conferenceTitle_t (the acronym and the "
                "full CORE title), each faceted on conferenceTitle_s to recover "
                "the exact surface strings. Then a deterministic evidence "
                "classification and winner-take-all contest resolution (one "
                "surface form belongs to exactly one venue)."
            ),
            "why_not_wildcards": (
                "conferenceTitle_s wildcards are case-sensitive (*NeurIPS* 737, "
                "*neurips* 0, *Neurips* 27) and multi-word wildcards need "
                "backslash-escaped spaces (*Traitement Automatique* matches 1, "
                "*Traitement\\ Automatique* matches 1414). conferenceTitle_t "
                "avoids both."
            ),
            "n_venues_probed": len(core),
            "n_probes": probes_run,
            "n_venues_with_forms": len(venues),
            "n_distinct_matched_forms": len(per_form),
            "n_contested_forms_resolved": len(contests),
        },
        "contested_forms": sorted(contests, key=lambda c: -c["n_docs"]),
        "venues": venues,
    }


if __name__ == "__main__":
    main()
