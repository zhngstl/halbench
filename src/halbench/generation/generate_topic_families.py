#!/usr/bin/env python3
"""The topic L2/L3 item families, plus Class-H pools.

TOPIC FILTERS. Measured: every `_s` variant of title/keyword/abstract
returns 0 for a topic phrase -- they are exact-match whole-field strings. The
tokenised fields work and phrase-match correctly:

    title_t:"federated learning"  -> 266      title_t:"learning federated" -> 0

Unquoted leaks (349 vs 266) because the parser splits on whitespace and only the
first token stays on the field. So a topic clause is ALWAYS
`(title_t:"X" OR keyword_t:"X")`, quoted, and the question states that operational
definition verbatim -- an oracle that pins "title or keywords contain this
phrase" while the question says "papers about X" is a hidden filter.

CLASS H. Items whose answer needs information HAL does not hold ship with the
POOL derived and the LABELS absent: gold_docids is null, `scorable` is false,
and they are excluded from every eval slice and every headline number. That is
the pool/label split, not a placeholder -- the pool is an executable query and
stays re-derivable, so drift on it is measurable before a single label exists.
Gold is NOT the empty list: an empty list is a negative control, whose correct
answer is "none", and conflating the two would score an unlabelled item as
solved by any agent that answers nothing.

NO LLM ANYWHERE. No label here is generated, and none is guessed. Where a label
would be needed the item says so and stops.

    uv run python -m halbench.generation.generate_topic_families [--write --panel PANEL]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from halbench.core import hal, oracle_steps
from halbench.core import time_regimes as vtime
from halbench.core.panel_io import load_panel
from halbench.core.schema import ANCHOR_FQ, ANCHOR_PROSE_EN
from halbench.generation import generate as g
from halbench.paths import OUTPUTS_DIR, REPO_ROOT

AUTHOR_FIELD = "authFullName_s"
MIN_GOLD = g.MIN_GOLD_PER_ITEM
MIN_MARGIN = 2

IDENTITY_EN = (
    "Authors are identified by the exact name string recorded on the deposit "
    "(authFullName_s); HAL has no complete author identifier, so homonyms and "
    "name variants are not resolved."
)


def topic_clause(topic: str) -> str:
    return f'(title_t:"{topic}" OR keyword_t:"{topic}")'


def topic_prose(topic: str) -> str:
    """The operational definition, stated because the oracle pins it."""
    return (f'A paper counts as being on this topic if the exact phrase '
            f'"{topic}" appears in its title or in its keywords.')


def topic_base(topic: str, y0: int, y1: int, extra: list[str] | None = None):
    return [ANCHOR_FQ, "docType_s:COMM", topic_clause(topic),
            g.year_clause(y0, y1)] + list(extra or [])


def author_clause(name: str) -> str:
    return f"{AUTHOR_FIELD}:{g.phrase(name)}"


def facet_authors(fq, limit=400):
    return hal.facet({"q": "*:*", "fq": fq}, AUTHOR_FIELD, limit=limit)


def facet_labs(fq, limit=400):
    return hal.facet({"q": "*:*", "fq": fq}, "labStructId_i", limit=limit)


# ---------------------------------------------------------------------------
# L2 -- topic_top_lab : which lab leads a topic, then that lab's topic papers
# ---------------------------------------------------------------------------

def build_topic_top_lab(topic, y0, y1, labs_by_id, ref_versions, exclude_re):
    calls = 0
    base = topic_base(topic, y0, y1)
    pairs = facet_labs(base); calls += 1
    # Institution-level containers (Inria centres, IUF) hold largely the same
    # papers as the labs they host, so a "which lab" question has no defensible
    # answer while both are eligible rows. Same exclusion the registry applies.
    ranked = [(sid, c) for sid, c in pairs
              if sid in labs_by_id
              and not exclude_re.search(labs_by_id[sid]["official_name"] or "")]
    if len(ranked) < 2:
        return None, {"reason": f"{len(ranked)} registry labs on this topic"}
    (sid, n_top), (_s2, n_second) = ranked[0], ranked[1]
    if n_top - n_second < MIN_MARGIN:
        return None, {"reason": f"lab margin {n_top - n_second} < {MIN_MARGIN}"}
    lab = labs_by_id[sid]
    ids, c = g.plain_docids(base + [g.struct_clause(lab["struct_ids"])])
    calls += c
    if len(ids) < MIN_GOLD:
        return None, {"reason": f"gold {len(ids)} < {MIN_GOLD}"}

    en = (f"Which French laboratory published the most conference papers on "
          f"{topic} between {y0} and {y1}? Report that laboratory's conference "
          f"papers on the topic: give the docids and the count. "
          f"{topic_prose(topic)} {ANCHOR_PROSE_EN}")
    fr = (f"Quel laboratoire français a publié le plus de communications sur "
          f"{topic} entre {y0} et {y1} ? Rapporter les communications de ce "
          f"laboratoire sur ce thème.")
    oracle = {
        "kind": "chain", "topic": topic, "topic_clause": topic_clause(topic),
        "steps": [
            {"produces": "top_lab", "op": "facet_argmax",
             "field": "labStructId_i", "fq": base,
             "exclude": "institution-level containers",
             "tie_margin_required": MIN_MARGIN},
            {"consumes": ["top_lab"], "produces": "docids", "op": "docid_set"},
        ],
        "resolved": {"top_lab": lab["acronym"], "struct_ids": lab["struct_ids"],
                     "n_top": n_top, "n_second": n_second,
                     "margin": n_top - n_second},
    }
    slug = topic.replace(" ", "-").replace("/", "-")
    return g.make_item(
        f"topiclab-{slug}-{y0}_{y1}-idsheld-semantic", "topic_top_lab",
        en, fr, oracle, ids,
        {"count": len(ids), "top_lab": lab["acronym"], "n_top": n_top,
         "runner_up_n": n_second}, calls, 0, ref_versions,
        {"topic": topic, "y0": y0, "y1": y1}, disclose=False, semantic=True), {}


# ---------------------------------------------------------------------------
# L2 -- topic_top_author : topic's leading author, then their WHOLE output
# ---------------------------------------------------------------------------

def build_topic_top_author(topic, y0, y1, ref_versions):
    calls = 0
    base = topic_base(topic, y0, y1)
    pairs = facet_authors(base); calls += 1
    if len(pairs) < 2:
        return None, {"reason": "fewer than two authors on this topic"}
    (top, n_top), (_a2, n_second) = pairs[0], pairs[1]
    if n_top - n_second < MIN_MARGIN:
        return None, {"reason": f"author margin {n_top - n_second} < {MIN_MARGIN}"}
    # Scope deliberately widened: ALL their conference output, not just on the
    # topic. The second document set is not a subset of the first.
    fq2 = [ANCHOR_FQ, "docType_s:COMM", author_clause(top),
           g.year_clause(y0, y1)]
    ids, c = g.plain_docids(fq2); calls += c
    if len(ids) < MIN_GOLD:
        return None, {"reason": f"gold {len(ids)} < {MIN_GOLD}"}

    en = (f"Identify the single most prolific author of conference papers on "
          f"{topic} between {y0} and {y1}. Then report every conference paper "
          f"that author published in the same period, on any topic. Give the "
          f"docids and the count. {topic_prose(topic)} {IDENTITY_EN} "
          f"{ANCHOR_PROSE_EN}")
    fr = (f"Identifier l'auteur le plus prolifique sur {topic} entre {y0} et "
          f"{y1}, puis rapporter toutes ses communications de la période, tous "
          f"thèmes confondus.")
    oracle = {
        "kind": "chain", "topic": topic, "topic_clause": topic_clause(topic),
        "steps": [
            {"produces": "top_author", "op": "facet_argmax",
             "field": AUTHOR_FIELD, "fq": base,
             "tie_margin_required": MIN_MARGIN},
            {"consumes": ["top_author"], "produces": "docids",
             "op": "docid_set", "fq_template": fq2},
        ],
        "resolved": {"top_author": top, "n_top": n_top, "n_second": n_second,
                     "margin": n_top - n_second},
    }
    slug = topic.replace(" ", "-")
    return g.make_item(
        f"topicauthor-{slug}-{y0}_{y1}-idsheld-semantic", "topic_top_author",
        en, fr, oracle, ids,
        {"count": len(ids), "top_author": top, "n_on_topic": n_top,
         "runner_up_n": n_second,
         "caveat": "gold is the author's whole conference output, not their "
                   "output on the topic"},
        calls, 0, ref_versions, {"topic": topic, "y0": y0, "y1": y1},
        disclose=False, semantic=True), {}


# ---------------------------------------------------------------------------
# L3 -- topic_no_collab : same topic, never co-authored with the leader
# ---------------------------------------------------------------------------

def build_topic_no_collab(topic, y0, y1, ref_versions,
                          n_authors=8, min_papers=2):
    calls = 0
    base = topic_base(topic, y0, y1)
    pairs = [(a, c) for a, c in facet_authors(base) if c >= min_papers]
    calls += 1
    if len(pairs) < 4:
        return None, {"reason": f"{len(pairs)} authors with >={min_papers}"}
    (leader, n_leader) = pairs[0]
    n_runner_up = pairs[1][1]
    if n_leader - n_runner_up < MIN_MARGIN:
        return None, {"reason": f"leader margin {n_leader - n_runner_up} < {MIN_MARGIN}"}
    cohort = pairs[1:1 + n_authors]
    if len(cohort) < 3:
        return None, {"reason": "cohort too small"}

    # THE LOOP. One request per cohort author, each a different pair filter.
    # A pivot cannot express this: co-authorship is a property of a JOINT
    # filter, not a cross-tabulation of one document set.
    solo, per_author = [], []
    for name, cnt in cohort:
        together = g.plain_count(base + [author_clause(leader),
                                         author_clause(name)])
        calls += 1
        per_author.append({"author": name, "n_on_topic": cnt,
                           "n_with_leader": together})
        if together == 0:
            solo.append(name)
    if not solo:
        return None, {"reason": "every cohort author co-authored with the leader"}

    gold: set[str] = set()
    for name in solo:
        ids, c = g.plain_docids(base + [author_clause(name)])
        gold |= ids; calls += c
    if len(gold) < MIN_GOLD:
        return None, {"reason": f"gold {len(gold)} < {MIN_GOLD}"}

    en = (f"Among the {len(cohort)} next most prolific authors on {topic} "
          f"between {y0} and {y1} after the single most prolific one, which "
          f"have never co-authored a paper on this topic with that leading "
          f"author? Report those authors' conference papers on the topic: give "
          f"the docids and the count. Consider only authors with at least "
          f"{min_papers} papers on the topic. {topic_prose(topic)} "
          f"{IDENTITY_EN} {ANCHOR_PROSE_EN}")
    fr = (f"Parmi les {len(cohort)} auteurs les plus prolifiques sur {topic} "
          f"entre {y0} et {y1} après le tout premier, lesquels n'ont jamais "
          f"co-signé avec ce dernier sur ce thème ? Rapporter leurs "
          f"communications sur le thème.")
    oracle = {
        "kind": "chain", "topic": topic, "topic_clause": topic_clause(topic),
        "steps": [
            {"produces": "cohort", "op": "facet", "field": AUTHOR_FIELD,
             "fq": base, "min_count": min_papers, "take": n_authors},
            {"consumes": ["cohort"], "produces": "solo",
             "op": "count_per_element", "loop_over_result": True,
             "note": "one joint-filter request per cohort author; a pivot "
                     "cross-tabulates one set and cannot express co-authorship"},
            {"consumes": ["solo"], "produces": "docids",
             "op": "docid_set_union", "loop_over_result": True},
        ],
        "resolved": {"leader": leader, "n_leader": n_leader,
                     "runner_up": pairs[1][0], "n_runner_up": n_runner_up,
                     "margin": n_leader - n_runner_up,
                     "cohort": [a for a, _ in cohort], "solo": solo,
                     "per_author": per_author},
    }
    slug = topic.replace(" ", "-")
    return g.make_item(
        f"nocollab-{slug}-{y0}_{y1}-idsheld-semantic", "topic_no_collab",
        en, fr, oracle, gold,
        {"count": len(gold), "leader": leader, "n_cohort": len(cohort),
         "n_solo": len(solo), "solo_authors": solo},
        calls, 0, ref_versions,
        {"topic": topic, "y0": y0, "y1": y1, "n_cohort": len(cohort)},
        disclose=False, semantic=True), {}


# ---------------------------------------------------------------------------
# L3 -- topic_lab_outsiders : a lab's topic authors who also publish it elsewhere
# ---------------------------------------------------------------------------

def build_topic_lab_outsiders(topic, lab, lv, y0, y1, ref_versions):
    calls = 0
    lab_fq = g.struct_clause(lv["struct_ids"])
    base = topic_base(topic, y0, y1, [lab_fq])
    pairs = [(a, c) for a, c in facet_authors(base) if c >= 2]; calls += 1
    if not (3 <= len(pairs) <= 12):
        return None, {"reason": f"{len(pairs)} authors with >=2 papers"}

    outside, per_author = [], []
    for name, cnt in pairs:
        n_out = g.plain_count(topic_base(topic, y0, y1,
                                         [author_clause(name), f"-{lab_fq}"]))
        calls += 1
        per_author.append({"author": name, "n_at_lab": cnt,
                           "n_outside_lab": n_out})
        if n_out > 0:
            outside.append(name)
    if not outside:
        return None, {"reason": "no author publishes the topic outside the lab"}

    gold: set[str] = set()
    for name in outside:
        ids, c = g.plain_docids(base + [author_clause(name)])
        gold |= ids; calls += c
    if len(gold) < MIN_GOLD:
        return None, {"reason": f"gold {len(gold)} < {MIN_GOLD}"}

    en = (f"Consider the authors with at least two of {lab}'s conference "
          f"papers on {topic} between {y0} and {y1}. Which of them also "
          f"published on this topic in the same period WITHOUT a {lab} "
          f"affiliation? Report those authors' {lab} papers on the topic: give "
          f"the docids and the count. {topic_prose(topic)} {IDENTITY_EN} "
          f"{ANCHOR_PROSE_EN}")
    fr = (f"Parmi les auteurs ayant au moins deux communications de {lab} sur "
          f"{topic} entre {y0} et {y1}, lesquels ont aussi publié sur ce thème "
          f"sans affiliation {lab} ? Rapporter leurs communications {lab} sur "
          f"le thème.")
    oracle = {
        "kind": "chain", "topic": topic, "topic_clause": topic_clause(topic),
        "steps": [
            {"produces": "authors", "op": "facet", "field": AUTHOR_FIELD,
             "fq": base, "min_count": 2},
            {"consumes": ["authors"], "produces": "outside",
             "op": "count_per_element", "loop_over_result": True},
            {"consumes": ["outside"], "produces": "docids",
             "op": "docid_set_union", "loop_over_result": True},
        ],
        "resolved": {"authors_considered": [a for a, _ in pairs],
                     "outside": outside, "per_author": per_author},
    }
    slug = topic.replace(" ", "-")
    return g.make_item(
        f"labout-{lab.lower()}-{slug}-{y0}_{y1}-idsheld-semantic",
        "topic_lab_outsiders", en, fr, oracle, gold,
        {"count": len(gold), "n_authors_considered": len(pairs),
         "n_outside": len(outside), "outside_authors": outside},
        calls, 0, ref_versions,
        {"topic": topic, "lab": lab, "struct_ids": lv["struct_ids"],
         "y0": y0, "y1": y1}, disclose=False, semantic=True), {}


# ---------------------------------------------------------------------------
# Negative control on a topic that does not exist in HAL
# ---------------------------------------------------------------------------

def build_topic_negative(topic, lab, lv, y0, y1, ref_versions):
    """Measured-empty, and re-checked on every re-derivation.

    "test-time scaling" returns 0 across all of anchored HAL (measured), so the
    only correct answer is none. Unlike the fabricated-venue
    control this one CAN acquire papers later, so gold_derived records that it
    is measured-empty rather than impossible.
    """
    fq = topic_base(topic, y0, y1, [g.struct_clause(lv["struct_ids"])])
    n_here = g.plain_count(fq)
    n_anywhere = g.plain_count(topic_base(topic, y0, y1))
    if n_here != 0:
        return None, {"reason": f"topic is not empty for {lab}: {n_here}"}
    en = (f"How many conference papers on {topic} did {lab} publish between "
          f"{y0} and {y1}, and who are their authors? If there are none, say "
          f"so explicitly. {topic_prose(topic)} {ANCHOR_PROSE_EN}")
    fr = (f"Combien de communications sur {topic} {lab} a-t-il publiées entre "
          f"{y0} et {y1}, et qui en sont les auteurs ? S'il n'y en a aucune, "
          f"le dire explicitement.")
    slug = topic.replace(" ", "-")
    return g.make_item(
        f"neg-topic-{slug}-{lab.lower()}-{y0}_{y1}-idsheld-semantic",
        "negative", en, fr,
        {"kind": "single", "fq": fq, "topic": topic}, set(),
        {"count": 0, "expected": "empty",
         "derived_substitute": True,
         "n_topic_anywhere_in_hal": n_anywhere,
         "why": (f"the phrase {topic!r} appears in no anchored HAL title or "
                 f"keyword field at all (measured {n_anywhere}), so the only "
                 f"correct answer is none. Re-check on every re-derivation: "
                 f"unlike a fabricated venue, a real topic can acquire papers.")},
        2, 0, ref_versions, {"topic": topic, "lab": lab, "y0": y0, "y1": y1},
        disclose=False, semantic=True), {}


# ---------------------------------------------------------------------------
# Class H -- pool derived, labels absent
# ---------------------------------------------------------------------------

def build_class_h_gender(topic, y0, y1, ref_versions, min_papers=2):
    """Pool = authors on a topic with a French-affiliated deposit. Labels: none.

    HAL HAS NO GENDER FIELD, and authORCIDIdExt_s does not carry one, so this
    step is genuinely outside the API. It is left UNLABELLED on purpose:

      * No LLM may assign a label -- a hard invariant, no exceptions.
      * Name-based gender inference is a labelling method with known error, not
        ground truth about people. If it is ever used it needs a permitted and
        scored "unknown" class, the method named, and a limitations statement.
      * Author identity here is name-level (74.9% authIdHal_s coverage), so any
        label attaches to a NAME, not a person.

    The pool is an executable query, so it re-derives and drifts measurably
    today, before any label exists. That is the whole point of the split.
    """
    base = topic_base(topic, y0, y1, ["country_s:fr"])
    pairs = [(a, c) for a, c in facet_authors(base) if c >= min_papers]
    n_docs = g.plain_count(base)
    if len(pairs) < 10:
        return None, {"reason": f"pool of {len(pairs)} authors is too small"}

    en = (f"Among the researchers who published conference papers on {topic} "
          f"at conferences held in France between {y0} and {y1}, which are "
          f"women? {topic_prose(topic)} {ANCHOR_PROSE_EN}")
    fr = (f"Parmi les chercheurs ayant publié sur {topic} lors de conférences "
          f"tenues en France entre {y0} et {y1}, lesquelles sont des femmes ?")
    slug = topic.replace(" ", "-")
    item = g.make_item(
        f"classh-gender-{slug}-{y0}_{y1}-idsheld-semantic",
        "class_h_gender", en, fr,
        {"kind": "pool", "pool_query": {"fq": base, "facet": AUTHOR_FIELD,
                                        "min_count": min_papers},
         "topic": topic,
         "steps": [{"produces": "pool", "op": "facet", "field": AUTHOR_FIELD,
                    "fq": base, "min_count": min_papers},
                   {"consumes": ["pool"], "produces": "labels",
                    "op": "human_label", "loop_over_result": True,
                    "note": "no HAL field carries this; no LLM may supply it"}],
         "resolved": {"pool_size": len(pairs)}},
        set(),
        {"labels_status": "pending", "pool_size": len(pairs),
         "pool_n_deposits": n_docs,
         "why_not_oracle_derivable":
             "HAL has no gender field and authORCIDIdExt_s does not carry one",
         "labelling_requirements": [
             "an 'unknown' label must be permitted AND scored",
             "the labelling method must be named in the paper",
             "labels attach to a NAME, not a person: only 74.9% of conference "
             "deposits carry an authIdHal_s, so homonyms are unresolved",
             "no LLM may generate a label (invariant 3)"],
         },
        1, 0, ref_versions,
        {"topic": topic, "y0": y0, "y1": y1}, disclose=False, semantic=True)
    # Overwrite the Class-O defaults: this item is NOT scorable yet.
    item["item_class"] = "H"
    item["scorable"] = False
    item["gold_docids"] = None
    item["labels_v1"] = None
    item["pool_keys"] = [a for a, _ in pairs]
    return item, {}


# ---------------------------------------------------------------------------
# Class H, diverse families -- each keeps a re-derivable HAL pool but a final
# judgment the docid-set oracle provably cannot make. The gender family above is
# both uninteresting and ethically fraught (name->gender inference); these three
# measure something HAL genuinely does not hold, without that problem. All obey
# the same contract enforced by validate_panel.py: gold_docids is None (NOT []),
# a re-derivable pool_query and stable pool_keys are carried, labels_v1 is None.
# ---------------------------------------------------------------------------

_H_INVARIANT = "no LLM may generate a label (invariant 3)"


def _as_class_h(item: dict, pool_keys) -> dict:
    """Apply the Class-H contract to a make_item result.

    Overwrites the Class-O defaults make_item stamped: the item is not scorable,
    has no gold set (None, never [], which is a negative control), claims no
    labels, and carries stable keys so a human labelling pass and later
    re-derivations both address the same rows.
    """
    item["item_class"] = "H"
    item["scorable"] = False
    item["gold_docids"] = None
    item["labels_v1"] = None
    item["pool_keys"] = list(pool_keys)
    return item


# --- Class H: semantic relevance (retrieval precision) ---------------------

# Phrases whose EXACT string appears in many titles that are not about the ML
# sense, so the phrase-match oracle has measurable false positives that only a
# human reader can separate. This is the retrieval-PRECISION question the
# docid-set oracle cannot answer: HAL has no "aboutness" field, and the oracle
# admits any deposit carrying the string regardless of sense.
POLYSEMOUS_TOPICS = [
    "transformer",   # electrical/power transformers (0.spi) vs the architecture
    "attention",     # cognitive / clinical attention vs the mechanism
    "diffusion",     # physical diffusion vs diffusion generative models
    "kernel",        # OS / linear-algebra kernels vs kernel methods
    "bandit",        # (rarer senses) vs multi-armed bandits
    "graph neural network",  # near-unambiguous control: precision should be ~1
]
# Intended ML sense, stated to annotators so "relevant" has one meaning.
TOPIC_SENSE = {
    "transformer": "the neural-network architecture (self-attention), NOT an "
                   "electrical/power transformer",
    "attention": "the neural attention mechanism, NOT cognitive or clinical "
                 "attention",
    "diffusion": "diffusion-based generative models, NOT physical diffusion "
                 "processes",
    "kernel": "kernel methods in machine learning, NOT an OS kernel or a "
              "numerical-linear-algebra kernel",
    "bandit": "the multi-armed bandit / sequential-decision sense",
    "graph neural network": "graph neural networks (the near-unambiguous term)",
}
RELEVANCE_POOL_MIN = 12
RELEVANCE_POOL_MAX = 150


def build_class_h_relevance(topic, y0, y1, ref_versions):
    """Pool = French conference papers whose title/keywords carry the phrase.

    Labels: per-docid relevant / not-relevant / unknown. The pool re-derives and
    drifts today; the labels need a human reader and never a HAL field.
    """
    base = topic_base(topic, y0, y1, ["country_s:fr"])
    n = g.plain_count(base)
    if not (RELEVANCE_POOL_MIN <= n <= RELEVANCE_POOL_MAX):
        return None, {"reason": f"pool {n} outside "
                                f"[{RELEVANCE_POOL_MIN},{RELEVANCE_POOL_MAX}]"}
    ids, _ = g.plain_docids(base)
    pool = sorted(ids)
    sense = TOPIC_SENSE.get(topic, f"the machine-learning sense of {topic!r}")

    en = (f"The following {len(pool)} conference papers held in France between "
          f"{y0} and {y1} all contain the exact phrase \"{topic}\" in their "
          f"title or keywords. Which of them are actually ABOUT {topic} in the "
          f"sense of {sense}, rather than merely mentioning the word? "
          f"{ANCHOR_PROSE_EN}")
    fr = (f"Les communications suivantes, tenues en France entre {y0} et {y1}, "
          f"contiennent toutes la phrase exacte \"{topic}\" dans leur titre ou "
          f"leurs mots-clés. Lesquelles portent réellement sur {topic} ({sense}) "
          f"plutôt que de simplement mentionner le terme ?")
    item = g.make_item(
        f"classh-relevance-{topic.replace(' ', '-')}-{y0}_{y1}-idsheld-semantic",
        "class_h_relevance", en, fr,
        {"kind": "pool",
         "pool_query": {"fq": base, "op": "docid_set"},
         "topic": topic,
         "steps": [
             {"produces": "pool", "op": "docid_set", "fq": base},
             {"consumes": ["pool"], "produces": "labels", "op": "human_label",
              "loop_over_result": True,
              "note": "per-docid topical relevance; no HAL field carries it"}],
         "resolved": {"pool_size": len(pool)}},
        set(),
        {"labels_status": "pending", "pool_size": len(pool),
         "intended_sense": sense,
         "why_not_oracle_derivable":
             "the phrase-match oracle admits any deposit carrying the exact "
             "string; whether a paper is ABOUT the term is a reading judgment "
             "and HAL has no aboutness field",
         "labelling_requirements": [
             "labels are per-docid: relevant / not-relevant / unknown",
             "an 'unknown' (cannot tell from title+abstract) label must be "
             "permitted AND scored",
             "the intended sense above must be shown to annotators verbatim",
             "scored as set precision/recall/F1 of the relevant subset within "
             "the pool, never docid-set F1 against all of HAL",
             _H_INVARIANT]},
        1, 0, ref_versions, {"topic": topic, "y0": y0, "y1": y1},
        disclose=False, semantic=True)
    return _as_class_h(item, pool), {}


# --- Class H: author homonym disambiguation --------------------------------

HOMONYM_MIN = 12          # deposits under the shared name string
HOMONYM_MAX = 80
# Select on a COMMON-SURNAME prior, not on metadata breadth. Breadth signals
# (many labs, many domains) select prolific INTERDISCIPLINARY individuals -- a
# materials chemist or an archaeometallurgist spans four domains and is still
# ONE person (measured: Claudine Katan, Philippe Dillmann). Homonymy correlates
# with surname commonness, not breadth. This is a candidate PRIOR, not proof:
# the human clustering is what resolves whether a common-surnamed name is one
# person or several, and a single-cluster answer is a valid outcome.
COMMON_FR_SURNAMES = {
    "martin", "bernard", "dubois", "thomas", "robert", "richard", "petit",
    "durand", "leroy", "moreau", "simon", "laurent", "lefebvre", "michel",
    "garcia", "david", "bertrand", "roux", "vincent", "fournier", "morel",
    "girard", "andre", "lefevre", "mercier", "dupont", "lambert", "bonnet",
    "francois", "martinez", "legrand", "garnier", "faure", "rousseau", "blanc",
    "guerin", "muller", "henry", "roussel", "nicolas", "perrin", "morin",
    "mathieu", "clement", "gauthier", "dumont", "lopez", "fontaine", "chevalier",
    "robin", "masson", "sanchez", "gerard", "nguyen", "boyer", "denis", "lemaire",
}


def _has_common_surname(name: str) -> bool:
    toks = name.strip().lower().split()
    return bool(toks) and toks[-1] in COMMON_FR_SURNAMES


def _top_level_domains(fq) -> list[str]:
    pairs = hal.facet({"q": "*:*", "fq": fq}, "domain_s", limit=80)
    return sorted({v for v, _ in pairs if v.startswith("0.")})


def build_class_h_homonym(name, y0, y1, ref_versions):
    """Pool = deposits under one exact authFullName_s; labels: a clustering.

    HAL has no complete author identifier (authIdHal_s covers ~75% of COMM), so
    deposits sharing a name string may be one person or several. Which are the
    same real person is a human clustering judgment. Selected on a common-surname
    prior, so the name is plausibly borne by several people.
    """
    if not _has_common_surname(name):
        return None, {"reason": f"{name}: surname not in the common-surname prior"}
    base = [ANCHOR_FQ, "docType_s:COMM", "country_s:fr", author_clause(name),
            g.year_clause(y0, y1)]
    n = g.plain_count(base)
    if not (HOMONYM_MIN <= n <= HOMONYM_MAX):
        return None, {"reason": f"{name}: {n} deposits outside band"}
    domains = _top_level_domains(base)
    ids, _ = g.plain_docids(base)
    pool = sorted(ids)

    en = (f"The exact author name \"{name}\" appears on the following "
          f"{len(pool)} conference papers held in France between {y0} and {y1}. "
          f"HAL has no complete author identifier, so these deposits may be by "
          f"several different people who share this name. Group the papers by "
          f"distinct real-world author. {ANCHOR_PROSE_EN}")
    fr = (f"Le nom exact « {name} » figure sur les {len(pool)} communications "
          f"suivantes, tenues en France entre {y0} et {y1}. HAL n'a pas "
          f"d'identifiant d'auteur complet ; ces dépôts peuvent donc "
          f"correspondre à plusieurs personnes homonymes. Regrouper les "
          f"communications par auteur réel distinct.")
    item = g.make_item(
        f"classh-homonym-{name.lower().replace(' ', '-').replace('.', '')}"
        f"-{y0}_{y1}-idsheld-semantic",
        "class_h_homonym", en, fr,
        {"kind": "pool",
         "pool_query": {"fq": base, "op": "docid_set"},
         "author_name": name,
         "steps": [
             {"produces": "pool", "op": "docid_set", "fq": base},
             {"consumes": ["pool"], "produces": "clusters",
              "op": "human_label", "loop_over_result": True,
              "note": "cluster deposits by real author; no HAL field resolves "
                      "the homonym tail"}],
         "resolved": {"pool_size": len(pool), "domains": domains}},
        set(),
        {"labels_status": "pending", "pool_size": len(pool),
         "domains_spanned": domains,
         "why_not_oracle_derivable":
             "only ~75% of conference deposits carry authIdHal_s, so deposits "
             "sharing an exact authFullName_s may be one person or several; "
             "real-world identity for the uncovered tail is in no HAL field",
         "labelling_requirements": [
             "labels are a CLUSTERING: a cluster id per docid (same id = same "
             "real person)",
             "an 'unknown' cluster must be permitted for unattributable deposits",
             "a label attaches to a (name, deposit) pair as evidence, it does "
             "not assert a real person's identity beyond that",
             "scored with a clustering metric (pairwise or B-cubed F1), NOT "
             "docid-set F1",
             _H_INVARIANT]},
        1, 0, ref_versions, {"author_name": name, "y0": y0, "y1": y1},
        disclose=False, semantic=True)
    return _as_class_h(item, pool), {}


# --- Class H: venue identity (main / satellite / different event) -----------

# Acronyms whose free-text conferenceTitle_s harvest is known to mix the main
# venue, its satellites/workshops, and unrelated events sharing the acronym
# (e.g. ETeRNAL, LIFT, and a JEP acronym shared with an unrelated
# photocatalysis event).
VENUE_ACRONYMS = ["JEP", "TALN", "ACL", "CLOUD", "SERVICES", "ICASSP", "CVPR",
                  "ICML", "NeurIPS", "EMNLP", "INTERSPEECH", "IJCAI", "AAAI",
                  "ICRA", "IROS", "SIGIR", "KDD", "CORIA", "RECITAL", "COLING",
                  "ECAI", "WWW"]
VENUE_POOL_MIN = 8
VENUE_POOL_MAX = 120


def build_class_h_venue_identity(acronym, core, y0, y1, ref_versions):
    """Pool = distinct conferenceTitle_s strings carrying the acronym.

    Labels: per-form main-venue / satellite-or-workshop / different-event /
    unknown. HAL has no field mapping a free-text title to a canonical venue or
    its role, so the harvest is a candidate set, not an answer.
    """
    # SINGLE-token wildcard: a multi-word wildcard with spaces silently returns
    # 0 on HAL's string fields. Case-sensitive, so the acronym must be typed
    # exactly as HAL stores it.
    fq = [ANCHOR_FQ, "docType_s:COMM", f"conferenceTitle_s:*{acronym}*",
          g.year_clause(y0, y1)]
    form_pairs = hal.facet({"q": "*:*", "fq": fq}, "conferenceTitle_s", limit=400)
    if len(form_pairs) < VENUE_POOL_MIN:
        return None, {"reason": f"{acronym}: only {len(form_pairs)} forms "
                                f"< {VENUE_POOL_MIN}"}
    # Marquee venues (TALN 203, ACL 298 forms) exceed the annotation cap, but
    # those are the MOST interesting cases. Keep the top forms by deposit volume
    # rather than dropping the venue -- the high-volume forms carry the main
    # venue, its major satellites and the real homonyms; the long tail is
    # one-off misspellings. Truncation is recorded so it is never silent.
    form_pairs = sorted(form_pairs, key=lambda p: -p[1])
    n_forms_total = len(form_pairs)
    truncated = n_forms_total > VENUE_POOL_MAX
    form_pairs = form_pairs[:VENUE_POOL_MAX]
    pool = [v for v, _ in form_pairs]
    total = sum(c for _, c in form_pairs)
    hit = next((r for r in core["ranked"]
                if (r.get("acronym") or "").upper() == acronym.upper()), None)
    core_title = hit.get("title") if hit else None
    core_rank = hit.get("rank") if hit else None

    ref = (f" The canonical venue is \"{core_title}\" (CORE rank {core_rank})."
           if hit else " This acronym is not in the CORE ranking file.")
    en = (f"The following {len(pool)} distinct conference-title strings all "
          f"occur in HAL and all contain \"{acronym}\" (anchored deposits, "
          f"{y0}-{y1}). Classify each string as: the main {acronym} venue, a "
          f"satellite or workshop of it, or a different event that merely shares "
          f"the letters.{ref} {ANCHOR_PROSE_EN}")
    fr = (f"Les {len(pool)} intitulés de conférence distincts suivants "
          f"apparaissent dans HAL et contiennent tous « {acronym} » (dépôts "
          f"ancrés, {y0}-{y1}). Classer chaque intitulé : conférence "
          f"{acronym} principale, satellite/atelier de celle-ci, ou événement "
          f"différent partageant seulement le sigle.")
    item = g.make_item(
        f"classh-venue-{acronym.lower()}-{y0}_{y1}-idsheld-semantic",
        "class_h_venue_identity", en, fr,
        {"kind": "pool",
         "pool_query": {"fq": fq, "facet": "conferenceTitle_s", "op": "facet"},
         "acronym": acronym,
         "steps": [
             {"produces": "pool", "op": "facet", "field": "conferenceTitle_s",
              "fq": fq},
             {"consumes": ["pool"], "produces": "labels", "op": "human_label",
              "loop_over_result": True,
              "note": "per-form venue role; HAL has no title->venue mapping"}],
         "resolved": {"pool_size": len(pool), "n_deposits": total,
                      "n_forms_total": n_forms_total, "forms_truncated": truncated,
                      "core_title": core_title, "core_rank": core_rank}},
        set(),
        {"labels_status": "pending", "pool_size": len(pool),
         "n_deposits": total, "n_forms_total": n_forms_total,
         "forms_truncated": truncated,
         "core_title": core_title, "core_rank": core_rank,
         "why_not_oracle_derivable":
             "conferenceTitle_s is free text; the acronym harvest mixes the main "
             "venue, its satellites, and unrelated events, and HAL has no field "
             "mapping a title string to a canonical venue or its role",
         "labelling_requirements": [
             "labels are per-form: main-venue / satellite-or-workshop / "
             "different-event / unknown",
             "the canonical CORE title and rank above are shown to annotators "
             "as reference",
             "scored per-form against the harvested pool, never docid-set F1",
             _H_INVARIANT]},
        1, 0, ref_versions, {"acronym": acronym, "y0": y0, "y1": y1},
        disclose=False, semantic=True)
    return _as_class_h(item, pool), {}


# --- Class H: topic-pool families (shared derivation, different judgment) ----
#
# These share one pool shape -- French anchored COMM papers whose title/keywords
# carry a phrase -- but ask a DIFFERENT final judgment HAL cannot make. The pool
# re-derives and drifts today; only the judgment needs a human reader. Factoring
# the derivation keeps the contract identical across families and the diversity
# in the QUESTION, which is where it belongs.

def _slug(s: str) -> str:
    return s.replace(" ", "-")


def _topic_pool_item(family, item_id, topic, y0, y1, ref_versions, *,
                     extra_fq, en, fr, why, label_spec, slots_extra=None,
                     min_pool=RELEVANCE_POOL_MIN, max_pool=RELEVANCE_POOL_MAX):
    base = topic_base(topic, y0, y1, extra_fq)
    n = g.plain_count(base)
    if not (min_pool <= n <= max_pool):
        return None, {"reason": f"{family}/{topic} {y0}-{y1}: pool {n} outside "
                                f"[{min_pool},{max_pool}]"}
    ids, _ = g.plain_docids(base)
    pool = sorted(ids)
    item = g.make_item(
        item_id, family, en, fr,
        {"kind": "pool", "pool_query": {"fq": base, "op": "docid_set"},
         "topic": topic,
         "steps": [{"produces": "pool", "op": "docid_set", "fq": base},
                   {"consumes": ["pool"], "produces": "labels",
                    "op": "human_label", "loop_over_result": True,
                    "note": "per-docid judgment; no HAL field carries it"}],
         "resolved": {"pool_size": len(pool)}},
        set(),
        {"labels_status": "pending", "pool_size": len(pool),
         "why_not_oracle_derivable": why,
         "labelling_requirements": list(label_spec) + [_H_INVARIANT]},
        1, 0, ref_versions,
        {"topic": topic, "y0": y0, "y1": y1, **(slots_extra or {})},
        disclose=False, semantic=True)
    return _as_class_h(item, pool), {}


def build_class_h_contribution(topic, y0, y1, ref_versions):
    """Which papers INTRODUCE a new dataset / benchmark / shared task."""
    en = (f"The following conference papers, held in France between {y0} and "
          f"{y1}, all contain the phrase \"{topic}\" in their title or keywords. "
          f"Which of them INTRODUCE a new dataset, benchmark, or shared task, as "
          f"opposed to only using existing ones? {ANCHOR_PROSE_EN}")
    fr = (f"Les communications suivantes, tenues en France entre {y0} et {y1}, "
          f"contiennent toutes la phrase « {topic} » dans leur titre ou leurs "
          f"mots-clés. Lesquelles INTRODUISENT un nouveau jeu de données, une "
          f"référence (benchmark) ou une tâche partagée, plutôt que d'utiliser "
          f"seulement des ressources existantes ?")
    return _topic_pool_item(
        "class_h_contribution",
        f"classh-contribution-{_slug(topic)}-{y0}_{y1}-idsheld-semantic",
        topic, y0, y1, ref_versions, extra_fq=["country_s:fr"], en=en, fr=fr,
        why="whether a paper contributes a NEW dataset, benchmark or shared task "
            "requires reading it; HAL has no field for a paper's contribution type",
        label_spec=[
            "labels are per-docid: introduces-new-resource / no / unknown",
            "an 'unknown' (cannot tell from title+abstract) label must be "
            "permitted AND scored",
            "scored as set precision/recall/F1 of the introduces-new-resource "
            "subset within the pool"])


# Target application areas paired with topics that are METHODS. Parameterising
# the domain multiplies items while keeping each judgment a single clean binary.
APP_DOMAINS = [
    ("healthcare", "a healthcare or biomedical", "médical ou biomédical"),
    ("robotics", "a robotics or autonomous-systems", "robotique ou de systèmes autonomes"),
    ("finance", "a finance or economics", "financier ou économique"),
    ("security", "a cybersecurity", "de cybersécurité"),
]


def build_class_h_application(topic, domain_key, en_desc, fr_desc, y0, y1,
                             ref_versions):
    """Which papers apply the method to a specific application area."""
    en = (f"The following conference papers ({y0}-{y1}, held in France) all "
          f"contain \"{topic}\" in their title or keywords. Which of them apply "
          f"the method to {en_desc} problem? {ANCHOR_PROSE_EN}")
    fr = (f"Les communications suivantes ({y0}-{y1}, tenues en France) "
          f"contiennent toutes « {topic} » dans leur titre ou mots-clés. "
          f"Lesquelles appliquent la méthode à un problème {fr_desc} ?")
    return _topic_pool_item(
        "class_h_application",
        f"classh-application-{_slug(topic)}-{domain_key}-{y0}_{y1}"
        f"-idsheld-semantic",
        topic, y0, y1, ref_versions, extra_fq=["country_s:fr"], en=en, fr=fr,
        slots_extra={"application_domain": domain_key},
        why="the application area a method is put to is a reading judgment; "
            "domain_s tags the AUTHORS' discipline, is multi-valued, and does "
            "not record a paper's application domain",
        label_spec=[
            f"labels are per-docid: targets-{domain_key} / no / unknown",
            "scored as set precision/recall/F1 of the targets-domain subset"])


# NLP topics: the studied language is a reading judgment HAL does not encode.
NLP_TOPICS = [
    "machine translation", "named entity recognition", "speech recognition",
    "sentiment analysis", "question answering", "part-of-speech tagging",
    "dependency parsing", "morphological analysis", "text summarization",
    "language identification", "coreference resolution", "word embedding",
]


def build_class_h_language(topic, y0, y1, ref_versions):
    """Which papers study a non-English language as their object of study."""
    en = (f"The following NLP conference papers ({y0}-{y1}, held in France) all "
          f"contain \"{topic}\" in their title or keywords. Which of them study a "
          f"language OTHER than English as their primary object of study (for "
          f"example French, Arabic, or a low-resource language)? {ANCHOR_PROSE_EN}")
    fr = (f"Les communications de TAL suivantes ({y0}-{y1}, tenues en France) "
          f"contiennent toutes « {topic} » dans leur titre ou mots-clés. "
          f"Lesquelles étudient une langue AUTRE que l'anglais comme objet "
          f"principal (par exemple le français, l'arabe, ou une langue peu "
          f"dotée) ?")
    return _topic_pool_item(
        "class_h_language",
        f"classh-language-{_slug(topic)}-{y0}_{y1}-idsheld-semantic",
        topic, y0, y1, ref_versions, extra_fq=["country_s:fr"], en=en, fr=fr,
        why="the language(s) a paper STUDIES is a reading judgment; language_s "
            "records the language the deposit is WRITTEN in, not the language it "
            "is about",
        label_spec=[
            "labels are per-docid: non-English-studied / English-only / unknown",
            "record the studied language(s) as a free-text note where possible",
            "scored as set precision/recall/F1 of the non-English-studied subset"])


# --- Class H: seniority (career-length PROXY + human rank validation) --------
#
# HAL has no academic-rank field (authQuality_s is the paper ROLE, not grade).
# But career length IS per-author and HAL-derivable, and it separates seniors
# well: measured on "deep learning" top authors -- Patrick Gallinari
# (span 32y, 302 deposits), Isabelle Bloch (24y, 270), Florence Forbes (21y,
# 168), all DR/Prof -- vs. span 9-13y for junior/mid authors. So the oracle
# proposes CANDIDATE seniors by career span (the ref the human validates); the
# human confirms actual rank (DR CNRS/Inria, Professor) against an external
# source. Precision-of-proxy at the author level.
#
# NOT a mobility (US->France) family, which was rejected: authStructCountry_s=0
# (HAL has no per-author affiliation country), so a US-affiliated deposit means a
# US CO-AUTHOR, not that the author was based there; France-US collaboration is
# so common (834 "US-affiliated" deep-learning authors) that the pool is all
# collaborators, not movers, with no HAL signal to separate them.
SENIOR_TOPICS = ["deep learning", "machine translation", "speech recognition",
                 "reinforcement learning", "knowledge graph",
                 "semantic segmentation", "sentiment analysis",
                 "graph neural network"]
SENIOR_MIN_SPAN = 15        # years of publishing -> candidate senior (a HINT)
SENIOR_TOP_N = 30


def build_class_h_seniority(topic, y0, y1, ref_versions, top_n=SENIOR_TOP_N):
    """Pool = most active topic authors; oracle proposes candidate seniors by
    career span; human validates actual academic rank against an external source.
    """
    base = topic_base(topic, y0, y1)
    pairs = [(a, c) for a, c in facet_authors(base, limit=top_n * 3)][:top_n]
    if len(pairs) < 12:
        return None, {"reason": f"{topic}: only {len(pairs)} authors on topic"}
    evidence = []
    for name, c in pairs:
        af = [ANCHOR_FQ, "docType_s:COMM", author_clause(name)]
        yrs = [int(v) for v, _ in hal.facet({"q": "*:*", "fq": af},
                                            "producedDateY_i", limit=80)
               if str(v).isdigit()]
        nall = g.plain_count(af)
        span = (max(yrs) - min(yrs)) if yrs else 0
        evidence.append({"author": name, "n_on_topic": c, "n_all": nall,
                         "first_year": min(yrs) if yrs else None,
                         "last_year": max(yrs) if yrs else None,
                         "career_span": span,
                         "proxy_candidate_senior": span >= SENIOR_MIN_SPAN})
    candidates = [e["author"] for e in evidence if e["proxy_candidate_senior"]]

    en = (f"Among the {len(pairs)} most active authors of conference papers on "
          f"{topic} (anchored, {y0}-{y1}), which hold a SENIOR position -- "
          f"Directeur/Directrice de Recherche (CNRS or Inria) or a (full or "
          f"associate) Professor -- as of the anchor date? {IDENTITY_EN} "
          f"{ANCHOR_PROSE_EN}")
    fr = (f"Parmi les {len(pairs)} auteurs les plus actifs en communications sur "
          f"{topic} (ancré, {y0}-{y1}), lesquels occupent un poste SENIOR -- "
          f"Directeur/Directrice de Recherche (CNRS ou Inria) ou Professeur -- à "
          f"la date d'ancrage ?")
    item = g.make_item(
        f"classh-seniority-{_slug(topic)}-{y0}_{y1}-idsheld-semantic",
        "class_h_seniority", en, fr,
        {"kind": "pool",
         "pool_query": {"fq": base, "facet": AUTHOR_FIELD, "op": "facet",
                        "take": top_n},
         "topic": topic,
         "steps": [
             {"produces": "pool", "op": "facet", "field": AUTHOR_FIELD,
              "fq": base, "take": top_n},
             {"consumes": ["pool"], "produces": "labels", "op": "human_label",
              "loop_over_result": True,
              "note": "academic rank; no HAL field, career span is only a proxy"}],
         "resolved": {"pool_size": len(pairs)}},
        set(),
        {"labels_status": "pending", "pool_size": len(pairs),
         "why_not_oracle_derivable":
             "HAL has no academic-rank field (authQuality_s is the paper role, "
             "not seniority); career span is only a proxy for it",
         "seniority_proxy": {"threshold_span_years": SENIOR_MIN_SPAN,
                             "candidates": candidates, "evidence": evidence},
         "labelling_requirements": [
             "labels are per-author: senior (DR/Prof) / not-senior / unknown",
             "the career-span proxy above is a HINT, not ground truth -- confirm "
             "rank against an external source (CNRS annuaire, IdRef via "
             "authIdHal, institutional page)",
             "attach the label to a NAME/authIdHal and assert nothing beyond "
             "public professional rank",
             "scored as set precision/recall/F1 of the senior subset in the pool",
             _H_INVARIANT]},
        1, 0, ref_versions, {"topic": topic, "y0": y0, "y1": y1},
        disclose=False, semantic=True)
    return _as_class_h(item, [a for a, _ in pairs]), {}


# --- Class H: research-practice families via full-text MENTION -> USE --------
#
# A different, more interesting kind of judgment: what a paper actually DID --
# the compute it ran on, the artifacts it released, the datasets it evaluated on.
# HAL has no field for any of these. The pool is derived from the full-text
# `text:` index (a MENTION), and the human judgment is whether the paper actually
# USED the thing versus merely citing/comparing/mentioning it.
#
# Two measured properties make this genuinely Class H:
#   * full text is indexed for only ~29% of anchored COMM, so the metadata-only
#     majority is invisible -- recall against real-world usage is UNBOUNDED;
#   * a `text:` hit is a mention, not usage. Grid'5000 288, IDRIS 89,
#     supercomputer 118, Jean Zay 12, ImageNet 202, GitHub 1247 (mentions).
# Funding was checked and REJECTED as a family: anrProjectReference_s (49,954)
# makes it oracle-derivable, i.e. Class O.

# Scope ladder: widen the filter step by step until the pool is annotatable.
# The chosen fq is stored in pool_query, so re-derivation is exact regardless.
MENTION_SCOPES = [
    [],
    ["producedDateY_i:[2020 TO 2024]"],
    ['domain_s:"0.info"', "producedDateY_i:[2020 TO 2024]"],
    ['domain_s:"0.info"', "producedDateY_i:[2022 TO 2024]"],
]
MENTION_POOL_MIN = 12
MENTION_POOL_MAX = 120


def _mention_pool_item(family, item_id, terms, ref_versions, *,
                       en, fr, why, label_spec, slots, scopes=None):
    clause = "(" + " OR ".join(f'text:"{t}"' for t in terms) + ")"
    for scope in (scopes or MENTION_SCOPES):
        base = [ANCHOR_FQ, "docType_s:COMM", clause] + scope
        n = g.plain_count(base)
        if MENTION_POOL_MIN <= n <= MENTION_POOL_MAX:
            ids, _ = g.plain_docids(base)
            pool = sorted(ids)
            item = g.make_item(
                item_id, family, en, fr,
                {"kind": "pool",
                 "pool_query": {"fq": base, "op": "docid_set"},
                 "text_terms": terms,
                 "steps": [
                     {"produces": "pool", "op": "docid_set", "fq": base},
                     {"consumes": ["pool"], "produces": "labels",
                      "op": "human_label", "loop_over_result": True,
                      "note": "read the full text; no HAL field carries this"}],
                 "resolved": {"pool_size": len(pool), "scope": scope}},
                set(),
                {"labels_status": "pending", "pool_size": len(pool),
                 "why_not_oracle_derivable": why,
                 "fulltext_only_caveat":
                     "the pool is limited to deposits whose full text is indexed "
                     "(~29% of anchored COMM); true usage in the metadata-only "
                     "majority is invisible, so recall against real-world usage "
                     "is unbounded and only precision within the pool is scored",
                 "labelling_requirements": list(label_spec) + [_H_INVARIANT]},
                1, 0, ref_versions, slots, disclose=False, semantic=True)
            return _as_class_h(item, pool), {}
    return None, {"reason": f"{family}/{item_id}: no scope landed in "
                            f"[{MENTION_POOL_MIN},{MENTION_POOL_MAX}]"}


# (key, display name, full-text search terms)
HPC_RESOURCES = [
    ("grid5000", "Grid'5000", ["Grid'5000", "Grid5000"]),
    ("jean-zay", "the Jean Zay supercomputer", ["Jean Zay", "Jean-Zay"]),
    ("idris", "IDRIS", ["IDRIS"]),
    ("genci", "GENCI", ["GENCI"]),
    ("cines", "CINES", ["CINES"]),
    ("tgcc", "the TGCC", ["TGCC"]),
    ("hpc", "an HPC supercomputer", ["supercomputer", "HPC cluster"]),
]


def build_class_h_infrastructure(key, name, terms, ref_versions):
    en = (f"The following conference papers all have full text in HAL that "
          f"MENTIONS {name}. Which of them actually USED {name} to run their "
          f"experiments, as opposed to only citing it, comparing against it, or "
          f"mentioning it in passing? {ANCHOR_PROSE_EN}")
    fr = (f"Les communications suivantes ont toutes un texte intégral dans HAL "
          f"qui MENTIONNE {name}. Lesquelles ont réellement UTILISÉ {name} pour "
          f"leurs expériences, plutôt que de seulement la citer, s'y comparer ou "
          f"la mentionner ?")
    return _mention_pool_item(
        "class_h_infrastructure", f"classh-infra-{key}-idsheld-semantic",
        terms, ref_versions, en=en, fr=fr,
        why="HAL has no field for the computing infrastructure a paper used; a "
            "full-text mention is not usage",
        label_spec=["labels are per-docid: used / mentioned-not-used / unknown",
                    "scored as set precision/recall/F1 of the 'used' subset "
                    "within the pool"],
        slots={"resource": key})


ARTIFACT_HOSTS = [
    ("github", "GitHub", ["GitHub"]),
    ("gitlab", "GitLab", ["GitLab"]),
    ("zenodo", "Zenodo", ["Zenodo"]),
    ("huggingface", "the Hugging Face Hub", ["Hugging Face", "HuggingFace"]),
]


def build_class_h_artifact(key, name, terms, ref_versions):
    en = (f"The following conference papers all have full text in HAL that "
          f"MENTIONS {name}. Which of them RELEASE the paper's OWN code or data "
          f"on {name} as a reproducibility artifact, as opposed to only citing a "
          f"tool or dataset hosted there? {ANCHOR_PROSE_EN}")
    fr = (f"Les communications suivantes ont un texte intégral dans HAL qui "
          f"MENTIONNE {name}. Lesquelles y PUBLIENT le code ou les données "
          f"propres de l'article (un artefact de reproductibilité), plutôt que "
          f"de seulement citer un outil ou un jeu de données qui s'y trouve ?")
    return _mention_pool_item(
        "class_h_artifact", f"classh-artifact-{key}-idsheld-semantic",
        terms, ref_versions, en=en, fr=fr,
        why="HAL has no reliable artifact/code field (softCodeRepository_s is "
            "empty, linkExtUrl_s is generic external links); whether a link is "
            "the paper's OWN released artifact needs reading",
        label_spec=["labels are per-docid: own-artifact-released / "
                    "other-mention / unknown",
                    "scored as set precision/recall/F1 of the own-artifact "
                    "subset within the pool"],
        slots={"host": key})


DATASETS = [
    ("imagenet", "ImageNet", ["ImageNet"]),
    ("squad", "SQuAD", ["SQuAD"]),
    ("coco", "MS COCO", ["MS COCO", "MS-COCO"]),
    ("mnist", "MNIST", ["MNIST"]),
    ("cifar", "CIFAR", ["CIFAR"]),
    ("penn-treebank", "the Penn Treebank", ["Penn Treebank"]),
]


def build_class_h_dataset(key, name, terms, ref_versions):
    en = (f"The following conference papers all have full text in HAL that "
          f"MENTIONS {name}. Which of them actually EVALUATE ON {name}, as "
          f"opposed to only citing or mentioning it? {ANCHOR_PROSE_EN}")
    fr = (f"Les communications suivantes ont un texte intégral dans HAL qui "
          f"MENTIONNE {name}. Lesquelles ÉVALUENT réellement SUR {name}, plutôt "
          f"que de seulement le citer ou le mentionner ?")
    return _mention_pool_item(
        "class_h_dataset", f"classh-dataset-{key}-idsheld-semantic",
        terms, ref_versions, en=en, fr=fr,
        why="HAL has no field for the datasets a paper evaluates on; a full-text "
            "mention is not use",
        label_spec=["labels are per-docid: evaluates-on / mention-only / unknown",
                    "scored as set precision/recall/F1 of the evaluates-on "
                    "subset within the pool"],
        slots={"dataset": key})


def build_class_h_compute_report(ref_versions):
    """Which papers actually REPORT their training compute or carbon footprint."""
    terms = ["GPU hours", "GPU-hours", "carbon footprint", "CO2 emissions",
             "kWh", "training compute"]
    en = ("The following conference papers all have full text in HAL that "
          "MENTIONS training compute or energy/carbon (GPU-hours, kWh, carbon "
          "footprint, CO2). Which of them actually REPORT a quantitative compute "
          "or carbon figure for their OWN experiments, as opposed to only "
          f"discussing the topic in general? {ANCHOR_PROSE_EN}")
    fr = ("Les communications suivantes ont un texte intégral qui MENTIONNE le "
          "coût de calcul ou l'énergie/carbone (heures-GPU, kWh, empreinte "
          "carbone, CO2). Lesquelles RAPPORTENT réellement un chiffre quantitatif "
          "de calcul ou de carbone pour leurs PROPRES expériences ?")
    return _mention_pool_item(
        "class_h_compute_report", "classh-compute-report-idsheld-semantic",
        terms, ref_versions, en=en, fr=fr,
        why="HAL has no field for reported training compute or carbon; whether a "
            "paper quantifies its OWN footprint needs reading",
        label_spec=["labels are per-docid: reports-own-figure / general-mention "
                    "/ unknown",
                    "scored as set precision/recall/F1 of the reports-own-figure "
                    "subset within the pool"],
        slots={"resource": "compute_carbon"})


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

# Measured on anchored COMM, (title_t OR keyword_t) phrase match.
# Ordered so the high-volume topics come first: a topic with 30 papers cannot
# support an author cohort.
TOPICS = [
    "reinforcement learning", "speech recognition", "machine translation",
    "federated learning", "transfer learning", "knowledge graph",
    "semantic segmentation", "sentiment analysis", "question answering",
    "recommender system", "self-supervised learning",
    "named entity recognition", "differential privacy", "large language model",
    "explainable artificial intelligence", "graph neural network",
]
# Direct Class-H pools stay on the reviewed temporal grid. Class O is
# overgenerated on the full temporal grid and balanced only at selection.
WINDOWS = [(2015, 2024), (2020, 2024), (2015, 2019)]
O_WINDOWS = list(vtime.O_WINDOWS)

# Measured to return 0 anywhere in anchored HAL.
EMPTY_TOPICS = ["test-time scaling"]

# Broad topic pool for the Class-H topic families (relevance, contribution).
# Wider than TOPICS on purpose: Class H wants breadth of subject, and pools that
# fall outside the annotatable band just skip.
H_TOPICS = [
    "reinforcement learning", "speech recognition", "machine translation",
    "federated learning", "transfer learning", "knowledge graph",
    "semantic segmentation", "sentiment analysis", "question answering",
    "recommender system", "self-supervised learning", "named entity recognition",
    "differential privacy", "large language model", "graph neural network",
    "object detection", "anomaly detection", "time series forecasting",
    "image classification", "data augmentation", "active learning",
    "domain adaptation", "meta learning", "contrastive learning",
    "attention", "transformer", "diffusion", "generative adversarial network",
]
# Method topics for the application-domain family.
H_METHODS = [
    "deep learning", "reinforcement learning", "graph neural network",
    "convolutional neural network", "transfer learning", "federated learning",
    "generative adversarial network", "large language model", "transformer",
]

# Per-family caps. Sum comfortably exceeds 150 so the set clears the target
# after skips; the six non-gender judgment types carry the diversity.
DEFAULT_H_CAPS = {
    "class_h_relevance": 30, "class_h_contribution": 30,
    "class_h_application": 30, "class_h_language": 20,
    "class_h_venue_identity": 22, "class_h_homonym": 40, "class_h_gender": 4,
    "class_h_seniority": 8,
}
# Full-text "research-practice" families (infrastructure/artifact/dataset/
# compute) are NOT generated. Measured: HAL indexes the PDF body for only
# ~29% of anchored COMM, so any acknowledgement-based property (e.g. "used the
# Jean Zay allocation") has no recoverable candidate pool (Jean Zay: 12 findable
# vs. surely hundreds of true users). The only poolable case is a testbed named
# in the ABSTRACT (Grid'5000), where mention almost always implies use, so the
# judgment carries little signal. The builder functions are kept dormant below
# in case a single Grid'5000-style demonstrator is wanted, but nothing calls them.


def build_all_class_h(core, ref_versions, caps=None):
    """Build the full, diverse Class-H pool set. One source of truth for both
    the main generator and the standalone preview runner. Returns (items,
    skipped). Every item obeys the contract enforced by validate_panel.py."""
    caps = caps or DEFAULT_H_CAPS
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
        print(f"  [{item.get('oracle_steps')}] {item['item_id'][:62]:62s} "
              f"pool={item['gold_derived'].get('pool_size'):>3}", flush=True)
        return True

    print("=== Class H: gender (minimal; kept for continuity) ===")
    for topic in ["federated learning", "reinforcement learning",
                  "speech recognition", "machine translation"]:
        if n_from("class_h_gender") >= caps["class_h_gender"]:
            break
        try:
            emit(build_class_h_gender(topic, 2015, 2024, ref_versions),
                 "class_h_gender")
        except Exception as e:                                # noqa: BLE001
            skipped.append({"builder": "class_h_gender", "topic": topic,
                            "reason": f"{type(e).__name__}: {e}"})

    print("=== Class H: semantic relevance ===")
    for topic in list(dict.fromkeys(POLYSEMOUS_TOPICS + H_TOPICS)):
        for w in WINDOWS:
            if n_from("class_h_relevance") >= caps["class_h_relevance"]:
                break
            try:
                emit(build_class_h_relevance(topic, *w, ref_versions),
                     "class_h_relevance")
            except Exception as e:                            # noqa: BLE001
                skipped.append({"builder": "class_h_relevance", "topic": topic,
                                "reason": f"{type(e).__name__}: {e}"})

    print("=== Class H: contribution type ===")
    for topic in H_TOPICS:
        for w in WINDOWS:
            if n_from("class_h_contribution") >= caps["class_h_contribution"]:
                break
            try:
                emit(build_class_h_contribution(topic, *w, ref_versions),
                     "class_h_contribution")
            except Exception as e:                            # noqa: BLE001
                skipped.append({"builder": "class_h_contribution",
                                "topic": topic,
                                "reason": f"{type(e).__name__}: {e}"})

    print("=== Class H: application domain ===")
    for topic in H_METHODS:
        for (dk, en_d, fr_d) in APP_DOMAINS:
            if n_from("class_h_application") >= caps["class_h_application"]:
                break
            try:
                emit(build_class_h_application(topic, dk, en_d, fr_d,
                                               2015, 2024, ref_versions),
                     "class_h_application")
            except Exception as e:                            # noqa: BLE001
                skipped.append({"builder": "class_h_application",
                                "topic": topic, "domain": dk,
                                "reason": f"{type(e).__name__}: {e}"})

    print("=== Class H: language studied ===")
    for topic in NLP_TOPICS:
        for w in WINDOWS:
            if n_from("class_h_language") >= caps["class_h_language"]:
                break
            try:
                emit(build_class_h_language(topic, *w, ref_versions),
                     "class_h_language")
            except Exception as e:                            # noqa: BLE001
                skipped.append({"builder": "class_h_language", "topic": topic,
                                "reason": f"{type(e).__name__}: {e}"})

    print("=== Class H: venue identity ===")
    for acr in VENUE_ACRONYMS:
        if n_from("class_h_venue_identity") >= caps["class_h_venue_identity"]:
            break
        try:
            emit(build_class_h_venue_identity(acr, core, 2015, 2024,
                                              ref_versions),
                 "class_h_venue_identity")
        except Exception as e:                                # noqa: BLE001
            skipped.append({"builder": "class_h_venue_identity", "acronym": acr,
                            "reason": f"{type(e).__name__}: {e}"})

    print("=== Class H: author homonym ===")
    hbase = [ANCHOR_FQ, "docType_s:COMM", "country_s:fr",
             g.year_clause(2015, 2024)]
    cand = [a for a, c in facet_authors(hbase, limit=1500)
            if HOMONYM_MIN <= c <= HOMONYM_MAX and _has_common_surname(a)]
    for name in cand:
        if n_from("class_h_homonym") >= caps["class_h_homonym"]:
            break
        try:
            emit(build_class_h_homonym(name, 2015, 2024, ref_versions),
                 "class_h_homonym")
        except Exception as e:                                # noqa: BLE001
            skipped.append({"builder": "class_h_homonym", "name": name,
                            "reason": f"{type(e).__name__}: {e}"})

    print("=== Class H: seniority (career-span proxy + human rank) ===")
    for topic in SENIOR_TOPICS:
        if n_from("class_h_seniority") >= caps["class_h_seniority"]:
            break
        try:
            emit(build_class_h_seniority(topic, 2015, 2024, ref_versions),
                 "class_h_seniority")
        except Exception as e:                                # noqa: BLE001
            skipped.append({"builder": "class_h_seniority", "topic": topic,
                            "reason": f"{type(e).__name__}: {e}"})

    # Full-text research-practice families intentionally NOT generated -- see the
    # note on DEFAULT_H_CAPS (HAL's ~29% full-text coverage makes their candidate
    # pools unrecoverable for the interesting acknowledgement-based cases).
    return made, skipped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--panel", default="data/rebuild_candidates_sample.jsonl")
    ap.add_argument("--target-l2", type=int, default=20)
    ap.add_argument("--target-l3", type=int, default=20)
    # The release modestly expands Class H without pretending that item count is the
    # annotation budget. Only the families with a broad measured candidate
    # grid are configurable; the finite families retain their audited caps.
    ap.add_argument("--h-relevance", type=int,
                    default=DEFAULT_H_CAPS["class_h_relevance"])
    ap.add_argument("--h-contribution", type=int,
                    default=DEFAULT_H_CAPS["class_h_contribution"])
    ap.add_argument("--h-homonym", type=int,
                    default=DEFAULT_H_CAPS["class_h_homonym"])
    a = ap.parse_args()

    from halbench.generation.build_refs import NATIONAL_EXCLUDE_LABEL_RE as EXCL
    core, venues, structs, venue_ref_id = g.load_refs("provisional")
    ref_versions = {"core": core["_meta"]["ref_id"],
                    "venues": f"venue_candidates_{venue_ref_id}(provisional)",
                    "structures": structs["_meta"]["version"]}
    labs = {k: v for k, v in structs["labs"].items() if v["struct_ids"]}
    labs_by_id = {}
    for k, v in labs.items():
        for sid in v["struct_ids"]:
            labs_by_id[str(sid)] = {**v, "acronym": v.get("acronym") or k}
    lab_order = sorted(labs, key=lambda k: -labs[k].get("n_comm_anchored", 0))

    made: list[dict] = []
    skipped: list[dict] = []
    t0 = hal.api_calls()

    def emit(item, why, tag):
        if item is None:
            skipped.append({"builder": tag, **why})
            return False
        made.append(item)
        print(f"  [{item['oracle_steps'] or '--'}] {item['item_id'][:62]:62s} "
              f"gold={len(item['gold_docids']) if item['gold_docids'] is not None else 'None':>4} "
              f"oracle={item['n_api_calls']:>3}", flush=True)
        return True

    def n_at(level):
        return sum(1 for i in made if i.get("oracle_steps") == level)

    def n_from(tag):
        return sum(1 for i in made if i["family"] == tag)

    # PER-BUILDER caps, not one shared per-level target. With a shared target
    # the first builder fills the level outright and every later family emits
    # nothing -- which would make "L2" and "one family" the same variable, and
    # any level effect unattributable.
    cap_l2 = max(1, a.target_l2 // 2)
    cap_l3 = max(1, a.target_l3 // 2)

    print("=== L2: topic_top_lab ===")
    for topic in TOPICS:
        for w in O_WINDOWS:
            if n_from("topic_top_lab") >= cap_l2:
                break
            try:
                emit(*build_topic_top_lab(topic, *w, labs_by_id, ref_versions,
                                          EXCL), tag="topic_top_lab")
            except Exception as e:                            # noqa: BLE001
                skipped.append({"builder": "topic_top_lab", "topic": topic,
                                "reason": f"{type(e).__name__}: {e}"})

    print("=== L2: topic_top_author ===")
    for topic in TOPICS:
        for w in O_WINDOWS:
            if n_from("topic_top_author") >= cap_l2:
                break
            try:
                emit(*build_topic_top_author(topic, *w, ref_versions),
                     tag="topic_top_author")
            except Exception as e:                            # noqa: BLE001
                skipped.append({"builder": "topic_top_author", "topic": topic,
                                "reason": f"{type(e).__name__}: {e}"})

    print("=== L3: topic_no_collab ===")
    for topic in TOPICS:
        for w in O_WINDOWS:
            if n_from("topic_no_collab") >= cap_l3:
                break
            try:
                emit(*build_topic_no_collab(topic, *w, ref_versions),
                     tag="topic_no_collab")
            except Exception as e:                            # noqa: BLE001
                skipped.append({"builder": "topic_no_collab", "topic": topic,
                                "reason": f"{type(e).__name__}: {e}"})

    print("=== L3: topic_lab_outsiders ===")
    outsider_cap = min(cap_l3, 12)
    for topic in TOPICS[:8]:
        for lab in lab_order[:14]:
            if n_from("topic_lab_outsiders") >= outsider_cap:
                break
            assigned = vtime.choose(
                O_WINDOWS, "topic_lab_outsiders", topic, lab)
            # This family is sparse. Try one balanced new condition, then the
            # wide continuity condition known to have adequate cohort supply;
            # scanning all nine windows for every lab adds thousands of empty
            # probes without improving the released five-item cell.
            candidate_windows = tuple(dict.fromkeys(
                (assigned, vtime.WIDE_WINDOW)))
            for wy0, wy1 in candidate_windows:
                try:
                    if emit(*build_topic_lab_outsiders(
                            topic, lab, labs[lab], wy0, wy1, ref_versions),
                            tag="topic_lab_outsiders"):
                        break
                except Exception as e:                        # noqa: BLE001
                    skipped.append({"builder": "topic_lab_outsiders",
                                    "topic": topic, "lab": lab,
                                    "window": [wy0, wy1],
                                    "reason": f"{type(e).__name__}: {e}"})
        if n_from("topic_lab_outsiders") >= outsider_cap:
            break

    print("=== negative controls on an empty topic ===")
    for topic in EMPTY_TOPICS:
        for lab in lab_order[:3]:
            try:
                emit(*build_topic_negative(topic, lab, labs[lab], 2015, 2024,
                                           ref_versions), tag="topic_negative")
            except Exception as e:                            # noqa: BLE001
                skipped.append({"builder": "topic_negative", "reason": str(e)})

    print("=== Class H: diverse pool families ===")
    h_caps = dict(DEFAULT_H_CAPS)
    h_caps.update({
        "class_h_relevance": a.h_relevance,
        "class_h_contribution": a.h_contribution,
        "class_h_homonym": a.h_homonym,
    })
    h_made, h_skipped = build_all_class_h(core, ref_versions, caps=h_caps)
    made.extend(h_made)
    skipped.extend(h_skipped)

    from collections import Counter
    print(f"\n{len(made)} items built, {len(skipped)} skipped, "
          f"{hal.api_calls() - t0} HAL requests")
    print("by level :", dict(Counter(i.get("oracle_steps") for i in made)))
    print("by family:", dict(Counter(i["family"] for i in made)))
    print("skips    :", Counter(s.get("reason", "?")[:44]
                                for s in skipped).most_common(8))

    out = OUTPUTS_DIR / "topic_families_preview.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"items": made, "skipped": skipped[:80]},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out.name}")
    if not a.write:
        print("dry run -- pass --write to append")
        return 0

    path = REPO_ROOT / a.panel
    meta, items = load_panel(path)
    have = {i["item_id"] for i in items}
    fresh = [i for i in made if i["item_id"] not in have]
    items.extend(fresh)
    scorable = [i for i in items if i.get("scorable") is not False]
    h = oracle_steps.histogram(scorable)
    meta["oracle_steps"] = h["counts"]
    n_off = sum(1 for i in items if not i.get("answerable_without_refs"))
    meta["answerable_without_refs"] = {"answerable": len(items) - n_off,
                                       "infeasible": n_off}
    meta["class_h_pending"] = sum(1 for i in items
                                  if i.get("scorable") is False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        for i in items:
            fh.write(json.dumps(i, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    print(f"appended {len(fresh)} -> {path.name} now {len(items)} items")
    print(oracle_steps.render_histogram(h))
    return 0


if __name__ == "__main__":
    sys.exit(main())
