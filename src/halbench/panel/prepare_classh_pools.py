#!/usr/bin/env python3
"""Prepare the Class-H candidate pools and annotation contracts.

Class H is a two-stage benchmark component:

1. an executable HAL recipe produces a candidate pool (L1/L2/L3 describes
   only this retrieval recipe); and
2. humans label every frozen candidate for a property HAL does not encode.

This script never invents labels. It freezes exactly eight candidates per item,
keeps ``gold_docids`` null, and writes an explicit candidate-level annotation
schema. L2/L3 pools are built from independently generated Class-O recipes, so
their depth is real rather than a human-label loop relabelled as L3.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from halbench.core import budget, oracle_steps
from halbench.core import time_regimes as vtime
from halbench.core.panel_io import load_panel
from halbench.core.schema import SYSTEM_PROMPT_ID
from halbench.generation.question_policy import clean_question, topic_fr
from halbench.paths import REPO_ROOT

MIN_POOL_SIZE = 6
POOL_SIZE = 8
SELECTION_SEED = "halbench-classh-pools"

# Direct, one-shot HAL pools.  The four gender items are an exploratory
# auxiliary addition on top of the balanced 60/60/60 H core.  They require
# public evidence and never permit inference from a name or photograph.
DIRECT_L1_QUOTAS = {
    "class_h_relevance": 12,
    "class_h_contribution": 12,
    "class_h_application": 12,
    "class_h_language": 8,
    "class_h_venue_identity": 8,
    "class_h_seniority": 8,
    "class_h_gender": 4,
}

# Orthogonally cross human judgment type with HAL retrieval depth. One source
# recipe is used once at each level; no duplicated source pool is counted as a
# new item merely because the annotation question changed.
WRAPPED_QUOTAS = {
    "class_h_relevance": 12,
    "class_h_contribution": 12,
    "class_h_application": 12,
    "class_h_language": 12,
    "class_h_artifact": 12,
}

APPLICATIONS = [
    ("healthcare", "a healthcare or biomedical problem",
     "un problème médical ou biomédical"),
    ("robotics", "a robotics or autonomous-systems problem",
     "un problème de robotique ou de systèmes autonomes"),
    ("finance", "a finance or economics problem",
     "un problème financier ou économique"),
    ("security", "a cybersecurity problem", "un problème de cybersécurité"),
]

NLP_TOPICS = {
    "machine translation", "named entity recognition", "speech recognition",
    "sentiment analysis", "question answering", "part-of-speech tagging",
    "dependency parsing", "morphological analysis", "text summarization",
    "language identification", "coreference resolution", "word embedding",
}

_IGNORED_SEMANTIC_SLOTS = {
    "struct_ids", "struct_ids_a", "struct_ids_b", "window", "y0", "y1",
    "earlier", "recent", "peak_year", "n_venue_forms", "n_authors",
    "n_cohort", "source_item_id", "source_family", "annotation_family",
}


def _rank(*parts: object) -> str:
    payload = "\0".join(str(x) for x in (SELECTION_SEED, *parts))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _semantic_unit(item: dict[str, Any]) -> str:
    slots = {
        k: v for k, v in (item.get("slots") or {}).items()
        if k not in _IGNORED_SEMANTIC_SLOTS and not k.startswith("n_")
    }
    return json.dumps({"family": item["family"], "slots": slots},
                      sort_keys=True, ensure_ascii=False)


def _sample_keys(keys: list[Any], item_id: str) -> list[str]:
    unique = sorted({str(k) for k in keys})
    if len(unique) < MIN_POOL_SIZE:
        raise ValueError(
            f"{item_id}: candidate pool has {len(unique)} keys; needs at least "
            f"{MIN_POOL_SIZE}")
    take = min(POOL_SIZE, len(unique))
    return sorted(unique, key=lambda key: _rank(item_id, key))[:take]


def _candidate_steps(item: dict[str, Any]) -> list[dict[str, Any]]:
    steps = copy.deepcopy((item.get("oracle") or {}).get("steps") or [])
    steps = [s for s in steps if s.get("op") != "human_label"]
    if not steps:
        raise ValueError(f"{item['item_id']}: no executable candidate steps")
    return steps


def _variant(item_id: str) -> int:
    return int(_rank(item_id, "wording")[:8], 16) % 4


def _binary_spec(positive: str, negative: str, *, evidence: str) -> dict:
    return {
        "schema_version": "halbench-h-annotation-v1",
        "unit": "candidate",
        "task_type": "binary_with_unknown",
        "labels": [positive, negative, "unknown"],
        "positive_label": positive,
        "negative_label": negative,
        "unknown_label": "unknown",
        "unknown_policy": "separate_scored_class",
        "minimum_annotators": 2,
        "adjudication_required": True,
        "evidence_required": evidence,
        "primary_metric": "candidate_macro_f1",
        "secondary_metrics": ["candidate_micro_f1", "exact_item_match",
                              "prediction_coverage"],
    }


def annotation_spec(family: str, slots: dict[str, Any]) -> dict:
    if family == "class_h_relevance":
        return _binary_spec(
            "relevant", "not_relevant",
            evidence="title/abstract passage or full-text passage")
    if family == "class_h_contribution":
        return _binary_spec(
            "introduces_new_resource", "does_not_introduce_new_resource",
            evidence="paper passage describing the contribution")
    if family == "class_h_application":
        domain = slots["application_domain"]
        return _binary_spec(
            f"targets_{domain}", f"does_not_target_{domain}",
            evidence="title/abstract or paper passage establishing application")
    if family == "class_h_language":
        return _binary_spec(
            "non_english_primary", "english_only_or_language_independent",
            evidence="paper passage naming the language(s) studied")
    if family == "class_h_artifact":
        return _binary_spec(
            "own_artifact_released", "no_own_artifact_released",
            evidence="paper or project URL for the authors' own code/data/model")
    if family == "class_h_seniority":
        return _binary_spec(
            "senior", "not_senior",
            evidence="dated public institutional, CNRS/Inria, or IdRef source")
    if family == "class_h_gender":
        spec = _binary_spec(
            "woman", "not_woman",
            evidence=("explicit self-identification or a reliable public "
                      "professional/institutional source; never a name or photograph"))
        spec["sensitive_attribute_policy"] = (
            "Do not infer gender from a name, photograph, voice, nationality, or "
            "statistical model. Use unknown when identity or explicit evidence is "
            "ambiguous.")
        return spec
    if family == "class_h_venue_identity":
        return {
            "schema_version": "halbench-h-annotation-v1",
            "unit": "candidate",
            "task_type": "multiclass",
            "labels": ["main_venue", "satellite_or_workshop",
                       "different_event", "unknown"],
            "unknown_label": "unknown",
            "unknown_policy": "separate_scored_class",
            "minimum_annotators": 2,
            "adjudication_required": True,
            "evidence_required": "official event page or proceedings record",
            "primary_metric": "candidate_macro_f1",
            "secondary_metrics": ["candidate_micro_f1", "exact_item_match",
                                  "prediction_coverage"],
        }
    raise ValueError(f"no annotation schema for {family}")


def _judgment_text(family: str, slots: dict[str, Any],
                   original: dict[str, Any] | None = None) -> tuple[str, str]:
    topic = slots.get("topic")
    if family == "class_h_relevance":
        sense = ((original or {}).get("gold_derived") or {}).get(
            "intended_sense") or f"the intended research sense of {topic}"
        if topic == "transformer":
            relevance_fr = (
                "indiquer s'il traite réellement de l'architecture neuronale "
                "Transformer fondée sur l'auto-attention, et non d'un transformateur "
                "électrique ni d'une simple occurrence textuelle")
        elif topic == "attention":
            relevance_fr = (
                "indiquer s'il traite réellement du mécanisme d'attention neuronal, "
                "et non de l'attention cognitive ou clinique ni d'une simple "
                "occurrence textuelle")
        else:
            relevance_fr = (
                f"indiquer s'il porte réellement sur {topic_fr(topic)}, et non sur "
                "une simple occurrence textuelle")
        return (
            f"label whether it is substantively about {topic} ({sense}), not "
            "merely a string match",
            relevance_fr)
    if family == "class_h_contribution":
        return (
            "label whether it introduces a new dataset, benchmark, or shared "
            "task rather than only using an existing resource",
            "indiquer s'il introduit un nouveau jeu de données, benchmark ou "
            "tâche partagée, plutôt que d'utiliser une ressource existante")
    if family == "class_h_application":
        domain = slots["application_domain"]
        desc = next(en for key, en, _fr in APPLICATIONS if key == domain)
        fr_desc = next(fr for key, _en, fr in APPLICATIONS if key == domain)
        return (f"label whether it applies its method to {desc}",
                f"indiquer s'il applique sa méthode à {fr_desc}")
    if family == "class_h_language":
        return (
            "label whether a language other than English is its primary object "
            "of study (not merely the language in which the paper is written)",
            "indiquer si une langue autre que l'anglais est son objet d'étude "
            "principal, et non simplement la langue de rédaction")
    if family == "class_h_artifact":
        return (
            "label whether the authors release their own code, data, trained "
            "model, or benchmark artifact, rather than only linking to others",
            "indiquer si les auteurs publient leur propre code, jeu de données, "
            "modèle entraîné ou ressource d'évaluation, plutôt que de "
            "seulement renvoyer vers les ressources d'autres personnes")
    if family == "class_h_seniority":
        return (
            "label whether the researcher held a senior position at the "
            "benchmark reference date: Directeur/Directrice de Recherche "
            "(CNRS/Inria) or full or "
            "associate Professor",
            "indiquer si la personne occupait, à la date de référence du "
            "benchmark, un poste de directeur ou directrice de recherche "
            "(CNRS/Inria), de professeur ou de maître de conférences")
    if family == "class_h_gender":
        return (
            "label whether reliable explicit public evidence identifies the "
            "researcher as a woman; use unknown rather than inferring from a "
            "name or photograph",
            "indiquer si une source publique fiable et explicite identifie la "
            "personne comme une femme ; choisir « inconnu » plutôt que de "
            "l'inférer à partir d'un nom ou d'une photographie")
    if family == "class_h_venue_identity":
        acronym = slots.get("acronym", "the named venue")
        return (
            f"classify it as the main {acronym} venue, a satellite/workshop, a "
            "different event sharing the acronym, or unknown",
            f"le classer comme conférence {acronym} principale, satellite/atelier, "
            "autre événement homonyme, ou inconnu")
    raise ValueError(f"no judgment text for {family}")


def _direct_questions(item: dict[str, Any]) -> tuple[str, str]:
    family = item["family"]
    slots = item.get("slots") or {}
    en_task, fr_task = _judgment_text(family, slots, item)
    y0, y1 = slots.get("y0"), slots.get("y1")
    topic = slots.get("topic")
    if family == "class_h_venue_identity":
        source_en = (f"conference-title strings recorded in HAL during {y0}–{y1} "
                     f"that contain {slots.get('acronym')}")
        source_fr = (f"intitulés de conférence enregistrés dans HAL entre "
                     f"{y0} et {y1} "
                     f"contenant {slots.get('acronym')}")
    elif family in {"class_h_seniority", "class_h_gender"}:
        source_en = (f"the authors with the most conference papers about "
                     f"{topic} during {y0}–{y1}")
        source_fr = (f"auteurs ayant publié le plus de communications sur "
                     f"{topic_fr(topic)} entre {y0} et {y1}")
    else:
        source_en = (f"conference papers presented at events held in France "
                     f"during {y0}–{y1} whose title or keywords contain the "
                     f"exact phrase “{topic}”")
        source_fr = (f"communications présentées en France entre {y0} et {y1}, "
                     f"repérées par l'expression exacte « {topic} » dans leur "
                     f"titre ou leurs mots-clés")
    sample_en = f"The released candidate list contains {POOL_SIZE} entries."
    sample_fr = f"La liste de candidats publiée en contient {POOL_SIZE}."
    variants = [
        (f"Start with {source_en}. {sample_en} For each candidate, {en_task}.",
         f"Partez des {source_fr}. {sample_fr} Pour chaque candidat, veuillez "
         f"{fr_task}."),
        (f"For each of the {POOL_SIZE} frozen candidates, {en_task}. They were "
         f"sampled from {source_en}.",
         f"Pour chacun des {POOL_SIZE} candidats figés, veuillez {fr_task}. Ils "
         f"proviennent des {source_fr}."),
        (f"Using {source_en} as the HAL pool, apply the released sample. "
         f"Then, candidate by candidate, {en_task}. {sample_en}",
         f"En prenant comme pool HAL les {source_fr}, appliquez l'échantillon "
         f"publié puis, candidat par candidat, veuillez {fr_task}. {sample_fr}"),
        (f"Build the candidate pool from {source_en}; only the {POOL_SIZE} "
         f"released candidates are annotated. For every one, {en_task}.",
         f"Construire le pool à partir des {source_fr} ; seuls les {POOL_SIZE} "
         f"candidats publiés sont annotés. Pour chacun, veuillez {fr_task}."),
    ]
    en, fr = variants[_variant(item["item_id"])]
    return clean_question(en, "en"), clean_question(fr, "fr")


def _render_source_questions(source: dict[str, Any]) -> tuple[str, str]:
    """Return the reviewed bilingual wording of an O candidate-pool rule."""
    # Import lazily to avoid coupling the generator import graph at module load.
    from halbench.panel.make_natural import template as render_source
    rendered_source = render_source(source)
    if rendered_source is None:
        source_en = source["question_en"]
        source_fr = source.get("question_fr") or source_en
    else:
        source_en, source_fr = rendered_source
    return clean_question(source_en, "en"), clean_question(source_fr, "fr")


def _choose_direct(items: list[dict[str, Any]], family: str,
                   n: int) -> list[dict[str, Any]]:
    pool = [i for i in items if i.get("family") == family
            and len(i.get("pool_keys") or []) >= POOL_SIZE]
    pool.sort(key=lambda i: _rank("direct", family, i["item_id"]))
    chosen: list[dict[str, Any]] = []
    used_units: collections.Counter[str] = collections.Counter()
    used_topics: collections.Counter[str] = collections.Counter()
    for max_per_unit in (1, 2):
        for item in pool:
            if item in chosen:
                continue
            unit = _semantic_unit(item)
            topic = str((item.get("slots") or {}).get("topic") or "")
            if (used_units[unit] >= max_per_unit
                    or (topic and used_topics[topic] >= 3)):
                continue
            chosen.append(item)
            used_units[unit] += 1
            if topic:
                used_topics[topic] += 1
            if len(chosen) == n:
                return chosen
    raise ValueError(f"H-L1 {family}: {len(chosen)} capped-diverse pools available; needs {n}")


def freeze_direct(item: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(item)
    original = list(out.get("pool_keys") or [])
    pool = _sample_keys(original, out["item_id"])
    oracle = out["oracle"]
    oracle["candidate_steps"] = _candidate_steps(out)
    oracle["candidate_selection"] = {
        "method": "sha256_lowest",
        "seed": f"{SELECTION_SEED}\\0{out['item_id']}",
        "take": POOL_SIZE,
        "source_pool_size": len(set(map(str, original))),
    }
    oracle.setdefault("resolved", {})["source_pool_size"] = len(set(map(str, original)))
    oracle["resolved"]["pool_size"] = POOL_SIZE
    gd = out.setdefault("gold_derived", {})
    gd["source_pool_size"] = len(set(map(str, original)))
    gd["pool_size"] = POOL_SIZE
    gd["labels_status"] = "pending_human_annotation"
    out["pool_keys"] = pool
    out["labels_v1"] = None
    out["gold_docids"] = None
    out["item_class"] = "H"
    out["scorable"] = False
    out["annotation_spec"] = annotation_spec(out["family"], out.get("slots") or {})
    out["candidate_key_type"] = (
        "author_name" if out["family"] in {
            "class_h_seniority", "class_h_gender"} else
        "venue_form" if out["family"] == "class_h_venue_identity" else "docid")
    out["question_en"], out["question_fr"] = _direct_questions(out)
    out["surface_form_variant"] = f"h-{_variant(out['item_id'])}"
    out["oracle_steps"] = oracle_steps.classify(out)
    if out["oracle_steps"] != "L1":
        raise ValueError(f"{out['item_id']}: direct H pool is not L1")
    return out


def _eligible_source(item: dict[str, Any], level: str, family: str) -> bool:
    if item.get("item_class", "O") != "O" or item.get("scorable") is False:
        return False
    if (item.get("gold_docids") is None
            or len(item["gold_docids"]) < MIN_POOL_SIZE):
        return False
    if item.get("family") == "negative" or oracle_steps.classify(item) != level:
        return False
    if item.get("n_api_calls", 0) > budget.ceiling_for(level):
        return False
    # Class-H pools are frozen on their reviewed source recipes. New Class-O
    # temporal variants must not silently replace them.
    if not vtime.is_legacy_h_source(item):
        return False
    topic = (item.get("slots") or {}).get("topic")
    if family == "class_h_relevance" and not topic:
        return False
    if family == "class_h_language" and topic not in NLP_TOPICS:
        return False
    return True



def entity_labs(item: dict[str, Any]) -> set[str]:
    slots = item.get("slots") or {}
    return {str(slots[k]) for k in ("lab", "lab_a", "lab_b")
            if slots.get(k)}


def _select_wrapped_sources(items: list[dict[str, Any]], level: str
                            ) -> dict[str, list[dict[str, Any]]]:
    selected: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    used_ids: set[str] = set()
    used_units: collections.Counter[str] = collections.Counter()
    used_source_families: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter)
    used_topics: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter)
    used_labs: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter)
    used_venues: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter)
    # Allocate the restricted judgments first, then the generic ones.
    order = ["class_h_language", "class_h_relevance", "class_h_contribution",
             "class_h_application", "class_h_artifact"]
    for family in order:
        need = WRAPPED_QUOTAS[family]
        while len(selected[family]) < need:
            pool = []
            for i in items:
                slots = i.get("slots") or {}
                labs = {str(slots[k]) for k in ("lab", "lab_a", "lab_b")
                        if slots.get(k)}
                venue = str(slots.get("venue") or "")
                topic = str(slots.get("topic") or "")
                if (i["item_id"] not in used_ids
                        and used_units[_semantic_unit(i)] < 2
                        and (not topic or used_topics[family][topic] < 3)
                        and all(used_labs[family][lab] < 2 for lab in labs)
                        and (not venue or used_venues[family][venue] < 3)
                        and _eligible_source(i, level, family)):
                    pool.append(i)
            if not pool:
                raise ValueError(
                    f"H-{level} {family}: only {len(selected[family])}/{need} "
                    "unique source recipes available")
            def key(i: dict[str, Any]):
                topic = (i.get("slots") or {}).get("topic") or ""
                return (used_source_families[family][i["family"]],
                        used_topics[family][topic] if topic else 0,
                        max((used_labs[family][lab] for lab in
                             entity_labs(i)), default=0),
                        used_venues[family][str((i.get("slots") or {}).get("venue") or "")],
                        _rank("wrapped", level, family, i["item_id"]))
            pick = min(pool, key=key)
            selected[family].append(pick)
            used_ids.add(pick["item_id"])
            used_units[_semantic_unit(pick)] += 1
            used_source_families[family][pick["family"]] += 1
            pick_slots = pick.get("slots") or {}
            topic = str(pick_slots.get("topic") or "")
            if topic:
                used_topics[family][topic] += 1
            for lab in entity_labs(pick):
                used_labs[family][lab] += 1
            venue = str(pick_slots.get("venue") or "")
            if venue:
                used_venues[family][venue] += 1
    return selected


def _wrapped_questions(source: dict[str, Any], family: str,
                       slots: dict[str, Any], item_id: str,
                       pool_size: int) -> tuple[str, str]:
    en_task, fr_task = _judgment_text(family, slots)
    # Reuse the reviewed family renderer instead of embedding old generator
    # prose (which may contain field names or unaccented French).
    source_en, source_fr = _render_source_questions(source)
    sample_en = (f"Use the papers returned by that rule as the candidate pool; "
                 f"the released list contains {pool_size}.")
    sample_fr = (f"Utilisez les articles renvoyés par cette règle comme candidats ; "
                 f"la liste publiée en contient {pool_size}.")
    variants = [
        (f"First execute this HAL candidate-pool rule: “{source_en}” {sample_en} "
         f"For each retained paper, {en_task}.",
         f"Exécuter d'abord cette règle de pool HAL : « {source_fr} » {sample_fr} "
         f"Pour chaque article retenu, veuillez {fr_task}."),
        (f"For every frozen candidate, {en_task}. The candidates come from this "
         f"HAL rule: “{source_en}” {sample_en}",
         f"Pour chaque candidat figé, veuillez {fr_task}. Les candidats proviennent de "
         f"cette règle HAL : « {source_fr} » {sample_fr}"),
        (f"Build a HAL pool using the following rule, treating the papers it "
         f"returns—not the requested count—as candidates: “{source_en}” "
         f"{sample_en} Then, for each candidate, {en_task}.",
         f"Construisez un pool HAL avec la règle suivante et utilisez les "
         f"articles renvoyés comme candidats : « {source_fr} » {sample_fr} "
         f"Puis, pour chaque candidat, veuillez {fr_task}."),
        (f"Candidate retrieval follows this rule: “{source_en}” {sample_en} "
         f"Candidate judgment is separate from HAL: {en_task}.",
         f"La recherche des candidats suit cette règle : « {source_fr} » "
         f"{sample_fr} Le jugement, distinct de HAL, consiste à {fr_task}."),
    ]
    en, fr = variants[_variant(item_id)]
    return clean_question(en, "en"), clean_question(fr, "fr")


def wrap_source(source: dict[str, Any], level: str, family: str) -> dict[str, Any]:
    suffix = family.removeprefix("class_h_").replace("_", "-")
    digest = hashlib.sha256(source["item_id"].encode("utf-8")).hexdigest()[:12]
    item_id = f"classh-{level.lower()}-{suffix}-{digest}-idsheld-semantic"
    slots = copy.deepcopy(source.get("slots") or {})
    if family == "class_h_application":
        domain, _en, _fr = APPLICATIONS[int(_rank(item_id, "domain")[:8], 16)
                                        % len(APPLICATIONS)]
        slots["application_domain"] = domain
    slots.update({"source_item_id": source["item_id"],
                  "source_family": source["family"],
                  "annotation_family": family})
    pool = _sample_keys(source["gold_docids"], item_id)
    steps = copy.deepcopy((source.get("oracle") or {}).get("steps") or [])
    if not steps:
        raise ValueError(f"{source['item_id']}: wrapped source has no steps")
    oracle = {
        "kind": "pool",
        "pool_query": {"source_item_id": source["item_id"],
                       "source_oracle": copy.deepcopy(source["oracle"])},
        "candidate_steps": steps,
        "steps": steps + [{"consumes": [steps[-1].get("produces", "docids")],
                           "produces": "labels", "op": "human_label",
                           "loop_over_result": True,
                           "note": "candidate judgment is not encoded in HAL"}],
        "candidate_selection": {
            "method": "sha256_lowest",
            "seed": f"{SELECTION_SEED}\\0{item_id}",
            "take": len(pool),
            "source_pool_size": len(set(source["gold_docids"])),
        },
        "resolved": {"source_item_id": source["item_id"],
                     "source_family": source["family"],
                     "source_pool_size": len(set(source["gold_docids"])),
                     "pool_size": len(pool)},
    }
    source_en, source_fr = _render_source_questions(source)
    en, fr = _wrapped_questions(source, family, slots, item_id, len(pool))
    spec = annotation_spec(family, slots)
    out = {
        "item_id": item_id,
        "family": family,
        "item_class": "H",
        "scorable": False,
        "system_prompt_id": source.get("system_prompt_id", SYSTEM_PROMPT_ID),
        "struct_ids_disclosed": False,
        "lab_disclosure_mode": "semantic",
        "question_en": en,
        "question_fr": fr,
        "candidate_pool_question_en": source_en,
        "candidate_pool_question_fr": source_fr,
        "oracle": oracle,
        "gold_docids": None,
        "gold_derived": {
            "labels_status": "pending_human_annotation",
            "pool_size": len(pool),
            "source_pool_size": len(set(source["gold_docids"])),
            "why_not_oracle_derivable": (
                "the candidate list is HAL-derived, but the requested semantic "
                "property is not a HAL field and requires human evidence"),
            "labelling_requirements": [
                "label every frozen candidate; an omitted label is missing, not negative",
                "permit and score unknown",
                "use at least two independent annotators and adjudicate disagreements",
                "do not use an LLM to create the gold labels"],
        },
        "n_api_calls": source["n_api_calls"],
        "n_ref_joins": source["n_ref_joins"],
        "difficulty": source.get("difficulty"),
        "ref_versions": copy.deepcopy(source.get("ref_versions") or {}),
        "anchor": source.get("anchor"),
        "slots": slots,
        "oracle_steps": level,
        "answerable_without_refs": source.get("answerable_without_refs", False),
        "labels_v1": None,
        "pool_keys": pool,
        "candidate_key_type": "docid",
        "annotation_spec": spec,
        "source_item_id": source["item_id"],
        "source_family": source["family"],
        "surface_form_variant": f"h-{_variant(item_id)}",
    }
    got = oracle_steps.classify(out)
    if got != level:
        raise ValueError(f"{item_id}: expected {level}, classifier returned {got}")
    return out


def prepare(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    class_o = [copy.deepcopy(i) for i in items
               if i.get("item_class", "O") == "O"
               and i.get("scorable") is not False]
    old_h = [i for i in items if i.get("item_class") == "H"
             or i.get("scorable") is False]
    direct: list[dict[str, Any]] = []
    for family, n in DIRECT_L1_QUOTAS.items():
        direct.extend(freeze_direct(i) for i in _choose_direct(old_h, family, n))

    wrapped: list[dict[str, Any]] = []
    for level in ("L2", "L3"):
        selected = _select_wrapped_sources(class_o, level)
        for family in WRAPPED_QUOTAS:
            wrapped.extend(wrap_source(source, level, family)
                           for source in selected[family])

    out = class_o + direct + wrapped
    ids = [i["item_id"] for i in out]
    duplicates = [iid for iid, n in collections.Counter(ids).items() if n > 1]
    if duplicates:
        raise ValueError(f"duplicate ids after H preparation: {duplicates[:5]}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--out", default=None,
                    help="output panel; defaults to replacing --panel atomically")
    args = ap.parse_args()
    source = Path(args.panel)
    if not source.is_absolute():
        source = REPO_ROOT / source
    meta, items = load_panel(source)
    prepared = prepare(items)
    counts = collections.Counter(
        (i.get("item_class", "O"), oracle_steps.classify(i)) for i in prepared)
    meta = copy.deepcopy(meta)
    meta["class_h_candidate_pool"] = {
        "version": "halbench-h-annotation-v1",
        "selection_seed": SELECTION_SEED,
        "pool_size_per_item": POOL_SIZE,
        "minimum_annotators": 2,
        "labels_status": "pending_human_annotation",
        "warning": "pending candidates are never interpreted as negative labels",
    }
    target = Path(args.out) if args.out else source
    if not target.is_absolute():
        target = REPO_ROOT / target
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        for item in prepared:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    tmp.replace(target)
    h = [i for i in prepared if i.get("item_class") == "H"]
    print(f"wrote {target}: {len(prepared)} candidates, {len(h)} Class H")
    print("  by class/level:", dict(sorted(counts.items())))
    print("  H families:", dict(collections.Counter(i["family"] for i in h)))
    print("  annotation decisions:", sum(len(i["pool_keys"]) for i in h))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
