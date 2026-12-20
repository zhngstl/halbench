#!/usr/bin/env python3
"""Build a NATURAL-phrasing sibling of an item panel. GOLD AND ORACLE ARE NEVER
TOUCHED -- only question_en / question_fr.

WHY EVERY FAMILY IS REWRITTEN
-----------------------------
A rewrite restricted to the 6 topic/chain families leaves ~95% of items
byte-identical between the panel and its "natural" sibling, so any observed
"naturalness effect" would be dominated by run-to-run noise on identical
questions. This script rewrites every family.

THE MANIPULATION IS REGISTER, NOT GLOBAL BOILERPLATE
---------------------------------------------
A genuinely human question ("papers at top AI venues recently") is
UNDERSPECIFIED and has no unique docid set, so it cannot be scored. Maximising
naturalness would confound phrasing with specification completeness. Every
rewrite here preserves item-specific operational content -- entities, years and
the literal topic keyword -- while leaving exact-topic matching, global
identity, thesis-director, cutoff and answer-format rules in the system prompt.

TWO STRATEGIES, CHOSEN PER FAMILY
----------------------------------
* TEMPLATE rebuild, where `slots` fully determines the sentence.
* SUBSTITUTION, for the class_h families, whose questions carry per-item prose
  that is NOT in slots -- e.g. class_h_relevance's sense gloss ("NOT an
  electrical/power transformer") and class_h_venue_identity's "This acronym is
  not in the CORE ranking file." A template rebuild would silently drop those.

Entity surface forms are lifted from the ORIGINAL question, never rebuilt from
slots: `slots.lab_b` is "LORIA" but the rendered question says "LORIA
(Vandoeuvre-lès-Nancy)", and that commune is load-bearing -- LORIA has national
homonyms, so dropping it makes the question ambiguous.

    uv run python -m halbench.panel.make_natural --panel data/halbench_structural.jsonl \
        --out data/rebuild_panel.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys

from halbench.core.panel_io import load_panel
from halbench.core.schema import ANCHOR_PROSE_EN, ANCHOR_PROSE_FR
from halbench.generation.question_policy import (
    apply_class_o_topic_policy,
    clean_question,
    exact_topic_en,
    exact_topic_fr,
    topic_fr,  # noqa: E402
)
from halbench.paths import REPO_ROOT

A_EN, A_FR = ANCHOR_PROSE_EN, ANCHOR_PROSE_FR

# Natural-register forms of the three recurring caveats. Same information,
# fewer words. The 6 topic/chain families keep a fixed, byte-stable wording so
# results on them stay comparable across panel rebuilds.
ID_EN = "Match authors by the name on the deposit; homonyms are not resolved."
ID_FR = ("Les auteurs sont identifiés par leur nom sur le dépôt ; les homonymes "
         "ne sont pas distingués.")
DIR_EN = ("Only count a thesis if HAL records this person as one of its directors "
          "(director_s); HAL lists the official directeur de these, an HDR holder, "
          "so a co-supervisor who was never recorded will not show up.")
DIR_FR = ("Ne comptez une thèse que si HAL enregistre cette personne parmi ses "
          "directeurs (director_s) ; HAL retient le directeur officiel (titulaire "
          "d'une HDR), donc un co-encadrant non enregistré n'y figurera pas.")


def tn_en(t): return exact_topic_en(t)
def tn_fr(t): return exact_topic_fr(t)


# ---------------------------------------------------------------------------
# Entity surface forms, lifted from the original question
# ---------------------------------------------------------------------------

def rendered(q: str, name: str | None) -> str | None:
    """The exact surface form the generator used, including any parenthetical.

    Covers BOTH disambiguation modes: the city qualifier that
    `generate.lab_city_qualifier` adds for a lab whose acronym has a national
    homonym ("LORIA (Vandoeuvre-lès-Nancy)"), and the disclosed-id mode
    ("IRISA (structId_i 2494, 105128 or 490899)"). Rebuilding either from
    `slots` would drop it.
    """
    if not name:
        return name
    m = re.search(r"\b" + re.escape(name) + r"\b\s*\(([^)]{1,90})\)", q)
    return f"{name} ({m.group(1)})" if m else name


def wants_winner(q: str) -> bool:
    """Does this question explicitly ask which side wins?

    compare_labs and compare_windows each ship three paraphrase variants: two
    request the winner in different words, one asks only for both counts. The
    scorer needs winner_correct AND both_counts_exact either way, but the
    natural rewrite must not ADD the request where the original lacked it (that
    would hand the natural condition an advantage) nor drop it where it exists.
    """
    return any(k in q.lower() for k in ("higher", "leads", "stronger"))


def labs_prose(q: str, labs: list[str], conj: str = "and") -> str:
    r = [rendered(q, x) for x in labs]
    if len(r) == 1:
        return r[0]
    return ", ".join(r[:-1]) + f" {conj} " + r[-1]


def indefinite_en(text: str) -> str:
    return "an" if text[:1].lower() in "aeiou" else "a"


# ---------------------------------------------------------------------------
# TEMPLATE families
# ---------------------------------------------------------------------------

def template(item) -> tuple[str, str] | None:
    """(en, fr) rewrite, or None if this family is not template-rebuilt."""
    f = item["family"]
    s = item.get("slots") or {}
    q, qf = item["question_en"], item.get("question_fr") or ""
    t = s.get("topic")
    tf = topic_fr(t)
    lab = rendered(q, s.get("lab"))
    ven = s.get("venue") or s.get("venue_literal")
    y0, y1 = s.get("y0"), s.get("y1")

    # ---- the 6 topic/chain families: fixed, byte-stable wording ---------
    if f == "topic_top_author" and t:
        return (f"Who published the most conference papers on {t} between {y0} and "
                f"{y1}? Once you've found that author, list all of their conference "
                f"papers from the same period, on any topic, and give the total. "
                f"{tn_en(t)} {ID_EN} {A_EN}",
                f"Qui a publié le plus de communications sur {tf} entre {y0} et {y1} ? "
                f"Une fois cet auteur trouvé, listez toutes ses communications de la "
                f"même période, tous thèmes confondus, et indiquez-en le nombre total. "
                f"{tn_fr(t)} {ID_FR} {A_FR}")
    if f == "topic_top_lab" and t:
        return (f"Which French laboratory published the most conference papers on {t} "
                f"between {y0} and {y1}? List that laboratory's conference papers "
                f"on the topic and give the total. {tn_en(t)} {A_EN}",
                f"Quel laboratoire français a publié le plus de communications sur "
                f"{tf} entre {y0} et {y1} ? Listez ses communications sur ce thème "
                f"et indiquez-en le nombre total. {tn_fr(t)} "
                f"{A_FR}")
    if f == "topic_no_collab" and t:
        n = s.get("n_cohort", 8)
        return (f"Take the {n} next most prolific authors on {t} between {y0} and "
                f"{y1}, after the single most prolific one. Which of them have never "
                f"co-authored a {t} paper with that top author? List those authors' "
                f"conference papers on the topic and give the total. Only "
                f"count authors with at least two papers on the topic. {tn_en(t)} "
                f"{ID_EN} {A_EN}",
                f"Prenez les {n} auteurs les plus prolifiques sur {tf} entre {y0} et "
                f"{y1}, après le tout premier. Lesquels n'ont jamais co-signé un "
                f"article sur {tf} avec ce premier auteur ? Listez leurs communications "
                f"sur le thème et indiquez-en le nombre total. Ne considérez que les "
                f"auteurs ayant au moins deux articles sur le thème. {tn_fr(t)} "
                f"{ID_FR} {A_FR}")
    if f == "topic_lab_outsiders" and t and lab:
        return (f"Look at the authors who have at least two of {lab}'s conference "
                f"papers on {t} between {y0} and {y1}. Which of them also published on "
                f"{t} in that period under an affiliation other than {lab}? List those "
                f"authors' {lab} papers on the topic and give the total. "
                f"{tn_en(t)} {ID_EN} {A_EN}",
                f"Considérez les auteurs ayant au moins deux communications du "
                f"laboratoire {lab} sur {tf} entre {y0} et {y1}. Lesquels ont aussi "
                f"publié sur {tf} durant "
                f"cette période sous une affiliation autre que {lab} ? Donnez les "
                f"communications {lab} de ces auteurs sur le thème et indiquez-en "
                f"le nombre total. {tn_fr(t)} {ID_FR} {A_FR}")
    if f == "author_multi_affil" and lab and ven:
        return (f"Among the authors with at least two of {lab}'s papers at {ven} "
                f"between {y0} and {y1}, which also appear on {indefinite_en(ven)} "
                f"{ven} paper in the "
                f"same period that isn't affiliated with {lab}? Give those authors' "
                f"{lab} {ven} papers and the total. {ID_EN} {A_EN}",
                f"Parmi les auteurs ayant au moins deux articles du laboratoire {lab} à {ven} "
                f"entre {y0} et {y1}, lesquels figurent aussi sur un article présenté à {ven} "
                f"de la même période non affilié à {lab} ? Donnez les articles {lab} à "
                f"{ven} de ces auteurs et indiquez-en le nombre total. {ID_FR} {A_FR}")
    if f == "chain_top_author" and lab and ven:
        return (f"Who was the most prolific author among {lab}'s papers at {ven} "
                f"between {y0} and {y1}? Then list every conference paper that author "
                f"published between {y0} and {y1}, at any venue and any affiliation, "
                f"and give the total. {ID_EN} {A_EN}",
                f"Qui est l'auteur le plus prolifique parmi les articles du laboratoire {lab} à "
                f"{ven} entre {y0} et {y1} ? Listez ensuite toutes ses communications "
                f"entre {y0} et {y1}, tous lieux et affiliations confondus, et "
                f"indiquez-en le nombre total. {ID_FR} {A_FR}")

    # ---- remaining template families -------------------------------------
    if f == "count" and lab and ven:
        return (f"How many of {lab}'s papers appeared at {ven} between {y0} and {y1}?",
                f"Combien d'articles du laboratoire {lab} sont parus à {ven} "
                f"entre {y0} et {y1} ?")

    if f == "collab":
        a, b = rendered(q, s.get("lab_a")), rendered(q, s.get("lab_b"))
        return (f"How many conference papers between {y0} and {y1} list both {a} and "
                f"{b} among their affiliations?",
                f"Combien de communications entre {y0} et {y1} associent les "
                f"laboratoires {a} et {b} parmi leurs affiliations ?")

    if f == "compare_labs":
        a, b = rendered(q, s.get("lab_a")), rendered(q, s.get("lab_b"))
        hi_en = " and say which one leads" if wants_winner(q) else ""
        hi_fr = " et dites lequel devance l'autre" if wants_winner(q) else ""
        return (f"Between {y0} and {y1}, did {a} or {b} publish more at venues ranked "
                f"A or A*? Give both counts{hi_en}.",
                f"Entre {y0} et {y1}, qui de {a} ou {b} a le plus publié dans des "
                f"conférences classées A ou A* ? Donnez les deux nombres{hi_fr}.")

    if f == "compare_windows" and lab and ven:
        wa, wb = s.get("window_a") or [y0, y0], s.get("window_b") or [y1, y1]
        hi_en = " and say which window is higher" if wants_winner(q) else ""
        hi_fr = " et dites quelle période est la plus élevée" if wants_winner(q) else ""
        return (f"Did {lab} publish more at {ven} in {wa[0]}-{wa[1]} than in "
                f"{wb[0]}-{wb[1]}? Give both counts{hi_en}.",
                f"{lab} a-t-il davantage publié à {ven} en {wa[0]}-{wa[1]} qu'en "
                f"{wb[0]}-{wb[1]} ? Donnez les deux nombres{hi_fr}.")

    if f == "ratio" and lab:
        return (f"Among {lab}'s conference papers from {y0} to {y1}, what fraction "
                f"appeared at a venue ranked A or A*?",
                f"Quelle fraction des communications du laboratoire {lab} entre "
                f"{y0} et {y1} est "
                f"parue dans une conférence classée A ou A* ?")

    if f == "ratio_b" and lab:
        rk = s.get("venue_rank", "B")
        return (f"Of {lab}'s conference papers between {y0} and {y1}, what fraction "
                f"were at a venue ranked {rk}?",
                f"Parmi les communications du laboratoire {lab} entre {y0} et {y1}, quelle "
                f"fraction est parue dans une conférence classée {rk} ?")

    if f == "negative" and lab and ven:
        shown = f"\"{ven}\"" if s.get("venue_literal") else ven
        return (f"How many conference papers did {lab} publish at {shown} between {y0} "
                f"and {y1}? If the answer is none, say so explicitly.",
                f"Combien de communications le laboratoire {lab} a-t-il publiées à "
                f"{shown} entre {y0} "
                f"et {y1} ? S’il n’y en a aucune, dites-le explicitement.")

    if f == "negative" and s.get("negative_kind") == "discovered_author_fabricated_venue":
        shown = s["venue_literal"]
        return (
            f"Who published the most conference papers on {t} between {y0} and "
            f"{y1}? Once you have identified that author, did they publish any "
            f"conference paper at “{shown}” during the same period? List any "
            f"matching papers; if there are none, say so explicitly. {tn_en(t)}",
            f"Qui a publié le plus de communications sur {tf} entre {y0} et {y1} ? "
            f"Une fois cet auteur identifié, a-t-il publié une communication à "
            f"« {shown} » durant la même période ? Listez les éventuelles "
            f"communications ; s’il n’y en a aucune, dites-le explicitement. "
            f"{tn_fr(t)}")

    if f == "negative" and s.get("negative_kind") == "author_cohort_fabricated_venue":
        shown = s["venue_literal"]
        minimum = s.get("min_papers", 3)
        return (
            f"Take every author with at least {minimum} conference papers on {t} "
            f"between {y0} and {y1}. Did any of them publish a paper at “{shown}” "
            f"during that period? List any matching papers; if there are none, "
            f"say so explicitly. {tn_en(t)}",
            f"Prenez tous les auteurs ayant au moins {minimum} communications sur "
            f"{tf} entre {y0} et {y1}. L'un d'eux a-t-il publié une communication "
            f"à « {shown} » durant cette période ? Listez les éventuelles "
            f"communications ; s’il n’y en a aucune, dites-le explicitement. "
            f"{tn_fr(t)}")

    if f == "cities" and ven:
        return (f"Where was {ven} held between {y0} and {y1}? List the cities shown "
                f"in HAL.",
                f"Où {ven} s'est-il tenu entre {y0} et {y1} ? Listez les villes, en "
                f"vous fondant sur les informations enregistrées dans HAL.")

    if f == "multilab_count" and s.get("labs"):
        ls = labs_prose(q, s["labs"])
        lsf = labs_prose(qf or q, s["labs"], conj="et")
        return (f"Between {y0} and {y1}, how many conference papers by {ls} appeared "
                f"at a top-tier artificial-intelligence or machine-learning "
                f"conference? Give the number of distinct papers, and the count per "
                f"laboratory.",
                f"Entre {y0} et {y1}, combien de communications de {lsf} sont parues "
                f"dans une conférence de premier plan en intelligence artificielle ou "
                f"en apprentissage automatique ? Donnez le nombre d'articles "
                f"distincts, ainsi que le compte par laboratoire.")

    if f == "topk_labs" and ven:
        k, yr = s.get("k"), s.get("year")
        return (f"Which {k} laboratories have the most {ven} {yr} papers in HAL? Rank "
                f"them with each one's paper count.",
                f"Quels {k} laboratoires ont le plus d'articles à {ven} {yr} dans HAL ? "
                f"Classez-les par nombre d'articles et précisez ce nombre.")

    if f == "topk_authors" and ven:
        k, reg = s.get("k"), s.get("region")
        return (f"Which {k} researchers at a laboratory in {reg} have the most {ven} "
                f"papers published between {y0} and {y1}? Rank them with their counts.",
                f"Quels {k} chercheurs d'un laboratoire en {reg} ont le plus d'articles "
                f"à {ven} publiés entre {y0} et {y1} ? Classez-les par nombre "
                f"d'articles et précisez ce nombre.")

    if f == "thesis_advisor_students":
        adv = s.get("advisor")
        return (f"Which doctoral theses defended between {y0} and {y1} were "
                f"directed by {adv}? Give the total. {DIR_EN} {A_EN}",
                f"Quelles thèses de doctorat soutenues entre {y0} et {y1} ont été "
                f"dirigées par {adv} ? Indiquez-en le nombre total. {DIR_FR} {A_FR}")

    if f == "thesis_top_advisor" and t:
        return (f"Who directed the most doctoral theses on {t}, defended between {y0} "
                f"and {y1}? Then list every thesis that person directed on {t} in that "
                f"period and give the total. {tn_en(t)} {DIR_EN} {A_EN}",
                f"Qui a dirigé le plus de thèses de doctorat sur {tf}, soutenues entre "
                f"{y0} et {y1} ? Listez ensuite toutes les thèses que cette personne a "
                f"dirigées sur {tf} durant cette période et indiquez-en le nombre total. "
                f"{tn_fr(t)} {DIR_FR} {A_FR}")

    if f == "topic_peak_year" and t:
        return (f"Between {y0} and {y1}, when did HAL record the most conference "
                f"papers on {t}? Give that peak year, then list its papers and "
                f"give the total. {tn_en(t)} {A_EN}",
                f"Entre {y0} et {y1}, quand HAL recense-t-il le plus de "
                f"communications sur {tf} ? Donnez cette année de pointe, puis listez "
                f"les articles correspondants et indiquez-en le nombre total. "
                f"{tn_fr(t)} {A_FR}")

    if f == "lab_venue_peak_year" and lab and ven:
        return (f"Between {y0} and {y1}, which year was {lab}'s busiest at {ven}? "
                f"List all of that lab's {ven} papers from the winning year and "
                f"give the total. {A_EN}",
                f"Entre {y0} et {y1}, quelle a été l'année la plus active de {lab} "
                f"à {ven} ? Listez tous ses articles de cette année et indiquez-en "
                f"le nombre total. {A_FR}")

    if f == "topic_lab_cross_period" and t and lab:
        earlier = s.get("earlier") or [y0, y0]
        recent = s.get("recent") or [y1, y1]
        minimum = s.get("min_papers", 2)
        return (f"Take every author with at least {minimum} of {lab}'s conference "
                f"papers on {t} in {recent[0]}-{recent[1]}. Which also published on "
                f"{t} in {earlier[0]}-{earlier[1]}, with any affiliation? Give their "
                f"recent {lab} papers and the total. {tn_en(t)} {ID_EN} {A_EN}",
                f"Prenez tous les auteurs ayant au moins {minimum} communications du "
                f"laboratoire {lab} sur {tf} entre {recent[0]} et {recent[1]}. Lesquels avaient aussi "
                f"publié sur {tf} entre {earlier[0]} et {earlier[1]}, quelle que soit "
                f"l'affiliation ? Listez leurs articles récents et indiquez-en le "
                f"nombre total. "
                f"{tn_fr(t)} {ID_FR} {A_FR}")

    if f == "topic_author_cross_period" and t:
        earlier = s.get("earlier") or [y0, y0]
        recent = s.get("recent") or [y1, y1]
        minimum = s.get("min_papers", 3)
        return (f"Among every author with at least {minimum} conference papers on "
                f"{t} in {recent[0]}-{recent[1]}, who had already published on that "
                f"topic in {earlier[0]}-{earlier[1]}? List their recent topic papers "
                f"and give the total. {tn_en(t)} {ID_EN} {A_EN}",
                f"Parmi tous les auteurs ayant au moins {minimum} communications sur "
                f"{tf} entre {recent[0]} et {recent[1]}, lesquels avaient déjà publié sur "
                f"ce thème entre {earlier[0]} et {earlier[1]} ? Listez leurs articles "
                f"récents et indiquez-en le nombre total. {tn_fr(t)} {ID_FR} {A_FR}")

    if f == "topic_author_cross_lab" and t:
        minimum = s.get("min_papers", 3)
        return (f"Consider every author with at least {minimum} conference papers on "
                f"{t} between {y0} and {y1}. Which appear with at least two different "
                f"registered French laboratories across those papers? Give their "
                f"topic papers and the total. {tn_en(t)} {ID_EN} {A_EN}",
                f"Considérez tous les auteurs ayant au moins {minimum} communications "
                f"sur {tf} entre {y0} et {y1}. Lesquels apparaissent avec au moins "
                f"deux laboratoires français enregistrés ? Donnez leurs articles sur "
                f"le thème et indiquez-en le nombre total. {tn_fr(t)} {ID_FR} {A_FR}")
    return None


# ---------------------------------------------------------------------------
# SUBSTITUTION families (class_h): register shift that cannot drop content
# ---------------------------------------------------------------------------

SUBS_EN: list[tuple[str, str]] = [
    (ANCHOR_PROSE_EN,
     ""),
    ("Authors are identified by the exact name string recorded on the deposit "
     "(authFullName_s); HAL has no complete author identifier, so homonyms and "
     "name variants are not resolved.",
     "Match authors by the name recorded on the deposit (authFullName_s); HAL has "
     "no complete author identifier, so homonyms and name variants are not resolved."),
    ("Which of them are actually ABOUT", "Which of them are really about"),
    ("Which of them INTRODUCE", "Which of them introduce"),
    ("as opposed to only using existing ones", "rather than just using existing ones"),
    ("Which of them apply the method to", "Which ones apply the method to"),
    ("Which of them study a language OTHER than English as their primary object of "
     "study", "Which ones take a language other than English as their main object "
     "of study"),
    ("which are women?", "which ones are women?"),
    ("which hold a SENIOR position", "which ones hold a senior position"),
    ("Classify each string as:", "Sort each string into one of:"),
    ("Group the papers by distinct real-world author.",
     "Group the papers by the distinct real-world people behind that name."),
    ("A current student typically appears as first author",
     "A current student usually appears as first author"),
    ("rather than merely mentioning the word?", "rather than just mentioning the word?"),
]

SUBS_FR: list[tuple[str, str]] = [
    (ANCHOR_PROSE_FR,
     ""),
    ("Les communications suivantes", "Ces communications"),
    ("Les articles suivants", "Ces articles"),
    ("Lesquelles portent réellement sur", "Lesquelles portent vraiment sur"),
    ("plutôt que de simplement mentionner le terme",
     "plutôt que de seulement mentionner le terme"),
    ("Les auteurs sont identifiés par le nom exact enregistré sur le dépôt",
     "Les auteurs sont repérés par le nom enregistré sur le dépôt"),
]


def substitute(text: str, subs: list[tuple[str, str]]) -> str:
    for a, b in subs:
        text = text.replace(a, b)
    return text


# ---------------------------------------------------------------------------
# Faithfulness
# ---------------------------------------------------------------------------

WORDNUM = {"two": "2", "three": "3", "four": "4", "five": "5",
           "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
           "eleven": "11", "twelve": "12", "thirty": "30",
           "deux": "2", "trois": "3", "huit": "8"}


def _norm_nums(s: str) -> set[str]:
    """Integers in the text, with spelled-out small numbers folded to digits.

    Needed because the natural register writes "at least two papers" where the
    original wrote "at least 2 papers"; a raw digit comparison would flag every
    correct rewrite.
    """
    low = s.lower()
    for w, d in WORDNUM.items():
        low = re.sub(r"\b" + w + r"\b", d, low)
    return set(re.findall(r"\d+", low))


def check(orig: str, new: str, entities: list[str]) -> list[str]:
    """What the rewrite must not have dropped. Returns a list of complaints."""
    # The policy deliberately drops global boilerplate. Compare only the
    # item-specific question that remains after that operation.
    orig = clean_question(orig)
    new = clean_question(new)
    bad: list[str] = []
    lost = _norm_nums(orig) - _norm_nums(new)
    if lost:
        bad.append(f"numbers dropped: {sorted(lost)}")
    for phrase in re.findall(r'"([^"]+)"', orig):
        if phrase.lower() not in new.lower():
            bad.append(f'quoted phrase dropped: "{phrase}"')
    for e in entities:
        # Only entities the ORIGINAL names can be "dropped" by the rewrite.
        # slots may carry entities the question deliberately withholds (e.g.
        # topk_authors lists the 10 region labs in slots but names none of them).
        if e and e.lower() in orig.lower() and e.lower() not in new.lower():
            bad.append(f"entity dropped: {e}")
    # Operational clauses: present in the rewrite iff present in the original.
    for marker, label in [("both counts", "both-counts request"),
                          ("per laboratory", "per-lab breakdown request"),
                          ("Rank them", "ranking request"),
                          ("explicitly", "explicit-zero request"),
                          ("mots-clés", "topic-match rule(fr)")]:
        if marker in orig and marker not in new:
            bad.append(f"{label} dropped ({marker!r})")
    # The topic-match rule, checked as a concept: the original may write "in its
    # title or in its keywords" where the natural register writes "in its title
    # or keywords". Both name the same two fields, which is what matters.
    if wants_winner(orig) != wants_winner(new):
        bad.append("winner request changed (added or dropped)")
    for marker in ("both counts", "per laboratory", "Rank them",
                   "explicitly"):
        if marker in new and marker not in orig:
            bad.append(f"instruction ADDED, not in original: {marker!r}")
    ol, nl = orig.lower(), new.lower()
    if "keyword" in ol and not ("keyword" in nl and "title" in nl):
        bad.append("topic-match rule dropped (title/keyword fields)")
    return bad


def distance(a: str, b: str) -> float:
    """Normalised token-level Jaccard distance, so the analysis can weight items
    by HOW MUCH the phrasing moved instead of treating natural/struct as binary.
    A family whose original already read naturally (count, collab) barely moves;
    the topic/chain families move a lot. Reporting one pooled "naturalness
    effect" over both would be uninterpretable."""
    ta = set(re.findall(r"\w+", a.lower()))
    tb = set(re.findall(r"\w+", b.lower()))
    if not ta and not tb:
        return 0.0
    return round(1 - len(ta & tb) / len(ta | tb), 4)


def entities_of(item, q: str) -> list[str]:
    s = item.get("slots") or {}
    out = []
    for k in ("lab", "lab_a", "lab_b", "venue", "topic", "advisor", "author_name",
              "region", "acronym"):
        v = s.get(k)
        if isinstance(v, str):
            out.append(rendered(q, v) if k.startswith("lab") else v)
    for v in (s.get("labs") or []):
        out.append(rendered(q, v))
    return out


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", default="data/halbench_structural.jsonl")
    ap.add_argument("--out", default="data/rebuild_panel.jsonl")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 on any faithfulness complaint (the default "
                         "already does; kept for backward compatibility)")
    a = ap.parse_args()

    meta, items = load_panel(a.panel)
    n_t = n_s = n_skip = 0
    failures: list[tuple[str, list[str]]] = []
    by_family: dict[str, list[float]] = {}

    for it in items:
        q_en = it.get("question_en") or ""
        q_fr = it.get("question_fr") or ""
        ents = entities_of(it, q_en)

        tpl = template(it)
        if tpl is not None:
            en, fr = tpl
            mode = "template"
            n_t += 1
        elif it["family"].startswith("class_h"):
            en = substitute(q_en, SUBS_EN)
            fr = substitute(q_fr, SUBS_FR)
            mode = "substitution"
            n_s += 1
        else:
            n_skip += 1
            continue

        en = clean_question(en, "en")
        fr = clean_question(fr, "fr")
        if it.get("item_class", "O") == "O":
            # Legacy templates still render the old explanatory sentence so
            # deferred Class-H pool descriptions remain byte-stable. Only the
            # evaluated Class-O sibling adopts the new prompt separation.
            en = apply_class_o_topic_policy(it, en, "en")
            fr = apply_class_o_topic_policy(it, fr, "fr")
        bad = check(q_en, en, ents)
        if bad:
            failures.append((it["item_id"], bad))

        d = distance(q_en, en)
        by_family.setdefault(it["family"], []).append(d)
        it["question_en"] = en
        if fr:
            it["question_fr"] = fr
        it["question_paraphrase"] = "natural"
        it["paraphrase_mode"] = mode
        it["paraphrase_distance"] = d

    meta["paraphrase"] = "natural"
    meta["paraphrase_note"] = (
        "question_en/question_fr rewritten to natural register for EVERY family "
        "(the first natural rewrite covered only the 6 topic/chain families = 5% of items). "
        "Gold and oracle untouched. Item-specific information is held invariant: "
        "entities, years and literal topic keywords are checked. Exact-topic "
        "matching, global identity, thesis-director, cutoff and answer-format "
        "rules live only in the bilingual system prompt. Per-item paraphrase_distance "
        "records how far the wording actually moved.")
    meta["paraphrase_source_panel"] = a.panel

    out = REPO_ROOT / a.out
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        for i in items:
            fh.write(json.dumps(i, ensure_ascii=False) + "\n")
    tmp.replace(out)

    print(f"wrote {out.name}: {len(items)} items "
          f"({n_t} template, {n_s} substitution, {n_skip} untouched)")
    print("\nmean paraphrase distance by family (0 = identical wording):")
    for f in sorted(by_family, key=lambda k: -sum(by_family[k]) / len(by_family[k])):
        v = by_family[f]
        print(f"   {f:<26} n={len(v):>3}  mean={sum(v)/len(v):.3f}")
    if failures:
        print(f"\n!! {len(failures)} FAITHFULNESS FAILURES:")
        for iid, b in failures[:15]:
            print(f"   {iid}: {b}")
        return 1
    print("\nfaithfulness check PASSED on all rewrites "
          "(item-specific numbers, phrases, entities and operations preserved)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
