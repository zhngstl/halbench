"""Shared policy for user-facing benchmark questions.

Oracle recipes may contain HAL/Solr field names.  User questions may not: the
system prompt carries the global API, identity, cutoff, and answer-format
contract, while a question states only its item-specific information need.
"""

from __future__ import annotations

import re

TOPIC_FR = {
    "active learning": "l'apprentissage actif",
    "anomaly detection": "la détection d'anomalies",
    "attention": "les mécanismes d'attention",
    "computer vision": "la vision par ordinateur",
    "contrastive learning": "l'apprentissage contrastif",
    "convolutional neural network": "les réseaux de neurones convolutifs",
    "data augmentation": "l'augmentation de données",
    "deep learning": "l'apprentissage profond",
    "dependency parsing": "l'analyse syntaxique en dépendances",
    "differential privacy": "la confidentialité différentielle",
    "diffusion": "les modèles de diffusion",
    "domain adaptation": "l'adaptation de domaine",
    "explainable artificial intelligence": "l'intelligence artificielle explicable",
    "federated learning": "l'apprentissage fédéré",
    "generative adversarial network": "les réseaux antagonistes génératifs",
    "graph neural network": "les réseaux de neurones sur graphes",
    "image classification": "la classification d'images",
    "knowledge graph": "les graphes de connaissances",
    "large language model": "les grands modèles de langue",
    "machine translation": "la traduction automatique",
    "meta learning": "le méta-apprentissage",
    "named entity recognition": "la reconnaissance d'entités nommées",
    "object detection": "la détection d'objets",
    "question answering": "la réponse automatique aux questions",
    "recommender system": "les systèmes de recommandation",
    "reinforcement learning": "l'apprentissage par renforcement",
    "self-supervised learning": "l'apprentissage auto-supervisé",
    "semantic segmentation": "la segmentation sémantique",
    "sentiment analysis": "l'analyse de sentiments",
    "speech recognition": "la reconnaissance automatique de la parole",
    "time series forecasting": "la prévision de séries temporelles",
    "transfer learning": "l'apprentissage par transfert",
    "transformer": "les architectures Transformer",
    "word embedding": "les plongements lexicaux",
}


def topic_fr(topic: str | None) -> str:
    """Reviewed French display name; the exact English query phrase stays separate."""
    if not topic:
        return "ce thème"
    return TOPIC_FR.get(topic, f"le thème « {topic} »")


def exact_topic_en(topic: str) -> str:
    return (f'For HAL retrieval, use the exact phrase “{topic}” in the title or '
            "keywords.")


def exact_topic_fr(topic: str) -> str:
    return (f'Pour la recherche dans HAL, utilisez l’expression exacte « {topic} » '
            "dans le titre ou les mots-clés.")


def topic_keyword_en(topic: str) -> str:
    """Natural agent-facing rendering of the literal topic query."""
    return f"“{topic}”"


def topic_keyword_fr(topic: str) -> str:
    """Reviewed French topic label with the literal query kept visible."""
    label = topic_fr(topic)
    if topic in TOPIC_FR:
        return f"{label} (« {topic} »)"
    # topic_fr's fallback already contains the literal in guillemets.
    return label


TOPIC_QUERY_FAMILIES = {
    "topic_top_lab", "topic_top_author", "topic_no_collab",
    "topic_lab_outsiders", "topic_peak_year", "topic_lab_cross_period",
    "topic_author_cross_period", "topic_author_cross_lab",
    "thesis_top_advisor", "negative",
}


# These clauses describe HOW to execute a topic query, not WHAT the user wants.
# They remain useful in legacy candidate builders (including the deferred
# Class-H annotation track), so clean_question() deliberately does not remove
# them globally. The Class-O normalisation pass removes them and relies on
# the versioned system prompt for this contract instead.
_EXACT_TOPIC_INSTRUCTION_PATTERNS = tuple(re.compile(p, re.I) for p in (
    r'For HAL retrieval, use the exact phrase [“"][^”"]+[”"] in the title or '
    r'keywords\.?',
    r'A paper counts as being on this topic if the exact phrase [“"][^”"]+[”"] '
    r'appears in its title or in its keywords\.?',
    r'Count a paper as being on .+? if that exact phrase appears in its title or '
    r'keywords\.?',
    r'Pour la recherche dans HAL, utilisez l[’\']expression exacte «[^»]+» dans '
    r'le titre ou les mots-clés\.?',
))


def strip_exact_topic_instruction(text: str) -> str:
    """Remove item-level topic retrieval instructions from a Class-O question."""
    for pattern in _EXACT_TOPIC_INSTRUCTION_PATTERNS:
        text = pattern.sub("", text)
    return text


def _quoted_topic(text: str, topic: str) -> bool:
    return bool(re.search(
        rf'(?:«|“|")\s*{re.escape(topic)}\s*(?:»|”|")', text, re.I))


def apply_class_o_topic_policy(item: dict, text: str, lang: str) -> str:
    """Keep the literal keyword in O questions; move its mechanics to system.

    English uses the literal directly. French retains a reviewed translation
    for readability and places the literal English HAL query beside it.
    """
    if (item.get("item_class", "O") != "O"
            or item.get("family") not in TOPIC_QUERY_FAMILIES):
        return clean_question(text, lang)
    topic = str((item.get("slots") or {}).get("topic") or "")
    if not topic:
        return clean_question(text, lang)

    text = strip_exact_topic_instruction(text)
    if lang == "en":
        if not _quoted_topic(text, topic):
            text = re.sub(re.escape(topic), topic_keyword_en(topic), text,
                          count=1, flags=re.I)
    elif lang == "fr":
        desired = topic_keyword_fr(topic)
        translated = topic_fr(topic)
        if desired not in text:
            quoted = re.compile(
                rf'(?:«|“|")\s*{re.escape(topic)}\s*(?:»|”|")', re.I)
            if quoted.search(text):
                text = quoted.sub(desired, text, count=1)
            elif re.search(re.escape(topic), text, re.I):
                text = re.sub(re.escape(topic), desired, text,
                              count=1, flags=re.I)
            elif translated in text:
                text = text.replace(translated, desired, 1)
    else:
        raise ValueError(f"unsupported question language: {lang!r}")
    return clean_question(text, lang)


def class_o_topic_policy_violations(item: dict, text: str) -> list[str]:
    """Return failures of the Class-O topic question/system separation."""
    if (item.get("item_class", "O") != "O"
            or item.get("family") not in TOPIC_QUERY_FAMILIES):
        return []
    topic = str((item.get("slots") or {}).get("topic") or "")
    if not topic:
        return []
    failures = []
    if any(pattern.search(text) for pattern in _EXACT_TOPIC_INSTRUCTION_PATTERNS):
        failures.append("item-level exact-topic retrieval instruction")
    if not _quoted_topic(text, topic):
        failures.append("literal topic keyword is not quoted")
    return failures


# Boilerplate emitted by older generators.  Keep these exact replacements here
# so both the canonical and natural panels are clean even when their candidate
# supply comes from a legacy builder.
_DROP_SENTENCES = (
    r"Consider only deposits submitted to HAL on or before 1 August 2026\.?",
    r"Only count deposits submitted to HAL on or before 1 August 2026\.?",
    r"Ne prendre en compte que les dépôts soumis à HAL au plus tard le 1er août 2026\.?",
    r"Ne comptez que les dépôts déposés dans HAL au plus tard le 1er août 2026\.?",
    r"Authors are identified by the exact name string recorded on the deposit "
    r"\(authFullName_s\); HAL has no complete author identifier, so homonyms and "
    r"name variants are not resolved\.?",
    r"Match authors by the name(?: recorded)? on the deposit(?: \(authFullName_s\))?; "
    r"(?:HAL has no complete author identifier, so )?homonyms(?: and name variants)? "
    r"are not resolved\.?",
    r"Les auteurs sont identifiés par (?:le |leur )?nom(?: exact)? enregistré sur le "
    r"dépôt(?: \(authFullName_s\))?\s*; les homonymes(?: et variantes de nom)? ne sont "
    r"pas distingués\.?",
    r"Les auteurs sont identifiés par leur nom sur le dépôt\s*; les homonymes ne "
    r"sont pas distingués\.?",
    r"Only count a thesis if HAL records this person as one of its directors "
    r"\(director_s\); HAL lists the official directeur de these, an HDR holder, "
    r"so a co-supervisor who was never recorded will not show up\.?",
    r"Ne comptez une thèse que si HAL enregistre cette personne parmi ses directeurs "
    r"\(director_s\)\s*; HAL retient le directeur officiel \(titulaire d'une HDR\), "
    r"donc un co-encadrant non enregistré n'y figurera pas\.?",
    r"Count a thesis only if this person is recorded as one of its directors "
    r"\(director_s\) in HAL; HAL records the official directeur de these "
    r"\(an HDR holder\), so an unrecorded co-supervisor will not appear\.?",
    r"Ne comptez une th[eè]se que si cette personne figure parmi ses directeurs "
    r"\(director_s\) dans HAL\s*; HAL enregistre le directeur officiel "
    r"\(titulaire d'une HDR\), de sorte qu'un co-encadrant non enregistr[eé] "
    r"n'y figurera pas\.?",
)

_REPLACEMENTS = (
    (r"Give the docids and the count\.", "Give the total."),
    (r"give the docids and the count", "give the total"),
    (r"with the docids and the count", "and give the total"),
    (r"with docids and count", "and give the total"),
    (r"with docids and the count", "and give the total"),
    (r"with their docids and their count", "and give the total"),
    (r"and give their docids and count", "and give the total"),
    (r"Donnez les docids et le nombre\.", "Donnez-en également le nombre total."),
    (r"avec les docids et le nombre", "et donnez-en le nombre total"),
    (r"avec leurs docids et leur nombre", "et donnez-en le nombre total"),
    (r"avec docids et nombre", "et donnez-en le nombre total"),
    (r"avec docids et le nombre", "et donnez-en le nombre total"),
    (r",?\s*(?:with\s+)?(?:the\s+|their\s+)?docids?\s*,?\s*and\s*"
     r"(?:the\s+|their\s+)?(?:count|number)", " and give the total"),
    (r",?\s*(?:avec\s+)?(?:les\s+|leurs\s+)?docids?\s*,?\s*et\s*"
     r"(?:le\s+|leur\s+)?(?:nombre|compte)", " et donnez-en le nombre total"),
    (r"Use its docid set as the pool and, if needed, retain the \d+ docids with "
     r"the lowest released (?:\S+ )?SHA-256 ranks\.?", "Use the released candidate list."),
    (r"Utiliser son ensemble de docids comme pool et, si nécessaire, garder les "
     r"\d+ docids aux rangs SHA-256 (?:\S+ )?les plus bas\.?",
     "Utilisez la liste de candidats publiée."),
    (r"treating its returned docids—not its requested count—as candidates",
     "treating the returned papers—not the requested count—as candidates"),
    (r"en traitant ses docids comme candidats",
     "en utilisant les articles renvoyés comme candidats"),
)


def clean_question(text: str, lang: str | None = None) -> str:
    """Remove global/technical prose from a legacy-rendered user question."""
    for pattern in _DROP_SENTENCES:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    for pattern, replacement in _REPLACEMENTS:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    text = re.sub(r"\s+([,.])", r"\1", text)
    if lang == "fr":
        text = re.sub(r"\s*([;:?!])", "\u00a0\\1", text)
    else:
        text = re.sub(r"\s+([;:?!])", r"\1", text)
    text = re.sub(r"([.!?])\s*\.", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def review_structural_fr(item: dict) -> str:
    """Polish legacy French while preserving a distinct structural register."""
    text = clean_question(item.get("question_fr") or "", "fr")
    slots = item.get("slots") or {}

    # Keep the reviewed French concept and literal item-specific keyword in the
    # question. The shared system prompt, rather than every user question,
    # explains exact matching and the title/keyword field restriction.
    topic = slots.get("topic")
    if (item.get("item_class", "O") == "O"
            and item.get("family") in TOPIC_QUERY_FAMILIES and topic):
        text = apply_class_o_topic_policy(item, text, "fr")

    # Structure acronyms are names, but French still needs a noun or contracted
    # article before them in these constructions.
    labs = [slots.get(k) for k in ("lab", "lab_a", "lab_b")]
    labs.extend(slots.get("labs") or [])
    for raw_lab in filter(None, labs):
        lab = re.escape(str(raw_lab))
        text = re.sub(rf"communications (récentes )?de ({lab})(?=\b|\s*\()",
                      lambda m: ("communications " + (m.group(1) or "")
                                 + "du laboratoire " + m.group(2)), text)
        text = re.sub(rf"production en congrès de ({lab})(?=\b|\s*\()",
                      r"production en congrès du laboratoire \1", text)
        text = re.sub(rf"articles ({lab})(?=\s+(?:a-t-il|sont|ont))",
                      r"articles du laboratoire \1", text)

    # Several source generators vary sentence openings with infinitives. Their
    # English counterparts use imperatives, so use the same address in French.
    imperatives = {
        "Lister": "Listez", "Rapporter": "Rapportez",
        "Identifier": "Identifiez", "Considérer": "Considérez",
        "Indiquer": "Indiquez", "Donner": "Donnez",
    }
    for old, new in imperatives.items():
        text = re.sub(rf"(^|[.!?]\s+)({old})\b",
                      lambda m: m.group(1) + new, text)
    text = re.sub(r"([.!?]\s+)Les classer\b", r"\1Classez-les", text)
    text = text.replace(" et nommer le plus élevé", " et nommez le plus élevé")
    text = text.replace(", et donnez-en le nombre total",
                        " et indiquez-en le nombre total")
    text = text.replace(": Donnez le total.", ". Donnez le total.")
    question_en = clean_question(item.get("question_en") or "", "en")
    if ("give the total" in question_en.lower()
            and not re.search(r"\b(?:nombre|total)\b", text, re.I)):
        text = f"{text} Indiquez-en le nombre total."
    return clean_question(text, "fr")


def review_structural_en(item: dict) -> str:
    """Apply the Class-O topic policy to structural English questions."""
    return apply_class_o_topic_policy(
        item, item.get("question_en") or "", "en")


BANNED_USER_QUESTION_PATTERNS = {
    "HAL field name": re.compile(
        r"\b(?:authFullName_s|director_s|submittedDate_tdate|producedDateY_i|"
        r"conferenceTitle_s|docType_s|structId_i)\b", re.I),
    "answer identifier": re.compile(r"\bdocids?\b", re.I),
    "global cutoff": re.compile(r"1(?:st)? August 2026|1er août 2026", re.I),
}


def policy_violations(text: str) -> list[str]:
    return [name for name, pattern in BANNED_USER_QUESTION_PATTERNS.items()
            if pattern.search(text)]
