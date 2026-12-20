"""Core data structures.

Design rules encoded here (do not relax without a reason you can write down):

1. GOLD ANSWERS ARE SETS OF DOCIDS, NEVER INTEGERS.
   A count is a derived metric computed on top of the set. If gold is 47 and an
   agent says 50 you learn nothing; if gold is 47 docids you can inspect the 3
   extras and decide whether the agent erred or your oracle under-recalled.

2. ANYTHING THE ORACLE PINS, THE TASK MUST EXPOSE.
   The deposit-date anchor, the CORE edition and the venue alias table all
   constrain the gold answer, so all three are handed to the agent. Otherwise a
   correct agent is punished for disagreeing with a private snapshot.

3. EVERY ITEM RECORDS THE VERSIONS IT DEPENDS ON.
   ref_versions makes an item reproducible and makes reference drift auditable:
   when refs bump, you can compute exactly which items changed and why.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

# ---------------------------------------------------------------------------
# Anchor
# ---------------------------------------------------------------------------

# The deposit-date ceiling. Every oracle query is filtered to deposits made at
# or before this instant, which neutralises monotone accretion: the same query
# returns the same set in 2028 as today, against the LIVE api, no snapshot.
#
# Residual variation after anchoring is referential drift (structId
# replacement, idHAL merges, retroactive affiliation edits, deletions) -- which
# is what re-deriving the gold at a later date measures.
ANCHOR = "2026-08-01T00:00:00Z"

# Increment whenever the agent-facing contract changes. The current contract moves the shared
# exact-topic matching rule out of individual Class-O questions.
SYSTEM_PROMPT_ID = "halbench"

ANCHOR_FQ = f"submittedDate_tdate:[* TO {ANCHOR}]"

# Legacy human-readable forms.  The benchmark keeps the cutoff in its system prompt and
# strips these from user questions; older generators still import the constants
# while producing the overgeneration pool.
ANCHOR_PROSE_EN = "Consider only deposits submitted to HAL on or before 1 August 2026."
ANCHOR_PROSE_FR = (
    "Ne prendre en compte que les dépôts soumis à HAL au plus tard le 1er août 2026."
)


# ---------------------------------------------------------------------------
# Oracle query
# ---------------------------------------------------------------------------


@dataclass
class OracleQuery:
    """A deterministic HAL search query whose result set IS the gold answer.

    No LLM is involved anywhere in this path. That is the point.
    """

    fq: list[str] = field(default_factory=list)
    q: str = "*:*"

    def params(self, fl: str = "docid,uri_s,label_s,modifiedDate_tdate") -> dict[str, Any]:
        return {
            "q": self.q,
            "fq": [ANCHOR_FQ] + list(self.fq),
            "fl": fl,
            "wt": "json",
        }

    def fingerprint(self) -> str:
        payload = json.dumps({"q": self.q, "fq": sorted(self.fq), "anchor": ANCHOR},
                             sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------

# Kept in sync BY HAND with generate.FAMILIES, which is the enforced list --
# nothing validates against this Literal (`Item` is never instantiated; the
# generator builds plain dicts), so it is documentation only.
Family = Literal[
    "count", "setdiff", "collab", "ratio", "ratio_b", "compare_windows",
    "compare_labs", "cities", "topk_labs", "topk_authors",
    "multilab_count", "negative", "chain_top_author", "author_multi_affil",
    "topic_top_lab", "topic_top_author", "topic_no_collab",
    "topic_lab_outsiders", "topic_peak_year", "lab_venue_peak_year",
    "topic_lab_cross_period", "topic_author_cross_period",
    "topic_author_cross_lab",
    "thesis_advisor_students", "thesis_top_advisor",
    "class_h_application", "class_h_contribution", "class_h_current_students",
    "class_h_gender", "class_h_homonym", "class_h_language",
    "class_h_relevance", "class_h_seniority", "class_h_venue_identity",
    "class_h_artifact",
]


@dataclass
class Item:
    item_id: str
    family: Family
    item_class: Literal["O", "H"]
    scorable: bool
    question_en: str
    question_fr: str | None

    # Reference solution, kept for difficulty scoring and error analysis.
    oracle: dict[str, Any]          # serialised OracleQuery / pair of them
    gold_docids: list[str] | None   # null only for pending-label Class H.
    gold_derived: dict[str, Any]    # e.g. {"count": 47} or {"ratio": 0.31}

    # Difficulty is DERIVED, not guessed: number of API calls plus number of
    # external reference joins in the reference solution.
    n_api_calls: int
    n_ref_joins: int

    ref_versions: dict[str, str]    # {"core": "icore2023", "venues": "v1", ...}
    anchor: str = ANCHOR

    @property
    def difficulty(self) -> str:
        score = self.n_api_calls + 2 * self.n_ref_joins
        return "easy" if score <= 1 else ("medium" if score <= 4 else "hard")

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["difficulty"] = self.difficulty
        return d


# ---------------------------------------------------------------------------
# Traces
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    """One agent API call, logged in full.

    raw_url + response_sha256 are what let you adjudicate a disagreement six
    weeks later. Without them, a failed rerun is unfalsifiable.
    """

    step: int
    tool: str
    raw_url: str
    params: dict[str, Any]
    status_code: int
    n_results: int
    response_sha256: str
    latency_ms: int
    timestamp_utc: str


@dataclass
class Trace:
    item_id: str
    run_id: str
    seed: int
    model: str
    scaffold: str
    anchor: str
    ref_versions: dict[str, str]
    calls: list[ToolCall]
    final_answer_raw: str
    predicted_docids: list[str]
    wall_time_s: float
    total_tokens: int | None = None
