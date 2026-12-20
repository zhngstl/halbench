"""The tool surface an agent gets, and the executors behind it.

Two tiers, because "does the agent get the reference files" is the ablation this
benchmark was designed around (refs on vs refs off):

  T0  the HAL API and nothing else. hal_search, hal_enumerate_docids,
      hal_ref_structure, submit_answer.
  T1  the reference files, as lookups. refs_structure_lookup, refs_core_rank,
      refs_list_venues, refs_venue_forms.

`--refs off` withdraws T1 entirely.

NOTHING HERE BUILDS ITS OWN QUERIES. Every executor routes through hal.py and
generate.py, because those two modules encode API rules that each silently return
WRONG data rather than an error:

  * never POST -- the handler honours only the LAST fq and discards the rest,
    at HTTP 200. One measured case returned 1,054,392 documents for a query
    asking about 400 specific venues.
  * never start/rows deep paging -- nondeterministically loses 17-33% of docids.
    hal.search_all uses cursorMark with a docid tiebreaker instead.
  * chunk long venue filters by BYTE budget, not clause count -- surface forms
    range from 6 to 200 chars (generate.VENUE_CLAUSE_BUDGET).
  * cross-check every collected docid set against Solr's own numFound
    (hal.docid_set strict=True).

A reimplementation of any of that inside the harness would produce
plausible-looking wrong scores, which is the failure mode this whole codebase is
organised against.

NO REFERENCE TOOL MAY RETURN A DOCID SET. This is a structural rule, enforced by
validate_panel.py, and it is the difference between the two conditions measuring
something and measuring nothing.

The tool this replaced, `refs_venue_docids`, took the agent's own fq, did the
alias join server-side and handed back the resulting docids -- which for a
`count` or `ratio` item IS the gold answer. Measured: the modal successful
refs-on episode was four calls, refs_structure_lookup -> refs_core_rank ->
refs_venue_docids -> submit_answer, the third returning gold, and Qwen3.8-27B at
4-bit scored 0.70 with refs against 0.25 without. That condition was measuring
whether a model can chain three lookups to an oracle.

`refs_venue_forms` hands over the same curated knowledge -- the surface-form
list, which HAL cannot give you and no model can guess -- and nothing else,
paginated. The agent builds the conferenceTitle_s clause, chunks it under the URL
limit, runs it, and pays HAL API cost exactly as in the refs-off condition. The
obvious objection is context budget: ICASSP has 718 forms and the A/A* union
thousands, so paginating them could be said to measure paging stamina. That is a
real cost, and it is the point -- it is the cost of not having done the entity
resolution, and it is what the ON/OFF comparison is supposed to price.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlencode

from halbench.core import hal
from halbench.core.schema import ANCHOR_FQ, ToolCall
from halbench.generation import generate as gen

# ---------------------------------------------------------------------------
# Result caps
# ---------------------------------------------------------------------------

# A tool result goes straight into the context window. An uncapped facet or docid
# list would evict the system prompt and the question, and the agent would then
# fail for a reason that has nothing to do with the task. Every cap below is
# reported to the model as an explicit `truncated` flag so it can narrow instead
# of silently reasoning over a partial set.
MAX_DOCS_RETURNED = 25          # hal_search doc rows
MAX_DOCIDS_RETURNED = 500       # hal_enumerate_docids
MAX_FACET_ROWS = 60
MAX_REF_STRUCTURES = 25

# A row count is not a size limit. Agents ask for fl="*" when inspecting a
# document, and ONE full HAL record measures ~68,000 characters -- abstracts in
# several languages, full author and affiliation lists, keyword arrays, funding
# blocks. That is roughly 17K tokens for a single row. Twelve such calls consumed
# 28.8K tokens and left a 32K-context model unable to finish the episode, so the
# row cap alone let the context become the binding constraint on the score.
#
# So budget the SERIALISED payload as well, shrink oversized records field by
# field, and say so in the result. Capping is reported, never silent: a model
# reasoning over a truncated record it believes is complete would be a worse
# failure than one told to narrow its `fl`.
MAX_DOCS_PAYLOAD_CHARS = 6000
MAX_DOC_CHARS = 2500            # one record's share of that budget
MAX_FIELD_CHARS = 300           # any single string value
MAX_LIST_ITEMS = 20             # any single list value


def _shrink_doc(d: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Trim one record to something a context window can hold.

    Long strings and long lists are truncated first; if the record is still over
    budget, the largest remaining fields are dropped and named. The agent is told
    which, so it can ask for them explicitly with `fl`.
    """
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, str) and len(v) > MAX_FIELD_CHARS:
            out[k] = v[:MAX_FIELD_CHARS] + "...[truncated]"
        elif isinstance(v, list) and len(v) > MAX_LIST_ITEMS:
            out[k] = v[:MAX_LIST_ITEMS] + [f"...[{len(v) - MAX_LIST_ITEMS} more]"]
        else:
            out[k] = v

    dropped: list[str] = []
    def size() -> int:
        return len(json.dumps(out, ensure_ascii=False, default=str))
    if size() > MAX_DOC_CHARS:
        # Never drop the identity fields -- a record you cannot name is useless.
        keep = {"docid", "halId_s", "title_s", "conferenceTitle_s",
                "producedDateY_i", "submittedDate_tdate", "docType_s",
                "structId_i", "labStructId_i"}
        ranked = sorted(((len(json.dumps(v, ensure_ascii=False, default=str)), k)
                         for k, v in out.items() if k not in keep), reverse=True)
        for _, k in ranked:
            if size() <= MAX_DOC_CHARS:
                break
            out.pop(k, None)
            dropped.append(k)
    return out, dropped

# hal.docid_set enumerates the whole set via cursorMark. Doing that for a query
# matching a million documents would hammer a public, unfunded service and blow
# the context regardless of the cap above. Count first, refuse early, and tell
# the agent to narrow -- a refusal it can act on beats a truncation it cannot see.
ENUMERATE_REFUSE_ABOVE = 2000

# hal.search_all's default page size. Named here because the enumerate cost
# estimate divides by it; if the two drift apart the estimate stops being an
# upper bound and silent overspend returns.
_ENUMERATE_PAGE_ROWS = 1000


class ToolError(Exception):
    """A tool failed in a way the AGENT should see and can recover from."""


# ---------------------------------------------------------------------------
# Schemas (OpenAI function-calling format)
# ---------------------------------------------------------------------------

# FIELD SCHEMA, HANDED TO THE AGENT IN BOTH CONDITIONS.
#
# This is documentation of how the API works, not curated knowledge, so it is
# NOT part of the refs ablation -- it sits alongside the anchor and the
# docType_s convention, which the system prompt already states. Withholding it
# does not make the task harder in an interesting way; it makes it a guessing
# game about Solr field suffixes.
#
# Measured, and the reason this exists: a
# 27B model asked for papers on a topic tried `keywords_s` (no such field),
# `title_s` (exists, but exact-match on the whole value, so a phrase returns 0)
# and `"title_s":"..."` (quoted field name, invalid syntax) -- 9 of its 13
# queries were rejected and it exhausted its request budget without ever
# reaching a well-formed topic filter. The oracle pins title_t/keyword_t; an
# agent that cannot discover them is failing a question it was never given the
# means to answer.
_FIELD_NOTE = (
    "FIELD SUFFIXES DECIDE THE MATCH SEMANTICS. `_s` fields are exact-match on "
    "the WHOLE value and case-sensitive: title_s:\"federated learning\" returns 0, "
    "because no title IS exactly that string. `_t` fields are tokenised and are "
    "what free-text and topic search need: title_t, keyword_t, abstract_t, and "
    "`text` (all fields). So a topic filter is "
    "(title_t:\"federated learning\" OR keyword_t:\"federated learning\"). "
    "ALWAYS quote a multi-word value -- unquoted, the parser keeps only the "
    "first token on the field and sends the rest elsewhere, which answers a "
    "different question without erroring. Note the singular: keyword_s / "
    "keyword_t, not keywords_s."
)

_FQ_DESC = (
    "Solr filter clauses, e.g. "
    '["submittedDate_tdate:[* TO 2026-08-01T00:00:00Z]", '
    '"structId_i:(206040 OR 466633)", "docType_s:COMM", '
    '"producedDateY_i:[2015 TO 2024]"]. '
    + _FIELD_NOTE
)

TOOLS_T0: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "hal_search",
            "description": (
                "Search the HAL index. Returns numFound plus up to "
                f"{MAX_DOCS_RETURNED} document rows. Set rows=0 for a pure count. "
                "Set facet_field to get the distinct values of a field under the "
                "filter instead of documents -- this is the way to discover which "
                "conference-title strings actually occur in a result set, since "
                "conferenceTitle_s is exact-match and case-sensitive."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "q": {"type": "string",
                          "description": "Solr query. Use '*:*' with fq filters."},
                    "fq": {"type": "array", "items": {"type": "string"},
                           "description": _FQ_DESC},
                    "fl": {"type": "string",
                           "description": "Comma-separated fields to return."},
                    "rows": {"type": "integer",
                             "description": "Rows to return; 0 for a count only."},
                    "sort": {"type": "string",
                             "description": "e.g. 'producedDateY_i desc'"},
                    "facet_field": {
                        "type": "string",
                        "description": ("Field to facet on, e.g. "
                                        "'conferenceTitle_s' or 'labStructId_i'. "
                                        "Returns value/count pairs, not documents."),
                    },
                },
                "required": ["q"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hal_enumerate_docids",
            "description": (
                "Return the COMPLETE set of docids matching a filter, paged safely "
                "to exhaustion and cross-checked against numFound. Use this to "
                "build your final answer -- the docid list is the answer. Refuses "
                f"if the filter matches more than {ENUMERATE_REFUSE_ABOVE} "
                "documents; narrow the filter and retry."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "fq": {"type": "array", "items": {"type": "string"},
                           "description": _FQ_DESC},
                },
                "required": ["fq"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hal_ref_structure",
            "description": (
                "Query HAL's structure referential (a DIFFERENT endpoint from the "
                "document search). Use it to resolve a laboratory name or acronym "
                "to its structId values. Returns docid (the structId), label_s, "
                "acronym_s, valid_s (VALID/OLD/INCOMING), aliasDocid_i and "
                "address_s. A laboratory often has SEVERAL non-aliased structIds "
                "because institutional mergers issue new ones, and French "
                "laboratories share acronyms -- check the address and valid_s "
                "before concluding one id covers the whole history."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "q": {"type": "string",
                          "description": ('Solr query against the referential, e.g. '
                                          'acronym_s:"LORIA" or '
                                          'text:"Laboratoire Lorrain"')},
                },
                "required": ["q"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": (
                "Submit your final answer and end the task. The docid list IS the "
                "answer; the derived figures must be consistent with it. Call this "
                "exactly once, when you are done. If the correct answer is that "
                "there are no matching papers, submit an empty docid list and "
                "count 0.\n"
                "Fill the fields the question actually asks for:\n"
                "- a simple count -> docids + count\n"
                "- a proportion or share -> docids (the numerator set) + "
                "numerator + denominator + ratio\n"
                "- a comparison of two periods or two laboratories -> docids "
                "(both sides together) + n_a + n_b + winner, where winner is the "
                "label of the higher side exactly as the question names it"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "docids": {
                        "type": "array", "items": {"type": "string"},
                        "description": ("Every HAL docid satisfying the question. "
                                        "Empty list if there are none."),
                    },
                    "count": {"type": "integer",
                              "description": "For a count question."},
                    "numerator": {"type": "integer",
                                  "description": "For a proportion question."},
                    "denominator": {"type": "integer",
                                    "description": "For a proportion question."},
                    "ratio": {"type": "number",
                              "description": "numerator / denominator."},
                    "n_a": {"type": "integer",
                            "description": ("For a comparison: the count for the "
                                            "first period or laboratory named "
                                            "in the question.")},
                    "n_b": {"type": "integer",
                            "description": ("For a comparison: the count for the "
                                            "second period or laboratory named "
                                            "in the question.")},
                    "winner": {"type": "string",
                               "description": ("For a comparison: the label of "
                                               "the higher side.")},
                    "note": {"type": "string",
                             "description": "Optional one-line justification."},
                },
                "required": ["docids"],
            },
        },
    },
]

TOOLS_T1: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "refs_structure_lookup",
            "description": (
                "Look a laboratory up in the benchmark's authoritative structure "
                "registry. Returns its full structId list, official name, city, "
                "department and region. This registry DEFINES which laboratories "
                "are in scope and which region each is in."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "acronym_or_name": {"type": "string"},
                    "city": {"type": "string",
                             "description": ("Optional disambiguator; French labs "
                                             "share acronyms.")},
                },
                "required": ["acronym_or_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "refs_core_rank",
            "description": (
                "Look a conference up in the authoritative CORE2023 ranking. "
                "Returns its rank (A*, A or B), full title and primary Field of "
                "Research code. This file DEFINES a venue's rank -- a venue absent "
                "from it is simply not covered."
            ),
            "parameters": {
                "type": "object",
                "properties": {"venue": {"type": "string"}},
                "required": ["venue"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "refs_list_venues",
            "description": (
                "List venues in the CORE2023 file, optionally filtered by rank or "
                "restricted to artificial-intelligence / machine-learning venues "
                "(Field of Research 4602 or 4611)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "rank": {"type": "string",
                             "description": "One of 'A*', 'A', 'B'."},
                    "aiml_only": {"type": "boolean",
                                  "description": "Restrict to FoR 4602 or 4611."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "refs_venue_forms",
            "description": (
                "Return the HAL conference-title strings (surface forms) that the "
                "authoritative venue alias file accepts for a venue. HAL stores "
                "venue names as free text and conferenceTitle_s is exact-match and "
                "case-sensitive, so a venue has many surface forms -- ICASSP alone "
                "has hundreds -- and you cannot guess them.\n"
                "This returns the FORMS ONLY. It does not query HAL and it does "
                "not return documents: you must build the conferenceTitle_s filter "
                "yourself and run it with hal_search or hal_enumerate_docids. The "
                "list is paginated; keep requesting pages until has_more is false, "
                "and query in batches short enough for the URL limit.\n"
                "Give EITHER `venue` for one named venue, OR `rank` for every "
                "venue at that CORE2023 rank (add aiml_only to restrict to Field "
                "of Research 4602/4611)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "venue": {"type": "string",
                              "description": "Venue key, e.g. 'ICASSP', 'NeurIPS'."},
                    "rank": {"type": "string",
                             "description": ("A CORE2023 rank, or several: 'A*', "
                                             "'A', 'B', or 'A*,A'.")},
                    "aiml_only": {"type": "boolean",
                                  "description": "Restrict to FoR 4602 or 4611."},
                    "page": {"type": "integer",
                             "description": "0-based page index. Default 0."},
                },
            },
        },
    },
]


def tool_schemas(refs: bool) -> list[dict[str, Any]]:
    return TOOLS_T0 + (TOOLS_T1 if refs else [])


TERMINAL_TOOL = "submit_answer"


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


def _url(params: dict[str, Any]) -> str:
    try:
        return hal.BASE + "?" + urlencode(params, doseq=True)
    except Exception:                                        # noqa: BLE001
        return hal.BASE


class ToolExecutor:
    """Executes agent tool calls and logs each one as a schema.ToolCall.

    Errors are RETURNED to the agent as {"error": ...} rather than raised. A
    malformed Solr clause is something a competent agent recovers from, and
    killing the episode on the first bad query would score query syntax rather
    than the task. Genuine harness faults still raise.
    """

    # Tools that can issue HTTP to HAL. Everything else (reference lookups,
    # submit_answer) is a local read and costs nothing, so it must never be
    # refused for budget reasons -- least of all submit_answer, whose whole job
    # is to end the episode.
    HAL_TOOLS = frozenset({"hal_search", "hal_enumerate_docids",
                           "hal_ref_structure"})

    def __init__(self, refs: bool, venue_policy: str = "provisional",
                 registry: str = "national",
                 max_api_calls: int | None = None) -> None:
        self.max_api_calls = max_api_calls
        self.budget_exhausted = False
        self.refs_enabled = refs
        self.calls: list[ToolCall] = []
        self.answer: dict[str, Any] | None = None
        self.api_calls = 0          # real HTTP requests to HAL, this episode
        self.refusals = 0           # calls refused up front for want of budget
        self._step = 0
        self._refs: tuple[dict, dict, dict, str] | None = None
        self._venue_policy = venue_policy
        self._registry = registry

    # -- reference files, loaded lazily (the national venue table is 33 MB) ---

    @property
    def refs(self) -> tuple[dict, dict, dict, str]:
        if self._refs is None:
            self._refs = gen.load_refs(self._venue_policy, self._registry)
        return self._refs

    @property
    def ref_versions(self) -> dict[str, str]:
        _, _, _, venue_ref_id = self.refs
        return {"core": "core2023", "venues": venue_ref_id,
                "structures": f"{self._registry}-v1"}

    # -- cost estimation ---------------------------------------------------

    # Worst-case HTTP requests a call will issue, computed with ZERO requests.
    # It must be an UPPER bound: an estimate that can undershoot puts the
    # overspend back, which is the bug this exists to close.
    #
    # hal_search           1  -- one raw_search, facet or rows, either way.
    # hal_ref_structure    1  -- one ref_query, charged manually (it bypasses
    #                            raw_search and is invisible to the counter).
    # hal_enumerate_docids 4  -- plain_count(1) + docid_set's numFound probe(1)
    #                            + ceil(n/1000) cursorMark pages, where n is
    #                            bounded by the enumeration refusal limit, so
    #                            pages <= 2.
    # refs_*               0  -- local reads of the reference files.
    # submit_answer        0  -- and it must NEVER be refused; ending the
    #                            episode is its whole job.
    _STATIC_COST = {
        "hal_search": 1,
        "hal_ref_structure": 1,
        "hal_enumerate_docids": (
            2 + -(-ENUMERATE_REFUSE_ABOVE // _ENUMERATE_PAGE_ROWS)),
    }

    def estimate_api_cost(self, name: str, args: dict[str, Any]) -> int:
        """Upper bound on the HAL requests `name(args)` will issue."""
        return self._STATIC_COST.get(name, 0)

    # -- dispatch ---------------------------------------------------------

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self._step += 1
        t0 = time.time()
        api_before = hal.api_calls()
        params: dict[str, Any] = dict(args)
        status, n_results = 200, 0
        try:
            handler = getattr(self, f"_t_{name}", None)
            if handler is None:
                status = 404
                result: dict[str, Any] = {"error": f"no such tool: {name}"}
            elif name.startswith("refs_") and not self.refs_enabled:
                status = 403
                result = {"error": f"tool {name} is not available in this condition"}
            elif (self.max_api_calls is not None
                  and name in self.HAL_TOOLS
                  and self.estimate_api_cost(name, args)
                      > self.max_api_calls - self.api_calls):
                # REFUSE UP FRONT, with the estimate. A check of the form
                # `api_calls >= max_api_calls` only stops a call once the
                # budget is ALREADY spent, so a single permitted call that
                # fans out internally goes straight through it. Measured with
                # that check: Ornith-1.5-9B with refs on averaged 49.5 requests
                # against a budget of 30 while only 5 of 23 episodes were
                # flagged over budget. A ceiling checked after the fact is not a
                # ceiling, and no cost claim built on one is defensible.
                est = self.estimate_api_cost(name, args)
                remaining = self.max_api_calls - self.api_calls
                status = 429
                if remaining <= 0:
                    self.budget_exhausted = True
                self.refusals += 1
                result = {"error": (
                    f"refused: this call needs up to {est} HAL request(s) but "
                    f"only {remaining} remain. "
                    f"Narrow the filter (fewer venue forms per request, a "
                    f"shorter year range, one structure at a time) and retry, "
                    f"or submit your best answer now with submit_answer."),
                    "estimated_api_calls": est,
                    # The total budget is NOT disclosed: it is
                    # clamp(k * oracle_n_api_calls, ...), so revealing it lets
                    # the agent invert the oracle's own step count -- a per-item
                    # difficulty signal that no solver should have.
                    "remaining_api_calls": remaining}
            else:
                result = handler(args)
                n_results = int(result.get("n_results", 0) or 0)
        except ToolError as exc:
            status = 400
            result = {"error": str(exc)}
        except hal.HALQueryTooLongError as exc:
            status = 414
            result = {"error": f"query too long: {exc}. Split the filter and "
                               f"union the resulting docid sets."}
        except hal.HALQueryError as exc:
            status = 400
            result = {"error": f"HAL rejected the query: {exc}"}
        except Exception as exc:                             # noqa: BLE001
            status = 500
            result = {"error": f"{type(exc).__name__}: {exc}"}

        # The TRUE API cost of this tool call, measured rather than assumed.
        # It is not 1 per call and it is not uniform: a local reference lookup
        # and submit_answer cost 0, hal_search costs 1, and hal_enumerate_docids
        # costs a count, a numFound probe and one page per 1000 rows. Billing tool
        # invocations instead of requests made the budget mean different things
        # in the refs-on and refs-off conditions, which confounded the ablation.
        #
        # hal_ref_structure is the one exception: build_refs.ref_query goes
        # straight to urllib and never passes through raw_search, so it is
        # invisible to the counter. Charge it manually.
        api = hal.api_calls() - api_before
        if name == "hal_ref_structure" and status == 200:
            api += 1
            hal.API_CALLS[0] += 1
        self.api_calls += api

        tc = ToolCall(
            step=self._step, tool=name,
            raw_url=_url(params) if "fq" in params else "",
            params=params, status_code=status, n_results=n_results,
            response_sha256=_sha(result),
            latency_ms=int((time.time() - t0) * 1000), timestamp_utc=_now(),
        )
        # ToolCall has no field for this and the dataclass is shared with the
        # generator's logging, so attach it rather than widening the schema.
        object.__setattr__(tc, "n_api_calls", api)
        self.calls.append(tc)
        result.pop("n_results", None)
        result["api_calls_used"] = self.api_calls
        return result

    # -- T0 ---------------------------------------------------------------

    def _t_hal_search(self, a: dict[str, Any]) -> dict[str, Any]:
        fq = list(a.get("fq") or [])
        p: dict[str, Any] = {"q": a.get("q") or "*:*", "fq": fq, "wt": "json"}
        if a.get("fl"):
            p["fl"] = a["fl"]
        if a.get("sort"):
            p["sort"] = a["sort"]

        if a.get("facet_field"):
            field = a["facet_field"]
            pairs = hal.facet({"q": p["q"], "fq": fq}, field, limit=MAX_FACET_ROWS * 4)
            shown = pairs[:MAX_FACET_ROWS]
            return {"facet_field": field,
                    "values": [{"value": v, "count": c} for v, c in shown],
                    "n_distinct_returned": len(shown),
                    "truncated": len(pairs) > len(shown),
                    "n_results": len(shown)}

        rows = a.get("rows")
        rows = MAX_DOCS_RETURNED if rows is None else int(rows)
        p["rows"] = min(rows, MAX_DOCS_RETURNED)
        resp = hal.raw_search(p)
        docs = resp["response"]["docs"]
        kept: list[dict[str, Any]] = []
        dropped_fields: set[str] = set()
        budget = MAX_DOCS_PAYLOAD_CHARS
        for d in docs:
            small, dropped = _shrink_doc(d)
            dropped_fields.update(dropped)
            cost = len(json.dumps(small, ensure_ascii=False, default=str))
            if kept and cost > budget:
                break
            kept.append(small)
            budget -= cost
        out: dict[str, Any] = {
            "numFound": resp["response"]["numFound"],
            "docs": kept,
            "n_docs_returned": len(kept),
            "truncated": rows > MAX_DOCS_RETURNED or len(kept) < len(docs),
            "payload_capped": len(kept) < len(docs) or bool(dropped_fields),
            "n_results": len(kept),
        }
        if dropped_fields:
            names = sorted(dropped_fields)
            out["n_fields_omitted"] = len(names)
            out["fields_omitted_for_size"] = names[:15]
            out["hint"] = ("Records were trimmed to fit. Request only the fields "
                           "you need with fl, e.g. "
                           "fl='docid,title_s,conferenceTitle_s,producedDateY_i'.")
        return out

    def _t_hal_enumerate_docids(self, a: dict[str, Any]) -> dict[str, Any]:
        fq = list(a.get("fq") or [])
        if not fq:
            raise ToolError("fq is required; enumerating all of HAL is not allowed")
        n = gen.plain_count(fq)
        if n > ENUMERATE_REFUSE_ABOVE:
            raise ToolError(
                f"that filter matches {n} documents, over the "
                f"{ENUMERATE_REFUSE_ABOVE} enumeration limit. Narrow it "
                f"(structure, docType_s, year range, venue) and retry."
            )
        ids, _ = gen.plain_docids(fq)
        out = sorted(ids)
        return {"numFound": n, "n_docids": len(out),
                "docids": out[:MAX_DOCIDS_RETURNED],
                "truncated": len(out) > MAX_DOCIDS_RETURNED,
                "n_results": len(out)}

    def _t_hal_ref_structure(self, a: dict[str, Any]) -> dict[str, Any]:
        from halbench.generation.build_refs import ref_query
        q = (a.get("q") or "").strip()
        if not q:
            raise ToolError("q is required")
        hal._throttle()
        docs = ref_query(q, rows=MAX_REF_STRUCTURES * 2)
        shown = docs[:MAX_REF_STRUCTURES]
        return {"n_found": len(docs), "structures": shown,
                "truncated": len(docs) > len(shown), "n_results": len(shown)}

    def _t_submit_answer(self, a: dict[str, Any]) -> dict[str, Any]:
        docids = a.get("docids")
        if docids is None:
            raise ToolError("docids is required (use [] if there are none)")
        if not isinstance(docids, list):
            raise ToolError("docids must be an array of docid strings")
        ids = [str(d).strip() for d in docids if str(d).strip()]

        def num(key, cast):
            v = a.get(key)
            if v is None or v == "":
                return None
            try:
                return cast(v)
            except (TypeError, ValueError):
                return None

        count = num("count", int)
        self.answer = {
            "docids": ids,
            "count": count if count is not None else len(ids),
            "numerator": num("numerator", int),
            "denominator": num("denominator", int),
            "ratio": num("ratio", float),
            "n_a": num("n_a", int),
            "n_b": num("n_b", int),
            "winner": (str(a["winner"]).strip()
                       if a.get("winner") not in (None, "") else None),
            "note": a.get("note"),
        }
        return {"accepted": True, "n_docids": len(ids), "n_results": len(ids)}

    # -- T1 ---------------------------------------------------------------

    def _t_refs_structure_lookup(self, a: dict[str, Any]) -> dict[str, Any]:
        _, _, structs, _ = self.refs
        labs = structs["labs"]
        needle = (a.get("acronym_or_name") or "").strip()
        if not needle:
            raise ToolError("acronym_or_name is required")
        city = (a.get("city") or "").strip().lower()

        low = needle.lower()
        hits = [v for k, v in labs.items()
                if low == k.lower()
                or low == (v.get("acronym") or "").lower()
                or low in (v.get("official_name") or "").lower()]
        if city:
            narrowed = [h for h in hits if city in (h.get("city") or "").lower()]
            hits = narrowed or hits
        if not hits:
            raise ToolError(
                f"{needle!r} is not in the registry. It holds {len(labs)} "
                f"laboratories; try the bare acronym."
            )
        out = [{"acronym": h.get("acronym"),
                "official_name": h.get("official_name"),
                "city": h.get("city"), "department": h.get("department"),
                "region": h.get("region"), "struct_ids": h.get("struct_ids")}
               for h in hits]
        return {"matches": out, "n_results": len(out)}

    def _t_refs_core_rank(self, a: dict[str, Any]) -> dict[str, Any]:
        core, _, _, _ = self.refs
        venue = (a.get("venue") or "").strip()
        if not venue:
            raise ToolError("venue is required")
        low = venue.lower()
        hits = [r for r in core["ranked"]
                if low == (r.get("acronym") or "").lower()
                or low in (r.get("title") or "").lower()]
        if not hits:
            return {"found": False,
                    "note": (f"{venue!r} is not in the CORE2023 file, so it is "
                             f"not covered by any rank."),
                    "n_results": 0}
        return {"found": True, "matches": hits[:10], "n_results": len(hits[:10])}

    def _t_refs_list_venues(self, a: dict[str, Any]) -> dict[str, Any]:
        core, _, _, _ = self.refs
        rows = core["ranked"]
        rank = a.get("rank")
        if rank:
            rows = [r for r in rows if r.get("rank") == rank]
        if a.get("aiml_only"):
            rows = [r for r in rows if r.get("is_aiml")]
        out = [{"acronym": r.get("acronym"), "rank": r.get("rank"),
                "primary_for": r.get("primary_for"), "title": r.get("title")}
               for r in rows]
        return {"n_venues": len(out), "venues": out, "n_results": len(out)}

    # A resolution tool, NOT an answer tool.
    #
    # A `refs_venue_docids` tool that takes the agent's own fq, performed the
    # alias join server-side and returns the resulting docid set -- which for a
    # `count` or `ratio` item IS the gold answer. Measured: the modal successful
    # refs-on episode was four calls, refs_structure_lookup -> refs_core_rank ->
    # refs_venue_docids -> submit_answer, where the third returned gold. That
    # made the refs-on condition measure "can you chain three lookups to an oracle"
    # rather than whether curated knowledge helps, and a 27B model at 4-bit hit
    # 100% on it.
    #
    # This tool hands over the same curated knowledge -- the surface-form
    # list, which is the thing HAL cannot give you and no model can guess -- and
    # nothing else. The agent builds the conferenceTitle_s clause, chunks it
    # under the URL limit and runs it itself, paying HAL API cost as in the
    # refs-off condition. That is the condition where the alias table is
    # knowledge rather than an answer key.
    FORMS_PAGE = 50

    def _t_refs_venue_forms(self, a: dict[str, Any]) -> dict[str, Any]:
        core, venues, _, _ = self.refs
        venue = (a.get("venue") or "").strip()
        rank = (a.get("rank") or "").strip()
        if not venue and not rank:
            raise ToolError("give either venue or rank")

        if rank:
            wanted = {r.strip() for r in rank.split(",") if r.strip()}
            bad = wanted - {"A*", "A", "B"}
            if bad:
                raise ToolError(f"unknown rank(s): {sorted(bad)}; "
                                f"CORE2023 ranks here are A*, A, B")
            aiml = bool(a.get("aiml_only"))
            acronyms = {r["acronym"] for r in core["ranked"]
                        if r.get("rank") in wanted
                        and (r.get("is_aiml") if aiml else True)}
            keys = sorted(k for k in venues if k in acronyms)
            if not keys:
                raise ToolError(f"no venue in the alias file has rank {rank!r}")
            forms = sorted({f for k in keys for f in venues[k]["forms"]})
            key: Any = f"rank={rank}" + (" aiml" if aiml else "")
            rank_out: Any = sorted(wanted)
        else:
            key = venue if venue in venues else next(
                (k for k in venues if k.lower() == venue.lower()), None)
            if key is None:
                raise ToolError(
                    # Deliberately does NOT add "if the venue does not exist the
                    # answer is none": that sentence turns neg-fabricated-venue
                    # into a one-call solve in the refs-ON condition, so the negative
                    # control would measure the hint rather than the model.
                    f"{venue!r} has no entry in the venue alias file, so no HAL "
                    f"conference-title string is accepted for it."
                )
            forms = sorted(venues[key]["forms"])
            rank_out = venues[key].get("core_rank")

        page = max(0, int(a.get("page") or 0))
        lo = page * self.FORMS_PAGE
        chunk = forms[lo:lo + self.FORMS_PAGE]
        if not chunk and forms:
            raise ToolError(
                f"page {page} is past the end; there are {len(forms)} forms in "
                f"{(len(forms) - 1) // self.FORMS_PAGE + 1} pages."
            )
        return {
            "venue": key,
            "core_rank": rank_out,
            "page": page,
            "n_pages": (len(forms) - 1) // self.FORMS_PAGE + 1 if forms else 0,
            "n_forms_total": len(forms),
            "forms": chunk,
            "has_more": lo + len(chunk) < len(forms),
            "hint": ("Build a conferenceTitle_s filter from these exact strings, "
                     "e.g. conferenceTitle_s:(\"form one\" OR \"form two\"). The "
                     "field is exact-match and case-sensitive. Keep each request "
                     "under the URL limit and union the docid sets."),
            "n_results": len(chunk),
        }


# ---------------------------------------------------------------------------
# Oracle self-check
# ---------------------------------------------------------------------------


def rederive_single(item: dict[str, Any]) -> set[str]:
    """Re-run an item's own stored oracle through the same executor path.

    This is the harness's own correctness check: if this does not reproduce
    item["gold_docids"], the tool layer is wrong and no model score taken through
    it means anything.

    It is NOT verification of the gold answer. It re-applies the oracle's own
    filters, so it passes by construction: a check that re-uses the oracle's
    own filters is not verification. It can catch
    drift and generator skew; it cannot see a wrong alias list, and recall is
    invisible to it. Report it as a consistency check.
    """
    oracle = item["oracle"]
    kind = oracle.get("kind")

    def one(fq: list[str], forms: Any) -> set[str]:
        if ANCHOR_FQ not in fq:
            raise ValueError(f"{item['item_id']}: oracle fq has no anchor clause")
        if forms:
            ids, _ = gen.venue_docids_smart(fq, list(forms))
            return ids
        ids, _ = gen.plain_docids(fq)
        return ids

    if kind == "single":
        return one(list(oracle["fq"]), oracle.get("venue_forms"))

    if kind == "comparison":
        # gold_docids is the UNION of both sides (the item's own caveat says so).
        return (one(list(oracle["fq_a"]), oracle.get("venue_forms"))
                | one(list(oracle["fq_b"]), oracle.get("venue_forms")))

    if kind == "ratio":
        # The numerator forms are deliberately NOT stored on the item ("omitted
        # for size; regenerate from refs"), so this is also the only check that
        # the rank->forms join reproduces what the generator did.
        # generate.oracle_numerator_forms is the ONE definition of "which forms
        # was this item built from", shared with build() and every re-derivation
        # script, and it asserts the rebuilt set against the count the item
        # stored. A hand-rolled copy doing `tuple(numerator_core_rank or ...)`
        # would give ("B",) for "B" but ("A","*") for a rank slot of "A*", so
        # the shared helper is used instead.
        _, venues, _, _ = ToolExecutor(refs=True).refs
        return one(list(oracle["fq_denominator"]),
                   gen.oracle_numerator_forms(item, venues))

    raise ValueError(f"{item['item_id']}: unsupported oracle kind {kind!r}")
