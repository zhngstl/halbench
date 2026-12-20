"""Thin HAL search API client.

Relied-on API behaviour (CCSD documentation, checked against the live API):
  - fq stacking, Solr range syntax  field:[start TO end]
  - submittedDate_tdate accepts an absolute ISO instant in place of NOW
  - rows caps at 10000; beyond that you must paginate (cursorMark is supported)
  - structId_i, parentDocid_i, docType_s, collCode_s, doiId_s, city_s, status_i
  - the unique document id is `docid` (see ID_FIELD below)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlencode

import requests

from halbench import paths

BASE = "https://api.archives-ouvertes.fr/search/"

# Measured: GET answers correctly up to ~8000 characters of encoded
# query and returns HTTP 414 at ~8900. Callers must chunk long venue filters to
# stay below this; see generate.budget_batches.
URL_LIMIT = 7800

# DO NOT SWITCH LONG QUERIES TO POST.
#
# HAL's endpoint accepts a form-encoded POST and answers 200, which makes it
# look like a clean way around the 414. It is not: the POST handler honours only
# ONE fq parameter and silently discards the rest. Measured against the live API
# with fq = [anchor, structId_i:(211251), docType_s:COMM,
# producedDateY_i:[2015 TO 2024], <venue clause>]:
#
#   POST, venue clause only          -> numFound 101
#   POST, venue clause + 4 filters   -> numFound 101   (filters dropped!)
#   GET,  short venue clause         -> numFound 0
#   POST, same short venue clause    -> numFound 3     (disagrees with GET)
#
# So a POST returns a plausible number for a query nobody asked, the deposit-date
# anchor and the structure filter included. That is the worst possible failure
# mode here: it does not raise, it corrupts gold answers, and the resulting
# ratio items had numerators LARGER than their denominators, which is the only
# reason it was caught at all. Chunk and use GET.


class HALQueryError(RuntimeError):
    """HAL answered with an error body instead of a result set."""


class HALQueryTooLongError(HALQueryError):
    """Query exceeds what the endpoint will accept on a GET. Chunk it."""

# HAL is a public service with limited capacity: throttle requests to avoid
# being rate-limited or blocked.
MIN_INTERVAL_S = 0.35
_last_call = [0.0]

# <repo>/data/cache (gitignored); see halbench.paths.
CACHE_DIR = paths.CACHE_DIR

# FORCE_LIVE bypasses the disk cache for every caller, checked INSIDE
# raw_search rather than by rebinding it.
#
# That distinction matters. Forcing live by monkeypatching `hal.raw_search`
# reaches hal.docid_set (it resolves the name from this module's globals) but
# NOT generate.py, which does `from hal import raw_search` at import time and
# therefore holds its own reference to the original function. A "forced live"
# run done that way still reads the cache for every venue pre-screen and every
# ratio denominator. A module flag consulted inside the function body is
# immune to import style, because there is only one function body.
#
# This matters beyond re-derivation: an AGENT evaluated against a warm cache is
# replaying responses the oracle stored at generation time, not querying HAL.
# Observed: a venue-alias join for an ICASSP item was served entirely from
# cache entries written the day before, so that evaluation arm never touched
# the network and could not have observed drift.
# Also honoured via the environment so a multi-process build (base generator +
# the appender scripts, each its own `uv run`) can force live for the whole
# pipeline from one place -- `HALBENCH_FORCE_LIVE=1 scripts/build_benchmark.sh` -- without a
# CLI flag on every script. The module attribute stays authoritative and can
# still be set directly in-process.
FORCE_LIVE = os.environ.get("HALBENCH_FORCE_LIVE") == "1"

# Count of real HTTP requests issued. Read it around a block to learn that
# block's true API cost -- which is NOT the number of function calls, since a
# venue join fans out into a facet plus one query per byte-budget batch.
API_CALLS = [0]


def api_calls() -> int:
    return API_CALLS[0]


def _throttle() -> None:
    dt = time.time() - _last_call[0]
    if dt < MIN_INTERVAL_S:
        time.sleep(MIN_INTERVAL_S - dt)
    _last_call[0] = time.time()


def _cache_key(params: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(params, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def raw_search(params: dict[str, Any], use_cache: bool = True) -> dict[str, Any]:
    """One call. Cached on disk by params hash.

    Caching matters more than it looks: it makes oracle regeneration cheap
    during development, and the cache doubles as the replay corpus if you later
    want a frozen replay mode alongside live mode.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = _cache_key(params)
    cached = CACHE_DIR / f"{key}.json"
    if use_cache and not FORCE_LIVE and cached.exists():
        return json.loads(cached.read_text())

    encoded_len = len(urlencode(params, doseq=True))
    if encoded_len > URL_LIMIT:
        raise HALQueryTooLongError(
            f"encoded query is {encoded_len} chars, over the {URL_LIMIT} GET "
            f"limit. Chunk the filter and union the resulting docid sets -- do "
            f"NOT retry as POST, which drops all but one fq. "
            f"fq={params.get('fq')!r}"
        )

    _throttle()
    API_CALLS[0] += 1
    r = requests.get(BASE, params=params, timeout=60)
    r.raise_for_status()
    payload = r.json()

    # HAL answers a malformed or over-long query with HTTP 200 and a body of
    # {"error": {"msg": "Error. See help : /docs"}}. Left alone this surfaces
    # much later as a KeyError on "response" -- and worse, the error body would
    # be written to the cache and replayed as if it were data. Fail here, and
    # never cache a non-answer.
    if "response" not in payload:
        raise HALQueryError(
            f"HAL returned no result set: {payload.get('error', payload)!r}. "
            f"Encoded query length was {encoded_len}. fq={params.get('fq')!r}"
        )

    # Do NOT write the cache during a forced-live run. The cache dir is the
    # ORACLE's corpus (responses captured at gold-generation time); an eval
    # agent reconstructs the same queries, so its responses land on byte-identical
    # cache keys and overwrite the generation-time entries with eval-epoch ones.
    # A later re-derivation reading that cache would then silently compare gold
    # against data captured after the fact, and report the difference as drift.
    # Forced-live callers want the network anyway, so there is nothing to gain.
    if not FORCE_LIVE:
        cached.write_text(json.dumps(payload, ensure_ascii=False))
    return payload


ID_FIELD = "docid"  # Confirmed against the live API.
# doc[0] exposes both `docid` (numeric, e.g. 1057111) and `halId_s`
# (e.g. hal-01057111). `docid_i` does NOT exist. docid is the join key.


def search_all(params: dict[str, Any], page_size: int = 1000) -> list[dict[str, Any]]:
    """Paginate a query to completion via cursorMark.

    NOT start/rows. Measured: for structId_i:466633 under the anchor,
    numFound=7547 but start/rows paging yielded only 6276 distinct docids -- it
    silently dropped 1271 documents (~17%). Deep paging on a live Solr index
    reorders equal-scoring documents between requests, so rows fall through the
    page boundaries. Every gold answer built that way is quietly under-recalled,
    and nothing in the pipeline would have flagged it.

    cursorMark is supported by the endpoint and is stable by construction:
    it pages on a total ordering rather than an offset. It requires a `sort`
    that ends in a unique tiebreaker field -- docid.
    """
    out: list[dict[str, Any]] = []
    cursor = "*"
    seen_cursors: set[str] = set()
    while True:
        p = dict(params)
        # A sort on the unique key is mandatory for cursorMark; if the caller
        # supplied their own sort, docid is appended as the tiebreaker.
        caller_sort = p.get("sort")
        if caller_sort and "docid" not in caller_sort:
            p["sort"] = f"{caller_sort},docid asc"
        else:
            p["sort"] = "docid asc"
        p.update({"rows": page_size, "cursorMark": cursor})
        p.pop("start", None)
        resp = raw_search(p)
        docs = resp["response"]["docs"]
        out.extend(docs)
        nxt = resp.get("nextCursorMark")
        # Solr signals exhaustion by returning the cursor unchanged.
        if not docs or nxt is None or nxt == cursor or nxt in seen_cursors:
            break
        seen_cursors.add(cursor)
        cursor = nxt
    return out


STRICT = True
# TEST SEAM. The numFound cross-check below is a load-bearing guard, not a
# nicety, so mutation tests need to be able to switch it off in order to prove
# that. Nothing in the production path ever assigns to this; if you find
# yourself wanting to, the honest move is to fix the query instead.


def docid_set(params: dict[str, Any], strict: bool | None = None) -> set[str]:
    """The canonical oracle return type: a set of document identifiers.

    With strict (the default for oracle construction) this cross-checks the
    collected set size against Solr's own numFound and raises on a mismatch.
    A silently short docid set is the single most dangerous failure mode in this
    codebase: it produces a plausible-looking gold answer that is simply wrong,
    and it penalises exactly the thorough agents you are trying to reward.
    """
    if strict is None:
        strict = STRICT
    docs = search_all(params)
    ids = {str(d[ID_FIELD]) for d in docs}
    if strict:
        p = dict(params)
        p.update({"rows": 0, "wt": "json"})
        p.pop("cursorMark", None)
        p.pop("start", None)
        expected = raw_search(p)["response"]["numFound"]
        if len(ids) != expected:
            raise RuntimeError(
                f"docid_set incomplete: collected {len(ids)} unique docids "
                f"({len(docs)} rows) but numFound={expected}. "
                f"fq={params.get('fq')!r}"
            )
    return ids


def facet(params: dict[str, Any], field: str, limit: int = 10000) -> list[tuple[str, int]]:
    p = dict(params)
    p.update({
        "rows": 0,
        "facet": "true",
        "facet.field": field,
        "facet.limit": limit,
        "facet.mincount": 1,
        "facet.sort": "count",
    })
    resp = raw_search(p)
    flat = resp["facet_counts"]["facet_fields"][field]
    return [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]