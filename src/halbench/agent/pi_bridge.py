#!/usr/bin/env python3
"""JSON-lines bridge exposing halbench's ToolExecutor to a non-Python harness.

WHY A BRIDGE AND NOT A REIMPLEMENTATION. The HAL tool surface is not a thin
wrapper over HTTP: it carries cursorMark enumeration, the byte-budget batching,
the document shrinker, the reference-file loaders, AND the API-request meter
that the per-level budget is defined in terms of. Rewriting that in TypeScript
would create a second derivation path, and the two copies would drift -- a
divergence between two copies of the query code would then present as model
behaviour.

So the pi arm and the llama.cpp arm call THE SAME ToolExecutor, and "budget" is
literally the same counter, not an equivalent one.

Protocol: one JSON object per line on stdin, one per line on stdout.

    -> {"op": "schemas"}
    <- {"ok": true, "schemas": [...openai function schemas...]}

    -> {"op": "call", "name": "hal_search", "args": {...}}
    <- {"ok": true, "result": {...}, "api_calls_used": 7,
        "budget_exhausted": false, "terminal": false}

    -> {"op": "state"}
    <- {"ok": true, "api_calls_used": 7, "refusals": 0, "answer": {...}|null,
        "budget_exhausted": false, "calls": [...]}

Stdout carries protocol ONLY. Anything the underlying code prints is rerouted to
stderr, because one stray print would desynchronise the line protocol and the
harness would misread a log line as a tool result.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import urllib.parse
import urllib.request

from halbench.agent.agent_tools import TERMINAL_TOOL, ToolExecutor, tool_schemas
from halbench.core import budget as bud
from halbench.core import hal


def _route_through_proxy(base: str) -> None:
    """Send every HAL request through the counting/capping proxy.

    TWO endpoints, not one. hal.BASE covers the search endpoint, but
    build_refs.ref_query hardcodes its own ref/structure/ URL and bypasses
    hal.raw_search entirely -- which is exactly why agent_tools charges
    hal_ref_structure by hand. Routing only hal.BASE would
    leave every structure resolution invisible to the proxy, and the two
    counters would disagree for a reason that is not the agent.

    agent_tools does `from build_refs import ref_query` INSIDE the handler, so
    it resolves from build_refs' globals at call time and this patch reaches it.
    (A name bound by a module-level `from build_refs import ref_query` would
    NOT see this patch; no such import is on this path, which the counter
    cross-check verifies.)
    """
    base = base.rstrip("/")
    hal.BASE = base + "/search/"
    from halbench.generation import build_refs

    def ref_query(q: str, rows: int = 60) -> list[dict]:
        url = (base + "/ref/structure/?q=" + urllib.parse.quote(q) +
               f"&fl={build_refs.REF_FL}&rows={rows}&wt=json")
        with urllib.request.urlopen(url, timeout=60) as fh:
            return json.loads(fh.read())["response"]["docs"]

    build_refs.ref_query = ref_query


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", choices=("on", "off"), required=True)
    ap.add_argument("--level", default=None,
                    help="oracle_steps level; sets the API ceiling via budget.py")
    ap.add_argument("--max-api-calls", type=int, default=None,
                    help="explicit ceiling; overrides --level")
    ap.add_argument("--venue-policy", default="provisional")
    ap.add_argument("--registry", default="national")
    # LIVE BY DEFAULT, for the same reason run_eval.py is. hal.raw_search is
    # cache-first and data/cache holds the GENERATION-time responses, so an
    # agent on a warm cache can be handed the oracle's own result set, and the
    # budget silently stops being a cost.
    ap.add_argument("--cache", choices=("live", "replay"), default="live")
    ap.add_argument("--hal-base", default=None,
                    help="route HAL traffic through this base URL (the budget "
                         "proxy), so the cap holds at the network layer too")
    a = ap.parse_args()

    hal.FORCE_LIVE = (a.cache == "live")
    if a.hal_base:
        _route_through_proxy(a.hal_base)

    ceiling = a.max_api_calls
    if ceiling is None:
        ceiling = bud.ceiling_for(a.level)

    ex = ToolExecutor(refs=(a.refs == "on"), venue_policy=a.venue_policy,
                      registry=a.registry, max_api_calls=ceiling)

    _emit({"ok": True, "op": "ready", "max_api_calls": ceiling,
           "refs": a.refs, "cache": a.cache, "force_live": hal.FORCE_LIVE,
           "hal_base": hal.BASE, "terminal_tool": TERMINAL_TOOL})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            _emit({"ok": False, "error": f"bad JSON: {e}"})
            continue

        op = req.get("op")
        try:
            if op == "schemas":
                _emit({"ok": True, "schemas": tool_schemas(ex.refs_enabled)})
            elif op == "call":
                name, args = req.get("name"), req.get("args") or {}
                # Reference-file loading and the HAL client both print; keep
                # every byte of it off the protocol channel.
                with contextlib.redirect_stdout(sys.stderr):
                    result = ex.call(name, args)
                _emit({"ok": True, "result": result,
                       "api_calls_used": ex.api_calls,
                       "max_api_calls": ex.max_api_calls,
                       "budget_exhausted": ex.budget_exhausted,
                       "refusals": ex.refusals,
                       "terminal": name == TERMINAL_TOOL,
                       "answer": ex.answer})
            elif op == "state":
                _emit({"ok": True, "api_calls_used": ex.api_calls,
                       "max_api_calls": ex.max_api_calls,
                       "budget_exhausted": ex.budget_exhausted,
                       "refusals": ex.refusals, "answer": ex.answer,
                       "calls": [{"name": c.name, "args": c.args,
                                  "n_api_calls": getattr(c, "n_api_calls", None)}
                                 for c in ex.calls]})
            elif op == "quit":
                return 0
            else:
                _emit({"ok": False, "error": f"unknown op {op!r}"})
        except Exception as exc:                            # noqa: BLE001
            _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}",
                   "api_calls_used": ex.api_calls})
    return 0


if __name__ == "__main__":
    sys.exit(main())
