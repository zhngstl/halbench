#!/usr/bin/env python3
"""MCP stdio server exposing halbench's ToolExecutor to Claude Code (`claude -p`).

The Claude Code counterpart of pi_bridge.py + ext/halbench.ts. It calls THE SAME
ToolExecutor, through the same budget proxy (pi_bridge._route_through_proxy), so
"30 API requests at L1" is the same counter as in the pi and llama.cpp arms.

Hand-rolled JSON-RPC (newline-delimited, MCP stdio transport) rather than the
`mcp` SDK: four methods are needed, and not adding a dependency keeps the root
environment unchanged.

Writes the same per-item files the pi extension writes, into HALBENCH_RUN_DIR:
    trace_<item>.jsonl     every tool call
    progress_<item>.json   rewritten after every call (liveness + partial state)
    answer_<item>.json     on submit_answer (outcome "submitted")
Turn counting and the turn limit live in run_cc_eval.py, which sees the
assistant messages on Claude Code's stream; this process only sees tool calls.

Stdout carries protocol ONLY -- everything the HAL client prints goes to stderr.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from pathlib import Path

from halbench.agent.agent_tools import TERMINAL_TOOL, ToolExecutor, tool_schemas
from halbench.agent.pi_bridge import _route_through_proxy
from halbench.core import budget as bud
from halbench.core import hal

REFS = os.environ.get("HALBENCH_REFS", "on")
LEVEL = os.environ.get("HALBENCH_LEVEL", "L1")
ITEM_ID = os.environ.get("HALBENCH_ITEM_ID", "unknown-item")
RUN_DIR = Path(os.environ.get("HALBENCH_RUN_DIR", "/tmp/halbench-cc"))
CACHE = os.environ.get("HALBENCH_CACHE", "live")
HAL_BASE = os.environ.get("HALBENCH_HAL_BASE", "")

TRACE = RUN_DIR / f"trace_{ITEM_ID}.jsonl"
PROGRESS = RUN_DIR / f"progress_{ITEM_ID}.json"
ANSWER = RUN_DIR / f"answer_{ITEM_ID}.json"


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _log(rec: dict) -> None:
    with open(TRACE, "a") as fh:
        fh.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec},
                            ensure_ascii=False) + "\n")


def main() -> int:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    hal.FORCE_LIVE = (CACHE == "live")
    if HAL_BASE:
        _route_through_proxy(HAL_BASE)
    ceiling = bud.ceiling_for(LEVEL)
    ex = ToolExecutor(refs=(REFS == "on"), max_api_calls=ceiling)
    schemas = tool_schemas(ex.refs_enabled)
    tool_calls = 0
    submitted = False

    def progress() -> None:
        PROGRESS.write_text(json.dumps({
            "item_id": ITEM_ID, "level": LEVEL, "refs": REFS,
            "tool_calls": tool_calls, "api_calls_used": ex.api_calls,
            "max_api_calls": ex.max_api_calls, "submitted": submitted,
        }, indent=2))

    _log({"event": "server_start", "item_id": ITEM_ID, "level": LEVEL,
          "refs": REFS, "max_api_calls": ceiling, "cache": CACHE,
          "force_live": hal.FORCE_LIVE, "hal_base": hal.BASE})
    progress()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        mid, method = msg.get("id"), msg.get("method")
        if mid is None:                 # notification (initialized, cancelled)
            continue
        try:
            if method == "initialize":
                res = {"protocolVersion": (msg.get("params") or {}).get(
                           "protocolVersion", "2025-06-18"),
                       "capabilities": {"tools": {}},
                       "serverInfo": {"name": "halbench", "version": "1"}}
            elif method == "ping":
                res = {}
            elif method == "tools/list":
                res = {"tools": [{"name": s["function"]["name"],
                                  "description": s["function"]["description"],
                                  "inputSchema": s["function"]["parameters"]}
                                 for s in schemas]}
            elif method == "tools/call":
                p = msg.get("params") or {}
                name, args = p.get("name"), p.get("arguments") or {}
                tool_calls += 1
                if submitted:
                    res = {"content": [{"type": "text",
                                        "text": "Answer already submitted."}],
                           "isError": True}
                    _log({"event": "blocked", "name": name,
                          "reason": "after_submit"})
                else:
                    err = None
                    try:
                        with contextlib.redirect_stdout(sys.stderr):
                            result = ex.call(name, args)
                    except Exception as exc:                # noqa: BLE001
                        err = f"{type(exc).__name__}: {exc}"
                    _log({"event": "tool_call", "name": name, "args": args,
                          "api_calls_used": ex.api_calls, "ok": err is None,
                          "error": err,
                          "budget_exhausted": ex.budget_exhausted,
                          "refusals": ex.refusals})
                    if err is None and name == TERMINAL_TOOL:
                        submitted = True
                        ANSWER.write_text(json.dumps({
                            "item_id": ITEM_ID, "level": LEVEL, "refs": REFS,
                            "answer": ex.answer, "outcome": "submitted",
                            "api_calls_used": ex.api_calls,
                            "max_api_calls": ex.max_api_calls,
                            "budget_exhausted": ex.budget_exhausted,
                            "refusals": ex.refusals, "tool_calls": tool_calls,
                        }, indent=2, ensure_ascii=False))
                        _log({"event": "answer_written",
                              "api_calls_used": ex.api_calls})
                    progress()
                    res = {"content": [{"type": "text", "text": json.dumps(
                               result if err is None else {"error": err},
                               ensure_ascii=False)}],
                           "isError": err is not None}
            else:
                _emit({"jsonrpc": "2.0", "id": mid, "error": {
                    "code": -32601, "message": f"unknown method {method}"}})
                continue
            _emit({"jsonrpc": "2.0", "id": mid, "result": res})
        except Exception as exc:                            # noqa: BLE001
            _emit({"jsonrpc": "2.0", "id": mid, "error": {
                "code": -32603, "message": f"{type(exc).__name__}: {exc}"}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
