#!/usr/bin/env python3
"""Counting, capping, never-caching proxy in front of the HAL API.

WHY AT THE NETWORK LAYER AND NOT THE TOOL LAYER. halbench's ToolExecutor meters
the budget inside the tool implementation, which works only while every HAL
request goes through that implementation. The moment the agent is allowed a
generic shell -- curl, python, wget -- the tool-layer meter is blind, and the
budget stops being a cap and becomes a suggestion. A proxy is the only
enforcement point that holds no matter which route the agent takes, because the
cap lives where the packets are, not where the code is.

Three guarantees, in the order they matter:

  1. COUNTS every request, whatever issued it. The count is independent of the
     agent-side meter, so the two can be cross-checked -- and because the two
     routes are genuinely independent, a disagreement is self-detecting rather
     than a shared blind spot.
  2. REFUSES past the ceiling, with an explicit error body and HTTP 429. It does
     NOT silently return a stale or empty result: a refusal that looks like an
     answer is how a budget-blown episode gets scored as a clean solve.
  3. NEVER CACHES. Every request is forwarded live. data/cache holds the
     GENERATION-time responses, so a cache hit can hand the agent the oracle's
     own result set.

    python hal_budget_proxy.py --port 8100 --max-requests 30 \
        --stats-file runs/hal_L1_item.json
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "https://api.archives-ouvertes.fr"
MAX_REQUESTS: int | None = None
STATS_FILE: str | None = None

_lock = threading.Lock()
_stats: dict = {"requests": 0, "refused_over_budget": 0, "errors": 0,
                "max_requests": None, "by_path": {}, "log": []}


def _snapshot() -> None:
    if STATS_FILE:
        with open(STATS_FILE, "w") as fh:
            json.dump(_stats, fh, indent=2)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code: int, obj: dict) -> None:
        payload = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path.rstrip("/").endswith("__stats"):
            with _lock:
                self._json(200, _stats)
            return

        path = self.path
        base_path = urllib.parse.urlparse(path).path

        with _lock:
            over = (MAX_REQUESTS is not None and _stats["requests"] >= MAX_REQUESTS)
            if over:
                _stats["refused_over_budget"] += 1
                _snapshot()
        if over:
            # Loud, and shaped like an error rather than a result. The agent is
            # told the budget is gone so it can still submit what it has -- the
            # same contract as ToolExecutor's pre-flight refusal.
            self._json(429, {"error": "api_budget_exhausted",
                             "message": f"This task's HAL request budget of "
                                        f"{MAX_REQUESTS} is used up. No further "
                                        f"HAL requests will succeed. Submit your "
                                        f"answer with what you already have.",
                             "requests_used": _stats["requests"],
                             "max_requests": MAX_REQUESTS})
            return

        with _lock:
            _stats["requests"] += 1
            _stats["by_path"][base_path] = _stats["by_path"].get(base_path, 0) + 1
            n = _stats["requests"]

        url = UPSTREAM + path
        try:
            up = urllib.request.urlopen(
                urllib.request.Request(url, headers={
                    "User-Agent": "halbench-pi-eval/1.0"}), timeout=90)
            payload, code = up.read(), up.status
            ctype = up.headers.get("Content-Type", "application/json")
        except urllib.error.HTTPError as e:
            payload, code = e.read(), e.code
            ctype = e.headers.get("Content-Type", "application/json")
            with _lock:
                _stats["errors"] += 1
        except Exception as exc:                              # noqa: BLE001
            with _lock:
                _stats["errors"] += 1
                _snapshot()
            self._json(502, {"error": "upstream_failure", "message": str(exc)})
            return

        with _lock:
            _stats["log"].append({"n": n, "path": base_path, "status": code,
                                  "query": urllib.parse.urlparse(path).query[:400]})
            _snapshot()

        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        # Surfaced so the agent -- and the trace -- can see the budget draining.
        self.send_header("X-Halbench-Requests-Used", str(n))
        if MAX_REQUESTS is not None:
            self.send_header("X-Halbench-Requests-Max", str(MAX_REQUESTS))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        # HAL quirk: a POST honours only the LAST fq and silently discards the
        # rest, answering HTTP 200 with a confident number for a query nobody
        # asked. Refusing it here means the pi arm cannot produce that failure.
        self._json(405, {"error": "post_not_allowed",
                         "message": "The HAL search endpoint silently drops all "
                                    "but one fq on POST. Use GET."})


def main() -> int:
    global UPSTREAM, MAX_REQUESTS, STATS_FILE
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--max-requests", type=int, default=None)
    ap.add_argument("--upstream", default=UPSTREAM)
    ap.add_argument("--stats-file", default=None)
    a = ap.parse_args()
    UPSTREAM = a.upstream.rstrip("/")
    MAX_REQUESTS = a.max_requests
    STATS_FILE = a.stats_file
    _stats["max_requests"] = MAX_REQUESTS
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"hal budget proxy :{a.port} -> {UPSTREAM} cap={MAX_REQUESTS}",
          file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _snapshot()
    return 0


if __name__ == "__main__":
    sys.exit(main())
