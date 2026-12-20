#!/usr/bin/env python3
"""Local shim that adds `tool_choice` to OpenAI-completions requests.

WHY THIS EXISTS. On the remote OpenAI-compatible provider used for the paper,
with `tools` present but no `tool_choice`, some models (gemma-4-31B-it,
DeepSeek-V4-Flash) answer finish_reason=stop with NO tool call and EMPTY
content, while the same request with tool_choice="auto" yields tool calls.

halbench's own harness (harness.py) sends tool_choice="auto". pi's
openai-completions path never sends it and exposes no setting for it. So the
same model would score 0% under pi and normally under halbench, for a reason
that is not the model.

This proxy makes the two arms send the same request: point pi's provider
baseUrl at it (see README.md). It also injects per-model sampling, paces
requests against the provider's rate limits, and counts requests, giving a
check on the agent-side meter that does not depend on the agent-side code.

The upstream base URL is supplied by the user, via --upstream or the
HALBENCH_UPSTREAM_BASE_URL environment variable (e.g. https://HOST/v1 for a
remote provider, http://127.0.0.1:8080/v1 for a local llama.cpp server):

    HALBENCH_UPSTREAM_BASE_URL=https://HOST/v1 \
        python toolchoice_proxy.py --port 8099 --stats-file proxy_stats.json
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get("HALBENCH_UPSTREAM_BASE_URL", "")
TOOL_CHOICE = "auto"

# PER-MODEL SAMPLING. pi exposes no temperature/top_p flag and
# ProviderModelConfig carries no sampling field, so this is the only place the
# pi arm can be made to send what run_eval.py's MODELS table sends. Matching it
# matters because sampling is otherwise a free variable between the two arms,
# and a harness comparison that leaves one would be measuring both.
#
# deepseek + gemma: temperature 1.0 / top_p 0.95, per the provider's guidance
# and the deepseek4-flash entry in run_eval.py.
# gpt-oss-120b: NOTHING SENT ON PURPOSE. No documented recommended sampling was
# found, so the endpoint's own defaults are used rather than a guessed value
# copied from a different model -- a borrowed constant would look like a
# controlled setting while being an invention.
SAMPLING: dict[str, dict] = {
    "deepseek-ai/DeepSeek-V4-Flash-0731": {"temperature": 1.0, "top_p": 0.95},
    "google/gemma-4-31B-it":              {"temperature": 1.0, "top_p": 0.95},
    # "openai/gpt-oss-120b": intentionally absent -- API defaults
    #
    # LOCAL llama.cpp MODELS. These take run_eval.py's shared SAMPLING constant
    # (temperature 0.7 / top_p 0.8) rather than the 1.0/0.95 the remote models
    # use, because that is what the llama.cpp arm ran them at -- matching the
    # remote models instead would make the local pi arm
    # differ from the local run_eval arm by sampling as well as by harness, and
    # the harness is the thing under test.
    "ornith-ai/Ornith-1.5-9B-GGUF:Q4_K_M":  {"temperature": 0.7, "top_p": 0.8},
    # QWEN RUNS IN THINKING MODE on the pi arm. pi sends no
    # thinking switch llama.cpp understands and the Qwen3 template defaults to
    # thinking ON, so the 0.7/0.8 non-thinking sampling above was being applied
    # to a thinking model. Use run_eval.py's qwen3.8-27b-think arm instead:
    # Qwen3 thinking sampling 0.6/0.95/top_k 20/min_p 0, enable_thinking explicit.
    "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M":   {"temperature": 0.6, "top_p": 0.95,
                                             "top_k": 20, "min_p": 0,
                                             "chat_template_kwargs": {"enable_thinking": True}},
}
# ---------------------------------------------------------------------------
# Per-model rate limiting
# ---------------------------------------------------------------------------
# WHY HERE AND NOT IN pi. run_eval.py's arm is rate limited by
# harness.RateLimiter, seeded from its MODELS table. pi has no
# equivalent and no setting for one, so without this the two arms differ in a
# way that is not the harness under test: one backs off and the other does not.
# The shim is the only point both arms' traffic passes through.
#
# pi is a serial loop with one request in flight, so it cannot burst on
# REQUESTS; tokens are the binding constraint, since late-episode contexts are
# long enough to approach a per-minute token ceiling on their own.
#
# This mirrors harness.RateLimiter deliberately rather than importing it: the
# shim runs from the sandbox with its own cwd and must not depend on the
# benchmark's import graph. Keep the two in step.
LIMITS = {"rpm": 50, "tpm": 250_000, "margin": 0.9, "per_model": False}


class Bucket:
    """Rolling-60s token+request bucket. Proactive: sleeps BEFORE a call that
    would breach the window, so a 429 is a bug rather than the mechanism."""

    def __init__(self, rpm: int, tpm: int, margin: float) -> None:
        self.rpm, self.tpm, self.margin = rpm, tpm, margin
        self._tok: deque = deque()      # [ts, tokens] -- list, so it can be corrected
        self._req: deque = deque()
        self._lk = threading.Lock()
        self.waits = 0
        self.wait_s = 0.0

    def _prune(self, now: float) -> None:
        while self._tok and now - self._tok[0][0] > 60:
            self._tok.popleft()
        while self._req and now - self._req[0] > 60:
            self._req.popleft()

    def acquire(self, est_tokens: int) -> list:
        cap = self.tpm * self.margin
        rcap = self.rpm * self.margin
        # A single request larger than the entire per-minute budget can never
        # fit a 60s window. Do not spin forever -- let it through and let the
        # upstream 429 (counted in stats) be the record of it.
        gate_tokens = est_tokens <= cap
        t0 = time.time()
        while True:
            with self._lk:
                now = time.time()
                self._prune(now)
                used = sum(e[1] for e in self._tok)
                tok_ok = (not gate_tokens) or (used + est_tokens <= cap)
                req_ok = len(self._req) + 1 <= rcap
                if tok_ok and req_ok:
                    entry = [now, est_tokens]
                    self._tok.append(entry)
                    self._req.append(now)
                    waited = now - t0
                    if waited > 0.05:
                        self.waits += 1
                        self.wait_s += waited
                    return entry
                waits = []
                if not tok_ok and self._tok:
                    waits.append(60 - (now - self._tok[0][0]))
                if not req_ok and self._req:
                    waits.append(60 - (now - self._req[0]))
            time.sleep(min(max(0.1, min(waits) if waits else 1.0), 60))

    def correct(self, entry: list, actual: int) -> None:
        """Replace the pre-call estimate with what the response actually used."""
        with self._lk:
            entry[1] = actual


_BUCKETS: dict[str, Bucket] = {}
_bucket_lock = threading.Lock()

# SHARED BY DEFAULT. Per-model buckets let two arms running in parallel each
# look compliant while their combined token rate exceeds the account's
# per-minute ceiling, and the resulting upstream 429s hang pi episodes. So the
# bucket is keyed by ACCOUNT unless told otherwise (--per-model-limits).
SHARED_KEY = "__account__"

# Retries on 429 before giving up and forwarding it to pi. 5 attempts with
# exponential backoff capped at 60s covers ~2min of upstream saturation.
RETRY_MAX = 5


class QuotaExhausted(Exception):
    """The model's DAILY quota is gone. Distinct from a capacity 429 because
    the correct response is to stop the run, not to wait."""

    def __init__(self, model: str, detail: str) -> None:
        super().__init__(f"{model}: {detail}")
        self.model, self.detail = model, detail


def bucket_for(model: str) -> Bucket:
    key = model if LIMITS.get("per_model") else SHARED_KEY
    with _bucket_lock:
        if key not in _BUCKETS:
            _BUCKETS[key] = Bucket(LIMITS["rpm"], LIMITS["tpm"],
                                   LIMITS["margin"])
        return _BUCKETS[key]


def est_tokens(body: dict) -> int:
    """Pre-call estimate at ~4 chars/token over messages AND tool schemas, plus
    the completion allowance. The shim sees the real payload, so this is a
    better estimate than the caller could make -- tool schemas are a fixed
    multi-kB tax on every request in an agent loop and are easy to forget."""
    chars = 0
    for m in body.get("messages") or []:
        c = m.get("content")
        chars += len(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False))
        for tc in m.get("tool_calls") or []:
            chars += len(json.dumps(tc, ensure_ascii=False))
    chars += len(json.dumps(body.get("tools") or [], ensure_ascii=False))
    return chars // 4 + 500 + int(body.get("max_tokens") or 1024)


_USAGE_RE = re.compile(rb'"total_tokens"\s*:\s*(\d+)')


def usage_from_stream(tail: bytes) -> int | None:
    """pi streams, so usage arrives in the last SSE frames rather than in a
    JSON body. Scan a small tail buffer instead of buffering the response --
    buffering would change turn timing, which is the thing being measured."""
    hits = _USAGE_RE.findall(tail)
    return int(hits[-1]) if hits else None


_lock = threading.Lock()
_stats = {"requests": 0, "with_tools": 0, "injected": 0, "errors": 0,
          "rate_limited_429": 0, "throttle_waits": 0, "throttle_wait_s": 0.0,
          "sampling_injected": 0, "sampling_left_to_api": 0,
          "by_model": {}, "sampling_by_model": {}, "tokens_by_model": {},
          "rate_limited_by_model": {}, "rate_limit_retries": 0,
          "rate_limit_retry_s": 0.0, "quota_exhausted": False,
          "quota_exhausted_models": {}, "limits": None}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # keep the console clean; stats file is the record
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n)
        try:
            body = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            body = {}

        injected = False
        if body.get("tools") and "tool_choice" not in body:
            body["tool_choice"] = TOOL_CHOICE
            injected = True

        # Never override a value the caller set explicitly -- that would make
        # the proxy, not the experiment, decide the sampling.
        model = body.get("model", "?")
        applied = {}
        for k, v in SAMPLING.get(model, {}).items():
            if k not in body:
                body[k] = v
                applied[k] = v
        data = json.dumps(body).encode()

        with _lock:
            _stats["requests"] += 1
            if body.get("tools"):
                _stats["with_tools"] += 1
            if injected:
                _stats["injected"] += 1
            _stats["by_model"][model] = _stats["by_model"].get(model, 0) + 1
            if applied:
                _stats["sampling_injected"] += 1
                _stats["sampling_by_model"][model] = applied
            elif model not in SAMPLING:
                _stats["sampling_left_to_api"] += 1
                _stats["sampling_by_model"][model] = "api defaults (none sent)"

        # THROTTLE BEFORE THE SOCKET, not after a 429. Both arms share this
        # path, so pacing is applied identically to every arm.
        bkt = bucket_for(model)
        est = est_tokens(body)
        entry = bkt.acquire(est)

        url = UPSTREAM + self.path.split("/v1", 1)[-1]
        req = urllib.request.Request(url, data=data, method="POST")
        for k in ("Authorization", "Content-Type", "Accept"):
            if self.headers.get(k):
                req.add_header(k, self.headers[k])
        req.add_header("Content-Length", str(len(data)))

        # REACTIVE BACKOFF, because proactive pacing cannot cover this case: on
        # a shared endpoint a 429 can be other tenants' load rather than
        # anything this key did. Without a retry the 429 reaches pi, which hangs
        # without emitting a tool call, so a transient upstream condition would
        # become a permanent episode failure. harness.py has the same backstop.
        attempt = 0
        try:
          while True:
            try:
                up = urllib.request.urlopen(req, timeout=600)
                break
            except urllib.error.HTTPError as e:
                if e.code != 429 or attempt >= RETRY_MAX:
                    raise
                # TWO KINDS OF 429, AND THEY NEED OPPOSITE HANDLING. A transient
                # capacity 429 clears in seconds and must be retried. A DAILY
                # QUOTA 429 (body containing "per day exceeded") will not clear
                # soon: retrying it hands pi a 429 anyway, which hangs the
                # episode until the stall backstop, for every remaining item.
                peek = b""
                with contextlib.suppress(Exception):
                    peek = e.read()
                if b"per day exceeded" in peek:
                    with _lock:
                        _stats["quota_exhausted"] = True
                        _stats["quota_exhausted_models"][model] = True
                    raise QuotaExhausted(model, peek.decode(errors="replace"))
                ra = e.headers.get("Retry-After") if e.headers else None
                try:
                    wait = float(ra) if ra else 0.0
                except ValueError:
                    wait = 0.0
                wait = min(max(wait, 2.0 * (2 ** attempt)), 60.0)
                attempt += 1
                with _lock:
                    _stats["rate_limit_retries"] += 1
                    _stats["rate_limit_retry_s"] = round(
                        _stats["rate_limit_retry_s"] + wait, 1)
                time.sleep(wait)
                # urllib consumes the Request on error; rebuild it.
                req = urllib.request.Request(url, data=data, method="POST")
                for k in ("Authorization", "Content-Type", "Accept"):
                    if self.headers.get(k):
                        req.add_header(k, self.headers[k])
                req.add_header("Content-Length", str(len(data)))
        except urllib.error.HTTPError as e:          # forward the real status
            with _lock:
                _stats["errors"] += 1
                # A 429 that reaches here means the bucket was wrong, not that
                # backpressure is working. Counted apart so the two cannot be
                # read as the same thing.
                # Only counted after RETRY_MAX backoffs failed, so this is
                # "upstream stayed saturated", not "a 429 happened".
                if e.code == 429:
                    _stats["rate_limited_429"] += 1
                    _stats["rate_limited_by_model"][model] = \
                        _stats["rate_limited_by_model"].get(model, 0) + 1
            payload = e.read() or b'{"error":{"message":"upstream error"}}'
            self.send_response(e.code)
            self.send_header("Content-Type",
                             e.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        except QuotaExhausted as exc:
            with _lock:
                _stats["errors"] += 1
                _stats["rate_limited_429"] += 1
                _stats["rate_limited_by_model"][model] = \
                    _stats["rate_limited_by_model"].get(model, 0) + 1
            payload = json.dumps({"error": {"message": str(exc),
                                            "code": "daily_quota_exhausted"}}).encode()
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        except Exception as exc:                      # noqa: BLE001
            with _lock:
                _stats["errors"] += 1
            payload = json.dumps({"error": {"message": str(exc)}}).encode()
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        # Chunked passthrough so SSE streaming is not buffered into one blob --
        # pi streams, and a buffered proxy would change turn timing.
        self.send_response(up.status)
        ctype = up.headers.get("Content-Type", "application/json")
        self.send_header("Content-Type", ctype)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        tail = b""
        try:
            while True:
                chunk = up.read(4096)
                if not chunk:
                    break
                self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()
                tail = (tail + chunk)[-8192:]
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

        # NEVER CORRECT DOWNWARD. Some providers return implausibly small usage
        # blocks (a few tokens for a long request), so honouring them would
        # replace a 40k estimate with 5 and the token gate would silently stop
        # gating -- a limiter that reports itself as working
        # while doing nothing. max() means upstream can only ever tighten the
        # window, never loosen it, and the char/4 estimate remains the floor.
        actual = usage_from_stream(tail)
        if actual and actual > est:
            bkt.correct(entry, actual)
        with _lock:
            tb = _stats["tokens_by_model"].setdefault(
                model, {"est": 0, "actual": 0, "n_actual": 0})
            tb["est"] += est
            if actual:
                tb["actual"] += actual
                tb["n_actual"] += 1
                # Kept so the gap is visible rather than inferred: if upstream
                # usage is systematically below the estimate, any cost or token
                # figure taken from the provider's usage block is not reportable.
                if actual < est * 0.5:
                    tb["upstream_under_half_est"] = \
                        tb.get("upstream_under_half_est", 0) + 1
            _stats["throttle_waits"] = sum(b.waits for b in _BUCKETS.values())
            _stats["throttle_wait_s"] = round(
                sum(b.wait_s for b in _BUCKETS.values()), 1)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/__stats"):
            payload = json.dumps(_stats).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        url = UPSTREAM + self.path.split("/v1", 1)[-1]
        req = urllib.request.Request(url)
        if self.headers.get("Authorization"):
            req.add_header("Authorization", self.headers["Authorization"])
        try:
            up = urllib.request.urlopen(req, timeout=120)
            payload = up.read()
            self.send_response(up.status)
        except urllib.error.HTTPError as e:
            payload = e.read()
            self.send_response(e.code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main() -> int:
    global UPSTREAM
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--upstream", default=UPSTREAM,
                    help="OpenAI-compatible base URL to forward to, ending in "
                         "/v1 (default: $HALBENCH_UPSTREAM_BASE_URL)")
    ap.add_argument("--stats-file", default=None)
    ap.add_argument("--rpm", type=int, default=LIMITS["rpm"],
                    help="request/min ceiling of the provider (default 50)")
    ap.add_argument("--tpm", type=int, default=LIMITS["tpm"],
                    help="token/min ceiling of the provider (default 250000)")
    ap.add_argument("--margin", type=float, default=LIMITS["margin"],
                    help="fraction of the ceiling actually used")
    ap.add_argument("--per-model-limits", action="store_true",
                    help="give each model its own bucket. Default is one bucket "
                         "per ACCOUNT: per-model buckets let parallel arms "
                         "exceed a shared per-key ceiling while each bucket "
                         "reads as compliant.")
    a = ap.parse_args()
    if not a.upstream:
        ap.error("no upstream: pass --upstream or set HALBENCH_UPSTREAM_BASE_URL")
    UPSTREAM = a.upstream.rstrip("/")
    LIMITS.update({"rpm": a.rpm, "tpm": a.tpm, "margin": a.margin,
                   "per_model": a.per_model_limits})
    _stats["limits"] = dict(LIMITS)
    print(f"  {'per-model' if a.per_model_limits else 'SHARED per-account'} "
          f"limits: {a.rpm} req/min, {a.tpm:,} tok/min "
          f"(margin {a.margin}) -> {a.rpm * a.margin:.0f} req/min, "
          f"{a.tpm * a.margin:,.0f} tok/min effective", file=sys.stderr, flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"tool_choice shim on http://127.0.0.1:{a.port}/v1 -> {UPSTREAM}",
          file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if a.stats_file:
            with open(a.stats_file, "w") as fh:
                json.dump(_stats, fh, indent=2)
            print(f"\nwrote {a.stats_file}: {_stats}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
