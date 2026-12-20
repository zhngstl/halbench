"""The agent loop.

Talks to an OpenAI-compatible endpoint -- in practice `llama serve` on port 8080:

    llama serve -hf <repo>:Q4_K_M --port 8080 -c 32768 -ngl 999 -fa on --jinja

`--jinja` is not optional. Without it llama.cpp does not apply the model's chat
template's tool-call grammar and never emits a parsed `tool_calls` array, so every
episode ends in no_submission and the run looks like total model failure when it
is actually a serving flag.

Two things this module refuses to do, both deliberate:

1. NO FREE-TEXT ANSWER PARSING. The answer arrives as a submit_answer tool call.
   A regex over prose would silently mis-extract and the resulting score would be
   measuring the regex. A model that ends its turn without calling submit_answer
   is recorded as `no_submission`, which is a different fact from a wrong answer
   and is reported separately.

2. NO SILENT FAILURE BUCKETS. malformed_tool_call, no_submission,
   max_calls_exhausted, context_exhausted and server_error are counted apart from
   accuracy. Ornith-1.0 shipped a chat template with a hard raise_exception on
   message order that broke tool calling in llama.cpp, and Qwen3.6-35B-A3B is
   documented as prone to malformed tool calls and reasoning loops. Folding any
   of that into "0% accuracy" would report a serving bug as a model result.
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict
from typing import Any

from openai import OpenAI, RateLimitError

from halbench.agent.agent_tools import TERMINAL_TOOL, ToolExecutor, tool_schemas
from halbench.core import hal
from halbench.core.schema import Trace

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"

# THE BUDGET IS HAL API REQUESTS, NOT TOOL INVOCATIONS.
#
# Billing tool invocations was wrong, and measurably so. Of 96 budget units in
# the refs-on run, 40 (42%) touched no network at all -- reference lookups and
# submit_answer -- against 14 of 184 (8%) in refs-off. So the same nominal cap
# squeezed the refs-off arm several times harder than the refs-on arm, and that
# was the arm scoring worse. It also billed submit_answer, so an agent at the
# cap could not submit at all, which is why every exhausted episode had an empty
# prediction.
#
# API requests are the resource that actually matters: they are the cost, the
# politeness constraint, and the quantity the panel's own difficulty measure is
# derived from (`n_api_calls`), so an agent's spend is directly comparable to the
# reference solution's. hal.API_CALLS counts real HTTP.
MAX_API_CALLS = 30

# Loop guard only, deliberately far above MAX_API_CALLS. Local reference lookups
# and repeated submit attempts cost no API budget, so a confused model could
# otherwise spin forever without spending anything.
MAX_TURNS = 45

# Outcomes. Exactly one is assigned per episode.
SUBMITTED = "submitted"
NO_SUBMISSION = "no_submission"
API_BUDGET_EXCEEDED = "api_budget_exceeded"
TURN_LIMIT = "turn_limit"
CONTEXT_EXHAUSTED = "context_exhausted"
MALFORMED_TOOL_CALLS = "malformed_tool_calls"
SERVER_ERROR = "server_error"

_CONTEXT_MARKERS = ("context", "n_ctx", "kv cache")
_TRUNCATED_TOOL_CALL_MARKERS = ("failed to parse tool call",
                                "parse error", "unexpected end of input",
                                "missing closing quote")
MAX_TRUNCATION_RETRIES = 3

# How many times to remind a model that it still owes a submit_answer call.
# Two is enough to separate "did not know the protocol" from "will not comply";
# more would start doing the model's turn-taking for it.
MAX_SUBMIT_NUDGES = 2
# A rate-limited remote API (e.g. DeepSeek: 246k tok/min, 50 req/min) returns
# HTTP 429 when a limit is crossed. That is RECOVERABLE (wait, retry the same
# turn) -- not a model failure -- so it must not land in the server_error bucket.
MAX_RATELIMIT_RETRIES = 8


class RateLimiter:
    """Token+request bucket over a rolling 60s window; a no-op if both limits are
    None (the local llama.cpp models). Proactive: sleeps before a call that would
    breach the window. The 429 handler in run_item is the reactive backstop for
    whatever the pre-call token estimate misses (or a single call larger than the
    whole per-minute budget, which no amount of waiting can fit)."""

    def __init__(self, tpm: int | None = None, rpm: int | None = None,
                 margin: float = 0.9) -> None:
        self.tpm = tpm
        self.rpm = rpm
        self.margin = margin
        self._tok: deque[tuple[float, int]] = deque()
        self._req: deque[float] = deque()

    def _prune(self, now: float) -> None:
        while self._tok and now - self._tok[0][0] > 60:
            self._tok.popleft()
        while self._req and now - self._req[0] > 60:
            self._req.popleft()

    def acquire(self, est_tokens: int) -> None:
        if not (self.tpm or self.rpm):
            return
        cap = self.tpm * self.margin if self.tpm else None
        # A single call bigger than the whole budget can never fit a 60s window;
        # do not spin -- proceed and let the 429 handler deal with it.
        gate_tokens = cap is not None and est_tokens <= cap
        while True:
            now = time.time()
            self._prune(now)
            used = sum(t for _, t in self._tok)
            tok_ok = (not gate_tokens) or (used + est_tokens <= cap)
            req_ok = (self.rpm is None) or (len(self._req) + 1 <= self.rpm)
            if tok_ok and req_ok:
                self._req.append(now)
                return
            waits = []
            if not tok_ok and self._tok:
                waits.append(60 - (now - self._tok[0][0]))
            if not req_ok and self._req:
                waits.append(60 - (now - self._req[0]))
            time.sleep(min(max(0.1, min(waits) if waits else 1.0), 60))

    def record(self, tokens: int | None) -> None:
        if self.tpm:
            self._tok.append((time.time(), tokens or 0))


def _est_tokens(messages: list[dict[str, Any]],
                sampling: dict[str, Any] | None) -> int:
    """Cheap pre-call token estimate for the bucket: ~4 chars/token over the
    conversation, plus a constant for tool schemas/role overhead, plus the
    completion budget. Rough on purpose -- the 429 backstop covers the slack."""
    chars = sum(len(str(m.get("content") or "")) for m in messages)
    return chars // 4 + 800 + int((sampling or {}).get("max_tokens", 1024))


def _retry_after(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) or {}
    ra = headers.get("retry-after") or headers.get("Retry-After")
    if ra:
        try:
            return float(ra)
        except (TypeError, ValueError):
            return None
    return None


def make_client(base_url: str = DEFAULT_BASE_URL, api_key: str = "none") -> OpenAI:
    # llama.cpp ignores the key but the SDK requires one to be set.
    #
    # timeout raised 600 -> 1200: a thinking-mode <think> trace up to max_tokens
    # (16384) at the 27B's ~20-25 tok/s can take >600s, and the 600s cap was
    # firing as APITimeoutError, losing episodes through no fault of the model.
    # max_retries 2 -> 1: the SDK retries timeouts, so a genuinely stuck turn
    # would cost up to 3x the timeout before erroring. One retry keeps
    # transient-blip recovery without the 3x amplification.
    return OpenAI(base_url=base_url, api_key=api_key, timeout=1200.0, max_retries=1)


def _looks_like_unparsed_tool_call(text: str) -> bool:
    """Did the model emit a tool call as prose instead of via the API?

    This is the signature of a chat-template mismatch rather than a model that
    chose not to use tools, and the two deserve different diagnoses.
    """
    if not text:
        return False
    t = text.strip()
    return ("<tool_call>" in t or "<|tool_call" in t
            or '"name"' in t and '"arguments"' in t
            or t.startswith("{") and '"name"' in t)


def run_item(
    client: OpenAI,
    model: str,
    item: dict[str, Any],
    system_prompt: str,
    *,
    refs: bool,
    run_id: str,
    seed: int,
    lang: str = "en",
    max_api_calls: int | None = MAX_API_CALLS,
    max_turns: int = MAX_TURNS,
    sampling: dict[str, Any] | None = None,
    extra_body: dict[str, Any] | None = None,
    rate_limiter: "RateLimiter | None" = None,
) -> tuple[Trace, dict[str, Any]]:
    """Run one item to completion. Returns (Trace, outcome-record)."""
    ex = ToolExecutor(refs=refs, max_api_calls=max_api_calls)
    tools = tool_schemas(refs)
    question = item[f"question_{lang}"]

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]

    outcome = NO_SUBMISSION
    malformed = 0
    total_tokens = 0
    last_text = ""
    error_detail: str | None = None
    t0 = time.time()

    turns = 0
    truncation_retries = 0
    ratelimit_retries = 0
    n_reasoning_chars = n_reasoning_turns = 0
    submit_nudges = 0
    while True:
        turns += 1
        if turns > max_turns:
            outcome = TURN_LIMIT
            break
        if rate_limiter is not None:
            rate_limiter.acquire(_est_tokens(messages, sampling))
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, tools=tools,
                tool_choice="auto", seed=seed,
                **(sampling or {}),
                **({"extra_body": extra_body} if extra_body else {}),
            )
        except Exception as exc:                              # noqa: BLE001
            detail = f"{type(exc).__name__}: {exc}"
            low = detail.lower()
            # HTTP 429 from a rate-limited API is recoverable: wait out the window
            # (honouring Retry-After) and retry the SAME turn -- never a failure.
            if isinstance(exc, RateLimitError) or any(
                    m in low for m in ("rate limit", "ratelimit",
                                       "too many requests", "error code: 429")):
                ratelimit_retries += 1
                if ratelimit_retries > MAX_RATELIMIT_RETRIES:
                    outcome = SERVER_ERROR
                    error_detail = f"429 unresolved after retries: {detail}"
                    break
                time.sleep(_retry_after(exc) or min(2 ** ratelimit_retries, 60))
                turns -= 1          # this attempt did not happen; do not count it
                continue
            # A truncated tool call is the model's problem, not the server's, and
            # it is RECOVERABLE. llama.cpp answers HTTP 500 "Failed to parse tool
            # call arguments as JSON" when generation stops mid-argument, which
            # happens whenever a model tries to paste a long docid list. Killing
            # the episode there cost 3 of 23 episodes and scored them as failures
            # that had nothing to do with the task. Tell the model and let it
            # retry with a shorter argument.
            if any(m in low for m in _TRUNCATED_TOOL_CALL_MARKERS):
                malformed += 1
                truncation_retries += 1
                if truncation_retries > MAX_TRUNCATION_RETRIES:
                    outcome = MALFORMED_TOOL_CALLS
                    error_detail = detail
                    break
                messages.append({
                    "role": "user",
                    "content": ("Your last tool call was cut off before it "
                                "finished, so its arguments were not valid JSON. "
                                "Send it again with a shorter argument -- split a "
                                "long docid list across several calls, or query "
                                "with a filter instead of listing ids."),
                })
                continue
            outcome = (CONTEXT_EXHAUSTED
                       if any(m in low for m in _CONTEXT_MARKERS)
                       else SERVER_ERROR)
            error_detail = detail
            break

        if getattr(resp, "usage", None):
            total_tokens = resp.usage.total_tokens or total_tokens
            if rate_limiter is not None:
                rate_limiter.record(resp.usage.total_tokens)

        msg = resp.choices[0].message
        # A reasoning-mode response carries its trace in a NON-STANDARD
        # `reasoning` field, not in `content`. Observed with DeepSeek-V4 on the
        # remote OpenAI-compatible provider:
        # with reasoning_effort set, `reasoning` runs 220-1181 chars while
        # `content` holds only the answer; with it unset, `reasoning` is "".
        # The OpenAI SDK drops unknown fields off the typed model, so it has to
        # be read from model_extra. Captured for the trace and token accounting
        # -- without it a thinking run looks identical to a non-thinking one in
        # every artifact we keep. Local llama.cpp models simply never set it.
        reasoning = (getattr(msg, "reasoning", None)
                     or (getattr(msg, "model_extra", None) or {}).get("reasoning")
                     or "")
        if reasoning:
            n_reasoning_chars += len(reasoning)
            n_reasoning_turns += 1
        last_text = msg.content or last_text
        calls = msg.tool_calls or []

        if not calls:
            # No tool call. If the text looks like a tool call the template
            # failed to parse, say so -- that is a serving bug, not a refusal.
            if _looks_like_unparsed_tool_call(msg.content or ""):
                malformed += 1
                outcome = NO_SUBMISSION
                break

            # NUDGE, not free-text parsing.
            #
            # Some models end episodes by writing a markdown report with an
            # "## Answer" section instead of calling submit_answer -- and those
            # reports often contain the right answer. Scoring those 0 measures
            # protocol adherence and calls it bibliometric capability, and it
            # does so asymmetrically across models, so a cross-model comparison
            # would mostly measure who followed the submission rule.
            #
            # The fix is to tell the model it still owes a submit_answer call, not
            # to regex its prose. Parsing prose would import exactly the
            # measurement error this harness was built to avoid; a reminder costs
            # nothing and leaves the task itself untouched.
            if submit_nudges < MAX_SUBMIT_NUDGES:
                submit_nudges += 1
                messages.append({
                    "role": "assistant", "content": msg.content or ""})
                messages.append({
                    "role": "user",
                    "content": ("You have not submitted an answer yet. Prose is "
                                "not recorded -- only a submit_answer tool call "
                                "is. Call submit_answer now with your final docid "
                                "list and the derived figure the question asked "
                                "for. If you believe there are no matching "
                                "papers, submit an empty list and 0."),
                })
                continue
            outcome = NO_SUBMISSION
            break

        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name,
                              "arguments": c.function.arguments}}
                for c in calls
            ],
        })

        done = False
        for c in calls:
            name = c.function.name
            try:
                args = json.loads(c.function.arguments or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be a JSON object")
            except Exception as exc:                          # noqa: BLE001
                malformed += 1
                messages.append({
                    "role": "tool", "tool_call_id": c.id,
                    "content": json.dumps({
                        "error": f"could not parse your arguments as JSON "
                                 f"({exc}). Re-send them as a JSON object."}),
                })
                continue

            result = ex.call(name, args)
            # content must be a STRING for the OpenAI wire format; the Qwen3
            # chat template also does `content if content is string else ''`,
            # so a dict here would arrive as an empty tool result.
            messages.append({"role": "tool", "tool_call_id": c.id,
                             "content": json.dumps(result, ensure_ascii=False,
                                                   default=str)})
            if name == TERMINAL_TOOL and ex.answer is not None:
                done = True

        if done:
            outcome = SUBMITTED
            break

    wall = time.time() - t0
    predicted = ex.answer["docids"] if ex.answer else []

    # The user-facing rule: exceeding the API budget IS a failure, even if the
    # model then submitted something. Record it as its own outcome so a
    # budget-blown answer can never be counted as a clean solve.
    # max_api_calls is None in --uncensored runs, where by definition nothing
    # can be over budget -- that is the point of lifting the cap.
    over_budget = bool(max_api_calls is not None
                       and (ex.api_calls > max_api_calls or ex.budget_exhausted))
    if over_budget and outcome == SUBMITTED:
        outcome = API_BUDGET_EXCEEDED

    trace = Trace(
        item_id=item["item_id"], run_id=run_id, seed=seed, model=model,
        # The mode is READ FROM hal, not asserted. This string used to end in a
        # literal "/live" regardless of what actually happened, so a trace
        # produced against a warm cache claimed to be a live run -- and
        # "validated offline, then timestamped live" became a claim the
        # artifacts could not back.
        scaffold=f"halbench-harness/refs={'on' if refs else 'off'}"
                 f"/max_api_calls={max_api_calls}"
                 f"/{'live' if hal.FORCE_LIVE else 'cache-first'}",
        anchor=item["anchor"], ref_versions=item["ref_versions"],
        calls=ex.calls,
        final_answer_raw=json.dumps(ex.answer, ensure_ascii=False)
        if ex.answer else last_text,
        predicted_docids=sorted(predicted),
        wall_time_s=round(wall, 2), total_tokens=total_tokens or None,
    )
    # THE WHOLE CONVERSATION, attached rather than declared on the dataclass
    # (schema.Trace is shared with the generator's logging). `messages` already
    # holds every assistant turn, every tool call and every tool RESULT BODY --
    # ToolCall only keeps a sha256 of the result, so without this an answer that
    # was visible in a tool result or in prose is unrecoverable after the run.
    # That matters most for the episodes that fail: no_submission,
    # api_budget_exceeded and turn_limit are exactly where you need to see what
    # the model had in hand when it stopped.
    object.__setattr__(trace, "transcript", _clip_messages(messages))

    record = {
        "item_id": item["item_id"],
        "family": item["family"],
        "outcome": outcome,
        "malformed_tool_calls": malformed,
        "submit_nudges": submit_nudges,
        # Evidence that a reasoning mode was actually ACTIVE, rather than merely
        # requested. The remote provider silently ignores `thinking: {"type": "enabled"}` and
        # honours only `reasoning_effort`, so a run tagged "thinking" can be
        # nothing of the sort. 0 here means the model did no separate reasoning.
        "n_reasoning_turns": n_reasoning_turns,
        "n_reasoning_chars": n_reasoning_chars,
        # Kept so a no_submission episode can be checked for an answer that was
        # present in prose but never submitted -- reported as a diagnostic, never
        # scored, so the strict metric stays strict.
        # Not truncated to 1200 any more: this is the only place an unsubmitted
        # answer survives, and the prose diagnostic reads it.
        "final_text": (last_text or "")[:20000],
        "n_tool_calls": len(ex.calls),
        "n_api_calls": ex.api_calls,
        "api_budget": max_api_calls,
        "over_budget": over_budget,
        # Calls stopped BEFORE they spent anything, because the pre-flight
        # estimate did not fit the remaining budget. A high count means the
        # agent kept asking for work it could not afford, which is a different
        # failure from spending the budget and getting the answer wrong.
        "n_budget_refusals": ex.refusals,
        "resolved_mode": "live" if hal.FORCE_LIVE else "cache-first",
        "n_turns": turns,
        "answer": ex.answer,
        "reported_count": ex.answer["count"] if ex.answer else None,
        "wall_time_s": round(wall, 2),
        "total_tokens": total_tokens or None,
        "error_detail": error_detail,
    }
    return trace, record


MAX_MESSAGE_CHARS = 24000       # per message, not per transcript


def _clip_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy the conversation, capping any single oversized message body.

    A `fl="*"` hal_search result is ~68,000 characters per record, so one tool
    message can dwarf the rest of a run. Clipping is per message and is MARKED,
    so a reader can tell a truncated result from a short one.
    """
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str) and len(c) > MAX_MESSAGE_CHARS:
            m = {**m, "content": c[:MAX_MESSAGE_CHARS],
                 "_clipped_chars": len(c) - MAX_MESSAGE_CHARS}
        out.append(m)
    return out


def trace_to_json(trace: Trace) -> dict[str, Any]:
    d = asdict(trace)
    d["transcript"] = getattr(trace, "transcript", None)
    # asdict only walks declared dataclass fields, so the per-call API cost
    # attached in ToolExecutor.call would be silently dropped -- which is exactly
    # the logging gap that would make real API load unrecoverable from traces.
    # Re-attach it here.
    for out, src in zip(d.get("calls", []), trace.calls):
        out["n_api_calls"] = getattr(src, "n_api_calls", None)
    d["total_api_calls"] = sum(c["n_api_calls"] or 0 for c in d.get("calls", []))
    return d


def probe_tool_calling(client: OpenAI, model: str,
                       sampling: dict[str, Any] | None = None,
                       extra_body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Does this model emit a well-formed tool call at all?

    Run this before any benchmark item. A model that fails here has a chat
    template or serving problem, and its benchmark score would be meaningless --
    Ornith-1.0's template raised on message order, breaking tool calls in
    llama.cpp entirely. Cheap, and it fails loudly instead of as a row of zeros.
    """
    tools = [{
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two integers and return the sum.",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
        },
    }]
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Use the add tool to compute 17 + 25."},
    ]
    try:
        resp = client.chat.completions.create(
            model=model, messages=messages, tools=tools, tool_choice="auto",
            seed=1, **(sampling or {}),
            **({"extra_body": extra_body} if extra_body else {}),
        )
    except Exception as exc:                                  # noqa: BLE001
        return {"ok": False, "stage": "first_call",
                "error": f"{type(exc).__name__}: {exc}"}

    msg = resp.choices[0].message
    calls = msg.tool_calls or []
    if not calls:
        return {"ok": False, "stage": "no_tool_call",
                "content": (msg.content or "")[:400],
                "looks_like_unparsed": _looks_like_unparsed_tool_call(
                    msg.content or "")}
    c = calls[0]
    try:
        args = json.loads(c.function.arguments or "{}")
    except Exception as exc:                                  # noqa: BLE001
        return {"ok": False, "stage": "bad_arguments",
                "raw": c.function.arguments, "error": str(exc)}

    # Second turn: feeding a tool RESULT back is where Ornith-1.0's template
    # raised, so a one-turn probe would have passed a broken model.
    messages.append({
        "role": "assistant", "content": msg.content or "",
        "tool_calls": [{"id": c.id, "type": "function",
                        "function": {"name": c.function.name,
                                     "arguments": c.function.arguments}}],
    })
    messages.append({"role": "tool", "tool_call_id": c.id,
                     "content": json.dumps({"sum": 42})})
    try:
        resp2 = client.chat.completions.create(
            model=model, messages=messages, tools=tools, seed=1,
            **(sampling or {}),
            **({"extra_body": extra_body} if extra_body else {}),
        )
    except Exception as exc:                                  # noqa: BLE001
        return {"ok": False, "stage": "tool_result_turn",
                "error": f"{type(exc).__name__}: {exc}",
                "note": ("the model emitted a tool call but the template "
                         "rejected the tool RESULT -- this is the Ornith-1.0 "
                         "chat-template failure mode")}

    text = resp2.choices[0].message.content or ""
    return {"ok": True, "tool": c.function.name, "args": args,
            "final_text": text[:300], "mentions_42": "42" in text}
