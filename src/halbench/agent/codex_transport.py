"""Validate Codex requests BEFORE forwarding them to the Codex CLI's backend.

Only the runner holds gold. This transport receives the public question, prompt
and tool schemas. Credentials pass from Codex to the fixed upstream endpoint; they
are never written to traces. Unknown prompt blocks/tools fail closed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

import requests

UPSTREAM = "https://chatgpt.com/backend-api/codex/responses"
RESOURCE_HELPERS = {"list_mcp_resources", "list_mcp_resource_templates",
                    "read_mcp_resource"}


class IsolationError(ValueError):
    pass


def digest(value) -> str:
    if not isinstance(value, str):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(value.encode()).hexdigest()


def _text(message: dict) -> str:
    parts = message.get("content")
    if not isinstance(parts, list) or any(p.get("type") != "input_text" for p in parts):
        raise IsolationError("Unexpected non-text input message")
    return "".join(p["text"] for p in parts)


def _check_environment(text: str, work: Path) -> None:
    """Accept only Codex's small machine-context block, then remove it upstream."""
    try:
        node = ET.fromstring(text)
    except ET.ParseError as e:
        raise IsolationError("Unexpected user context") from e
    expected = {"cwd", "shell", "current_date", "timezone", "filesystem"}
    if node.tag != "environment_context" or {c.tag for c in node} != expected:
        raise IsolationError("Unexpected environment context fields")
    if len(node) != len(expected) or len(text) > 4000:
        raise IsolationError("Unexpected environment context size")
    if node.findtext("cwd") != str(work):
        raise IsolationError("Codex is not running in the episode scratch directory")
    for c in node:
        if c.tag != "filesystem" and (len(c) or len(c.text or "") > 200):
            raise IsolationError("Unexpected environment context content")


def prepare_request(body: dict, *, model: str, effort: str, prompt: str,
                    question: str, schemas: list[dict], work: Path) -> dict:
    """Allow exact benchmark instructions/tools; strip only known CLI scaffolding."""
    body = copy.deepcopy(body)
    if body.get("model") != model or body.get("reasoning", {}).get("effort") != effort:
        raise IsolationError("Requested model or reasoning effort changed")
    if body.get("store") is not False:
        raise IsolationError("Response storage must be disabled")
    if body.get("previous_response_id") or body.get("conversation"):
        raise IsolationError("Cross-request server-side conversation state is forbidden")
    expected = {s["function"]["name"]: s["function"] for s in schemas}
    seen: set[str] = set()

    def check_tools(groups):
        kept = []
        for group in groups:
            if group.get("type") == "namespace":
                ns = group.get("name")
                if ns == "functions":
                    if any(t.get("type") != "function" or t.get("name") not in
                           RESOURCE_HELPERS for t in group.get("tools", [])):
                        raise IsolationError("Unexpected built-in Codex tools")
                    continue  # MCP resource helpers are not benchmark tools.
                if ns != "mcp__halbench":
                    raise IsolationError(f"Unexpected tool namespace: {ns}")
                if group.get("description", "") != "Tools in the mcp__halbench namespace.":
                    raise IsolationError("Unexpected MCP namespace instructions")
                functions = group.get("tools", [])
            else:
                functions = [group]
            for t in functions:
                name = t.get("name", "")
                name = name.removeprefix("mcp__halbench__")
                if t.get("type") != "function" or name not in expected or name in seen:
                    raise IsolationError(f"Unexpected or duplicate tool: {name}")
                ref = expected[name]
                if t.get("parameters") != ref["parameters"] or t.get("description") != ref["description"]:
                    raise IsolationError(f"Tool schema changed: {name}")
                seen.add(name)
            kept.append(group)
        return kept

    if "tools" in body:
        body["tools"] = check_tools(body["tools"])
    instructions = body.get("instructions")
    prompt_count = 0
    if instructions:
        if instructions != prompt:
            raise IsolationError("Unexpected system instructions")
        prompt_count += 1
    question_count = 0
    env_count = 0
    clean = []
    for entry in body.get("input", []):
        kind, role = entry.get("type"), entry.get("role")
        if kind == "additional_tools":
            entry["tools"] = check_tools(entry.get("tools", []))
        elif role in ("developer", "system"):
            if kind != "message" or _text(entry) != prompt:
                raise IsolationError("Unexpected developer/system context")
            prompt_count += 1
        elif role == "user":
            text = _text(entry)
            if text == question:
                question_count += 1
            else:
                _check_environment(text, work)
                env_count += 1
                continue
        elif role == "assistant" or kind in ("reasoning", "function_call", "function_call_output"):
            # Only this episode's model messages and tool results are carried.
            if kind == "function_call":
                name = entry.get("name", "").removeprefix("mcp__halbench__")
                if name not in expected:
                    raise IsolationError(f"Unexpected tool call in history: {name}")
        else:
            raise IsolationError(f"Unexpected input kind: {kind}/{role}")
        clean.append(entry)
    if seen != set(expected) or prompt_count != 1 or question_count != 1 or env_count > 1:
        raise IsolationError("Missing/duplicate benchmark prompt, question or tool schemas")
    body["input"] = clean
    return body


class RequestGate:
    """Local authenticated transport with request auditing and a hard turn cap."""

    def __init__(self, *, model, effort, prompt, question, schemas, work,
                 audit: Path, max_turns: int, preflight=False, is_submitted=lambda: False):
        self.validation = dict(model=model, effort=effort, prompt=prompt,
                               question=question, schemas=schemas, work=work)
        self.audit = audit
        self.max_turns = max_turns
        self.preflight = preflight
        self.is_submitted = is_submitted
        self.closing = False
        self.requests = 0
        self.validated = 0
        self.outcome = None
        self.note = None
        self.usage = []
        self.rate_limits = {}
        self.lock = threading.Lock()
        self.server = None

    def log(self, record):
        with self.lock, self.audit.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def start(self):
        gate = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reject(self, status, message):
                data = json.dumps({"error": {"message": message}}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                if urlsplit(self.path).path != "/v1/responses":
                    gate.outcome, gate.note = "isolation_violation", "Unexpected inference endpoint"
                    return self.reject(400, gate.note)
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    if not 0 < length <= 16 * 1024 * 1024 or self.headers.get("Content-Encoding"):
                        raise IsolationError("Unexpected request encoding/size")
                    raw = json.loads(self.rfile.read(length))
                    body = prepare_request(raw, **gate.validation)
                except (ValueError, KeyError, TypeError) as e:
                    gate.outcome, gate.note = "isolation_violation", str(e)
                    gate.log({"event": "rejected", "reason": gate.note})
                    return self.reject(400, gate.note)
                gate.validated += 1
                gate.log({"event": "validated", "request": gate.requests + 1,
                          "model": body["model"], "effort": body["reasoning"]["effort"],
                          "prompt_sha256": digest(gate.validation["prompt"]),
                          "tool_names": sorted(s["function"]["name"] for s in gate.validation["schemas"]),
                          "input_sha256": digest(body["input"])})
                if gate.is_submitted():
                    return self.reject(400, "HALBENCH_SUBMITTED: the episode is complete")
                if gate.preflight:
                    if gate.validated > 1:
                        return self.reject(400, "HALBENCH_PREFLIGHT_COMPLETE")
                    # A synthetic response verifies MCP execution/approval and
                    # terminal submission too, without any LLM or HAL request.
                    call = {"type": "function_call", "id": "fc_halbench_preflight",
                            "call_id": "call_halbench_preflight", "namespace": "mcp__halbench",
                            "name": "submit_answer", "arguments": '{"docids":[],"count":0}'}
                    response = {"id": "resp_halbench_preflight", "object": "response",
                                "model": gate.validation["model"], "status": "completed",
                                "output": [call], "usage": {"input_tokens": 0, "output_tokens": 0}}
                    events = [
                        {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
                        {"type": "response.output_item.added", "output_index": 0, "item": {**call, "arguments": ""}},
                        {"type": "response.function_call_arguments.delta", "output_index": 0,
                         "item_id": call["id"], "delta": call["arguments"]},
                        {"type": "response.output_item.done", "output_index": 0, "item": call},
                        {"type": "response.completed", "response": response},
                    ]
                    data = "".join("data: " + json.dumps(e) + "\n\n" for e in events).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if gate.requests >= gate.max_turns:
                    gate.outcome, gate.note = "turn_limit", "HALBench model-request limit reached"
                    return self.reject(400, gate.note)
                if gate.outcome:
                    return self.reject(400, "HALBench episode already stopped")
                gate.requests += 1
                # Codex supplies/refreshes its own auth. Do not copy or
                # print credential files; never accept an arbitrary upstream.
                headers = {k: v for k, v in self.headers.items()
                           if k.lower() in {"authorization", "chatgpt-account-id",
                                            "openai-beta", "originator", "user-agent"}}
                headers["Content-Type"] = "application/json"
                try:
                    with requests.post(UPSTREAM, json=body, headers=headers,
                                       stream=True, timeout=(30, 900), allow_redirects=False) as response:
                        gate.rate_limits = {k: v for k, v in response.headers.items()
                                            if k.lower().startswith("x-codex-") and
                                            any(s in k.lower() for s in ("limit", "used", "reset", "window"))}
                        if response.status_code != 200:
                            gate.outcome = "usage_limit" if response.status_code == 429 else "codex_error"
                            gate.note = f"OpenAI returned HTTP {response.status_code}: {response.text[:1000]}"
                            gate.log({"event": "upstream_error", "status": response.status_code,
                                      "rate_limits": gate.rate_limits})
                            return self.reject(response.status_code, gate.note)
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        for line in response.iter_lines():
                            if line.startswith(b"data: "):
                                try:
                                    event = json.loads(line[6:])
                                    if event.get("type") == "response.completed":
                                        usage = event.get("response", {}).get("usage") or {}
                                        # Token attribution can contain thousands of item IDs;
                                        # retain counts rather than copying it into every summary.
                                        usage = {k: v for k, v in usage.items() if k != "attribution"}
                                        gate.usage.append(usage)
                                        gate.log({"event": "response_completed", "usage": usage,
                                                  "model": event.get("response", {}).get("model"),
                                                  "rate_limits": gate.rate_limits})
                                    elif event.get("type") in {"error", "response.failed"}:
                                        error = event.get("error") or event.get("response", {}).get("error") or {}
                                        detail = json.dumps(error).lower()
                                        gate.outcome = "usage_limit" if any(s in detail for s in
                                            ("usage_limit", "rate_limit", "quota", "usage limit")) else "codex_error"
                                        gate.note = f"OpenAI stream error: {str(error)[:1000]}"
                                except (ValueError, TypeError):
                                    pass
                            self.wfile.write(line + b"\n")
                            self.wfile.flush()
                        self.close_connection = True
                except (requests.RequestException, OSError) as e:
                    if not gate.closing and not gate.is_submitted():
                        gate.outcome, gate.note = "codex_error", f"Inference transport failed: {type(e).__name__}"

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def close(self):
        self.closing = True
        if self.server:
            self.server.shutdown()
            self.server.server_close()
