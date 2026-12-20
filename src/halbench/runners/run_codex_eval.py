#!/usr/bin/env python3
"""Evaluate HALBench with the Codex CLI, using the CLI's logged-in account.

    uv run python -m halbench.runners.run_codex_eval --model MODEL --preflight
    uv run python -m halbench.runners.run_codex_eval --model MODEL --limit 3
    uv run python -m halbench.runners.run_codex_eval --model MODEL --resume
    uv run python -m halbench.runners.run_codex_eval --model MODEL --all --resume

MODEL is a Codex model slug advertised in the Codex model catalogue (it may
also be set with HALBENCH_CODEX_MODEL); the effort level is checked against
the same catalogue.

Each item gets a fresh ephemeral Codex process and empty temporary cwd. The
request gate validates every outgoing prompt/tool schema before sending it to
OpenAI, removes Codex's environment message and MCP resource helpers, and caps
model requests. The existing MCP server, HAL budget proxy and scorer are reused.
Gold, run results and the repository are never exposed through agent tools:
the agent runs in an isolated working directory so it cannot read repository
files containing reference answers.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path

from halbench.agent.agent_tools import tool_schemas
from halbench.agent.codex_transport import RequestGate, digest
from halbench.core import budget as bud
from halbench.core.panel_io import load_panel, system_prompt
from halbench.paths import MANIFEST, OUTPUTS_DIR, PANEL
from halbench.runners import run_eval as RE
from halbench.runners.run_pi_eval import HAL_PROXY, RANKING_FAMILIES, _free_port

MODEL = os.environ.get("HALBENCH_CODEX_MODEL")
# The MCP tool server, launched as `python -m` with this interpreter.
MCP_SERVER_MODULE = "halbench.agent.cc_mcp_server"
# Code shared with the other arms whose digests go into the run config, keyed by
# file name ("cc_mcp_server.py", ...) as in earlier run summaries.
SHARED_CODE_MODULES = ("halbench.agent.cc_mcp_server", "halbench.agent.agent_tools",
                       "halbench.core.budget", "halbench.runners.run_eval")


def _module_file(module: str) -> Path:
    """Source file of `module`, located without importing it."""
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None:
        raise ValueError(f"cannot locate module {module}")
    return Path(spec.origin)
MODEL_OVERRIDES = {"apply_patch_tool_type": None, "tool_mode": "default",
                   "supports_search_tool": False}
DISABLED_FEATURES = (
    "shell_tool", "unified_exec", "view_image", "apps", "plugins", "memories",
    "multi_agent", "multi_agent_v2", "code_mode", "code_mode_only", "code_mode_host",
    "skill_search", "tool_suggest", "hooks", "shell_snapshot", "personality",
    "sleep_tool", "browser_use", "computer_use", "chronicle", "image_generation",
)
HARNESS_FAILURES = {"isolation_violation", "codex_error", "usage_limit",
                    "harness_timeout", "harness_stall", "interrupted", "budget_mismatch"}


def atomic_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def answer_ready(path: Path) -> bool:
    # The shared MCP server writes directly. Do not kill it halfway through
    # writing a large submitted docid set just because the file now exists.
    try:
        answer = read_json(path)
        return isinstance(answer, dict) and answer.get("outcome") == "submitted"
    except (OSError, ValueError):
        return False


def quota_stop(headers: dict, primary: float, weekly: float):
    headers = {k.lower(): v for k, v in headers.items()}
    for window in ("primary", "secondary"):
        try:
            minutes = float(headers[f"x-codex-{window}-window-minutes"])
            used = float(headers[f"x-codex-{window}-used-percent"]) / 100
        except (KeyError, ValueError):
            continue
        threshold = weekly if minutes >= 10080 else primary
        if used >= threshold:
            reset = headers.get(f"x-codex-{window}-reset-at", "unknown")
            return f"Codex {minutes:g}-minute quota {used:.0%} >= {threshold:.0%}; reset timestamp {reset}"
    return None


def load_model(catalog: Path, model: str, effort: str) -> dict:
    """Pin the real cached model metadata; do not guess unknown model capabilities."""
    data = read_json(catalog)
    if not data:
        raise ValueError(f"Missing model catalogue: {catalog}. Open Codex once to refresh it.")
    row = next((m for m in data.get("models", []) if m.get("slug") == model), None)
    if row is None or effort not in {r["effort"] for r in row.get("supported_reasoning_levels", [])}:
        raise ValueError(f"{model} / {effort} is not advertised by {catalog}")
    row = copy.deepcopy(row)
    row.update(MODEL_OVERRIDES)
    return row


def clean_env() -> dict:
    # Auth remains managed by Codex. Keep the user's HOME/CODEX_HOME unchanged.
    env = dict(os.environ)
    for name in list(env):
        if name.startswith(("HALBENCH_", "CODEX_", "OPENAI_", "ANTHROPIC_", "CLAUDE")) and name != "CODEX_HOME":
            env.pop(name)
    # A login-shell startup must not inject project-dependent shell state.
    env.pop("BASH_ENV", None)
    env.pop("ENV", None)
    return env


def command(work: Path, model_file: Path, prompt_file: Path, endpoint: str,
            a, item: dict, run_dir: Path, hal_port: int | None) -> list[str]:
    cfg = {
        "model_provider": "halbench",
        "model_providers.halbench.name": "HALBench audited Codex transport",
        "model_providers.halbench.base_url": endpoint,
        "model_providers.halbench.requires_openai_auth": True,
        "model_providers.halbench.wire_api": "responses",
        "model_providers.halbench.supports_websockets": False,
        "model_providers.halbench.request_max_retries": 0,
        "model_providers.halbench.stream_max_retries": 0,
        "model_catalog_json": str(model_file),
        "model_instructions_file": str(prompt_file),
        "model_reasoning_effort": a.effort,
        "model_auto_compact_token_limit": 1000000000,
        "tool_output_token_limit": 200000,
        "project_doc_max_bytes": 0,
        "project_doc_fallback_filenames": [],
        "developer_instructions": "",
        "web_search": "disabled",
        "approval_policy": "never",
        "include_apps_instructions": False,
        "include_collaboration_mode_instructions": False,
        "include_permissions_instructions": False,
        "skills.include_instructions": False,
        "skills.bundled.enabled": False,
        "memories.use_memories": False,
        "memories.generate_memories": False,
        "agents.enabled": False,
        "tools.update_plan.enabled": False,
        "tools.experimental_request_user_input.enabled": False,
        "analytics.enabled": False,
        "mcp_servers.halbench.command": sys.executable,
        "mcp_servers.halbench.args": ["-m", MCP_SERVER_MODULE],
        "mcp_servers.halbench.required": True,
        "mcp_servers.halbench.default_tools_approval_mode": "approve",
        "mcp_servers.halbench.startup_timeout_sec": 120,
        "mcp_servers.halbench.tool_timeout_sec": 900,
        "mcp_servers.halbench.enabled_tools": [s["function"]["name"] for s in tool_schemas(a.refs == "on")],
        "mcp_servers.halbench.env.HALBENCH_REFS": a.refs,
        "mcp_servers.halbench.env.HALBENCH_LEVEL": item.get("oracle_steps") or "L1",
        "mcp_servers.halbench.env.HALBENCH_ITEM_ID": item["item_id"],
        "mcp_servers.halbench.env.HALBENCH_RUN_DIR": str(run_dir),
        "mcp_servers.halbench.env.HALBENCH_CACHE": a.cache,
        "mcp_servers.halbench.env.HALBENCH_HAL_BASE": f"http://127.0.0.1:{hal_port}" if hal_port else "",
    }
    cfg.update({"features." + name: False for name in DISABLED_FEATURES})
    cmd = [a.codex_bin, "exec", "--ignore-user-config", "--ignore-rules",
           "--ephemeral", "--skip-git-repo-check", "--json", "--sandbox", "read-only",
           "-m", a.model, "-C", str(work)]
    for key, value in cfg.items():
        cmd += ["-c", key + "=" + json.dumps(value)]
    return cmd + ["-"]  # Only the public question arrives on stdin.


def stop(proc) -> None:
    if proc is not None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)


def stream_failure(path: Path, allowed: set[str]):
    """Do not report a blocked tool transport as model failure/no_submission."""
    if not path.exists():
        return None, None
    # JSONL records are separated by physical newlines; U+2028 can appear
    # inside a model's message and must not split a record.
    with path.open(encoding="utf-8", errors="replace") as stream:
        lines = list(stream)
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        item = event.get("item") or {}
        if item.get("type") in {"command_execution", "file_change", "web_search", "collab_tool_call"}:
            return "isolation_violation", "Unexpected built-in tool execution"
        if item.get("type") == "mcp_tool_call":
            if item.get("server") != "halbench" or item.get("tool") not in allowed:
                return "isolation_violation", "Unexpected MCP tool execution"
            error = item.get("error")
            if error:
                return "codex_error", f"MCP transport failure: {error}"
    return None, None


def start_hal_proxy(cap: int, stats: Path):
    """Reuse the existing proxy implementation without an extra uv process."""
    if not HAL_PROXY.is_file():
        raise ValueError(f"Missing shared HAL proxy: {HAL_PROXY} (HALBENCH_PI_SANDBOX)")
    port = _free_port()
    proc = subprocess.Popen([sys.executable, str(HAL_PROXY), "--port", str(port),
                             "--max-requests", str(cap), "--stats-file", str(stats)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
    try:
        for _ in range(60):
            if proc.poll() is not None:
                raise RuntimeError("HAL proxy exited during startup")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/__stats", timeout=1):
                    return proc, port
            except OSError:
                time.sleep(.25)
        raise RuntimeError("HAL proxy startup timed out")
    except BaseException:
        stop(proc)
        raise


def run_item(item, a, prompt, model, run_dir, *, preflight=False):
    iid = item["item_id"]
    level = item.get("oracle_steps") or "L1"
    cap = bud.ceiling_for(level)
    answer_path = run_dir / f"answer_{iid}.json"
    for prefix, suffix in (("answer", "json"), ("progress", "json"),
                           ("halproxy", "json"), ("trace", "jsonl"), ("audit", "jsonl")):
        (run_dir / f"{prefix}_{iid}.{suffix}").unlink(missing_ok=True)
    proxy = proc = gate = None
    outcome = note = None
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="halbench-codex-") as scratch:
        root = Path(scratch)
        work = root / "work"
        work.mkdir()
        model_file, prompt_file = root / "models.json", root / "system.txt"
        atomic_json(model_file, {"models": [model]})
        prompt_file.write_text(prompt)
        try:
            port = None
            if not preflight:
                proxy, port = start_hal_proxy(cap, run_dir / f"halproxy_{iid}.json")
            gate = RequestGate(model=a.model, effort=a.effort, prompt=prompt,
                               question=item[f"question_{a.lang}"],
                               schemas=tool_schemas(a.refs == "on"), work=work,
                               audit=run_dir / f"audit_{iid}.jsonl",
                               max_turns=a.max_turns, preflight=preflight,
                               is_submitted=lambda: answer_ready(answer_path))
            endpoint = gate.start()
            cmd = command(work, model_file, prompt_file, endpoint, a, item, run_dir, port)
            stream = run_dir / f"stream_{iid}.jsonl"
            with stream.open("w") as out, (run_dir / f"stderr_{iid}.log").open("w") as err:
                proc = subprocess.Popen(cmd, cwd=work, env=clean_env(), stdin=subprocess.PIPE,
                                        stdout=out, stderr=err, text=True, start_new_session=True)
                proc.stdin.write(item[f"question_{a.lang}"])
                proc.stdin.close()
                last_size, last_seen = -1, time.monotonic()
                while proc.poll() is None:
                    now = time.monotonic()
                    progress = run_dir / f"progress_{iid}.json"
                    size = (stream.stat().st_size, progress.stat().st_mtime_ns if progress.exists() else 0,
                            gate.requests, gate.validated)
                    if size != last_size:
                        last_size, last_seen = size, now
                        outcome, note = stream_failure(stream, {s["function"]["name"]
                                                               for s in tool_schemas(a.refs == "on")})
                        if outcome:
                            break
                    if gate.outcome:
                        outcome, note = gate.outcome, gate.note
                        break
                    if answer_ready(answer_path):
                        break  # submit_answer is terminal; no extra inference.
                    if a.timeout and now - started > a.timeout:
                        outcome = "harness_timeout"
                        break
                    if a.stall_timeout and now - last_seen > a.stall_timeout:
                        outcome = "harness_stall"
                        break
                    time.sleep(.2)
                if not outcome and not preflight and not answer_ready(answer_path) and proc.poll() not in (None, 0):
                    outcome, note = "codex_error", f"Codex exited {proc.returncode}; see stderr/stream"
                if not outcome:
                    outcome, note = stream_failure(stream, {s["function"]["name"]
                                                           for s in tool_schemas(a.refs == "on")})
        except KeyboardInterrupt:
            outcome, note = "interrupted", "Interrupted; resume retries this item"
        except (OSError, ValueError, RuntimeError) as e:
            outcome, note = "codex_error", str(e)
        finally:
            if gate:
                gate.closing = True
            stop(proc)
            stop(proxy)
            if gate:
                gate.close()
    if preflight:
        return {"outcome": "preflight_ok" if gate and gate.validated and not gate.outcome
                and not outcome and answer_ready(answer_path) else
                (gate.outcome if gate and gate.outcome else outcome or "codex_error"),
                "note": (gate.note if gate else None) or note, "item_id": iid}
    if gate and gate.outcome:
        outcome, note = gate.outcome, gate.note
    rec = read_json(answer_path, {"item_id": iid, "answer": None})
    try:
        progress = read_json(run_dir / f"progress_{iid}.json", {})
    except ValueError:
        progress = {}  # termination may coincide with a non-atomic progress write
    proxy_stats = read_json(run_dir / f"halproxy_{iid}.json", {})
    tool_count = progress.get("api_calls_used", rec.get("api_calls_used"))
    network_count = proxy_stats.get("requests")
    if rec.get("answer") is not None and not outcome and (
            tool_count is None or network_count is None or tool_count != network_count or network_count > cap):
        outcome, note = "budget_mismatch", "HAL tool/proxy request counters did not agree"
    rec.update({"model": a.model, "effort": a.effort, "refs": a.refs, "level": level,
                "wall_s": round(time.monotonic() - started, 2), "api_budget": cap,
                "max_turns": a.max_turns, "turns": gate.requests if gate else 0,
                "tool_calls": progress.get("tool_calls"), "api_calls_used": tool_count,
                "proxy_requests": network_count,
                "budget_counters_agree": tool_count is not None and tool_count == network_count,
                "proxy_errors": proxy_stats.get("errors"),
                "usage": gate.usage if gate else [],
                "rate_limits": gate.rate_limits if gate else {},
                "peak_input_tokens": max((u.get("input_tokens", 0) for u in gate.usage), default=0) if gate else 0,
                "validated_requests": gate.validated if gate else 0})
    rec["outcome"] = outcome or rec.get("outcome") or "no_submission"
    if outcome:
        rec["answer"] = None
    if note:
        rec["note"] = note
    return rec


def write_summary(path, config, ids, results, failures, by_id, meta, stopped):
    negative = set(meta.get("negative_control_ids") or [])
    for r in results:
        item = by_id[r["item_id"]]
        r["score"] = RE.score_item(item, r.get("answer"))
        r["solved"] = bool(r["score"].get("solved"))
        r["is_negative"] = r["item_id"] in negative or item.get("family") == "negative"
    head = [r for r in results if not r["is_negative"]]
    neg = [r for r in results if r["is_negative"]]
    by_level = {}
    for lv in ("L1", "L2", "L3"):
        rows = [r for r in head if r["level"] == lv]
        if rows:
            solved = sum(r["solved"] for r in rows)
            by_level[lv] = {"n": len(rows), "solved": solved, "rate": round(solved / len(rows), 3)}
    atomic_json(path, {**config, "config_fingerprint": digest(config),
                      "run_id": path.parent.name, "slice": {"n": len(ids), "item_ids": ids},
                      "n_items": len(results), "complete": len(results) == len(ids) and not stopped,
                      "headline_valid": config["cache_policy"] == "live" and not failures,
                      "stopped": stopped, "harness_failures": failures,
                      "scoring": {"headline_n_items": len(head),
                                  "headline_solved": sum(r["solved"] for r in head) / len(head) if head else None,
                                  "negatives_n": len(neg), "negatives_solved": sum(r["solved"] for r in neg),
                                  "by_level": by_level,
                                  "by_outcome": dict(Counter(r["outcome"] for r in results))},
                      "results": results})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL,
                    help="Codex model slug from the Codex model catalogue "
                         "(default: $HALBENCH_CODEX_MODEL)")
    ap.add_argument("--effort", default="medium",
                    help="reasoning effort; must be advertised for the model "
                         "in the Codex model catalogue")
    ap.add_argument("--panel", type=Path, default=PANEL)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--refs", choices=("on", "off"), default="on")
    ap.add_argument("--lang", choices=("fr", "en"), default="fr")
    ap.add_argument("--cache", choices=("live", "replay"), default="live")
    ap.add_argument("--max-turns", type=int, default=45)
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--stall-timeout", type=int, default=900)
    ap.add_argument("--max-primary", type=float, default=.90,
                    help="stop between items at this fraction of the account's "
                         "short usage window")
    ap.add_argument("--max-weekly", type=float, default=.80,
                    help="stop between items at this fraction of the account's "
                         "weekly usage window")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--item-ids", help="comma-separated ids; otherwise use the manifest")
    ap.add_argument("--all", action="store_true",
                    help="every scorable Class-O item in the panel (263) instead "
                         "of the manifest's 69, as run_pi_eval.py --all; ranking "
                         "families topk_labs/topk_authors excluded")
    ap.add_argument("--out-dir", type=Path,
                    help="run directory (default outputs/eval/<tag>-<date>)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--preflight", action="store_true", help="inspect the actual request locally; no model/HAL calls")
    ap.add_argument("--dry-run", action="store_true", help="validate selection/configuration without starting Codex")
    ap.add_argument("--codex-bin", default="codex")
    ap.add_argument("--model-catalog", type=Path,
                    default=Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "models_cache.json")
    a = ap.parse_args(argv)
    if not a.model:
        ap.error("--model is required (or set HALBENCH_CODEX_MODEL)")
    if a.all and a.item_ids:
        ap.error("--all and --item-ids are mutually exclusive")
    if a.max_turns < 1 or a.timeout < 0 or a.stall_timeout < 0 or (a.limit is not None and a.limit < 1):
        ap.error("Limits must be positive (timeouts may be zero)")
    if not (0 < a.max_primary <= 1 and 0 < a.max_weekly <= 1):
        ap.error("Quota thresholds must be in (0, 1]")
    try:
        a.panel, a.manifest = RE.resolve_path(a.panel), RE.resolve_path(a.manifest)
        meta, items = load_panel(a.panel.resolve())
        by_id = {i["item_id"]: i for i in items}
        manifest = read_json(a.manifest.resolve())
        if a.item_ids:
            ids = a.item_ids.split(",")
        elif a.all:
            ids = [i["item_id"] for i in RE.select_all_scorable(items)]
        else:
            ids = manifest["refs_off_item_ids" if a.refs == "off" else "item_ids"]
        if a.limit:
            ids = ids[:a.limit]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Empty or duplicate item selection")
        for iid in ids:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", iid) or iid not in by_id:
                raise ValueError(f"Unknown/unsafe item id: {iid}")
            if by_id[iid].get("item_class") == "H" or by_id[iid].get("family") in RANKING_FAMILIES:
                raise ValueError(f"Unscorable item: {iid}")
        pids = {by_id[i]["system_prompt_id"] for i in ids}
        if len(pids) != 1:
            raise ValueError("Selected items must share a system prompt")
        prompt = system_prompt(meta, next(iter(pids)), a.lang)
        model = load_model(a.model_catalog, a.model, a.effort)
        version = subprocess.run([a.codex_bin, "--version"], capture_output=True, text=True, check=True).stdout.strip()
        config = {
            "harness": "codex-cli", "harness_version": version,
            "auth": "Codex CLI logged-in account", "model": a.model,
            "effort": a.effort, "refs": a.refs, "lang": a.lang, "cache_policy": a.cache,
            "panel": str(a.panel.resolve()), "panel_sha256": digest(a.panel.read_text()),
            "manifest": str(a.manifest.resolve()), "manifest_sha256": digest(a.manifest.read_text()),
            "manifest_id": manifest.get("manifest_id"), "system_prompt_sha256": digest(prompt),
            "model_catalog_sha256": digest(model),
            "tool_schemas_sha256": digest(tool_schemas(a.refs == "on")),
            "runner_sha256": digest(Path(__file__).read_text()),
            "transport_sha256": digest(_module_file("halbench.agent.codex_transport").read_text()),
            "shared_code_sha256": {f"{mod.rsplit('.', 1)[1]}.py": digest(_module_file(mod).read_text())
                                   for mod in SHARED_CODE_MODULES},
            "stopping_rule": {"max_turns": a.max_turns, "wall_timeout_s": a.timeout,
                              "stall_timeout_s": a.stall_timeout, "turn_unit": "inference HTTP requests"},
            "budget_policy": {"ceiling_by_level": dict(bud.CEILING)},
            "isolation": {"ephemeral": True, "fresh_cwd_per_attempt": True,
                          "request_gate": True, "allowed_tools": "HALBench only",
                          "model_metadata_overrides": MODEL_OVERRIDES,
                          "disabled_features": DISABLED_FEATURES,
                          "stripped_scaffolding": ["environment_context", "MCP resource helpers"],
                          "automatic_compaction": False},
        }
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
        ap.error(str(e))
    tag = f"codex-{a.model}-{a.effort}-{a.lang}-refs{a.refs}"
    base = OUTPUTS_DIR / "eval"
    run_dir = a.out_dir or base / f"{tag}-{time.strftime('%Y-%m-%d')}"
    if a.resume and not a.out_dir and not run_dir.exists():
        previous = sorted(base.glob(f"{tag}-*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if previous:
            run_dir = previous[0]
    run_dir = run_dir.resolve()
    print(f"{version}: {a.model} / {a.effort}; {len(ids)} items, {a.lang}, refs={a.refs}", flush=True)
    print(f"Results: {run_dir}", flush=True)
    if a.dry_run:
        return 0
    status = subprocess.run([a.codex_bin, "login", "status"], env=clean_env(), capture_output=True, text=True)
    if status.returncode or "Logged in" not in status.stdout + status.stderr:
        ap.error("This runner requires a logged-in Codex CLI; run `codex login` first")
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    prior = read_json(summary_path)
    if prior and not a.preflight:
        if not a.resume:
            ap.error("Output already has a summary; use --resume or a new --out-dir")
        if prior.get("config_fingerprint") != digest(config):
            ap.error("Saved run configuration changed; use a new --out-dir")
        if not set(prior["slice"]["item_ids"]).issubset(ids):
            ap.error("Resume must include all previously selected item IDs")
    preflight_dir = run_dir / "preflight"
    preflight_dir.mkdir(exist_ok=True)
    check = run_item(by_id[ids[0]], a, prompt, model, preflight_dir, preflight=True)
    atomic_json(preflight_dir / "result.json", check)
    print(f"Preflight: {check['outcome']}", flush=True)
    if check["outcome"] != "preflight_ok":
        print(check.get("note") or "Inspect preflight stderr and stream", file=sys.stderr)
        return 1
    if a.preflight:
        return 0
    done = {r["item_id"]: r for r in (prior or {}).get("results", [])}
    results, failures, stopped = [], [], None
    for n, iid in enumerate(ids, 1):
        if iid in done:
            results.append(done[iid])
            print(f"[{n}/{len(ids)}] {iid}: resumed", flush=True)
            continue
        result = run_item(by_id[iid], a, prompt, model, run_dir)
        if result["outcome"] in HARNESS_FAILURES:
            failures.append(result)
            stopped = result.get("note") or result["outcome"]
        else:
            results.append(result)
            if n < len(ids):
                stopped = quota_stop(result.get("rate_limits", {}), a.max_primary, a.max_weekly)
        write_summary(summary_path, config, ids, results, failures, by_id, meta, stopped)
        print(f"[{n}/{len(ids)}] {iid}: {result['outcome']}; "
              f"HAL={result['api_calls_used']}/{result['api_budget']}; turns={result['turns']}", flush=True)
        if stopped:
            print(f"Stopped: {stopped}. --resume retries the unfinished item.", flush=True)
            break
    write_summary(summary_path, config, ids, results, failures, by_id, meta, stopped)
    print(f"Saved {len(results)}/{len(ids)} results to {summary_path}")
    return 1 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
