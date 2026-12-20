#!/usr/bin/env python3
"""Run a halbench manifest through the pi coding agent, isolated from this repo.

WHY AN ISOLATED CWD. pi discovers AGENTS.md, skills and extensions from the
working directory and has no sandbox of its own, while the panel files in this
repository contain gold_docids outright. So the agent runs in an isolated
working directory (pi_sandbox/work/...) with discovery switched off, and the
extension refuses any built-in tool call whose path leaves that directory, so
it cannot read repository files containing reference answers.

The budget is NOT re-implemented here: pi_bridge.py hands the same ToolExecutor
to pi that harness.py hands to the llama.cpp arm, so "30 API requests at L1" is
the same counter on both sides rather than two things that happen to agree.

Everything except the model has a default, so adding a model means adding one
row to MODELS (and the matching provider to ~/.pi/agent/models.json; see
pi_sandbox/README.md):

    uv run python -m halbench.runners.run_pi_eval --model gemma          # manifest, refs on
    uv run python -m halbench.runners.run_pi_eval --model gpt-oss --all  # all 263 scorable items
    uv run python -m halbench.runners.run_pi_eval --model deepseek --item-ids-from RUN.json
    uv run python -m halbench.runners.run_pi_eval --list-models

PREFLIGHT. Two failures are otherwise silent and cost a whole run: the
tool_choice shim being down (some models then emit no tool calls at all and
every episode records no_submission, which reads as total model failure), and a
model that cannot call tools. Both are checked in one cheap request before the
first episode.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import socket
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

from halbench.core import budget as bud
from halbench.core.panel_io import load_panel, system_prompt
from halbench.paths import PI_SANDBOX_DIR, REPO_ROOT
from halbench.runners import run_eval as RE

SANDBOX = PI_SANDBOX_DIR          # $HALBENCH_PI_SANDBOX, default <repo>/pi_sandbox
EXT = SANDBOX / "ext" / "halbench.ts"
HAL_PROXY = SANDBOX / "hal_budget_proxy.py"
SHIM = SANDBOX / "toolchoice_proxy.py"
SHIM_PORT = int(os.environ.get("HALBENCH_SHIM_PORT", "8099"))

# How long pi may stay alive after announcing agent_settled before the episode is
# ended anyway. A healthy exit takes seconds, so 60s leaves ample margin and is
# still far cheaper than the 900s stall path.
SETTLE_GRACE_S = int(os.environ.get("HALBENCH_SETTLE_GRACE_S", "60"))
_SETTLED_MARKERS = (b'"type":"agent_settled"', b'"type":"agent_end"')


def _agent_settled(path: Path) -> bool:
    """True once pi has emitted agent_settled/agent_end on its stdout stream.

    Reads only the tail: the stdout of one episode can reach several MB, and
    this is polled every 2s for the life of every episode.
    """
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 65536))
            tail = fh.read()
    except OSError:
        return False
    return any(m in tail for m in _SETTLED_MARKERS)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
# Short key -> everything needed to run it. `provider` is the pi provider from
# ~/.pi/agent/models.json (template in pi_sandbox/README.md); the `remote*`
# providers point at a remote OpenAI-compatible endpoint THROUGH
# toolchoice_proxy.py,
# which is what supplies tool_choice (pi's openai-completions path never sends
# it) and the per-model sampling (pi has no temperature flag and
# ProviderModelConfig has no sampling field, so there is nowhere else to put it).
#
# `sampling` below is DOCUMENTATION of what the shim injects -- the shim's
# SAMPLING table is the single source of truth. Keep the two in step.
#
# ONE PROVIDER PER MODEL, because pi's apiKey is per PROVIDER and not per model
# (~/.pi/agent/models.json), and the shim has no key of its own: it forwards
# whatever Authorization header pi sends. Giving a model its own API key
# therefore means giving it its own provider row. The remote providers point at
# the SAME shim port; only the key may differ.
MODELS: dict[str, dict[str, str | None]] = {
    "deepseek": {
        "id": "deepseek-ai/DeepSeek-V4-Flash-0731",
        "provider": "remote",
        "sampling": "temperature 1.0 / top_p 0.95 (shim)",
        "params": "284B total / 13B active; function calling marked experimental",
        # Same endpoint and model id as run_eval.py's deepseek4-flash arm, which
        # is what makes a paired run a harness comparison rather than a model
        # comparison. No baseline file ships with the release: produce one with
        # run_eval.py and pass it via --item-ids-from.
        "paired_baseline": None,
    },
    "gemma": {
        "id": "google/gemma-4-31B-it",
        "provider": "remote-gemma",
        "sampling": "temperature 1.0 / top_p 0.95 (shim)",
        "params": "30.7B; function calling marked experimental",
        "paired_baseline": None,
    },
    "gpt-oss": {
        "id": "openai/gpt-oss-120b",
        "provider": "remote-gpt",
        # Deliberately unset: no documented recommended sampling was found, so
        # the endpoint's defaults are used rather than a constant borrowed from
        # another model, which would look controlled while being invented.
        "sampling": "API defaults (nothing sent)",
        "params": "117B; function calling supported (not flagged experimental)",
        "paired_baseline": None,
    },
    "mistral": {
        "id": "mistral-small-3-2-24b-instruct-2506",
        "provider": "remote-mistral",
        # Deliberately unset, as for gpt-oss: no recommended sampling was
        # verified from a primary source in-session, and borrowing gemma's
        # 1.0/0.95 would look controlled while being invented. Mistral's model
        # card is said to recommend temperature 0.15 -- set it in the shim's
        # SAMPLING table if that is confirmed, and re-run.
        "sampling": "API defaults (nothing sent)",
        "params": "24B dense instruct; French-native, on a French-primary panel",
        "paired_baseline": None,
    },
    # LOCAL llama.cpp ARM. Same pi harness, same extension, same budget and the
    # same tool_choice shim -- only the upstream differs: `local` points at
    # toolchoice_proxy.py on :8100, which forwards to a llama.cpp server on
    # :8080 instead of the remote provider. That is what makes a local-vs-remote
    # number a model comparison rather than a harness one.
    #
    # Sampling is run_eval.py's shared SAMPLING (0.7/0.8), NOT the remote models'
    # 1.0/0.95, so the local pi arm and the local llama.cpp arm differ only by
    # harness. The shim's SAMPLING table is the source of truth; these strings
    # document it.
    "ornith-9b": {
        "id": "ornith-ai/Ornith-1.5-9B-GGUF:Q4_K_M",
        "provider": "local",
        "sampling": "temperature 0.7 / top_p 0.8 (shim)",
        "params": "9B dense, Q4_K_M; thinking on by template default",
        "paired_baseline": None,
    },
    "qwen3.8-27b": {
        "id": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
        "provider": "local",
        "sampling": "temperature 0.7 / top_p 0.8 (shim)",
        "params": "27B dense Q4_K_M, hybrid Gated DeltaNet",
        "paired_baseline": None,
    },
}


def resolve_model(name: str) -> tuple[str, dict]:
    """Accept a short key or a full provider model id."""
    if name in MODELS:
        return name, dict(MODELS[name])
    for k, v in MODELS.items():
        if v["id"] == name:
            return k, dict(v)
    raise SystemExit(
        f"unknown model {name!r}. Known keys: {', '.join(sorted(MODELS))}\n"
        f"(or pass a full id; add a row to MODELS to make it a key)")


def ensure_shim() -> None:
    """Start toolchoice_proxy.py if it is not already up.

    A shim that is down makes some models score 0% for a reason that is not the
    model, so it is started here rather than left as a manual step.
    """
    url = f"http://127.0.0.1:{SHIM_PORT}/v1/__stats"
    with contextlib.suppress(Exception):
        urllib.request.urlopen(url, timeout=2).read()
        print(f"  tool_choice shim: already up on :{SHIM_PORT}")
        return
    print(f"  tool_choice shim: not running, starting on :{SHIM_PORT}")
    subprocess.Popen(
        ["uv", "run", "--project", str(REPO_ROOT), "python", str(SHIM), "--port", str(SHIM_PORT),
         "--stats-file", str(SANDBOX / "runs" / "proxy_stats.json")],
        cwd=str(SANDBOX), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)
    for _ in range(40):
        with contextlib.suppress(Exception):
            urllib.request.urlopen(url, timeout=1).read()
            print("    up")
            return
        time.sleep(0.5)
    raise SystemExit(f"tool_choice shim did not come up on :{SHIM_PORT}")


def preflight(provider: str, model_id: str) -> dict:
    """One request that proves the model can emit a tool call at all."""
    cfg = json.loads(
        (Path.home() / ".pi/agent/models.json").read_text())["providers"][provider]
    # 512, not 40. gpt-oss-120b emits 119-144 reasoning tokens BEFORE the tool
    # call, so a tight cap returns finish_reason="length" with no tool_calls --
    # which the check would then report as "this model cannot call tools",
    # failing the run for a property of the preflight rather than the model.
    body = {"model": model_id, "max_tokens": 512,
            "messages": [{"role": "user",
                          "content": "Call hal_search with q=test."}],
            "tools": [{"type": "function", "function": {
                "name": "hal_search", "description": "Search HAL.",
                "parameters": {"type": "object",
                               "properties": {"q": {"type": "string"}},
                               "required": ["q"]}}}]}
    req = urllib.request.Request(
        cfg["baseUrl"] + "/chat/completions", data=json.dumps(body).encode(),
        method="POST", headers={"Authorization": f"Bearer {cfg['apiKey']}",
                                "Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=90))
    except Exception as e:                                   # noqa: BLE001
        raise SystemExit(f"  PREFLIGHT FAILED: {type(e).__name__}: {e}")
    msg = r["choices"][0]["message"]
    fin = r["choices"][0].get("finish_reason")
    ok = bool(msg.get("tool_calls"))
    print(f"  preflight: tool_calls={'YES' if ok else 'NO'} finish={fin} "
          f"reasoning_chars={len(msg.get('reasoning') or '')}")
    if not ok and fin == "length":
        raise SystemExit(
            "  PREFLIGHT INCONCLUSIVE: hit the token cap before any tool call. "
            "Raise the preflight max_tokens rather than concluding the model "
            "cannot call tools.")
    if not ok:
        raise SystemExit(
            "  PREFLIGHT FAILED: the model returned no tool call. Every episode "
            "would record no_submission and the run would read as total model "
            "failure. Check the shim is injecting tool_choice, and that this "
            "model supports function calling.")
    return {"tool_calls": ok,
            "finish_reason": r["choices"][0].get("finish_reason")}


def _quota_exhausted() -> bool:
    """Ask the shim whether upstream has reported a daily-quota 429 (some
    hosted providers enforce a per-day request quota). Asked of
    the shim rather than inferred from an episode's outcome, because quota
    exhaustion presents as a HANG -- pi receives the 429 and emits no tool
    call -- which is indistinguishable from a slow model at the episode level."""
    with contextlib.suppress(Exception):
        url = f"http://127.0.0.1:{SHIM_PORT}/v1/__stats"
        return bool(json.loads(
            urllib.request.urlopen(url, timeout=5).read()).get("quota_exhausted"))
    return False


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_hal_proxy(cap: int, stats_file: Path) -> tuple[subprocess.Popen, int]:
    """One capped proxy per episode. Per EPISODE, not per run: the budget is a
    per-item quantity (budget.ceiling_for), so a shared proxy would let a cheap
    item donate headroom to an expensive one and no item would be measurably
    over budget."""
    port = _free_port()
    proc = subprocess.Popen(
        ["uv", "run", "--project", str(REPO_ROOT), "python", str(HAL_PROXY), "--port", str(port),
         "--max-requests", str(cap), "--stats-file", str(stats_file)],
        cwd=str(SANDBOX), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            urllib.request.urlopen(base + "/__stats", timeout=1).read()
            return proc, port
        except Exception:                                    # noqa: BLE001
            time.sleep(0.25)
    proc.kill()
    raise RuntimeError(f"hal budget proxy did not come up on {port}")

# Every discovery channel pi has, switched off. --no-extensions also stops
# ~/.pi/agent/settings.json's `packages` list from loading; the halbench extension is re-added explicitly with -e.
ISOLATION_FLAGS = [
    "--no-context-files",     # AGENTS.md and similar context files
    "--no-skills",
    "--no-prompt-templates",
    "--no-extensions",
    "--no-themes",
    "--no-approve",           # do not trust project-local files
    "--offline",              # no catalog refresh mid-run
]

# bash/powershell are removed. The file tools stay: pi IS a file-using agent and
# stripping them would compare halbench-in-pi against something that is not pi.
# They are confined to the scratch dir by the extension.
# score_item (run_eval.py) has no branch for an ordered answer, so these come
# back solved=None. They stay in the taxonomy and out of the manifest for the
# same reason. Excluded from --all so they do not consume
# episodes to produce an unscorable result.
RANKING_FAMILIES = {"topk_labs", "topk_authors"}

EXCLUDED_TOOLS = "bash,powershell"
EXCLUDED_TOOLS_WITH_BASH = "powershell"


def run_item(item: dict, model: str, provider: str, refs: str,
             system_prompt: str, run_dir: Path, timeout: int,
             thinking: str | None, cache: str, allow_bash: bool,
             max_turns: int, lang: str, tag: str, stall_s: int) -> dict:
    item_id = item["item_id"]
    level = item.get("oracle_steps") or "L1"
    # NAMESPACED BY RUN, NOT JUST BY ITEM. Two arms (deepseek and gemma, or fr
    # and en) run the same item_id, and pi IS a file-using agent: a shared
    # scratch dir would let one arm read the other's notes. That is not a
    # hypothetical -- the agent is encouraged to write intermediate results.
    work = SANDBOX / "work" / tag / item_id
    work.mkdir(parents=True, exist_ok=True)

    cap = bud.ceiling_for(level)
    proxy_stats = run_dir / f"halproxy_{item_id}.json"
    # CLEARED BEFORE THE EPISODE, NOT AFTER. run_dir is keyed model+refs+date,
    # so a same-day re-run lands in the same directory; an episode that dies
    # before the extension writes would otherwise be scored on the PREVIOUS
    # run's answer file and read as a result.
    ans_path = run_dir / f"answer_{item_id}.json"
    prog_path = run_dir / f"progress_{item_id}.json"
    for stale in (ans_path, prog_path, proxy_stats):
        stale.unlink(missing_ok=True)
    proxy, port = _start_hal_proxy(cap, proxy_stats)

    env = {
        **os.environ,
        "HALBENCH_REPO": str(REPO_ROOT),
        "HALBENCH_REFS": refs,
        "HALBENCH_LEVEL": level,
        "HALBENCH_ITEM_ID": item_id,
        "HALBENCH_RUN_DIR": str(run_dir),
        "HALBENCH_SANDBOX": str(work),
        "HALBENCH_CACHE": cache,
        "HALBENCH_HAL_BASE": f"http://127.0.0.1:{port}",
        "HALBENCH_ALLOW_BASH": "1" if allow_bash else "0",
        "HALBENCH_MAX_TURNS": str(max_turns),
    }

    cmd = ["pi", "--print", "--mode", "json",
           "--provider", provider, "--model", model,
           "--system-prompt", system_prompt,
           "--exclude-tools",
           EXCLUDED_TOOLS_WITH_BASH if allow_bash else EXCLUDED_TOOLS,
           *ISOLATION_FLAGS,
           "-e", str(EXT),
           "--session-dir", str(SANDBOX / "sessions" / tag),
           item[f"question_{lang}"]]
    if thinking:
        cmd[len(cmd) - 1:len(cmd) - 1] = ["--thinking", thinking]

    # TWO BACKSTOPS, AND THE STALL ONE IS THE USEFUL ONE. A single wall-clock
    # limit has to be set for the slowest LEGITIMATE episode, so it is also how
    # long you wait on a genuinely hung one.
    #
    # The extension rewrites progress_<item>.json after every turn and every
    # tool call, so its mtime IS a liveness signal. Killing on "no progress for
    # stall_s" ends a hung episode in minutes while letting a slow-but-working
    # one run to the real stopping rule, which is max_turns.
    t0 = time.time()
    outcome = None
    outf = run_dir / f"_stdout_{item_id}.tmp"
    errf = run_dir / f"_stderr_{item_id}.tmp"
    with open(outf, "w") as fo, open(errf, "w") as fe:
        proc_pi = subprocess.Popen(cmd, cwd=work, env=env, stdout=fo,
                                   stderr=fe, text=True)
        last_seen = time.time()
        last_mtime = None
        settled_at = None
        while True:
            if proc_pi.poll() is not None:
                break
            now = time.time()
            mt = prog_path.stat().st_mtime if prog_path.exists() else None
            if mt != last_mtime:
                last_mtime, last_seen = mt, now
            # PI ANNOUNCES IT IS FINISHED AND THEN DOES NOT EXIT. When the model
            # ends its turn without calling submit_answer, pi emits agent_settled
            # and hangs; poll() stays None and the progress file goes quiet, so
            # the stall backstop below charges the full stall_s for an episode
            # that was over in seconds.
            #
            # This is NOT a shorter stall timeout -- it is a different signal, and
            # it cannot fire while the agent is working. agent_settled is terminal:
            # it is the LAST event emitted, and a healthy pi exits within seconds
            # of it. So a grace period well above that max means "settled and still alive"
            # is the hang, not a slow HAL request -- one of those keeps writing
            # progress and never emits agent_settled at all, and is still governed
            # by stall_s exactly as before.
            if settled_at is None and _agent_settled(outf):
                settled_at = now
            if settled_at is not None and now - settled_at > SETTLE_GRACE_S:
                # The label is deliberately UNCHANGED. Whether "finished without
                # submitting" deserves its own outcome (and whether it is then
                # eligible for --retry-harness-failures) is a scoring decision,
                # not a timing one; this block only stops paying 900s for it.
                outcome = None if ans_path.exists() else "harness_stall"
                break
            if stall_s and now - last_seen > stall_s:
                outcome = "harness_stall"
                break
            if timeout and now - t0 > timeout:
                outcome = "harness_timeout"
                break
            time.sleep(2)
        if outcome:
            proc_pi.kill()
            with contextlib.suppress(Exception):
                proc_pi.wait(timeout=15)
    rc = proc_pi.returncode if outcome is None else -1
    out = outf.read_text(errors="replace") if outf.exists() else ""
    err = errf.read_text(errors="replace") if errf.exists() else ""
    for tmp in (outf, errf):
        tmp.unlink(missing_ok=True)
    wall = round(time.time() - t0, 1)

    proxy.terminate()
    with contextlib.suppress(Exception):
        proxy.wait(timeout=10)
    pstats = {}
    with contextlib.suppress(Exception):
        pstats = json.loads(proxy_stats.read_text())

    rec = json.loads(ans_path.read_text()) if ans_path.exists() else {
        "item_id": item_id, "answer": None, "outcome": "no_answer_file"}

    # A WALL-CLOCK TIMEOUT IS A HARNESS ARTIFACT, NOT A MODEL RESULT. Keep the
    # partial state for diagnosis -- turns reached, budget spent, peak context,
    # the last thing the model said -- but the episode is FAILED regardless of
    # what that partial state contains. Scoring a truncated answer would let the
    # backstop decide correctness, and the backstop has no counterpart in the
    # llama.cpp arm.
    if outcome in ("harness_timeout", "harness_stall"):
        partial = {}
        with contextlib.suppress(Exception):
            partial = json.loads(prog_path.read_text())
        rec = {**rec, "item_id": item_id,
               "answer": None,                 # never scored
               "outcome": outcome,
               "partial": partial,
               "turns": partial.get("turns"),
               "tool_calls": partial.get("tool_calls"),
               "api_calls_used": partial.get("api_calls_used"),
               "peak_input_tokens": partial.get("peak_input_tokens"),
               "peak_total_tokens": partial.get("peak_total_tokens"),
               "partial_text": (partial.get("last_text") or "")[:2000]}
    # TWO INDEPENDENT COUNTERS. ToolExecutor counts what it believes it issued;
    # the proxy counts what actually crossed the socket. They are different code
    # on different sides of the boundary, so a disagreement is self-detecting --
    # a single shared counter could be wrong in silence.
    tool_side = rec.get("api_calls_used")
    net_side = pstats.get("requests")
    rec.update({"level": level, "wall_s": wall, "returncode": rc,
                "model": model, "provider": provider, "refs": refs,
                "api_budget": cap, "max_turns": max_turns,
                "proxy_requests": net_side,
                "proxy_refused_over_budget": pstats.get("refused_over_budget"),
                "proxy_errors": pstats.get("errors"),
                "budget_counters_agree": (None if tool_side is None
                                          or net_side is None
                                          else tool_side == net_side),
                "over_budget": bool(net_side is not None and net_side > cap)})
    if outcome:
        rec["outcome"] = outcome
    (run_dir / f"stdout_{item_id}.json").write_text(out or "")
    if err:
        (run_dir / f"stderr_{item_id}.log").write_text(err)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="models: " + ", ".join(sorted(MODELS)))
    ap.add_argument("--model", help="short key from MODELS, or a full model id")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--provider", default=None,
                    help="overrides the model's registered provider")
    ap.add_argument("--paired", action="store_true",
                    help="score head to head against the model's registered "
                         "baseline run. No baseline is registered in this "
                         "release: supply a run_eval.py output file with "
                         "--item-ids-from instead (it is paired automatically)")
    ap.add_argument("--no-preflight", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="resolve the model, start the shim, preflight, load "
                         "the panel and print the slice -- then stop. Verifies "
                         "the whole path without spending episodes.")
    ap.add_argument("--panel", default=None,
                    help="defaults to data/halbench_panel.jsonl, or the "
                         "baseline's panel under --item-ids-from")
    ap.add_argument("--manifest", default="data/halbench_manifest.json",
                    help="eval manifest (relative paths resolve against this "
                         "script's directory)")
    ap.add_argument("--refs", choices=("on", "off"), default="on")
    ap.add_argument("--lang", choices=("fr", "en"), default="fr",
                    help="question and system-prompt language. The benchmark is "
                         "French-primary and run_eval.py "
                         "defaults to fr, so the pi arm must too or the two "
                         "harnesses are not running the same benchmark.")
    ap.add_argument("--thinking", default=None,
                    help="pi thinking level; leave unset to use the model default")
    ap.add_argument("--cache", choices=("live", "replay"), default="live",
                    help="live (default) bypasses the disk cache, matching "
                         "run_eval.py; replay can hand the agent the oracle's "
                         "own generation-time responses")
    ap.add_argument("--timeout", type=int, default=2400,
                    help="hard wall-clock ceiling. Deliberately generous: the "
                         "real stopping rule is --max-turns, and --stall-timeout "
                         "is what ends a hung episode. A kill by either backstop "
                         "is a harness artifact, not a model result, and is "
                         "always scored as a failure.")
    ap.add_argument("--stall-timeout", type=int, default=900,
                    help="kill an episode that has not written progress for "
                         "this long. DERIVED, not picked: the longest LEGITIMATE "
                         "gap is one upstream request, and toolchoice_proxy.py "
                         "allows urlopen(timeout=600) plus up to 60s of rate-limit "
                         "wait, so anything under ~660s would kill working "
                         "episodes and manufacture the very artifact this is "
                         "meant to remove. 900s keeps margin over that while "
                         "still ending a hung episode in 15min rather than 40.")
    ap.add_argument("--max-turns", type=int, default=45,
                    help="matches harness.MAX_TURNS so turn_limit means the "
                         "same thing in both arms' outcome tables")
    ap.add_argument("--all", action="store_true",
                    help="run every scorable Class-O item in the panel instead "
                         "(263) instead of the manifest's 69-item slice (60 "
                         "headline + 9 controls). Ranking families "
                         "(topk_labs/topk_authors) are excluded: score_item has "
                         "no branch for an ordered answer and returns "
                         "solved=None, so those episodes cost tokens and "
                         "produce nothing scorable.")
    ap.add_argument("--retry-harness-failures", action="store_true",
                    help="with --resume: also re-run episodes whose recorded "
                         "outcome was a HARNESS artifact (timeout/stall/missing "
                         "answer file). Does NOT re-run wrong answers or "
                         "turn_limit, which are model results.")
    ap.add_argument("--limit", type=int, default=None,
                    help="run only the first N manifest items (smoke test)")
    ap.add_argument("--bash", action="store_true",
                    help="condition (b): allow pi's bash tool, with a logged "
                         "denylist filter. NOT a boundary -- see the extension.")
    ap.add_argument("--item-ids-from", default=None,
                    help="take the item id list from an existing run_eval.py "
                         "eval JSON, so the pi arm runs EXACTLY the items the "
                         "custom harness already ran -- same model, same gold, "
                         "only the harness differs")
    ap.add_argument("--resume", action="store_true",
                    help="skip items whose answer file already exists in the "
                         "run dir, to continue an interrupted run")
    ap.add_argument("--out-dir", default=None,
                    help="run directory (default pi_sandbox/runs/<tag>-<date>)")
    a = ap.parse_args()

    if a.list_models:
        print(f"{'key':10s} {'provider':18s} {'model id':38s} sampling")
        for k, v in sorted(MODELS.items()):
            print(f"{k:10s} {v['provider']:18s} {v['id']:38s} {v['sampling']}")
            print(f"{'':10s} {v['params']}")
        return 0
    if not a.model:
        ap.error("--model is required (or --list-models)")
    if not EXT.exists():
        ap.error(f"extension missing: {EXT}")

    key, mcfg = resolve_model(a.model)
    model_id = mcfg["id"]
    provider = a.provider or mcfg["provider"]

    # --paired only means anything when a baseline exists for THIS model; a
    # cross-model "paired" comparison would silently become a model comparison
    # wearing a harness-comparison label.
    if a.paired:
        if not mcfg.get("paired_baseline"):
            ap.error(f"--paired: no baseline run registered for {key!r}. "
                     f"Supply a run_eval.py output file for the same model "
                     f"with --item-ids-from.")
        a.item_ids_from = a.item_ids_from or mcfg["paired_baseline"]
    if a.panel is None:
        a.panel = (json.loads(Path(a.item_ids_from).read_text())["panel"]
                   if a.item_ids_from else "data/halbench_panel.jsonl")

    print(f"=== {key} ({model_id}) via {provider} ===")
    print(f"  sampling: {mcfg['sampling']}")
    print(f"  panel   : {a.panel}")
    ensure_shim()
    pre = None if a.no_preflight else preflight(provider, model_id)

    _meta, items = load_panel(REPO_ROOT / a.panel)
    by_id = {i["item_id"]: i for i in items}
    man = json.loads((REPO_ROOT / a.manifest).read_text())
    # The refs-off arm must use the manifest's frozen feasible subset, and be
    # compared with that SAME subset under refs-on -- not with the full run.
    if a.item_ids_from:
        src = json.loads(Path(a.item_ids_from).read_text())
        ids = src["slice"]["item_ids"]
        print(f"paired slice from {Path(a.item_ids_from).name}: {len(ids)} items "
              f"(model was {src.get('model')}, panel {src.get('panel')})")
    elif a.all:
        ids = [i["item_id"] for i in items
               if i.get("item_class") == "O" and i.get("scorable")
               and i["family"] not in RANKING_FAMILIES]
        print(f"--all: {len(ids)} scorable Class-O items "
              f"({sum(1 for i in items if i.get('family') in RANKING_FAMILIES)} "
              f"ranking-family items excluded as unscorable)")
    else:
        ids = man["refs_off_item_ids"] if a.refs == "off" else man["item_ids"]
    if a.limit:
        ids = ids[:a.limit]

    prompt_ids = {by_id[iid]["system_prompt_id"] for iid in ids if iid in by_id}
    if len(prompt_ids) != 1:
        ap.error(f"evaluation items must share one system prompt, got {prompt_ids}")
    prompt_id = next(iter(prompt_ids))
    sp = system_prompt(_meta, prompt_id, a.lang)

    # The eval slice is Class O only. Class H has no gold until the human
    # labels are adjudicated, so an H item here would spend a full episode to
    # produce something unscorable. Asserted rather than assumed: the manifest
    # excludes them today, and this keeps that true if the manifest changes.
    h = [i for i in ids if (by_id.get(i) or {}).get("item_class") == "H"]
    if h:
        ap.error(f"{len(h)} Class-H items in the slice ({h[:3]}); they have no "
                 f"gold and cannot be scored. Use a Class-O manifest.")

    stamp = time.strftime("%Y-%m-%d")
    tag = f"{key}-{a.lang}-refs{a.refs}"
    if a.out_dir:
        run_dir = Path(a.out_dir)
    else:
        run_dir = SANDBOX / "runs" / f"{tag}-{stamp}"
        # THE DATE IS PART OF THE PATH, SO A RESUME AFTER MIDNIGHT WOULD LOOK
        # LIKE A FRESH RUN, re-running completed episodes and mixing two
        # derivation dates in one result set. Under --resume, adopt the most
        # recent existing directory for this tag instead of today's.
        if a.resume and not run_dir.exists():
            prior_dirs = sorted((SANDBOX / "runs").glob(f"{tag}-*"),
                                key=lambda p: p.stat().st_mtime, reverse=True)
            if prior_dirs:
                run_dir = prior_dirs[0]
                print(f"  resume: adopting existing run dir {run_dir.name} "
                      f"(today would have been {tag}-{stamp})")
    run_dir.mkdir(parents=True, exist_ok=True)

    # RE-RUN HARNESS ARTIFACTS ONLY. A harness_timeout / harness_stall /
    # missing answer file is not a model result -- the episode was killed by
    # this script -- so re-running it measures the model rather than the
    # backstop. A WRONG ANSWER is a model result and is NOT re-run: retrying
    # unsolved items and keeping whichever attempt scored better is selection
    # on the outcome variable, and it inflates the headline by construction.
    # turn_limit is also left alone -- it is the real stopping rule, identical
    # in both arms, so an episode that hit it has been measured, not censored.
    HARNESS_ARTIFACTS = {"harness_timeout", "harness_stall", "no_answer_file",
                         "no_submission"}
    if a.retry_harness_failures:
        if not a.resume:
            ap.error("--retry-harness-failures only means anything with --resume")
        cleared = []
        for iid in ids:
            f = run_dir / f"answer_{iid}.json"
            if not f.exists():
                continue
            try:
                oc = json.loads(f.read_text()).get("outcome")
            except Exception:                                    # noqa: BLE001
                oc = "no_answer_file"
            if oc in HARNESS_ARTIFACTS:
                f.unlink()
                cleared.append((iid, oc))
        print(f"--retry-harness-failures: cleared {len(cleared)} harness-artifact "
              f"episodes for re-run")
        for iid, oc in cleared[:12]:
            print(f"    {oc:16s} {iid}")

    # Prior per-item records, keyed by item, for --resume to reuse.
    prior: dict[str, dict] = {}
    prev_summary = run_dir / "summary.json"
    if a.resume and prev_summary.exists():
        with contextlib.suppress(Exception):
            prior = {r["item_id"]: r
                     for r in json.loads(prev_summary.read_text())["results"]}
        print(f"  resume: {len(prior)} prior records available for reuse")

    print(f"=== pi arm: {provider}/{model_id} lang={a.lang} refs={a.refs} "
          f"{len(ids)} items -> {run_dir} ===")
    if a.dry_run:
        lv = Counter((by_id[i]["oracle_steps"] for i in ids if i in by_id))
        fam = Counter((by_id[i]["family"] for i in ids if i in by_id))
        missing = [i for i in ids if i not in by_id]
        print(f"  DRY RUN -- no episodes will run")
        print(f"  slice      : {len(ids)} items, by level {dict(sorted(lv.items()))}")
        print(f"  families   : {len(fam)} -> {dict(fam.most_common(6))} ...")
        print(f"  budget caps: {dict(bud.CEILING)}")
        print(f"  stop rule  : {a.max_turns} turns, {a.timeout}s wall backstop")
        print(f"  cache      : {a.cache}   bash: {'ON' if a.bash else 'off'}")
        print(f"  extension  : {EXT}")
        if missing:
            print(f"  !! {len(missing)} manifest ids NOT in {a.panel}: {missing[:3]}")
        if a.item_ids_from:
            print(f"  paired with: {a.item_ids_from}")
        return 0
    results = []
    quota_stop = False
    for n, iid in enumerate(ids, 1):
        it = by_id.get(iid)
        if it is None:
            print(f"  [{n}/{len(ids)}] {iid}: NOT IN PANEL -- skipped")
            continue
        done = run_dir / f"answer_{iid}.json"
        if a.resume and done.exists():
            # Prefer the PRIOR SUMMARY's record over the bare answer file. The
            # file carries only what the extension wrote; the summary record
            # also carries the proxy counters, wall time and budget cross-check
            # that run_item added. Without this, a resumed run reports
            # "counter_mismatches: 0" while simply having dropped the evidence
            # for every episode it skipped.
            prev = prior.get(iid) or json.loads(done.read_text())
            prev = dict(prev)
            prev.setdefault("level", it.get("oracle_steps") or "L1")
            prev["resumed_from_disk"] = True
            results.append(prev)
            print(f"  [{n}/{len(ids)}] {iid[:46]:46s} {prev['level']} "
                  f"{'resumed (already on disk)'}")
            continue
        r = run_item(it, model_id, provider, a.refs, sp, run_dir,
                     a.timeout, a.thinking, a.cache, a.bash, a.max_turns,
                     a.lang, tag, a.stall_timeout)
        results.append(r)
        # DAILY QUOTA IS A STOP CONDITION, NOT A RETRYABLE ERROR. Once it is
        # gone every remaining episode would hang and die on the 900s stall
        # backstop, producing nothing. Stop at the last good episode; --resume
        # picks up from here once the quota resets.
        if _quota_exhausted():
            print(f"\n!! {model_id} DAILY QUOTA EXHAUSTED after {n}/{len(ids)} "
                  f"-- stopping cleanly. Re-run the same command tomorrow; "
                  f"--resume continues from here.")
            quota_stop = True
            break
        got = "submitted" if r.get("answer") else r.get("outcome", "?")
        agree = r.get("budget_counters_agree")
        flag = "" if agree in (True, None) else "  !! COUNTER MISMATCH"
        if r.get("proxy_refused_over_budget"):
            flag += f"  !! {r['proxy_refused_over_budget']} over-budget refusals"
        print(f"  [{n}/{len(ids)}] {iid[:46]:46s} {r['level']} {got:12s} "
              f"api={r.get('api_calls_used')}/proxy={r.get('proxy_requests')}"
              f"/cap={r.get('api_budget')} turns={r.get('turns')} "
              f"ctx={r.get('peak_input_tokens')} "
              f"{r['wall_s']}s{flag}", flush=True)

    # --- scoring -------------------------------------------------------
    # THE SAME score_item BOTH ARMS USE, so a paired comparison never measures a
    # difference between two scorers.
    baseline = {}
    if a.item_ids_from:
        with contextlib.suppress(Exception):
            src = json.loads(Path(a.item_ids_from).read_text())
            baseline = {i["item_id"]: i
                        for i in src["by_seed"]["1"]["items"]}

    neg = set(_meta.get("negative_control_ids") or [])
    for r in results:
        it = by_id.get(r["item_id"])
        # A harness_timeout carries answer=None by construction, so this scores
        # it as failed without a special case.
        sc = RE.score_item(it, r.get("answer")) if it else {}
        r["score"] = sc
        r["solved"] = bool(sc.get("solved"))
        r["is_negative"] = r["item_id"] in neg or (
            it or {}).get("family") == "negative"
        if r["item_id"] in baseline:
            r["baseline_solved"] = bool(
                baseline[r["item_id"]].get("score", {}).get("solved"))
            r["baseline_outcome"] = baseline[r["item_id"]].get("outcome")

    head = [r for r in results if not r["is_negative"]]
    n = len(head) or 1
    solved = sum(r["solved"] for r in head)
    by_level = {}
    for lv in ("L1", "L2", "L3"):
        s_ = [r for r in head if r["level"] == lv]
        if s_:
            by_level[lv] = {"n": len(s_), "solved": sum(x["solved"] for x in s_),
                            "rate": round(sum(x["solved"] for x in s_) / len(s_), 3)}
    scoring = {"headline_solved": round(solved / n, 4), "headline_n_items": n,
               "n_negative_excluded": len(results) - len(head),
               "by_level": by_level,
               "by_outcome": dict(Counter(r.get("outcome") or "submitted"
                                          for r in results))}

    if baseline:
        paired = [r for r in head if "baseline_solved" in r]
        w = sum(1 for r in paired if r["solved"] and not r["baseline_solved"])
        l = sum(1 for r in paired if r["baseline_solved"] and not r["solved"])
        bn = sum(r["baseline_solved"] for r in paired)
        # Exact two-sided binomial (McNemar) on the discordant pairs only.
        pv = (sum(math.comb(w + l, k) for k in range(min(w, l) + 1)) * 2
              / 2 ** (w + l)) if (w + l) else 1.0
        scoring["paired"] = {
            "baseline_file": a.item_ids_from,
            "n": len(paired),
            "pi_solved": sum(r["solved"] for r in paired),
            "baseline_solved": bn,
            "pi_rate": round(sum(r["solved"] for r in paired) / (len(paired) or 1), 4),
            "baseline_rate": round(bn / (len(paired) or 1), 4),
            "agreement": round(sum(1 for r in paired
                                   if r["solved"] == r["baseline_solved"])
                               / (len(paired) or 1), 4),
            "pi_only_wins": w, "baseline_only_wins": l,
            "mcnemar_two_sided_p": round(min(pv, 1.0), 4),
        }

    print(f"\n=== {key}: {solved}/{n} = {solved/n:.3f} "
          f"(negatives excluded) ===")
    for lv, d in by_level.items():
        print(f"    {lv}: {d['solved']:2d}/{d['n']:2d} = {d['rate']:.2f}")
    print("    outcomes:", scoring["by_outcome"])
    if "paired" in scoring:
        p_ = scoring["paired"]
        print(f"\n  vs llama.cpp arm on the same {p_['n']} items:")
        print(f"    pi       {p_['pi_solved']:2d}/{p_['n']} = {p_['pi_rate']:.3f}")
        print(f"    baseline {p_['baseline_solved']:2d}/{p_['n']} = {p_['baseline_rate']:.3f}")
        print(f"    agreement {p_['agreement']:.1%}, McNemar p={p_['mcnemar_two_sided_p']:.3f} "
              f"({p_['pi_only_wins']} pi-only / {p_['baseline_only_wins']} baseline-only)")

    summary = {
        "run_id": f"pi-{tag}-{stamp}",
        "harness": "pi-coding-agent",
        "harness_version": subprocess.run(["pi", "--version"],
                                          capture_output=True, text=True
                                          ).stdout.strip(),
        "provider": provider, "model": model_id, "model_key": key,
        "sampling": mcfg["sampling"], "preflight": pre, "refs": a.refs,
        "lang": a.lang,
        "cache_policy": a.cache, "headline_valid": a.cache == "live",
        "stopping_rule": {"max_turns": a.max_turns,
                          "matches": "harness.MAX_TURNS",
                          "wall_timeout_s": a.timeout,
                          "stall_timeout_s": a.stall_timeout},
        "slice": {"mode": ("all-scorable-O" if a.all else
                           "paired" if a.item_ids_from else "manifest"),
                  "n": len(ids), "item_ids": ids},
        "thinking": a.thinking, "panel": a.panel, "manifest": a.manifest,
        "manifest_id": man.get("manifest_id"),
        "paired_with": a.item_ids_from,
        "n_items": len(results),
        "quota_stopped": quota_stop,
        "complete": not quota_stop and len(results) == len(ids),
        "scoring": scoring,
        "isolation": {"flags": ISOLATION_FLAGS, "excluded_tools": EXCLUDED_TOOLS,
                      "sandbox_root": str(SANDBOX / "work" / tag),
                      "bash_allowed": a.bash,
                      "bash_containment": ("regex denylist on the command "
                                           "string -- speed bump, not a "
                                           "boundary") if a.bash else "bash disabled"},
        "budget_policy": {
            "ceiling_by_level": dict(bud.CEILING),
            "enforced_at": ["tool_layer(ToolExecutor pre-flight refusal)",
                            "network_layer(hal_budget_proxy, HTTP 429)"],
            "timeout_policy": ("wall-clock backstop; partial state retained "
                               "for diagnosis, episode always scored failed"),
            "counter_mismatches": sum(
                1 for r in results if r.get("budget_counters_agree") is False),
            "items_over_budget": sum(1 for r in results if r.get("over_budget")),
        },
        "results": results,
    }
    out = run_dir / "summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
