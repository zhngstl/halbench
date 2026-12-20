#!/usr/bin/env python3
"""Run a halbench manifest through Claude Code (`claude -p`), isolated from this repo.

The Claude Code counterpart of run_pi_eval.py. Same panel, same manifest, same
system prompt, same ToolExecutor (via cc_mcp_server.py), same per-episode budget
proxy, same score_item. Only the harness and the model differ.

AUTH IS THE CLI'S LOGGED-IN ACCOUNT, which is why --bare cannot be used: --bare
reads only ANTHROPIC_API_KEY. Isolation is therefore built from flags, so the
agent runs in an isolated working directory and cannot read repository files
containing reference answers:

    cwd outside the repo      no project context files on the upward walk; per-item cwd so
                              auto-memory (keyed on cwd) never carries notes
                              from one item to the next
    --setting-sources ""      user/project/local settings (hooks, plugins,
                              effortLevel, permissions) are not loaded
    --tools ""                no built-in tools at all: no Read/Bash/Grep that
                              could reach the repo's gold or reference files
    --strict-mcp-config       only the halbench MCP server
    --permission-mode dontAsk + --allowedTools <halbench tools>
    --system-prompt           the panel's prompt REPLACES Claude Code's default
    --no-session-persistence  no session history written to disk

The init event of every episode is checked: if any tool other than the
halbench MCP tools is visible, the episode is aborted rather than scored.

USAGE LIMITS ARE A STOP CONDITION. Once the account's usage limit is hit every
further episode fails instantly, so the run stops at the last good episode and
--resume continues from there.

    uv run python -m halbench.runners.run_cc_eval --limit 3            # smoke test
    uv run python -m halbench.runners.run_cc_eval --resume              # full manifest, resumable
    uv run python -m halbench.runners.run_cc_eval --all --resume        # all 263 scorable items
    uv run python -m halbench.runners.run_cc_eval --model claude-opus-5-5 --resume
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from halbench.agent.agent_tools import tool_schemas
from halbench.core import budget as bud
from halbench.core.panel_io import load_panel, system_prompt
from halbench.paths import REPO_ROOT
from halbench.runners import run_eval as RE
from halbench.runners.run_pi_eval import RANKING_FAMILIES, SANDBOX, _start_hal_proxy

# Launched as a module so it imports the installed halbench package.
SERVER_MODULE = "halbench.agent.cc_mcp_server"
MCP_PREFIX = "mcp__halbench__"

# Harness-only env. MAX_MCP_OUTPUT_TOKENS is raised because Claude Code
# otherwise truncates large MCP results (hal_enumerate_docids can return
# thousands of docids) -- a truncation the pi and llama.cpp arms do not apply.
CC_ENV = {
    "MCP_TIMEOUT": "120000",            # server startup (uv run + imports)
    "MCP_TOOL_TIMEOUT": "900000",       # one HAL enumeration can be slow
    "MAX_MCP_OUTPUT_TOKENS": "200000",
    "DISABLE_AUTOUPDATER": "1",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
}

LIMIT_RE = re.compile(r"usage limit|rate[ _-]?limit|limit reached|"
                      r"out of extra usage|weekly limit|resets? at", re.I)
HARNESS_ARTIFACTS = {"harness_timeout", "harness_stall", "no_answer_file",
                     "isolation_violation", "cc_error", "usage_limit"}


def _read_stream(path: Path) -> list[dict]:
    evs = []
    with contextlib.suppress(OSError):
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                with contextlib.suppress(json.JSONDecodeError):
                    evs.append(json.loads(line))
    return evs


def _stream_stats(evs: list[dict]) -> dict:
    """Turns = distinct assistant message ids (one API response each; a single
    response may carry several parallel tool calls), matching the pi arm's
    turn_end count. Context = input + cache tokens of the largest request."""
    ids, peak_in, last_text = [], 0, ""
    init, result, limit_hit, last_rl = None, None, None, None
    for e in evs:
        t = e.get("type")
        if t == "system" and e.get("subtype") == "init":
            init = e
        elif t == "assistant":
            m = e.get("message") or {}
            if m.get("id") and m["id"] not in ids:
                ids.append(m["id"])
            u = m.get("usage") or {}
            peak_in = max(peak_in, (u.get("input_tokens") or 0)
                          + (u.get("cache_read_input_tokens") or 0)
                          + (u.get("cache_creation_input_tokens") or 0))
            txt = "".join(c.get("text", "") for c in m.get("content") or []
                          if c.get("type") == "text")
            if txt:
                last_text = txt
        elif t == "result":
            result = e
        elif t == "rate_limit_event":
            info = e.get("rate_limit_info") or {}
            last_rl = info
            if info.get("status") not in (None, "allowed", "allowed_warning"):
                limit_hit = info
    return {"turns": len(ids), "peak_input_tokens": peak_in,
            "last_text": last_text, "init": init, "result": result,
            "limit_hit": limit_hit, "rate_limit": last_rl}


def _check_isolation(init: dict | None, allowed: set[str]) -> str | None:
    if init is None:
        return None                     # not arrived yet
    tools = set(init.get("tools") or [])
    extra = tools - allowed
    if extra:
        return f"unexpected tools visible: {sorted(extra)}"
    servers = [s.get("name") for s in init.get("mcp_servers") or []]
    if servers != ["halbench"]:
        return f"unexpected MCP servers: {servers}"
    bad = [s for s in init.get("mcp_servers") or []
           if s.get("status") != "connected"]
    if bad:
        return f"halbench MCP server not connected: {bad}"
    return None


def run_item(item: dict, model: str, effort: str | None, refs: str, sp: str,
             run_dir: Path, tag: str, lang: str, max_turns: int, timeout: int,
             stall_s: int, cache: str) -> dict:
    iid = item["item_id"]
    level = item.get("oracle_steps") or "L1"
    work = SANDBOX / "work" / tag / iid
    work.mkdir(parents=True, exist_ok=True)
    cap = bud.ceiling_for(level)

    ans_path = run_dir / f"answer_{iid}.json"
    prog_path = run_dir / f"progress_{iid}.json"
    proxy_stats = run_dir / f"halproxy_{iid}.json"
    trace = run_dir / f"trace_{iid}.jsonl"
    for stale in (ans_path, prog_path, proxy_stats, trace):
        stale.unlink(missing_ok=True)
    proxy, port = _start_hal_proxy(cap, proxy_stats)

    mcp_cfg = work / "mcp.json"
    mcp_cfg.write_text(json.dumps({"mcpServers": {"halbench": {
        "type": "stdio", "command": "uv",
        "args": ["run", "--project", str(REPO_ROOT), "python", "-m", SERVER_MODULE],
        "env": {"HALBENCH_REFS": refs, "HALBENCH_LEVEL": level,
                "HALBENCH_ITEM_ID": iid, "HALBENCH_RUN_DIR": str(run_dir),
                "HALBENCH_CACHE": cache,
                "HALBENCH_HAL_BASE": f"http://127.0.0.1:{port}"}}}}))
    allowed = {MCP_PREFIX + s["function"]["name"]
               for s in tool_schemas(refs == "on")}

    cmd = ["claude", "-p", item[f"question_{lang}"],
           "--output-format", "stream-json", "--verbose",
           "--model", model,
           "--system-prompt", sp,
           "--tools", "",
           "--mcp-config", str(mcp_cfg), "--strict-mcp-config",
           "--allowedTools", ",".join(sorted(allowed)),
           "--permission-mode", "dontAsk",
           "--setting-sources", "",
           "--no-session-persistence", "--no-chrome"]
    if effort:
        cmd += ["--effort", effort]
    env = {**os.environ, **CC_ENV}
    env.pop("ANTHROPIC_API_KEY", None)  # the logged-in account, never a stray key
    env.pop("CLAUDECODE", None)         # this runner may itself be under CC

    outf = run_dir / f"stream_{iid}.jsonl"
    errf = run_dir / f"_stderr_{iid}.tmp"
    t0 = time.time()
    outcome, note = None, None
    with open(outf, "w") as fo, open(errf, "w") as fe:
        proc = subprocess.Popen(cmd, cwd=work, env=env, stdout=fo, stderr=fe,
                                stdin=subprocess.DEVNULL, text=True)
        last_size, last_seen, iso_checked = -1, time.time(), False
        while proc.poll() is None:
            now = time.time()
            size = outf.stat().st_size
            if size != last_size:
                last_size, last_seen = size, now
                st = _stream_stats(_read_stream(outf))
                if not iso_checked and st["init"] is not None:
                    iso_checked = True
                    note = _check_isolation(st["init"], allowed)
                    if note:
                        outcome = "isolation_violation"
                        break
                # Refuse turn max_turns+1, as harness.py and the pi extension
                # do. A submitted answer is final regardless.
                if st["turns"] > max_turns and not ans_path.exists():
                    outcome = "turn_limit"
                    break
            if stall_s and now - last_seen > stall_s:
                outcome = "harness_stall"
                break
            if timeout and now - t0 > timeout:
                outcome = "harness_timeout"
                break
            time.sleep(1)
        if proc.poll() is None:
            proc.kill()
            with contextlib.suppress(Exception):
                proc.wait(timeout=15)
    wall = round(time.time() - t0, 1)
    proxy.terminate()
    with contextlib.suppress(Exception):
        proxy.wait(timeout=10)
    err = errf.read_text(errors="replace") if errf.exists() else ""
    errf.unlink(missing_ok=True)
    if err.strip():
        (run_dir / f"stderr_{iid}.log").write_text(err)

    st = _stream_stats(_read_stream(outf))
    res = st["result"] or {}
    pstats = {}
    with contextlib.suppress(Exception):
        pstats = json.loads(proxy_stats.read_text())
    progress = {}
    with contextlib.suppress(Exception):
        progress = json.loads(prog_path.read_text())

    if ans_path.exists():
        rec = json.loads(ans_path.read_text())
        if outcome in ("harness_stall", "harness_timeout"):
            outcome = None              # answer landed; the hang was after it
    else:
        rec = {"item_id": iid, "answer": None}
        if outcome is None:
            text = " ".join(str(x) for x in (res.get("result"), err))
            if st["limit_hit"] or (res.get("is_error") and LIMIT_RE.search(text)):
                outcome, note = "usage_limit", (text[:500] or str(st["limit_hit"]))
            elif res.get("is_error") or proc.returncode not in (0, None):
                outcome, note = "cc_error", (text[:500] or f"rc={proc.returncode}")
            else:
                outcome = "no_submission"
    if outcome:
        rec["outcome"] = outcome
        rec["answer"] = None            # killed / unsubmitted: never scored
    tool_side = progress.get("api_calls_used", rec.get("api_calls_used"))
    net_side = pstats.get("requests")
    rec.update({
        "item_id": iid, "level": level, "wall_s": wall, "model": model,
        "effort": effort, "refs": refs, "api_budget": cap,
        "max_turns": max_turns, "turns": st["turns"],
        "tool_calls": progress.get("tool_calls"),
        "api_calls_used": tool_side,
        "peak_input_tokens": st["peak_input_tokens"],
        "cc_num_turns": res.get("num_turns"),
        "cc_subtype": res.get("subtype"),
        "cc_cost_usd_equiv": res.get("total_cost_usd"),
        "cc_usage": res.get("usage"),
        "cc_model_usage": res.get("modelUsage"),
        "last_text": st["last_text"][-2000:],
        "rate_limit_after": st["rate_limit"],
        "proxy_requests": net_side,
        "proxy_refused_over_budget": pstats.get("refused_over_budget"),
        "proxy_errors": pstats.get("errors"),
        "budget_counters_agree": (None if tool_side is None or net_side is None
                                  else tool_side == net_side),
        "over_budget": bool(net_side is not None and net_side > cap),
    })
    if note:
        rec["note"] = note
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="claude-sonnet-5",
                    help="pinned full model id, not an alias, so the run "
                         "records exactly what was tested")
    ap.add_argument("--effort", default="medium",
                    help="Claude Code effort level, pinned explicitly because "
                         "user settings are not loaded")
    ap.add_argument("--panel", default="data/halbench_panel.jsonl",
                    help="relative paths resolve against this script's directory")
    ap.add_argument("--manifest", default="data/halbench_manifest.json",
                    help="relative paths resolve against this script's directory")
    ap.add_argument("--refs", choices=("on", "off"), default="on")
    ap.add_argument("--lang", choices=("fr", "en"), default="fr")
    ap.add_argument("--cache", choices=("live", "replay"), default="live")
    ap.add_argument("--max-turns", type=int, default=45,
                    help="matches harness.MAX_TURNS and the pi arm")
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--stall-timeout", type=int, default=900)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--all", action="store_true",
                    help="every scorable Class-O item in the panel (263) instead "
                         "of the manifest's 69, as run_pi_eval.py --all; ranking "
                         "families excluded")
    ap.add_argument("--item-ids", default=None,
                    help="comma-separated item ids (overrides the manifest)")
    ap.add_argument("--max-weekly", type=float, default=0.80,
                    help="stop before the next episode once the account's "
                         "reported seven-day utilization reaches this fraction")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run from its summary.json")
    ap.add_argument("--retry-harness-failures", action="store_true",
                    help="with --resume: re-run episodes whose outcome was a "
                         "harness artifact (timeout/stall/usage limit/...)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the slice and run directory, then stop")
    ap.add_argument("--out-dir", default=None,
                    help="run directory (default pi_sandbox/runs/<tag>-<date>)")
    a = ap.parse_args()

    meta, items = load_panel(REPO_ROOT / a.panel)
    by_id = {i["item_id"]: i for i in items}
    man = json.loads((REPO_ROOT / a.manifest).read_text())
    if a.item_ids:
        ids = a.item_ids.split(",")
    elif a.all:
        # Manifest items first, so an --all --resume on a finished manifest run
        # only adds the remaining items and the two stay one result set.
        rest = [i["item_id"] for i in RE.select_all_scorable(items)]
        ids = man["item_ids"] + [i for i in rest if i not in set(man["item_ids"])]
    else:
        ids = man["refs_off_item_ids"] if a.refs == "off" else man["item_ids"]
    if a.limit:
        ids = ids[:a.limit]
    missing = [i for i in ids if i not in by_id]
    if missing:
        ap.error(f"{len(missing)} ids not in {a.panel}: {missing[:3]}")
    bad = [i for i in ids if by_id[i].get("item_class") == "H"
           or by_id[i].get("family") in RANKING_FAMILIES]
    if bad:
        ap.error(f"unscorable items in slice: {bad[:3]}")
    pids = {by_id[i]["system_prompt_id"] for i in ids}
    if len(pids) != 1:
        ap.error(f"items must share one system prompt, got {pids}")
    sp = system_prompt(meta, next(iter(pids)), a.lang)

    key = a.model.replace("claude-", "cc-")
    tag = f"{key}-{a.effort or 'default'}-{a.lang}-refs{a.refs}"
    stamp = time.strftime("%Y-%m-%d")
    run_dir = Path(a.out_dir) if a.out_dir else SANDBOX / "runs" / f"{tag}-{stamp}"
    if a.resume and not a.out_dir and not run_dir.exists():
        prior_dirs = sorted((SANDBOX / "runs").glob(f"{tag}-*"),
                            key=lambda p: p.stat().st_mtime, reverse=True)
        if prior_dirs:
            run_dir = prior_dirs[0]
            print(f"  resume: adopting {run_dir.name}")
    run_dir.mkdir(parents=True, exist_ok=True)

    cc_version = subprocess.run(["claude", "--version"], capture_output=True,
                                text=True).stdout.strip()
    lv = Counter(by_id[i]["oracle_steps"] for i in ids)
    print(f"=== Claude Code arm: {a.model} effort={a.effort} lang={a.lang} "
          f"refs={a.refs} ({cc_version}) ===")
    print(f"  {len(ids)} items {dict(sorted(lv.items()))} -> {run_dir}")
    if a.dry_run:
        return 0

    prior: dict[str, dict] = {}
    summ = run_dir / "summary.json"
    if a.resume and summ.exists():
        with contextlib.suppress(Exception):
            prior = {r["item_id"]: r for r in json.loads(summ.read_text())["results"]}
    if a.retry_harness_failures:
        prior = {k: v for k, v in prior.items()
                 if v.get("outcome") not in HARNESS_ARTIFACTS}

    results, stopped = [], None
    for n, iid in enumerate(ids, 1):
        if a.resume and iid in prior:
            results.append({**prior[iid], "resumed_from_disk": True})
            print(f"  [{n}/{len(ids)}] {iid[:46]:46s} resumed")
            continue
        r = run_item(by_id[iid], a.model, a.effort, a.refs, sp, run_dir, tag,
                     a.lang, a.max_turns, a.timeout, a.stall_timeout, a.cache)
        if r.get("outcome") == "usage_limit":
            # Not a result: the model never got to answer. Not recorded, so
            # --resume re-runs it.
            stopped = r.get("note")
            print(f"\n!! usage limit hit at item {n}/{len(ids)}: {stopped}\n"
                  f"   stopping; re-run with --resume once the window resets.")
            break
        results.append(r)
        got = "submitted" if r.get("answer") else r.get("outcome", "?")
        flag = "" if r.get("budget_counters_agree") in (True, None) \
            else "  !! COUNTER MISMATCH"
        if r.get("outcome") == "isolation_violation":
            flag += f"  !! {r.get('note')}"
        print(f"  [{n}/{len(ids)}] {iid[:46]:46s} {r['level']} {got:12s} "
              f"api={r.get('api_calls_used')}/proxy={r.get('proxy_requests')}"
              f"/cap={r['api_budget']} turns={r['turns']} "
              f"ctx={r['peak_input_tokens']} {r['wall_s']}s "
              f"5h={((r.get('rate_limit_after') or {}).get('unifiedWindows') or {}).get('five_hour', {}).get('utilization')}"
              f"{flag}", flush=True)
        _write_summary(summ, a, meta, man, by_id, ids, results, cc_version, sp,
                       stopped, final=False)
        if r.get("outcome") == "isolation_violation":
            print("!! isolation violated -- aborting the run")
            break
        wk = (((r.get("rate_limit_after") or {}).get("unifiedWindows") or {})
              .get("seven_day") or {}).get("utilization")
        if wk is not None and wk >= a.max_weekly:
            stopped = f"seven_day utilization {wk} >= --max-weekly {a.max_weekly}"
            print(f"\n!! {stopped} -- stopping; --resume continues later.")
            break

    _write_summary(summ, a, meta, man, by_id, ids, results, cc_version, sp,
                   stopped, final=True)
    return 0


def _write_summary(path, a, meta, man, by_id, ids, results, cc_version, sp,
                   stopped, final):
    neg = set(meta.get("negative_control_ids") or [])
    for r in results:
        it = by_id[r["item_id"]]
        sc = RE.score_item(it, r.get("answer"))
        r["score"] = sc
        r["solved"] = bool(sc.get("solved"))
        r["is_negative"] = r["item_id"] in neg or it.get("family") == "negative"
    head = [r for r in results if not r["is_negative"]]
    negs = [r for r in results if r["is_negative"]]
    n = len(head) or 1
    solved = sum(r["solved"] for r in head)
    by_level = {}
    for lv in ("L1", "L2", "L3"):
        s_ = [r for r in head if r["level"] == lv]
        if s_:
            k = sum(x["solved"] for x in s_)
            by_level[lv] = {"n": len(s_), "solved": k, "rate": round(k / len(s_), 3)}
    scoring = {"headline_solved": round(solved / n, 4), "headline_n_items": len(head),
               "negatives_n": len(negs),
               "negatives_solved": sum(r["solved"] for r in negs),
               "by_level": by_level,
               "by_outcome": dict(Counter(r.get("outcome") or "submitted"
                                          for r in results))}
    summary = {
        "run_id": f"cc-{path.parent.name}",
        "harness": "claude-code", "harness_version": cc_version,
        "auth": "CLI logged-in account, not API key",
        "model": a.model, "effort": a.effort, "refs": a.refs, "lang": a.lang,
        "cache_policy": a.cache, "headline_valid": a.cache == "live",
        "panel": a.panel, "manifest": a.manifest,
        "manifest_id": man.get("manifest_id"),
        "stopping_rule": {"max_turns": a.max_turns, "matches": "harness.MAX_TURNS",
                          "wall_timeout_s": a.timeout,
                          "stall_timeout_s": a.stall_timeout},
        "slice": {"n": len(ids), "item_ids": ids},
        "n_items": len(results), "usage_limit_stop": stopped,
        "complete": final and not stopped and len(results) == len(ids),
        "system_prompt_sha_len": len(sp),
        "isolation": {"cwd": str(SANDBOX / "work"), "tools": "halbench MCP only",
                      "setting_sources": "none", "strict_mcp_config": True,
                      "session_persistence": False, "env": CC_ENV},
        "budget_policy": {
            "ceiling_by_level": dict(bud.CEILING),
            "counter_mismatches": sum(1 for r in results
                                      if r.get("budget_counters_agree") is False),
            "items_over_budget": sum(1 for r in results if r.get("over_budget"))},
        "scoring": scoring,
        "results": results,
    }
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    if final:
        print(f"\n=== {a.model}: {solved}/{len(head)} headline solved "
              f"({solved / n:.3f}); negatives {scoring['negatives_solved']}"
              f"/{len(negs)} ===")
        for lv, d in by_level.items():
            print(f"    {lv}: {d['solved']:2d}/{d['n']:2d} = {d['rate']:.2f}")
        print("    outcomes:", scoring["by_outcome"])
        print(f"wrote {path}")


if __name__ == "__main__":
    sys.exit(main())
