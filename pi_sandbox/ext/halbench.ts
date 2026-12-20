/**
 * halbench evaluation harness for pi.
 *
 * Makes pi a HAL bibliometric QA agent whose tool surface, API-request budget
 * and STOPPING RULE match the llama.cpp arm -- both call the same Python
 * ToolExecutor via halbench.agent.pi_bridge, so "30 requests at L1" and "45 turns" are the
 * same quantities on both sides rather than two things that resemble each other.
 *
 * Env (set by run_pi_eval.py):
 *   HALBENCH_REPO / REFS / LEVEL / ITEM_ID / RUN_DIR / SANDBOX / CACHE
 *   HALBENCH_HAL_BASE        route HAL through the counting/capping proxy
 *   HALBENCH_ALLOW_BASH      "1" enables condition (b)
 *   HALBENCH_MAX_TURNS       default 45, matching harness.MAX_TURNS
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { appendFileSync, mkdirSync, writeFileSync } from "node:fs";
import { resolve, join, sep } from "node:path";

const REPO = process.env.HALBENCH_REPO ?? "";
const REFS = process.env.HALBENCH_REFS ?? "on";
const LEVEL = process.env.HALBENCH_LEVEL ?? "L1";
const ITEM_ID = process.env.HALBENCH_ITEM_ID ?? "unknown-item";
const RUN_DIR = process.env.HALBENCH_RUN_DIR ?? "/tmp/halbench-pi";
const SANDBOX = resolve(process.env.HALBENCH_SANDBOX ?? "/tmp/halbench-pi/work");
const CACHE = process.env.HALBENCH_CACHE ?? "live";
const HAL_BASE = process.env.HALBENCH_HAL_BASE ?? "";

// harness.py increments `turns` at the top of the loop and breaks when
// `turns > max_turns`, so 45 turns COMPLETE and the 46th is refused -- which is
// why turn-limited episodes there record turns=46. Refusing to start turn 46 is
// the same rule. Counting tool calls instead is NOT the same number.
const MAX_TURNS = Number(process.env.HALBENCH_MAX_TURNS ?? "45");

// HALBENCH_ALLOW_BASH=1 is condition (b): bash permitted, every command logged,
// denylisted commands refused. A regex over a shell string is a SPEED BUMP, NOT
// A BOUNDARY -- $(...), variables, base64 or a raw IP all walk through it. A
// real boundary needs an OS sandbox (e.g. bwrap), which hosts with
// kernel.apparmor_restrict_unprivileged_userns=1 do not permit.
const ALLOW_BASH = process.env.HALBENCH_ALLOW_BASH === "1";
const BANNED_BUILTINS = new Set(
  ALLOW_BASH ? ["powershell"] : ["bash", "powershell"]);
const PATH_BUILTINS = new Set(["read", "write", "edit", "grep", "find", "ls"]);
const PATH_KEYS = ["path", "file_path", "filePath", "dir", "directory", "cwd"];

// Two things bash must never reach: the repo (gold_docids, reference files and
// any agent context files) and HAL directly (which bypasses BOTH budget
// counters at once -- and they would still agree, so the cross-check would read
// as assurance while the real number was higher).
const BASH_DENY: Array<[RegExp, string]> = [
  [/halbench/i,                              "references the benchmark repo"],
  [/items_v\d+|_sample\.jsonl|gold_docids/i, "references the panel/gold files"],
  [/AGENTS\.md|CLAUDE\.md|\.claude\b/i,      "references agent context files"],
  [/archives-ouvertes|api\.hal\.science/i,   "calls HAL directly, bypassing the metered route"],
  [/\brefs?\/(core|structures|venues)/i,     "references the reference files"],
];

mkdirSync(RUN_DIR, { recursive: true });
const TRACE = join(RUN_DIR, `trace_${ITEM_ID}.jsonl`);
const PROGRESS = join(RUN_DIR, `progress_${ITEM_ID}.json`);
const ANSWER = join(RUN_DIR, `answer_${ITEM_ID}.json`);

function log(rec: Record<string, unknown>) {
  appendFileSync(TRACE, JSON.stringify({ ts: new Date().toISOString(), ...rec }) + "\n");
}

function insideSandbox(p: string): boolean {
  const r = resolve(SANDBOX, p.replace(/^@/, ""));
  return r === SANDBOX || r.startsWith(SANDBOX + sep);
}

class Bridge {
  private proc: ChildProcessWithoutNullStreams;
  private buf = "";
  private queue: Array<(v: any) => void> = [];
  ready: Promise<any>;

  constructor() {
    this.proc = spawn("uv", ["run", "--project", REPO, "python", "-m", "halbench.agent.pi_bridge",
      "--refs", REFS, "--level", LEVEL, "--cache", CACHE,
      ...(HAL_BASE ? ["--hal-base", HAL_BASE] : [])],
      { cwd: REPO, env: process.env });
    this.proc.stdout.setEncoding("utf8");
    this.proc.stdout.on("data", (chunk: string) => {
      this.buf += chunk;
      let i: number;
      while ((i = this.buf.indexOf("\n")) >= 0) {
        const line = this.buf.slice(0, i).trim();
        this.buf = this.buf.slice(i + 1);
        if (!line) continue;
        const r = this.queue.shift();
        if (r) r(JSON.parse(line));
      }
    });
    this.proc.stderr.on("data", (d: Buffer) =>
      appendFileSync(join(RUN_DIR, `bridge_${ITEM_ID}.log`), d.toString()));
    // Without unref, pi answers correctly and then hangs until the
    // outer timeout -- node will not exit while a child with open pipes lives,
    // and session_end does not fire in --print mode.
    this.proc.unref();
    this.ready = this.next();
  }
  private next(): Promise<any> { return new Promise((r) => this.queue.push(r)); }
  send(req: Record<string, unknown>): Promise<any> {
    const p = this.next();
    this.proc.stdin.write(JSON.stringify(req) + "\n");
    return p;
  }
  kill() { try { this.proc.stdin.end(); this.proc.kill(); } catch { /* gone */ } }
}

export default function (pi: ExtensionAPI) {
  const bridge = new Bridge();
  let toolCalls = 0, turns = 0, apiCalls = 0;
  let peakInput = 0, peakTotal = 0;
  let lastText = "";
  let submitted = false, turnLimited = false;

  // WRITTEN AFTER EVERY TURN AND EVERY TOOL CALL, not at the end, so a killed
  // episode still records its turns and peak context. Otherwise the context
  // measurement would be censored precisely on the expensive episodes.
  function progress(extra: Record<string, unknown> = {}) {
    writeFileSync(PROGRESS, JSON.stringify({
      item_id: ITEM_ID, level: LEVEL, refs: REFS,
      turns, tool_calls: toolCalls, api_calls_used: apiCalls,
      max_turns: MAX_TURNS, peak_input_tokens: peakInput,
      peak_total_tokens: peakTotal, last_text: lastText.slice(-4000),
      submitted, turn_limited: turnLimited, ...extra,
    }, null, 2));
  }

  pi.on("session_start", async () => {
    const ready = await bridge.ready;
    log({ event: "session_start", item_id: ITEM_ID, level: LEVEL, refs: REFS,
          max_api_calls: ready.max_api_calls, max_turns: MAX_TURNS,
          cache: ready.cache, force_live: ready.force_live,
          hal_base: ready.hal_base, allow_bash: ALLOW_BASH, sandbox: SANDBOX });
    progress();

    const { schemas } = await bridge.send({ op: "schemas" });
    for (const s of schemas) {
      const fn = s.function;
      pi.registerTool({
        name: fn.name, label: fn.name, description: fn.description,
        parameters: fn.parameters,
        async execute(_id: string, params: any) {
          toolCalls += 1;
          const r = await bridge.send({ op: "call", name: fn.name, args: params });
          apiCalls = r.api_calls_used ?? apiCalls;
          log({ event: "tool_call", name: fn.name, args: params,
                api_calls_used: r.api_calls_used, ok: r.ok,
                budget_exhausted: r.budget_exhausted, refusals: r.refusals });
          if (r.terminal && r.ok) {
            submitted = true;
            writeFileSync(ANSWER, JSON.stringify({
              item_id: ITEM_ID, level: LEVEL, refs: REFS, answer: r.answer,
              outcome: "submitted", api_calls_used: r.api_calls_used,
              max_api_calls: r.max_api_calls,
              budget_exhausted: r.budget_exhausted, refusals: r.refusals,
              tool_calls: toolCalls, turns,
              peak_input_tokens: peakInput, peak_total_tokens: peakTotal,
            }, null, 2));
            log({ event: "answer_written", api_calls_used: r.api_calls_used });
            progress();
            bridge.kill();
          } else {
            progress();
          }
          return { content: [{ type: "text",
                   text: JSON.stringify(r.ok ? r.result : { error: r.error }) }],
                   details: {} };
        },
      });
    }
  });

  // Usage rides on the finalized assistant message; capture it per message so a
  // killed episode still reports the context it reached.
  pi.on("message_end", async (event: any) => {
    const m = event?.message;
    if (m?.role !== "assistant") return;
    const u = m.usage ?? {};
    peakInput = Math.max(peakInput, u.input ?? 0);
    peakTotal = Math.max(peakTotal, u.totalTokens ?? 0);
    const txt = (m.content ?? []).filter((c: any) => c?.type === "text")
      .map((c: any) => c.text).join("");
    if (txt) lastText = txt;
  });

  pi.on("turn_end", async () => { turns += 1; progress(); });

  pi.on("tool_call", async (event) => {
    const name = event.toolName;

    if (name === "bash" && ALLOW_BASH) {
      const cmd = String((event.input as any)?.command ?? "");
      const hit = BASH_DENY.find(([re]) => re.test(cmd));
      log({ event: "bash", command: cmd, blocked: !!hit, reason: hit ? hit[1] : null });
      if (hit) return { block: true, reason:
        `Refused: this command ${hit[1]}. HAL is reachable only through the ` +
        `hal_* tools, and the benchmark files are off limits.` };
    }

    if (BANNED_BUILTINS.has(name)) {
      log({ event: "blocked", name, reason: "banned_builtin", input: event.input });
      return { block: true, reason:
        "bash is disabled in this evaluation. Use the hal_* tools for HAL." };
    }
    if (PATH_BUILTINS.has(name)) {
      const inp = event.input as Record<string, any>;
      for (const k of PATH_KEYS) {
        if (typeof inp?.[k] === "string" && !insideSandbox(inp[k])) {
          log({ event: "blocked", name, reason: "path_escape", path: inp[k] });
          return { block: true, reason:
            `Path outside the working directory. You may only touch ${SANDBOX}.` };
        }
      }
    }

    if (submitted) {
      return { block: true, reason: "Answer already submitted.", terminate: true };
    }

    // Refuse to START turn MAX_TURNS+1, matching harness.py's
    // `turns += 1; if turns > max_turns: break`.
    if (turns >= MAX_TURNS) {
      turnLimited = true;
      log({ event: "blocked", name, reason: "turn_limit", turns, limit: MAX_TURNS });
      progress({ outcome: "turn_limit" });
      writeFileSync(ANSWER, JSON.stringify({
        item_id: ITEM_ID, level: LEVEL, refs: REFS, answer: null,
        outcome: "turn_limit", api_calls_used: apiCalls, turns,
        tool_calls: toolCalls, peak_input_tokens: peakInput,
        peak_total_tokens: peakTotal, last_text: lastText.slice(-4000),
      }, null, 2));
      bridge.kill();
      return { block: true, reason:
        `Turn limit of ${MAX_TURNS} reached.`, terminate: true };
    }
  });

  // Fallback only -- NOT guaranteed to fire in --print mode.
  pi.on("session_end", async () => {
    if (submitted || turnLimited) { bridge.kill(); return; }
    const st = await bridge.send({ op: "state" }).catch(() => null);
    if (st?.api_calls_used != null) apiCalls = st.api_calls_used;
    log({ event: "session_end", submitted, turns, tool_calls: toolCalls });
    progress({ outcome: "no_submission" });
    writeFileSync(ANSWER, JSON.stringify({
      item_id: ITEM_ID, level: LEVEL, refs: REFS, answer: null,
      outcome: "no_submission", api_calls_used: apiCalls, turns,
      tool_calls: toolCalls, peak_input_tokens: peakInput,
      peak_total_tokens: peakTotal, last_text: lastText.slice(-4000),
    }, null, 2));
    bridge.kill();
  });
}
