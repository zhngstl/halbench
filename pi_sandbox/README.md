# `pi_sandbox/` — External Harness Bridge and Proxies

Support files used by `halbench-pi-eval` (and shared with `halbench-cc-eval` and `halbench-codex-eval`) so external coding agents run under the same tool surface, request budget, and turn limit as the built-in harness (`halbench.agent.harness`).

## Files

| File | Role |
| --- | --- |
| `ext/halbench.ts` | Extension loaded by `pi -e`. Spawns `halbench.agent.pi_bridge` to expose the Python `ToolExecutor`, enforces the 45-turn cap, restricts file tools to `work/<tag>/<item>`, disables `bash` by default, and writes per-item logs. |
| `hal_budget_proxy.py` | Per-episode HTTP proxy in front of HAL (used by `pi`, Claude Code, and Codex runners). Never caches responses, returns HTTP 429 once the item's request cap is reached, and logs an independent request count (`budget_counters_agree`). |
| `toolchoice_proxy.py` | Local OpenAI-compatible pass-through for `pi`. Injects `tool_choice="auto"` and per-model sampling parameters, handles rate-limit backoff, and stops runs on daily-quota 429s. Started automatically on `$HALBENCH_SHIM_PORT` (default `8099`). |

Runtime outputs are written to `runs/`, `work/`, and `sessions/` inside this directory (all gitignored).

## Prerequisites

- `@earendil-works/pi-coding-agent` (`pi` on `PATH`, Node.js >= 22.19; developed against 0.85.x)
- `uv sync` run at the repository root
- An OpenAI-compatible model endpoint (remote API or local `llama.cpp` server started with `--jinja`)
- Provider entries in `~/.pi/agent/models.json` pointing at the local `toolchoice_proxy.py`

## Configuration

Set `HALBENCH_UPSTREAM_BASE_URL` (or pass `--upstream`) before running:

```bash
# Remote OpenAI-compatible provider (deepseek, gemma, gpt-oss, mistral)
export HALBENCH_UPSTREAM_BASE_URL=https://YOUR-PROVIDER/v1
uv run halbench-pi-eval --model gemma --dry-run

# Local llama.cpp server (ornith-9b, qwen3.8-27b) on a separate proxy port
export HALBENCH_UPSTREAM_BASE_URL=http://127.0.0.1:8080/v1
export HALBENCH_SHIM_PORT=8100
uv run halbench-pi-eval --model ornith-9b --dry-run
```

The proxy forwards the `Authorization` header supplied by `pi` (`apiKey` in `models.json`).

### `~/.pi/agent/models.json` Template

Run `uv run halbench-pi-eval --list-models` to see the model-to-provider mapping. Match each `baseUrl` port to `HALBENCH_SHIM_PORT` (`8099` remote, `8100` local below).

```json
{
  "providers": {
    "remote": {
      "baseUrl": "http://127.0.0.1:8099/v1",
      "api": "openai-completions",
      "apiKey": "YOUR_API_KEY",
      "models": [
        {"id": "deepseek-ai/DeepSeek-V4-Flash-0731",
         "name": "deepseek-ai/DeepSeek-V4-Flash-0731",
         "reasoning": true, "input": ["text"],
         "contextWindow": 128000, "maxTokens": 32000,
         "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}
      ]
    },
    "remote-gemma": {
      "baseUrl": "http://127.0.0.1:8099/v1",
      "api": "openai-completions",
      "apiKey": "YOUR_API_KEY",
      "models": [
        {"id": "google/gemma-4-31B-it", "name": "google/gemma-4-31B-it",
         "reasoning": true, "input": ["text"],
         "contextWindow": 128000, "maxTokens": 32000,
         "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}
      ]
    },
    "remote-gpt": {
      "baseUrl": "http://127.0.0.1:8099/v1",
      "api": "openai-completions",
      "apiKey": "YOUR_API_KEY",
      "models": [
        {"id": "openai/gpt-oss-120b", "name": "openai/gpt-oss-120b",
         "reasoning": true, "input": ["text"],
         "contextWindow": 128000, "maxTokens": 32000,
         "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}
      ]
    },
    "remote-mistral": {
      "baseUrl": "http://127.0.0.1:8099/v1",
      "api": "openai-completions",
      "apiKey": "YOUR_API_KEY",
      "models": [
        {"id": "mistral-small-3-2-24b-instruct-2506",
         "name": "mistral-small-3-2-24b-instruct-2506",
         "reasoning": false, "input": ["text"],
         "contextWindow": 128000, "maxTokens": 32000,
         "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}
      ]
    },
    "local": {
      "baseUrl": "http://127.0.0.1:8100/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "models": [
        {"id": "ornith-ai/Ornith-1.5-9B-GGUF:Q4_K_M",
         "name": "ornith-ai/Ornith-1.5-9B-GGUF:Q4_K_M",
         "reasoning": true, "input": ["text"],
         "contextWindow": 65536, "maxTokens": 32000,
         "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}},
        {"id": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
         "name": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
         "reasoning": true, "input": ["text"],
         "contextWindow": 65536, "maxTokens": 32000,
         "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}
      ]
    }
  }
}
```

## Running

```bash
uv run halbench-pi-eval --list-models
uv run halbench-pi-eval --model gemma --dry-run       # proxy + preflight check
uv run halbench-pi-eval --model gemma                 # 69-item manifest
uv run halbench-pi-eval --model gemma --all           # all 263 scorable items
uv run halbench-pi-eval --model gemma --all --resume  # resume an interrupted run
```

Outputs are written to `runs/<model>-<lang>-refs<on|off>-<date>/summary.json` alongside per-item answers, traces, and proxy counts.
