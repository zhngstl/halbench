# `src/halbench/` — Python Package

Installable package structured into six subpackages plus a shared path resolver.

## Subpackages

| Path | Responsibility | Key modules |
| --- | --- | --- |
| `paths.py` | Repository root and resource directory resolution (`HALBENCH_ROOT`, `HALBENCH_CACHE_DIR`, `HALBENCH_PI_SANDBOX`) | `REPO_ROOT`, `DATA_DIR`, `REFS_DIR`, `repo_path()` |
| `core/` | HAL search client, constants, request budgets, level classification, JSONL I/O | `hal`, `schema`, `budget`, `oracle_steps`, `time_regimes`, `panel_io` |
| `generation/` | Reference-table builder, family generators, wording/leak policy | `build_refs`, `generate`, `generate_l2l3`, `generate_topic_families`, `generate_cohort_families`, `generate_thesis_families`, `generate_negatives`, `question_policy` |
| `panel/` | Class-H pool freezing, metadata, taxonomy selection, natural rewriting, validation, manifests, stats | `prepare_classh_pools`, `refresh_panel_meta`, `taxonomy`, `make_natural`, `validate_panel`, `make_eval_manifest`, `make_eval_set`, `export_classh_pools`, `panel_stats` |
| `scoring/` | Scoring rules, standalone answer scorer, paired run comparisons | `verify`, `score_answers`, `compare_runs` |
| `agent/` | Shared `ToolExecutor` (8 tools), built-in OpenAI tool loop, `pi` JSON-lines bridge, MCP server, Codex transport checks | `agent_tools`, `harness`, `pi_bridge`, `cc_mcp_server`, `codex_transport` |
| `runners/` | Evaluation harnesses for OpenAI-compatible servers, `pi`, Claude Code, and Codex CLI | `run_eval`, `run_pi_eval`, `run_cc_eval`, `run_codex_eval` |

## Conventions

- **No hardcoded relative paths:** modules resolve `data/`, `refs/`, `reproduction/`, and `pi_sandbox/` through `halbench.paths`.
- **Safe HAL paging:** `core.hal.docid_set` uses `cursorMark` pagination with a `docid` tiebreaker and checks the collected count against Solr's `numFound`, avoiding silent drops from offset paging or HTTP POST truncation.
- **Single tool implementation:** all four runners execute the same `ToolExecutor` from `agent.agent_tools`, keeping tool schemas, truncation limits, and request accounting identical across harnesses.
- **Runnable modules:** every generator, panel tool, scorer, and runner supports `uv run python -m halbench.<subpackage>.<module> --help`.
