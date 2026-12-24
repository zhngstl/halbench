# HALBench: Evaluating Agents on a French Live Scholarly API

[![arXiv](https://img.shields.io/badge/arXiv-2612.34938-b31b1b.svg)](https://arxiv.org/abs/2612.34938)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)

HALBench evaluates tool-using agents on French bibliometric questions answered by querying the live [HAL search API](https://api.archives-ouvertes.fr/search/).

> *Entre 2019 et 2023, qui de IRISA ou LORIA (Vandoeuvre-lès-Nancy) a le plus publié dans des conférences classées A ou A\* ? Donnez les deux nombres et dites lequel devance l'autre.*

Each reference answer is computed by an executable query program — no LLM is involved. Agents are scored on complete HAL document-id sets (`docids`) and exact derived numbers.

---

## Snapshot & Provenance

HAL is a live archive; the released files capture one dated snapshot of its state:

| Event | Date | Details |
| --- | --- | --- |
| **Deposit-date cutoff** (`anchor`) | **2026-08-01** | `2026-08-01T00:00:00Z` (`submittedDate_tdate:[* TO 2026-08-01T00:00:00Z]`) |
| **Live HAL reference build** (`oracle_rederivation_date`) | **2026-09-12** | Build started `2026-09-11T21:44:45Z` (`HALBENCH_FORCE_LIVE=1`); references computed `2026-09-12T01:19:10Z`–`01:19:12Z` |
| **Reference review** | **2026-10-11** | Excluded one explicitly titled extended abstract from two IJCAI period comparisons (LIP6, LAMSADE) per prompt rules |
| **Candidate pool sample** | **2026-10-11** | `data/halbench_candidates_sample.jsonl` regenerated live (`2026-10-11T00:09:15Z`–`02:44:56Z`, 1,238 items) |

Because deposits made before `2026-08-01` can still be edited in HAL, rerunning the reference programs later can change some answers. See [Rebuilding & Drift](#rebuilding-and-live-drift).

---

## Repository Layout

| Directory | Contents | Guide |
| --- | --- | --- |
| `data/` | Released benchmark sets (`263` eval items, `463` full panel, `69` manifest, candidate pool) | [data/README.md](data/README.md) |
| `refs/` | Curated tables for 48 French CS labs, CORE2023 ranks, and HAL venue strings | [refs/README.md](refs/README.md) |
| `reproduction/` | Exact French system prompt, English reading translation, and tool schemas | [reproduction/README.md](reproduction/README.md) |
| `scripts/` | Shell pipelines to regenerate candidate pools and rebuild the benchmark | [scripts/README.md](scripts/README.md) |
| `src/halbench/` | Installable Python package (API client, generators, panel builder, scorer, runners) | [src/halbench/README.md](src/halbench/README.md) |
| `pi_sandbox/` | Extension and HTTP proxies for the `pi`, Claude Code, and Codex runners | [pi_sandbox/README.md](pi_sandbox/README.md) |

---

## Quick Start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/zhngstl/halbench.git
cd halbench
uv sync

# Verify the stored references score 263/263
uv run halbench-score --gold-self-check

# Score a predictions file
uv run halbench-score answers.jsonl --out scores.jsonl
```

### CLI Entry Points

| Command | Module | Purpose |
| --- | --- | --- |
| `halbench-score` | `halbench.scoring.score_answers` | Score any system's JSONL answers |
| `halbench-compare` | `halbench.scoring.compare_runs` | Paired comparison of two run summaries |
| `halbench-validate` | `halbench.panel.validate_panel` | Run structural and policy checks on a panel |
| `halbench-eval` | `halbench.runners.run_eval` | Run an OpenAI-compatible model endpoint |
| `halbench-pi-eval` | `halbench.runners.run_pi_eval` | Run via the `pi` coding agent |
| `halbench-cc-eval` | `halbench.runners.run_cc_eval` | Run via Claude Code (MCP server) |
| `halbench-codex-eval` | `halbench.runners.run_codex_eval` | Run via Codex CLI (MCP server) |

Paths resolve relative to the repository root via `halbench.paths` (override with `HALBENCH_ROOT` or `HALBENCH_CACHE_DIR`).

---

## Benchmark Overview

`data/halbench_263.jsonl` contains **263 French questions** (with English translations in `question_en`):

- **254 main questions** with matching papers: 210 paper lists, 24 count comparisons, 20 ratios (77 L1, 93 L2, 93 L3)
- **9 no-match controls** (3 per level) whose answer is the empty set

**Levels** reflect the reference program's search structure:
- **L1 (direct):** all HAL queries are determined upfront from the question.
- **L2 (dependent):** a later query uses an entity discovered in an earlier search (e.g., top author → all papers by that author).
- **L3 (expanding):** an initial search produces a set of candidates that each require follow-up queries.

See [data/README.md](data/README.md) for the full 463-item panel (Class O vs. Class H), the 69-item balanced manifest, and the JSONL schema.

---

## Scoring

Write one JSON object per question matching the `submit_answer` schema:

```json
{"item_id": "collab-icube-liris-2019_2023-idsheld-semantic", "docids": ["2179414", "3158273"], "count": 2}
```

| Question type | Required fields | Solved when |
| --- | --- | --- |
| Lists, counts, chains | `docids`, `count` | `docids` matches the reference set exactly |
| No-match control | `docids: []`, `count: 0` | Submitted answer is empty |
| Ratio (`ratio`, `ratio_b`) | `docids`, `numerator`, `denominator` or `ratio` | Numerator `docids` exact and ratio within `0.01` |
| Comparison (`compare_windows`, `compare_labs`) | `n_a`, `n_b`, `winner`, `docids` | Winner correct and both counts exact |

For period comparisons, `n_a` and `n_b` are accepted in either order when the named winning period is correct. Missing items count as unsolved.

---

## Running Agents

All runners pass the same French system prompt (`reproduction/evaluation_prompt_fr.txt`), tools (`reproduction/tool_schemas.json`), 45-turn limit, and per-question HAL request budget (`5×` oracle requests, clamped to `[12, 30]` at L1, `[20, 30]` at L2, `[30, 50]` at L3; reference lookups and `submit_answer` are free).

```bash
# Built-in tool loop (local llama.cpp server or OpenAI-compatible API)
uv run halbench-eval --model qwen3.8-27b --base-url http://localhost:8080/v1 --all

# External agent harnesses (default: 69-item manifest; add --all for all 263 items)
uv run halbench-pi-eval --model gemma --all
uv run halbench-cc-eval --model MODEL_ID --all
uv run halbench-codex-eval --model MODEL_ID --all
```

Common flags: `--all`, `--manifest data/halbench_manifest.json`, `--refs on|off`, `--lang fr|en`, `--out-dir DIR`. See [pi_sandbox/README.md](pi_sandbox/README.md) for `pi` setup and proxy configuration.

---

## Generating Questions

Templates draw entities from `refs/`, execute each candidate's reference program live against HAL, and filter out degenerate or ambiguous instances.

```bash
# Candidate pool only (writes data/rebuild_candidates_sample.jsonl)
HALBENCH_FORCE_LIVE=1 scripts/build_pool.sh

# Full 14-step pipeline (writes data/rebuild_panel.jsonl, manifest, Class-H pools)
HALBENCH_FORCE_LIVE=1 scripts/build_benchmark.sh

# Derive the scorable evaluation set from the rebuilt panel
uv run python -m halbench.panel.make_eval_set \
    --panel data/rebuild_panel.jsonl --out data/rebuild_263.jsonl
```

Neither script overwrites the released `data/halbench_*` files. Setting `HALBENCH_FORCE_LIVE=1` bypasses `data/cache/` so every oracle query hits live HAL (a full build takes several hours). Without it, cached responses may be reused and the output is marked `release_ready: false`.

See [scripts/README.md](scripts/README.md) for the 14 pipeline steps and individual generator flags.

---

## Rebuilding and Live Drift

Every query enforces `submittedDate_tdate:[* TO 2026-08-01T00:00:00Z]`, preventing new deposits from entering answers. However, existing HAL records can still be edited (e.g., corrected affiliations or conference titles). The stored references reflect HAL on **2026-09-12** (with the **2026-10-11** review). To benchmark against current HAL records, rebuild with `scripts/build_benchmark.sh` and score against the rebuilt file via `halbench-score --panel data/rebuild_263.jsonl`.

---

## License

- **Code:** [MIT License](LICENSE)
- **Data** (`data/`, `refs/`, `reproduction/`): [CC BY 4.0](LICENSE-DATA)
- **Third-party sources:** Bibliographic metadata comes from [HAL](https://hal.science) (CC0 1.0); CORE2023 conference ranks remain subject to [CORE's terms](https://portal.core.edu.au/conf-ranks/).
