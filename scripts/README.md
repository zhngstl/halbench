# `scripts/` — Benchmark Build Pipelines

Shell scripts that chain the generation, selection, rewriting, and validation modules. Both scripts can be run from any working directory and default to writing `data/rebuild*` so released files in `data/halbench_*` are never overwritten.

## Scripts

| Script | Purpose | Default output |
| --- | --- | --- |
| `build_pool.sh [PREFIX]` | Run the generation steps only and keep the raw candidate pool | `data/rebuild_candidates_sample.jsonl` |
| `build_benchmark.sh [PREFIX]` | Full 14-step build: generation, Class-H pools, selection, natural rewriting, validation, manifest | `data/rebuild_{structural,panel}.jsonl`, `data/rebuild_manifest.json`, Class-H exports |

## Usage

```bash
# Release build: every oracle query hits live HAL (takes several hours)
HALBENCH_FORCE_LIVE=1 scripts/build_pool.sh
HALBENCH_FORCE_LIVE=1 scripts/build_benchmark.sh

# Derive the scorable evaluation set (drops the 16 ranking items)
uv run python -m halbench.panel.make_eval_set \
    --panel data/rebuild_panel.jsonl --out data/rebuild_263.jsonl

# Development run (reuses data/cache/; panel is marked release_ready=false)
scripts/build_benchmark.sh data/dev_run
```

Pass `--help` to either script for options.

## Pipeline Steps (`build_benchmark.sh`)

1. **Base Class-O overgeneration** (`halbench.generation.generate`) — L1 counts, collaborations, comparisons, ratios, and rankings across 9 windows.
2. **Lab/venue L2–L3 chains** (`halbench.generation.generate_l2l3`) — top author, peak year, multi-affiliation chains.
3. **Topic families & direct Class-H pools** (`halbench.generation.generate_topic_families`).
4. **Winner and cross-cohort families** (`halbench.generation.generate_cohort_families`).
5. **Doctoral thesis families** (`halbench.generation.generate_thesis_families`).
6. **No-match controls** (`halbench.generation.generate_negatives`).
7. **Freeze Class-H candidate pools** (`halbench.panel.prepare_classh_pools`).
8. **Metadata refresh & leak check** (`halbench.panel.refresh_panel_meta`) — verifies no withheld `structId_i` leaks into questions.
9. **Fixed 463-item taxonomy selection** (`halbench.panel.taxonomy`) — applies per-family quotas, budget caps, and entity/temporal diversity rules.
10. **Structural validation** (`halbench.panel.validate_panel`).
11. **Natural French/English rewriting & re-validation** (`halbench.panel.make_natural`, `validate_panel`).
12. **Class-H pool and annotation template export** (`halbench.panel.export_classh_pools`).
13. **69-item balanced evaluation manifest** (`halbench.panel.make_eval_manifest`).
14. **Descriptive statistics** (`halbench.panel.panel_stats`).
