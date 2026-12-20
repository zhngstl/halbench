#!/usr/bin/env bash
# Regenerate the candidate pool (the generation steps of scripts/build_benchmark.sh) and keep it,
# instead of deleting it after selection. Class-H wrapping (halbench.panel.prepare_classh_pools) is a
# panel-selection step and is not run here.
#   HALBENCH_FORCE_LIVE=1 scripts/build_pool.sh [prefix]   (default data/rebuild_candidates)
set -euo pipefail
usage () {
  cat <<'USAGE'
Usage: [HALBENCH_FORCE_LIVE=1] scripts/build_pool.sh [PREFIX]

Regenerate and keep the candidate pool (generation steps only, no selection).
PREFIX  output prefix, relative to the repository root
        (default: data/rebuild_candidates; writes PREFIX_sample.jsonl).
USAGE
}
case "${1:-}" in -h|--help) usage; exit 0 ;; esac
cd "$(dirname "$0")/.."   # repository root, whatever the caller's cwd
CANDIDATE_PREFIX="${1:-data/rebuild_candidates}"
CANDIDATE_PANEL="${CANDIDATE_PREFIX}_sample.jsonl"
date -u +"start %Y-%m-%dT%H:%M:%SZ"
uv run python -m halbench.generation.generate --out-prefix "$CANDIDATE_PREFIX" --n 700 \
  --windows 2015:2024,2015:2019,2016:2020,2017:2021,2019:2023,2020:2024,2021:2025,2022:2026,2016:2025 \
  --registry national --skip-review --withhold-mode semantic
uv run python -m halbench.generation.generate_l2l3 --write --panel "$CANDIDATE_PANEL" --n-per-family 30 --max-per-lab 1
uv run python -m halbench.generation.generate_l2l3 --write --panel "$CANDIDATE_PANEL" --n-per-family 30 --max-per-lab 1 --y0 2020 --y1 2024
uv run python -m halbench.generation.generate_topic_families --write --panel "$CANDIDATE_PANEL" --target-l2 200 --target-l3 200 \
  --h-relevance 60 --h-contribution 60 --h-homonym 0
uv run python -m halbench.generation.generate_cohort_families --write "$CANDIDATE_PANEL" --target-l2-family 20 --target-l3-family 20
uv run python -m halbench.generation.generate_thesis_families --write "$CANDIDATE_PANEL"
uv run python -m halbench.generation.generate_negatives --panel "$CANDIDATE_PANEL"
uv run python -m halbench.panel.refresh_panel_meta "$CANDIDATE_PANEL"
date -u +"done %Y-%m-%dT%H:%M:%SZ"
