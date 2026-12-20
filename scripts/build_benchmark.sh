#!/usr/bin/env bash
# Reproducible build: overgenerate under the quality guards, construct
# frozen Class-H candidate pools, then apply preregistered taxonomy/diversity
# constraints.
#
# Development build (cache replay allowed; marked release_ready=false):
#   scripts/build_benchmark.sh
#
# Release build (all oracle queries hit live HAL; slow):
#   HALBENCH_FORCE_LIVE=1 scripts/build_benchmark.sh
#
# $1 is the output prefix (default: data/rebuild, so the released data/halbench_* files are never overwritten).
set -euo pipefail
usage () {
  cat <<'USAGE'
Usage: [HALBENCH_FORCE_LIVE=1] scripts/build_benchmark.sh [PREFIX]

Full HALBench build: Class-O overgeneration, Class-H pools, taxonomy
selection, validation, natural-French rewriting, Class-H export, the
balanced manifest and descriptive statistics (14 steps).

PREFIX  output prefix, relative to the repository root (default: data/rebuild).
        Writes PREFIX_{structural,panel}.jsonl, PREFIX_manifest.json,
        PREFIX_classh_pools.json and PREFIX_classh_annotation_template.csv.
        The released data/halbench_* files are never overwritten by default.

HALBENCH_FORCE_LIVE=1 sends every oracle query to live HAL (release build);
without it, cached responses in data/cache/ may be replayed and the panel is
marked release_ready=false.
USAGE
}
case "${1:-}" in -h|--help) usage; exit 0 ;; esac
cd "$(dirname "$0")/.."   # repository root, whatever the caller's cwd

PREFIX="${1:-data/rebuild}"
PANEL="${PREFIX}_structural.jsonl"
NATURAL="${PREFIX}_panel.jsonl"
MANIFEST="${PREFIX}_manifest.json"
H_POOLS="${PREFIX}_classh_pools.json"
H_TEMPLATE="${PREFIX}_classh_annotation_template.csv"
TASK_TMP_DIR="$(mktemp -d /tmp/halbench-build.XXXXXX)"
CANDIDATE_PREFIX="$TASK_TMP_DIR/candidates"
CANDIDATE_PANEL="${CANDIDATE_PREFIX}_sample.jsonl"

cleanup_build () {
  rm -rf -- "$TASK_TMP_DIR"
}
trap cleanup_build EXIT

echo "=== build $PANEL (HALBENCH_FORCE_LIVE=${HALBENCH_FORCE_LIVE:-0}) ==="
date -u +"start %Y-%m-%dT%H:%M:%SZ"

echo "--- [1/14] base Class-O overgeneration ---"
uv run python -m halbench.generation.generate --out-prefix "$CANDIDATE_PREFIX" --n 700 \
  --windows 2015:2024,2015:2019,2016:2020,2017:2021,2019:2023,2020:2024,2021:2025,2022:2026,2016:2025 \
  --registry national --skip-review \
  --withhold-mode semantic

echo "--- [2/14] lab/venue L2-L3 reserve pool ---"
uv run python -m halbench.generation.generate_l2l3 --write --panel "$CANDIDATE_PANEL" \
  --n-per-family 30 --max-per-lab 1
uv run python -m halbench.generation.generate_l2l3 --write --panel "$CANDIDATE_PANEL" \
  --n-per-family 30 --max-per-lab 1 --y0 2020 --y1 2024

echo "--- [3/14] topic L2-L3 and direct Class-H pools ---"
uv run python -m halbench.generation.generate_topic_families --write --panel "$CANDIDATE_PANEL" \
  --target-l2 200 --target-l3 200 \
  --h-relevance 60 --h-contribution 60 --h-homonym 0

echo "--- [4/14] winner and cross-cohort Class-O families ---"
uv run python -m halbench.generation.generate_cohort_families --write "$CANDIDATE_PANEL" \
  --target-l2-family 20 --target-l3-family 20

echo "--- [5/14] thesis families ---"
uv run python -m halbench.generation.generate_thesis_families --write "$CANDIDATE_PANEL"

echo "--- [6/14] genuine L2/L3 negative controls ---"
uv run python -m halbench.generation.generate_negatives --panel "$CANDIDATE_PANEL"

echo "--- [7/14] freeze 60/60/60 Class-H core plus 4 H-L1 gender pools ---"
uv run python -m halbench.panel.prepare_classh_pools --panel "$CANDIDATE_PANEL"

echo "--- [8/14] candidate metadata and leak gate ---"
uv run python -m halbench.panel.refresh_panel_meta "$CANDIDATE_PANEL"

echo "--- [9/14] fixed 463-item taxonomy selection ---"
uv run python -m halbench.panel.taxonomy --input "$CANDIDATE_PANEL" --output "$PANEL"
uv run python -m halbench.panel.refresh_panel_meta "$PANEL"

echo "--- [10/14] structural-panel acceptance checks ---"
uv run python -m halbench.panel.validate_panel "$PANEL"

echo "--- [11/14] natural-register sibling and acceptance checks ---"
uv run python -m halbench.panel.make_natural --panel "$PANEL" --out "$NATURAL"
uv run python -m halbench.panel.refresh_panel_meta "$NATURAL"
uv run python -m halbench.panel.validate_panel "$NATURAL"

echo "--- [12/14] frozen Class-H pools and blank annotation sheet ---"
uv run python -m halbench.panel.export_classh_pools --panel "$PANEL" --out "$H_POOLS" \
  --annotations-out "$H_TEMPLATE"

echo "--- [13/14] frozen balanced Class-O evaluation manifest ---"
uv run python -m halbench.panel.make_eval_manifest --panel "$PANEL" --out "$MANIFEST"

echo "--- [14/14] descriptive statistics ---"
uv run python -m halbench.panel.panel_stats "$PANEL"

date -u +"done %Y-%m-%dT%H:%M:%SZ"
echo "=== built $PANEL, $NATURAL, $MANIFEST, $H_POOLS and $H_TEMPLATE ==="
