# `data/` — Released Benchmark Files

All files in this directory are licensed under [CC BY 4.0](../LICENSE-DATA).

## Files

| File | Items | Snapshot date | Description |
| --- | ---: | --- | --- |
| `halbench_263.jsonl` | 263 | 2026-09-12 (reviewed 2026-10-11) | **Evaluation set:** 254 positive questions (210 lists, 24 comparisons, 20 ratios; 77 L1, 93 L2, 93 L3) + 9 no-match controls (3 per level). |
| `halbench_panel.jsonl` | 463 | 2026-09-12 (reviewed 2026-10-11) | **Full panel:** 279 Class O (93 per level) + 184 Class H. Used as input by the agent runners. Excludes 16 unsupported ranking items (`topk_labs`, `topk_authors`) when deriving `halbench_263.jsonl`. |
| `halbench_structural.jsonl` | 463 | 2026-09-12 (reviewed 2026-10-11) | Same 463 questions in template wording, before natural-language rewriting (`halbench.panel.make_natural`). |
| `halbench_manifest.json` | 69 | 2026-09-12 | Fixed balanced subset (60 positive + 9 no-match controls) for cheaper comparisons. |
| `halbench_candidates_sample.jsonl` | 1,238 | 2026-10-11 | Live regenerated candidate pool (`HALBENCH_FORCE_LIVE=1`): 1,044 Class O (642 L1, 251 L2, 151 L3) + 194 Class H. |

`data/cache/` (created at runtime and gitignored) stores cached HAL API responses when `HALBENCH_FORCE_LIVE` is not set. Local rebuilds write to `data/rebuild*` (also gitignored) and do not overwrite `data/halbench_*`.

## Provenance Dates

- **Deposit-date cutoff (`anchor`):** `2026-08-01T00:00:00Z` on every question.
- **Reference computation (`oracle_rederivation_date`):** `2026-09-12T01:19:10Z`–`01:19:12Z` (live build started `2026-09-11T21:44:45Z`).
- **2026-10-11 review:** One explicitly titled extended abstract was removed from the two IJCAI period-comparison questions (LIP6 and LAMSADE) to match the evaluation prompt.

## JSONL Format

Line 1 of every `.jsonl` file is a `{"_meta": {...}}` header containing system prompts, cutoff date, reference-table versions, and counts. Remaining lines are one JSON object per question:

| Field | Content |
| --- | --- |
| `item_id`, `family`, `oracle_steps` | Unique id, question family, level (`L1`, `L2`, `L3`) |
| `item_class`, `scorable` | `O` (automatic reference) or `H` (candidate pool requiring human labels; not scored) |
| `question_fr`, `question_en` | French evaluation question and English translation |
| `gold_docids` | Expected HAL document id set (`[]` for no-match controls, `null` for Class H) |
| `gold_derived` | Derived values (`count`; `n_a`, `n_b`, `winner`; `numerator`, `denominator`, `ratio`; intermediate leader/year) |
| `oracle`, `n_api_calls` | Executable reference program and its HAL request count |
| `anchor` | Deposit-date cutoff (`2026-08-01T00:00:00Z`) |

Always load JSONL files with `halbench.core.panel_io.load_panel` (or split on `\n` explicitly) rather than `str.splitlines()`, because some HAL titles contain raw `U+2028` line separators.
