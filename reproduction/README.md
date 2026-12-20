# `reproduction/` — Prompts and Tool Schemas

Exact evaluation inputs used in the reported runs (`--refs on`, French primary setting).

## Files

| File | Description |
| --- | --- |
| `evaluation_prompt_fr.txt` | Exact UTF-8 French system prompt given to every agent. Identical to `_meta.system_prompts.halbench.fr` in `data/halbench_panel.jsonl`. |
| `evaluation_prompt_en.txt` | English reading translation of the French prompt (for readers; not sent to agents). Running `--lang en` uses `_meta.system_prompts.halbench.en` from the panel instead. |
| `tool_schemas.json` | JSON definitions of the 8 tools (`3` HAL API tools, `4` reference lookup tools, `submit_answer`) exposed in the reported runs. |

## Notes

- Each episode receives the system prompt and the item's `question_fr` only — never `oracle`, `gold_docids`, or `gold_derived`.
- `src/halbench/agent/agent_tools.py` differs from `tool_schemas.json` in one minor wording clarification: `submit_answer`'s `n_a` and `n_b` descriptions now specify "the first (second) period or laboratory named in the question" rather than "the first (second) side". Scoring behavior is unchanged.
