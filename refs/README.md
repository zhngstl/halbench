# `refs/` — Reference Tables

Curated laboratory, ranking, and conference-title mappings shared between question generation and the agent reference tools (`--refs on`).

## Files

| File | Content | Exposed to agents |
| --- | --- | --- |
| `structures_national_v1.json` | 48 French computer science laboratories across 12 regions (HAL `structId_i`, city, region, predecessor candidates) | `refs_structure_lookup` |
| `core_rank_v1.json` | CORE2023 conference ranks (A\*, A, B, C) and acronyms | `refs_core_rank`, `refs_list_venues` |
| `venue_candidates_national_v1.json` | Harvested HAL `conferenceTitle_s` strings for CORE A\*/A/B venues with acceptance decisions | `refs_venue_forms` |
| `venue_overrides_v1.json` | Manual exclusions and canonical name overrides for ambiguous conference titles | `refs_venue_forms` (merged) |
| `french_venues_v1.json` | French-language conference titles | No (generator input only) |
| `core2023_raw.csv` | Raw CORE2023 export | No (input to `build_refs`) |

Reference tools return metadata only — never document id sets or answers. Agents still construct HAL queries and pay request budget.

## Rebuilding Reference Tables

```bash
uv run python -m halbench.generation.build_refs structs-national
uv run python -m halbench.generation.build_refs core
uv run python -m halbench.generation.build_refs national
uv run python -m halbench.generation.build_refs french
```

## Licensing

Files in `refs/` are released under [CC BY 4.0](../LICENSE-DATA). HAL structure and conference metadata originates from [HAL](https://hal.science) (CC0 1.0); CORE2023 rankings remain subject to [CORE's terms](https://portal.core.edu.au/conf-ranks/).
