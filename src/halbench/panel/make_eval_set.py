"""Write the 263-question evaluation set from the full panel.

The evaluation set is every automatically scored (Class O) question of the
panel, except the two ranking families (`topk_labs`, `topk_authors`): their
answer is an ordered list, which the scorer does not support.

    uv run python -m halbench.panel.make_eval_set                      # data/halbench_263.jsonl
    uv run python -m halbench.panel.make_eval_set --panel data/rebuild_panel.jsonl --out data/rebuild_263.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from halbench.core.panel_io import load_panel
from halbench.paths import REPO_ROOT

RANKING_FAMILIES = ("topk_labs", "topk_authors")

# Panel-level metadata that still holds for the subset (prompt, anchor, reference
# tables, generation provenance). Counts and Class-H fields describe the full
# panel and are replaced below.
KEEP = ("system_prompts", "anchor", "anchor_fq", "registry", "venue_policy",
        "ref_versions", "struct_ids_disclosed", "semantic_withhold",
        "negative_control_ids", "generated_utc", "oracle_rederivation_date",
        "forced_live_build", "release_ready", "benchmark_version",
        "taxonomy_definition", "paraphrase", "paraphrase_note")


def in_eval_set(item: dict) -> bool:
    return (item["item_class"] == "O" and bool(item.get("scorable"))
            and item["family"] not in RANKING_FAMILIES)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", default="data/halbench_panel.jsonl")
    ap.add_argument("--out", default="data/halbench_263.jsonl")
    a = ap.parse_args()

    panel_path = Path(a.panel) if Path(a.panel).is_absolute() else REPO_ROOT / a.panel
    meta, items = load_panel(panel_path)
    chosen = [i for i in items if in_eval_set(i)]
    excluded = sorted(i["item_id"] for i in items
                      if i["item_class"] == "O" and i["family"] in RANKING_FAMILIES)

    out_meta = {k: meta[k] for k in KEEP if k in meta}
    out_meta.update({
        "eval_set": "every scored Class-O question of the source panel, ranking families excluded",
        "source_panel": panel_path.name,
        "source_panel_sha256": hashlib.sha256(panel_path.read_bytes()).hexdigest(),
        "n_items": len(chosen),
        "by_level": dict(sorted(Counter(i["oracle_steps"] for i in chosen).items())),
        "n_no_match_controls": sum(i["family"] == "negative" for i in chosen),
        "by_family": dict(sorted(Counter(i["family"] for i in chosen).items())),
        "excluded_ranking_items": excluded,
        "excluded_reason": "ordered-ranking answers; the scorer has no rule for them",
    })

    out = Path(a.out) if Path(a.out).is_absolute() else REPO_ROOT / a.out
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"_meta": out_meta}, ensure_ascii=False) + "\n")
        for item in chosen:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"wrote {out.name}: {len(chosen)} questions {out_meta['by_level']}, "
          f"{len(excluded)} ranking questions excluded")


if __name__ == "__main__":
    main()
