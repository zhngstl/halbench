"""Score a file of answers against the 263-question HALBench evaluation set.

Answers are JSON Lines, one object per question:

    {"item_id": "...", "docids": ["1234567", ...], "count": 12}

Comparison questions also give "n_a", "n_b" and "winner"; ratio questions give
"numerator" and "denominator" (or "ratio"). These are the fields of the
`submit_answer` tool in `agent_tools.py`. A question without an answer line
counts as unanswered.

    uv run python -m halbench.scoring.score_answers answers.jsonl
    uv run python -m halbench.scoring.score_answers --gold-self-check     # scorer sanity check
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from halbench.core.panel_io import load_panel
from halbench.paths import DATA_DIR
from halbench.runners.run_eval import score_item


def gold_answer(item: dict) -> dict:
    gd = item.get("gold_derived") or {}
    ans = {"docids": list(item["gold_docids"]), "count": gd.get("count", len(item["gold_docids"]))}
    for k in ("n_a", "n_b", "winner", "numerator", "denominator", "ratio"):
        if k in gd:
            ans[k] = gd[k]
    return ans


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("answers", nargs="?", type=Path)
    ap.add_argument("--panel", default=str(DATA_DIR / "halbench_263.jsonl"))
    ap.add_argument("--gold-self-check", action="store_true",
                    help="score the stored reference answers; every question should be solved")
    ap.add_argument("--out", type=Path, help="write per-question scores as JSON Lines")
    a = ap.parse_args()
    if not a.answers and not a.gold_self_check:
        ap.error("give an answers file or --gold-self-check")

    _, items = load_panel(a.panel)
    if a.gold_self_check:
        answers = {i["item_id"]: gold_answer(i) for i in items}
    else:
        answers = {}
        for line in a.answers.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                answers[row["item_id"]] = row
        unknown = set(answers) - {i["item_id"] for i in items}
        if unknown:
            raise SystemExit(f"{len(unknown)} answers do not match a question id, e.g. {sorted(unknown)[:3]}")

    by_level: dict[str, list[bool]] = defaultdict(list)
    rows = []
    for item in items:
        s = score_item(item, answers.get(item["item_id"]))
        solved = bool(s.get("solved"))
        by_level[item["oracle_steps"]].append(solved)
        rows.append({"item_id": item["item_id"], "level": item["oracle_steps"],
                     "family": item["family"], "answered": item["item_id"] in answers,
                     "solved": solved, "f1": s["set"].get("f1")})

    allv = [r["solved"] for r in rows]
    print(f"questions {len(allv)}  answered {sum(r['answered'] for r in rows)}  "
          f"solved {sum(allv)}  accuracy {100 * sum(allv) / len(allv):.1f}%")
    for lv in sorted(by_level):
        v = by_level[lv]
        print(f"  {lv}: {sum(v)}/{len(v)}  {100 * sum(v) / len(v):.1f}%")
    if a.out:
        a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
