"""Reading an item panel off disk.

This exists for ONE reason, and it is not tidiness.

Some items (e.g. count-labri-concur-2015_2024) carry a raw U+2028 LINE
SEPARATOR inside an oracle.venue_forms entry:

    'CONCUR 2022 - 33rd International Conference  on Concurrency Theory'

That is a real HAL conferenceTitle_s value, not corruption -- somebody pasted a
conference name out of a PDF into the deposit form. generate.py writes the panel
with json.dumps(ensure_ascii=False), which does not escape U+2028, and Python's
str.splitlines() DOES split on it. So:

    open(path).read().splitlines()   -> extra physical lines, some unparseable
    for line in open(path)           -> one record per line, correct

The second form is right because text-mode file iteration splits on \\n (and, with
universal newlines, \\r) but never on U+2028. Passing newline="\\n" pins that
down explicitly rather than relying on the universal-newline default.

Any code that reads a panel should use load_panel() rather than a hand-rolled
reader built on splitlines(), which raises JSONDecodeError on such items.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from halbench.paths import REPO_ROOT


def load_panel(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read a panel file. Returns (_meta, items).

    The panel's first record is a single-key {"_meta": {...}} envelope; every
    later record is an item. Raises if the first record is not that envelope,
    because a panel whose _meta is missing has no system prompt, no anchor and no
    ref_versions, and an eval run without those is unreportable.
    """
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p

    records: list[dict[str, Any]] = []
    with p.open(encoding="utf-8", newline="\n") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{p.name}:{lineno} is not valid JSON ({exc}). If the line "
                    f"count looks inflated, the reader split on U+2028 -- see "
                    f"this module's docstring."
                ) from exc

    if not records or "_meta" not in records[0]:
        raise ValueError(f"{p.name} has no _meta record on its first line")

    return records[0]["_meta"], records[1:]


def system_prompt(meta: dict[str, Any], prompt_id: str, lang: str = "fr") -> str:
    """The agent-facing system prompt, taken from the panel.

    Never hand-write this. The prompt states the anchor instant, the docType_s
    convention, the archival-track policy, the container-exclusion rule and the
    required answer format; an eval run against a re-typed prompt is measuring a
    different benchmark.
    """
    prompts = meta.get("system_prompts") or {}
    if prompt_id not in prompts:
        raise KeyError(
            f"panel _meta has no system prompt {prompt_id!r} "
            f"(has: {sorted(prompts)})"
        )
    if lang not in prompts[prompt_id]:
        raise KeyError(
            f"system prompt {prompt_id!r} has no {lang!r} variant "
            f"(has: {sorted(prompts[prompt_id])})"
        )
    return prompts[prompt_id][lang]
