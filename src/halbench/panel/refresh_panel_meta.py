#!/usr/bin/env python3
"""Recompute a panel's `_meta` over ALL items, after the appender scripts have run.

The base generator (`generate.py`) writes a correct `_meta`, but it only sees the
base families. The appenders (`generate_topic_families.py`, `generate_thesis_families.py`)
add ~235 items and refresh only a couple of `_meta` fields, so a layered panel ends
up with `n_items`, `by_family`, `by_difficulty`, `by_condition`,
`answerable_without_refs` and `structid_leak_check` describing only the base build.
This makes `_meta` consistent again in one pass, and -- importantly -- **re-runs the
structId-leak HARD GATE over the whole panel**, since `generate.py` runs it only
on the base items and the appended families never pass through it.

Also stamps `oracle_rederivation_date`: the gold in a forced-live build was
re-derived today, not at the base build's `generated_utc`.

    uv run python -m halbench.panel.refresh_panel_meta data/rebuild_candidates_sample.jsonl
Exit 2 if any withheld-ids question leaks a registry structId (write is refused).
"""
from __future__ import annotations

import collections
import json
import os
import sys
from datetime import datetime, timezone

from halbench.core import oracle_steps
from halbench.core.panel_io import load_panel
from halbench.generation import generate as g
from halbench.paths import REPO_ROOT


def main(path: str) -> int:
    p = REPO_ROOT / path
    meta, items = load_panel(p)

    scorable = [i for i in items if i.get("scorable") is not False]
    pending = [i for i in items if i.get("scorable") is False]

    # --- full-panel structId leak gate (generate.py only gates the base build) --
    policy = meta.get("venue_policy", "provisional")
    registry = (meta.get("registry") or {}).get("requested", "auto")
    _c, _v, structs, _r = g.load_refs(policy, registry)
    leaks = g.assert_no_structid_leak(items, structs["labs"])
    if leaks:
        print(f"REFUSING TO REFRESH: {len(leaks)} withheld-ids question(s) leak a "
              f"registry structId:")
        for lk in leaks[:20]:
            print(f"  {lk['item_id']} [{lk['field']}] -> {lk['struct_ids_found']}")
        return 2
    meta["structid_leak_check"] = {
        "checked_items": sum(1 for i in items
                             if not i.get("struct_ids_disclosed")),
        "leaks": 0,
        "what": ("no registry structId_i appears as a standalone number in any "
                 "withheld-ids question, EN or FR")}

    # --- descriptive counts, recomputed over the WHOLE panel ------------------
    meta["n_items"] = len(items)
    meta["by_family"] = dict(collections.Counter(i["family"] for i in items))
    meta["by_class"] = {"O": len(scorable), "H": len(pending)}
    meta["by_difficulty"] = dict(collections.Counter(
        i.get("difficulty") for i in items))
    meta["by_condition"] = {
        "ids_given": sum(1 for i in items if i.get("struct_ids_disclosed")),
        "ids_withheld": sum(1 for i in items if not i.get("struct_ids_disclosed"))}
    # oracle_steps histogram over SCORABLE items only -- an unlabelled Class-H
    # item is not a level the eval can draw from.
    meta["oracle_steps"] = oracle_steps.histogram(scorable)["counts"]
    n_off = sum(1 for i in items if not i.get("answerable_without_refs"))
    meta["answerable_without_refs"] = {"answerable": len(items) - n_off,
                                       "infeasible": n_off}
    meta["class_h_pending"] = len(pending)
    meta["class_h_families"] = dict(collections.Counter(
        i["family"] for i in pending))

    # --- provenance -----------------------------------------------------------
    now = datetime.now(timezone.utc).isoformat()
    forced_live = os.environ.get("HALBENCH_FORCE_LIVE") == "1"
    # A metadata refresh does not itself touch HAL. Overwriting this field on a
    # cache-only selection would falsely date old gold as fresh, so only a
    # forced-live build earns a new oracle date.
    if forced_live:
        meta["oracle_rederivation_date"] = now
    meta["meta_refreshed_utc"] = now
    meta["forced_live_build"] = forced_live
    meta["release_ready"] = forced_live

    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        for i in items:
            fh.write(json.dumps(i, ensure_ascii=False) + "\n")
    os.replace(tmp, p)

    print(f"refreshed _meta on {path}: {len(items)} items "
          f"({len(scorable)} O + {len(pending)} H)")
    print(f"  by_family     : {meta['by_family']}")
    print(f"  oracle_steps  : {meta['oracle_steps']}")
    print(f"  answerable    : {meta['answerable_without_refs']}")
    print(f"  leak gate     : PASS (checked {meta['structid_leak_check']['checked_items']})")
    print(f"  oracle date   : {meta.get('oracle_rederivation_date')}  "
          f"forced_live={meta['forced_live_build']}")
    return 0


def cli() -> int:
    """Command-line entry point: `python -m halbench.panel.refresh_panel_meta [PATH]`."""
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", default="data/rebuild_candidates_sample.jsonl",
                    help="panel whose _meta is recomputed in place, relative to the repository root (default: %(default)s)")
    a = ap.parse_args()
    return main(a.path)


if __name__ == "__main__":
    sys.exit(cli())
