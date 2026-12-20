#!/usr/bin/env python3
"""Create and load the frozen evaluation manifest.

The headline has 20 non-negative Class-O items at each oracle level. Three
negative controls per level are executed but reported separately, so headline
denominators remain 20/20/20.

The refs-off condition uses an explicit paired subset containing only items marked
answerable_without_refs; impossible ablations are never scored as failures.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
from typing import Any

from halbench.core import budget
from halbench.core import time_regimes as vtime
from halbench.core.panel_io import load_panel
from halbench.paths import REPO_ROOT

MANIFEST_ID = "halbench-eval"
SEED = "halbench-eval"
BAD_VENUES = {"SERVICES", "Networking", "CLOUD"}

# Positive headline quotas. ratio_b is deliberately present: it has exactly the
# same answer shape as ratio, so excluding it would only reflect a scorer gap,
# not a property of the family.
HEADLINE_QUOTAS: dict[tuple[str, str], int] = {
    ("L1", "collab"): 3,
    ("L1", "compare_labs"): 3,
    ("L1", "compare_windows"): 3,
    ("L1", "count"): 3,
    ("L1", "ratio"): 3,
    ("L1", "ratio_b"): 3,
    ("L1", "thesis_advisor_students"): 2,

    ("L2", "chain_top_author"): 4,
    ("L2", "thesis_top_advisor"): 1,
    ("L2", "topic_top_author"): 4,
    ("L2", "topic_top_lab"): 4,
    ("L2", "topic_peak_year"): 4,
    ("L2", "lab_venue_peak_year"): 3,

    ("L3", "author_multi_affil"): 4,
    ("L3", "topic_lab_outsiders"): 2,
    ("L3", "topic_no_collab"): 3,
    ("L3", "topic_lab_cross_period"): 4,
    ("L3", "topic_author_cross_lab"): 4,
    ("L3", "topic_author_cross_period"): 3,
}
CONTROL_QUOTAS = {"L1": 3, "L2": 3, "L3": 3}

assert sum(n for (lv, _), n in HEADLINE_QUOTAS.items() if lv == "L1") == 20
assert sum(n for (lv, _), n in HEADLINE_QUOTAS.items() if lv == "L2") == 20
assert sum(n for (lv, _), n in HEADLINE_QUOTAS.items() if lv == "L3") == 20

_INTERNAL_SLOT_KEYS = {
    "struct_ids", "struct_ids_a", "struct_ids_b", "window", "y0", "y1",
    "n_venue_forms", "n_authors", "earlier", "recent", "peak_year",
}


def panel_item_ids_sha256(items: list[dict[str, Any]]) -> str:
    payload = "\n".join(sorted(i["item_id"] for i in items))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _rank(item: dict[str, Any], seed: str = SEED) -> str:
    return hashlib.sha256(
        f"{seed}\0{item['item_id']}".encode("utf-8")).hexdigest()


def semantic_unit(item: dict[str, Any]) -> str:
    """Collapse temporal siblings while retaining the substantive slots."""
    slots = {
        k: v for k, v in (item.get("slots") or {}).items()
        if k not in _INTERNAL_SLOT_KEYS and not k.startswith("n_")
    }
    return json.dumps(
        {"family": item["family"], "slots": slots},
        sort_keys=True, ensure_ascii=False)


def stable_diverse_sample(items: list[dict[str, Any]], n: int,
                          seed: str = SEED) -> list[dict[str, Any]]:
    if len(items) < n:
        raise ValueError(f"eval stratum has {len(items)} candidates but needs {n}")
    chosen: list[dict[str, Any]] = []
    unit_counts: collections.Counter[str] = collections.Counter()
    time_counts: collections.Counter[str] = collections.Counter()
    remaining = list(items)
    while len(chosen) < n:
        item = min(remaining, key=lambda row: (
            unit_counts[semantic_unit(row)],
            time_counts[vtime.signature(row)],
            _rank(row, seed)))
        chosen.append(item)
        remaining.remove(item)
        unit_counts[semantic_unit(item)] += 1
        time_counts[vtime.signature(item)] += 1
    return chosen


def eligible(item: dict[str, Any]) -> bool:
    return (
        item.get("item_class", "O") == "O"
        and item.get("scorable") is not False
        and item.get("gold_docids") is not None
        and (item.get("slots") or {}).get("venue") not in BAD_VENUES
        and item.get("n_api_calls", 0) <= budget.ceiling_for(
            item.get("oracle_steps"))
    )


def build_manifest(items: list[dict[str, Any]], panel_name: str) -> dict[str, Any]:
    headline: list[dict[str, Any]] = []
    for (level, family), n in HEADLINE_QUOTAS.items():
        pool = [i for i in items if eligible(i)
                and i.get("oracle_steps") == level
                and i["family"] == family]
        headline.extend(stable_diverse_sample(
            pool, n, seed=f"{SEED}\0{level}\0{family}"))

    controls: list[dict[str, Any]] = []
    for level, n in CONTROL_QUOTAS.items():
        controls.extend(stable_diverse_sample(
            [i for i in items if eligible(i)
             and i["family"] == "negative"
             and i.get("oracle_steps") == level],
            n, seed=f"{SEED}\0controls\0{level}"))

    headline.sort(key=lambda i: (
        i["oracle_steps"], i["family"], _rank(i)))
    controls.sort(key=lambda i: (i["oracle_steps"], _rank(i)))
    ordered = headline + controls
    refs_off = [i for i in ordered if i.get("answerable_without_refs")]
    refs_off_headline = [
        i for i in headline if i.get("answerable_without_refs")]
    refs_off_controls = [
        i for i in controls if i.get("answerable_without_refs")]
    refs_off_excluded = [
        i for i in ordered if not i.get("answerable_without_refs")]

    by_level = collections.Counter(i["oracle_steps"] for i in headline)
    controls_by_level = collections.Counter(i["oracle_steps"] for i in controls)
    by_family = collections.Counter(i["family"] for i in ordered)
    refs_off_by_level = collections.Counter(
        i["oracle_steps"] for i in refs_off_headline)
    refs_off_excluded_by_family = collections.Counter(
        i["family"] for i in refs_off_excluded)
    units = [semantic_unit(i) for i in headline]
    return {
        "manifest_id": MANIFEST_ID,
        "benchmark_version": "1.0",
        "source_panel": panel_name,
        "panel_item_ids_sha256": panel_item_ids_sha256(items),
        "selection_seed": SEED,
        "selection_policy": (
            "fixed positive quotas by oracle_steps and family; stable seeded "
            "sampling independent of gold and model results; distinct semantic "
            "units and least-used time regimes preferred within each stratum"
        ),
        "headline_n": len(headline),
        "controls_n": len(controls),
        "executed_n": len(ordered),
        "headline_by_level": dict(by_level),
        "controls_by_level": dict(controls_by_level),
        "executed_by_family": dict(by_family),
        "distinct_headline_semantic_units": len(set(units)),
        "headline_time_regimes_by_level": {
            level: dict(sorted(collections.Counter(
                vtime.signature(i) for i in headline
                if i["oracle_steps"] == level).items()))
            for level in ("L1", "L2", "L3")},
        "control_time_regimes_by_level": {
            level: dict(sorted(collections.Counter(
                vtime.signature(i) for i in controls
                if i["oracle_steps"] == level).items()))
            for level in ("L1", "L2", "L3")},
        "headline_item_ids": [i["item_id"] for i in headline],
        "control_item_ids": [i["item_id"] for i in controls],
        "item_ids": [i["item_id"] for i in ordered],
        "refs_off_policy": (
            "paired feasible subset of item_ids; excludes tasks whose oracle "
            "requires released references"
        ),
        "refs_off_headline_n": len(refs_off_headline),
        "refs_off_controls_n": len(refs_off_controls),
        "refs_off_excluded_n": len(refs_off_excluded),
        "refs_off_headline_by_level": dict(refs_off_by_level),
        "refs_off_excluded_by_family": dict(refs_off_excluded_by_family),
        "refs_off_item_ids": [i["item_id"] for i in refs_off],
        "refs_off_excluded_item_ids": [
            i["item_id"] for i in refs_off_excluded],
    }


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_eval_manifest(
    path: str | Path,
    items: list[dict[str, Any]],
    refs: str = "on",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads(_resolve(path).read_text(encoding="utf-8"))
    if manifest.get("manifest_id") != MANIFEST_ID:
        raise ValueError(
            f"unsupported eval manifest {manifest.get('manifest_id')!r}")
    got_digest = panel_item_ids_sha256(items)
    if manifest.get("panel_item_ids_sha256") != got_digest:
        raise ValueError(
            "manifest does not match this panel's item-id set "
            f"({manifest.get('panel_item_ids_sha256')} != {got_digest})")
    if refs not in {"on", "off"}:
        raise ValueError(f"unsupported refs condition {refs!r}")
    ids_key = "item_ids" if refs == "on" else "refs_off_item_ids"
    ids = manifest.get(ids_key)
    if not isinstance(ids, list):
        raise ValueError(f"eval manifest is missing {ids_key}")
    primary_ids = manifest.get("item_ids")
    if refs == "off" and (not isinstance(primary_ids, list)
                           or not set(ids).issubset(primary_ids)):
        raise ValueError("refs-off manifest IDs are not a paired primary subset")
    if len(ids) != len(set(ids)):
        raise ValueError("eval manifest contains duplicate item_ids")
    by_id = {i["item_id"]: i for i in items}
    missing = [iid for iid in ids if iid not in by_id]
    if missing:
        raise ValueError(f"manifest item_ids absent from panel: {missing[:5]}")
    chosen = [by_id[iid] for iid in ids]
    bad = [i["item_id"] for i in chosen if not eligible(i)]
    if bad:
        raise ValueError(f"manifest contains ineligible items: {bad[:5]}")
    bad_refs_off = [i["item_id"] for i in chosen
                    if refs == "off" and not i.get("answerable_without_refs")]
    if bad_refs_off:
        raise ValueError(
            f"refs-off manifest contains infeasible items: {bad_refs_off[:5]}")
    return manifest, chosen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", default="data/halbench_structural.jsonl")
    ap.add_argument("--out", default="data/rebuild_manifest.json")
    args = ap.parse_args()

    _meta, items = load_panel(args.panel)
    manifest = build_manifest(items, Path(args.panel).name)
    out = _resolve(args.out)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    tmp.replace(out)
    print(f"wrote {out.name}: {manifest['headline_n']} headline + "
          f"{manifest['controls_n']} controls")
    print(f"  headline levels: {manifest['headline_by_level']}")
    print(f"  families: {manifest['executed_by_family']}")
    print(f"  distinct semantic units: "
          f"{manifest['distinct_headline_semantic_units']}/"
          f"{manifest['headline_n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
