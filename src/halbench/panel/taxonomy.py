#!/usr/bin/env python3
"""Select the fixed 463-item release from an overgenerated panel.

The panel is balanced independently within each answer class: Class O contains
90 positive items plus 3 diagnostic negative controls at each level. Class H
contains a balanced 60-item core per level plus four additional H-L1 gender
items. Family quotas and diversity caps are benchmark-definition constants,
never adjusted after observing model scores or human labels.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from halbench.core import budget, oracle_steps
from halbench.core import time_regimes as vtime
from halbench.core.panel_io import load_panel
from halbench.generation.question_policy import review_structural_en, review_structural_fr
from halbench.paths import REPO_ROOT

VERSION = "1.0"
SELECTION_SEED = "halbench-panel"

FAMILY_QUOTAS: dict[tuple[str, str, str], int] = {
    # Class O, L1: direct retrieval, comparison, proportion, ranking, thesis,
    # and diagnostic-control archetypes. No single family exceeds 13.3%.
    ("O", "L1", "count"): 12,
    ("O", "L1", "collab"): 12,
    ("O", "L1", "compare_labs"): 12,
    ("O", "L1", "compare_windows"): 12,
    ("O", "L1", "ratio"): 10,
    ("O", "L1", "ratio_b"): 10,
    ("O", "L1", "topk_authors"): 8,
    ("O", "L1", "topk_labs"): 8,
    ("O", "L1", "thesis_advisor_students"): 6,
    ("O", "L1", "negative"): 3,

    # Class O, L2: discover one result, then use it in a later query.
    ("O", "L2", "chain_top_author"): 18,
    ("O", "L2", "topic_top_author"): 18,
    ("O", "L2", "topic_top_lab"): 18,
    ("O", "L2", "topic_peak_year"): 16,
    ("O", "L2", "lab_venue_peak_year"): 17,
    ("O", "L2", "thesis_top_advisor"): 3,
    ("O", "L2", "negative"): 3,

    # Class O, L3: a data-dependent cohort determines the number of later
    # queries. The cross-* families were added to avoid making L3
    # synonymous with one no-collaboration template.
    ("O", "L3", "author_multi_affil"): 18,
    ("O", "L3", "topic_no_collab"): 23,
    ("O", "L3", "topic_lab_outsiders"): 5,
    ("O", "L3", "topic_lab_cross_period"): 14,
    ("O", "L3", "topic_author_cross_lab"): 20,
    ("O", "L3", "topic_author_cross_period"): 10,
    ("O", "L3", "negative"): 3,

    # Class H, L1: direct HAL pool followed by candidate-level human labels.
    ("H", "L1", "class_h_relevance"): 12,
    ("H", "L1", "class_h_contribution"): 12,
    ("H", "L1", "class_h_application"): 12,
    ("H", "L1", "class_h_language"): 8,
    ("H", "L1", "class_h_venue_identity"): 8,
    ("H", "L1", "class_h_seniority"): 8,
    ("H", "L1", "class_h_gender"): 4,

    # Class H, L2/L3: the same judgment mix is crossed with candidate-pool
    # retrieval depth, 12 items per family in each level.
    **{("H", level, family): 12
       for level in ("L2", "L3")
       for family in ("class_h_relevance", "class_h_contribution",
                      "class_h_application", "class_h_language",
                      "class_h_artifact")},
}

EXPECTED_TOTAL = 463
EXPECTED_BY_CLASS = {"O": 279, "H": 184}
EXPECTED_LEVELS = {
    "O": {"L1": 93, "L2": 93, "L3": 93},
    "H": {"L1": 64, "L2": 60, "L3": 60},
}

# Per (class, level, family) stratum. These prevent a nominally balanced table
# from still being a table of repeated years for one entity. A semantic unit
# may occur twice (e.g. two time windows); topics may occur at most three times;
# laboratory/person/venue caps are stricter where supply permits.
DIVERSITY_CAPS = {
    "semantic_unit": 2,
    "topic": 3,
    "lab": 2,
    "venue": 3,
    "person": 1,
}
TEMPORAL_MIN_REGIMES_PER_O_LEVEL = 6
TEMPORAL_MIN_CUTOFF_ITEMS_PER_O_LEVEL = 3
TEMPORAL_MAX_WIDE_ITEMS_PER_O_LEVEL = 30

assert sum(FAMILY_QUOTAS.values()) == EXPECTED_TOTAL
assert {c: sum(n for (klass, _lv, _f), n in FAMILY_QUOTAS.items()
               if klass == c) for c in ("O", "H")} == EXPECTED_BY_CLASS
for klass, levels in EXPECTED_LEVELS.items():
    assert {lv: sum(n for (c, level, _f), n in FAMILY_QUOTAS.items()
                   if c == klass and level == lv)
            for lv in oracle_steps.LEVELS} == levels

_INTERNAL_SLOTS = {
    "struct_ids", "struct_ids_a", "struct_ids_b", "window", "y0", "y1",
    "earlier", "recent", "peak_year", "n_venue_forms", "n_authors",
    "n_cohort", "source_item_id", "annotation_family",
}


def item_class(item: dict[str, Any]) -> str:
    declared = item.get("item_class")
    if declared in {"O", "H"}:
        return declared
    return "H" if item.get("scorable") is False else "O"


def stable_rank(item_id: str, seed: str = SELECTION_SEED) -> str:
    return hashlib.sha256(f"{seed}\0{item_id}".encode("utf-8")).hexdigest()


def semantic_unit(item: dict[str, Any]) -> str:
    slots = {k: v for k, v in (item.get("slots") or {}).items()
             if k not in _INTERNAL_SLOTS and not k.startswith("n_")}
    return json.dumps({"family": item["family"], "slots": slots},
                      sort_keys=True, ensure_ascii=False)


def entity_values(item: dict[str, Any]) -> dict[str, set[str]]:
    slots = item.get("slots") or {}
    labs = {str(slots[k]) for k in ("lab", "lab_a", "lab_b")
            if slots.get(k)}
    people = {str(slots[k]) for k in ("advisor", "director", "author_name")
              if slots.get(k)}
    return {
        "semantic_unit": {semantic_unit(item)},
        "topic": {str(slots["topic"])} if slots.get("topic") else set(),
        "lab": labs,
        "venue": {str(slots["venue"])} if slots.get("venue") else set(),
        "person": people,
    }


def sample_stratum(items: list[dict[str, Any]], n: int,
                    seed: str = SELECTION_SEED) -> list[dict[str, Any]]:
    """Stable score-independent sampling under entity and time balance."""
    if len(items) < n:
        raise ValueError(f"stratum has {len(items)} candidates but needs {n}")
    counts: collections.Counter[tuple[str, str]] = collections.Counter()
    time_counts: collections.Counter[str] = collections.Counter()
    chosen: list[dict[str, Any]] = []
    remaining = list(items)
    while len(chosen) < n:
        eligible = []
        for item in remaining:
            values = entity_values(item)
            if any(counts[(kind, value)] >= DIVERSITY_CAPS[kind]
                   for kind, members in values.items() for value in members):
                continue
            eligible.append(item)
        if not eligible:
            break
        def key(item: dict[str, Any]):
            unit = semantic_unit(item)
            time_load = (time_counts[vtime.signature(item)]
                         if item_class(item) == "O" else 0)
            return (counts[("semantic_unit", unit)], time_load,
                    stable_rank(item["item_id"], seed))
        item = min(eligible, key=key)
        values = entity_values(item)
        chosen.append(item)
        remaining.remove(item)
        for kind, members in values.items():
            for value in members:
                counts[(kind, value)] += 1
        if item_class(item) == "O":
            time_counts[vtime.signature(item)] += 1
    if len(chosen) == n:
        return chosen
    maxima = {kind: max((count for (k, _), count in counts.items() if k == kind),
                        default=0)
              for kind in DIVERSITY_CAPS}
    raise ValueError(
        f"stratum has {len(items)} candidates but only {len(chosen)} fit "
        f"diversity caps for quota {n}; observed maxima {maxima}")


def temporal_report(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Distribution of user-visible time regimes for scorable Class O."""
    out: dict[str, Any] = {}
    for level in oracle_steps.LEVELS:
        rows = [item for item in items
                if item_class(item) == "O"
                and oracle_steps.classify(item) == level]
        counts = collections.Counter(vtime.signature(item) for item in rows)
        out[level] = {
            "n": len(rows),
            "n_time_regimes": len(counts),
            "by_time_regime": dict(sorted(counts.items())),
            "includes_cutoff_year_2026": sum(
                vtime.includes_year(item, vtime.CUTOFF_YEAR) for item in rows),
            "wide_2015_2024": counts["window:2015-2024"],
        }
    return out


def require_temporal_balance(items: list[dict[str, Any]]) -> None:
    report = temporal_report(items)
    failures = []
    for level, row in report.items():
        if row["n_time_regimes"] < TEMPORAL_MIN_REGIMES_PER_O_LEVEL:
            failures.append(
                f"{level}: {row['n_time_regimes']} time regimes < "
                f"{TEMPORAL_MIN_REGIMES_PER_O_LEVEL}")
        if (row["includes_cutoff_year_2026"]
                < TEMPORAL_MIN_CUTOFF_ITEMS_PER_O_LEVEL):
            failures.append(
                f"{level}: {row['includes_cutoff_year_2026']} cutoff-year "
                f"items < {TEMPORAL_MIN_CUTOFF_ITEMS_PER_O_LEVEL}")
        if row["wide_2015_2024"] > TEMPORAL_MAX_WIDE_ITEMS_PER_O_LEVEL:
            failures.append(
                f"{level}: {row['wide_2015_2024']} wide-window items > "
                f"{TEMPORAL_MAX_WIDE_ITEMS_PER_O_LEVEL}")
    if failures:
        raise ValueError("Class-O temporal balance failed:\n  " +
                         "\n  ".join(failures))


def fits_oracle_budget(item: dict[str, Any], level: str) -> bool:
    return item.get("n_api_calls", 0) <= budget.ceiling_for(level)


def select(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ids = [i["item_id"] for i in items]
    dup = [key for key, count in collections.Counter(ids).items() if count > 1]
    if dup:
        raise ValueError(f"candidate panel has duplicate item_ids: {dup[:5]}")

    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = (
        collections.defaultdict(list))
    for item in items:
        klass = item_class(item)
        level = oracle_steps.classify(item)
        if not fits_oracle_budget(item, level):
            continue
        buckets[(klass, level, item["family"])].append(item)

    selected: list[dict[str, Any]] = []
    shortages: list[str] = []
    for stratum, quota in FAMILY_QUOTAS.items():
        pool = buckets.get(stratum, [])
        if len(pool) < quota:
            shortages.append(f"{stratum}: {len(pool)} < {quota}")
            continue
        try:
            selected.extend(sample_stratum(
                pool, quota, seed=f"{SELECTION_SEED}\0{'|'.join(stratum)}"))
        except ValueError as exc:
            shortages.append(f"{stratum}: {exc}")

    if shortages:
        raise ValueError("candidate supply/diversity is insufficient:\n  " +
                         "\n  ".join(shortages))

    selected.sort(key=lambda i: (
        0 if item_class(i) == "O" else 1,
        oracle_steps.classify(i), i["family"], stable_rank(i["item_id"])))
    return selected


def diversity_report(items: list[dict[str, Any]]) -> dict[str, Any]:
    by_stratum: dict[str, dict[str, Any]] = {}
    for item in items:
        key = "|".join((item_class(item), item["oracle_steps"], item["family"]))
        row = by_stratum.setdefault(key, {"n": 0, "values": {
            kind: collections.Counter() for kind in DIVERSITY_CAPS}})
        row["n"] += 1
        for kind, members in entity_values(item).items():
            row["values"][kind].update(members)
    out = {}
    for key, row in sorted(by_stratum.items()):
        out[key] = {
            "n": row["n"],
            **{f"unique_{kind}": len(row["values"][kind])
               for kind in DIVERSITY_CAPS},
            **{f"max_per_{kind}": max(row["values"][kind].values(), default=0)
               for kind in DIVERSITY_CAPS},
        }
    return out


H_CANDIDATE_KEY_CAPS = {
    "class_h_seniority": 2,
    "class_h_gender": 2,
    "default": 3,
}


def h_candidate_diversity(items: list[dict[str, Any]]) -> dict[str, Any]:
    by_family: dict[str, collections.Counter[str]] = collections.defaultdict(
        collections.Counter)
    for item in items:
        if item_class(item) == "H":
            by_family[item["family"]].update(
                str(key) for key in item.get("pool_keys") or [])
    return {
        family: {
            "n_candidate_slots": sum(counts.values()),
            "n_unique_candidate_keys": len(counts),
            "max_candidate_key_occurrence": max(counts.values(), default=0),
        }
        for family, counts in sorted(by_family.items())
    }

def normalise(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = copy.deepcopy(items)
    for item in out:
        item["question_en"] = review_structural_en(item)
        item["question_fr"] = review_structural_fr(item)
        item["question_contract"] = "item-specific-only-v1"
        klass = item_class(item)
        item["item_class"] = klass
        item["scorable"] = klass == "O"
        if klass == "H":
            if item.get("gold_docids") is not None:
                raise ValueError(f"{item['item_id']}: H gold_docids must be null")
            if item.get("labels_v1") is not None:
                raise ValueError(f"{item['item_id']}: pending H labels must be null")
            if not (6 <= len(item.get("pool_keys") or []) <= 8):
                raise ValueError(f"{item['item_id']}: H pool must contain 6-8 keys")
            if not item.get("annotation_spec"):
                raise ValueError(f"{item['item_id']}: missing annotation_spec")
            if not (item.get("oracle") or {}).get("candidate_steps"):
                raise ValueError(f"{item['item_id']}: missing candidate_steps")
        elif not isinstance(item.get("gold_docids"), list):
            raise ValueError(f"{item['item_id']}: O gold_docids must be a list")
        item["oracle_steps"] = oracle_steps.classify(item)
    report = h_candidate_diversity(out)
    failures = []
    for family, row in report.items():
        cap = H_CANDIDATE_KEY_CAPS.get(
            family, H_CANDIDATE_KEY_CAPS["default"])
        if row["max_candidate_key_occurrence"] > cap:
            failures.append((family, row["max_candidate_key_occurrence"], cap))
    if failures:
        raise ValueError(
            f"Class-H candidate concentration exceeds caps: {failures}")
    return out


def refresh_meta(source: dict[str, Any], items: list[dict[str, Any]],
                 source_path: Path) -> dict[str, Any]:
    meta = copy.deepcopy(source)
    meta.update({
        "benchmark_version": VERSION,
        "source_candidate_panel": source_path.name,
        "source_generated_utc": source.get("generated_utc"),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_items": len(items),
        "headline_scorable_items": EXPECTED_BY_CLASS["O"],
        "by_class": dict(collections.Counter(i["item_class"] for i in items)),
        "by_family": dict(collections.Counter(i["family"] for i in items)),
        "by_difficulty": dict(collections.Counter(i.get("difficulty") for i in items)),
        "by_condition": {
            "ids_given": sum(bool(i.get("struct_ids_disclosed")) for i in items),
            "ids_withheld": sum(not i.get("struct_ids_disclosed") for i in items),
        },
    })
    by_class_level = {
        klass: dict(collections.Counter(i["oracle_steps"] for i in items
                                        if i["item_class"] == klass))
        for klass in ("O", "H")}
    h = [i for i in items if i["item_class"] == "H"]
    meta["oracle_steps"] = by_class_level["O"]
    meta["oracle_steps_by_class"] = by_class_level
    meta["oracle_steps_target"] = {
        "min_pct_l2_plus": 66.0,
        "min_pct_l3": 33.0,
        "denominator": "Class O only",
    }
    meta["class_h_pending"] = len(h)
    meta["class_h_families"] = dict(collections.Counter(i["family"] for i in h))
    meta["class_h_annotation_units"] = sum(len(i["pool_keys"]) for i in h)
    meta["class_h_max_annotation_units"] = EXPECTED_BY_CLASS["H"] * 8
    meta["class_h_candidate_diversity"] = h_candidate_diversity(items)
    meta["class_h_candidate_key_caps"] = H_CANDIDATE_KEY_CAPS
    meta["taxonomy_target"] = {
        "total": EXPECTED_TOTAL,
        "by_class": EXPECTED_BY_CLASS,
        "by_class_by_oracle_steps": EXPECTED_LEVELS,
        "by_stratum_family": {"|".join(key): n
                               for key, n in FAMILY_QUOTAS.items()},
    }
    meta["taxonomy_sampling"] = {
        "seed": SELECTION_SEED,
        "policy": ("fixed class/level/family quotas; stable SHA-256 order; "
                   "hard entity-concentration caps; least-used Class-O time "
                   "regime within each stratum; independent of gold size, "
                   "model outputs, and human labels"),
        "diversity_caps_per_stratum": DIVERSITY_CAPS,
        "temporal_acceptance": {
            "min_regimes_per_o_level": TEMPORAL_MIN_REGIMES_PER_O_LEVEL,
            "min_items_including_2026_per_o_level":
                TEMPORAL_MIN_CUTOFF_ITEMS_PER_O_LEVEL,
            "max_2015_2024_items_per_o_level":
                TEMPORAL_MAX_WIDE_ITEMS_PER_O_LEVEL,
        },
    }
    meta["taxonomy_diversity"] = diversity_report(items)
    meta["temporal_diversity"] = temporal_report(items)
    meta["temporal_grid"] = {
        "class_o_windows": [list(w) for w in vtime.O_WINDOWS],
        "class_o_cross_periods": [
            [list(earlier), list(recent)]
            for earlier, recent in vtime.CROSS_PERIODS],
        "cutoff_year_is_partial": vtime.CUTOFF_YEAR,
        "class_h_policy": "unchanged; deferred for later redesign",
    }
    meta["taxonomy_definition"] = {
        "O": "final answer is fully executable from HAL plus released references",
        "H": ("HAL produces a frozen candidate list; final candidate labels "
              "require human/external evidence and remain unscored until adjudicated"),
        "L1": "all HAL query inputs are known before the first request",
        "L2": "a later HAL query consumes a result from an earlier query",
        "L3": "the number of later HAL queries depends on result-set cardinality",
    }
    return meta


def write_panel(path: Path, meta: dict[str, Any],
                items: list[dict[str, Any]]) -> None:
    path = path if path.is_absolute() else REPO_ROOT / path
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="data/rebuild_structural.jsonl")
    args = ap.parse_args()
    source_path = Path(args.input)
    if not source_path.is_absolute():
        source_path = REPO_ROOT / source_path
    source_meta, candidates = load_panel(source_path)
    chosen = normalise(select(candidates))
    require_temporal_balance(chosen)
    meta = refresh_meta(source_meta, chosen, source_path)
    write_panel(Path(args.output), meta, chosen)
    print(f"wrote {args.output}: {len(chosen)} items")
    print("  class:", dict(collections.Counter(i["item_class"] for i in chosen)))
    print("  class/level:", meta["oracle_steps_by_class"])
    print("  H annotation units:", meta["class_h_annotation_units"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
