#!/usr/bin/env python3
"""Export frozen Class-H pools and a candidate-level annotation sheet.

The JSON file is the immutable pool reference. The CSV is copied once per human
annotator and filled without changing item or candidate keys. Blank labels mean
*unannotated* and are never interpreted as negative.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from halbench.core.panel_io import load_panel
from halbench.paths import REPO_ROOT

CSV_FIELDS = [
    "item_id", "oracle_steps", "family", "question_fr", "question_en",
    "candidate_position", "candidate_key_type", "candidate_key",
    "allowed_labels", "evidence_required", "sensitive_attribute_policy", "label",
    "annotator_id", "evidence_url", "evidence_excerpt", "notes",
]


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def pool_digest(items: list[dict[str, Any]]) -> str:
    payload = "\n".join(
        f"{item['item_id']}\t{position}\t{key}"
        for item in sorted(items, key=lambda x: x["item_id"])
        for position, key in enumerate(item["pool_keys"], 1))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_reference(meta: dict[str, Any], items: list[dict[str, Any]],
                    panel_name: str) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    families: Counter[str] = Counter()
    levels: Counter[str] = Counter()
    for item in sorted(items, key=lambda x: x["item_id"]):
        family = item["family"]
        families[family] += 1
        levels[item["oracle_steps"]] += 1
        oracle = item.get("oracle") or {}
        gd = item.get("gold_derived") or {}
        rows[item["item_id"]] = {
            "family": family,
            "oracle_steps": item["oracle_steps"],
            "question_en": item.get("question_en"),
            "question_fr": item.get("question_fr"),
            "slots": item.get("slots"),
            "candidate_key_type": item.get("candidate_key_type"),
            "candidate_steps": oracle.get("candidate_steps"),
            "candidate_selection": oracle.get("candidate_selection"),
            "pool_query": oracle.get("pool_query"),
            "pool_keys": item["pool_keys"],
            "annotation_spec": item.get("annotation_spec"),
            "labels": None,
            "labels_status": gd.get("labels_status",
                                    "pending_human_annotation"),
            "why_not_oracle_derivable": gd.get("why_not_oracle_derivable"),
            "labelling_requirements": gd.get("labelling_requirements"),
        }
    return {
        "_meta": {
            "schema_version": "halbench-h-pools",
            "source_panel": panel_name,
            "panel_generated_utc": meta.get("generated_utc"),
            "anchor": meta.get("anchor"),
            "ref_versions": meta.get("ref_versions"),
            "exported": date.today().isoformat(),
            "n_items": len(items),
            "n_pool_entries": sum(len(i["pool_keys"]) for i in items),
            "pool_sha256": pool_digest(items),
            "by_level": dict(sorted(levels.items())),
            "by_family": dict(sorted(families.items())),
            "status": ("POOLS FROZEN; LABELS PENDING. Class-H items remain "
                       "scorable=false until every candidate has an adjudicated "
                       "label. Missing labels are never negative labels."),
        },
        "items": rows,
    }


def write_template(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for item in sorted(items, key=lambda x: (
                x["oracle_steps"], x["family"], x["item_id"])):
            spec = item["annotation_spec"]
            labels = "|".join(spec["labels"])
            for position, key in enumerate(item["pool_keys"], 1):
                writer.writerow({
                    "item_id": item["item_id"],
                    "oracle_steps": item["oracle_steps"],
                    "family": item["family"],
                    "question_fr": item.get("question_fr") or "",
                    "question_en": item.get("question_en") or "",
                    "candidate_position": position,
                    "candidate_key_type": item["candidate_key_type"],
                    "candidate_key": key,
                    "allowed_labels": labels,
                    "evidence_required": spec.get("evidence_required", ""),
                    "sensitive_attribute_policy": spec.get(
                        "sensitive_attribute_policy", ""),
                    "label": "",
                    "annotator_id": "",
                    "evidence_url": "",
                    "evidence_excerpt": "",
                    "notes": "",
                })
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", default="data/halbench_structural.jsonl")
    ap.add_argument("--out", default="data/rebuild_classh_pools.json")
    ap.add_argument("--annotations-out",
                    default="data/rebuild_classh_annotation_template.csv")
    args = ap.parse_args()

    meta, panel = load_panel(args.panel)
    items = [item for item in panel if item.get("item_class") == "H"]
    if not items:
        raise ValueError("panel has no explicit Class-H items")
    bad = [item["item_id"] for item in items
           if item.get("gold_docids") is not None
           or item.get("labels_v1") is not None
           or not (6 <= len(item.get("pool_keys") or []) <= 8)
           or not item.get("annotation_spec")]
    if bad:
        raise ValueError(f"invalid/prematurely-labelled Class-H items: {bad[:5]}")

    reference = build_reference(meta, items, Path(args.panel).name)
    out = _resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(reference, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    tmp.replace(out)
    annotations = _resolve(args.annotations_out)
    write_template(annotations, items)

    print(f"wrote {out}: {len(items)} H items, "
          f"{reference['_meta']['n_pool_entries']} candidate decisions")
    print(f"wrote blank annotation template: {annotations}")
    print("  levels:", reference["_meta"]["by_level"])
    print("  pool sha256:", reference["_meta"]["pool_sha256"])
    print("  copy the CSV once per annotator; do not overwrite the blank template")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
