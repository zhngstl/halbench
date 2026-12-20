#!/usr/bin/env python3
"""Acceptance checks for a generated panel.

Every check here corresponds to a defect observed during panel construction, so
a green run means those specific failures are gone -- not that the panel is
correct in general. Recall is still invisible to all of it; only an independent
re-derivation of the gold can measure it.

Usage:  python -m halbench.panel.validate_panel data/halbench_panel.jsonl
Exit 1 if any check fails.
"""
from __future__ import annotations

import collections
import json
import re
import sys

from halbench.core import oracle_steps
from halbench.core.panel_io import load_panel
from halbench.generation import question_policy
from halbench.paths import REPO_ROOT

FAILS: list[str] = []
WARNS: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if not ok:
        FAILS.append(f"{label}: {detail}")


def warn(ok: bool, label: str, detail: str = "") -> None:
    print(f"  [{'ok' if ok else 'WARN'}] {label}" + (f" -- {detail}" if detail else ""))
    if not ok:
        WARNS.append(f"{label}: {detail}")


def main(path: str) -> int:
    meta, items = load_panel(REPO_ROOT / path)
    # Class-H items whose labels do not exist yet carry gold_docids = None and
    # scorable = False. They are held to a DIFFERENT contract (see the Class-H
    # section) and must be kept out of every gold check -- an unlabelled item is
    # not an item whose answer is empty. Split here, before the first use.
    pending = [i for i in items if i.get("scorable") is False]
    scorable = [i for i in items if i.get("scorable") is not False]
    print(f"\n=== {path}: {len(items)} items "
          f"({len(scorable)} scorable, {len(pending)} Class-H pending) ===\n")

    print("-- structure --")
    ids = [i["item_id"] for i in items]
    dups = [k for k, v in collections.Counter(ids).items() if v > 1]
    check(not dups, "no duplicate item_ids", f"{len(dups)} dups: {dups[:5]}")
    qs = collections.Counter(i.get("question_en", "") for i in items)
    qd = [q for q, c in qs.items() if c > 1]
    check(not qd, "no duplicate question text", f"{len(qd)} duplicated")
    missing_language = [
        (i["item_id"], lang) for i in items
        for lang in ("question_en", "question_fr")
        if not (i.get(lang) or "").strip()]
    check(not missing_language, "every item has English and French questions",
          f"{len(missing_language)} missing: {missing_language[:5]}")
    question_policy_failures = []
    for item in items:
        for lang in ("question_en", "question_fr"):
            violations = question_policy.policy_violations(item.get(lang) or "")
            violations += question_policy.class_o_topic_policy_violations(
                item, item.get(lang) or "")
            if violations:
                question_policy_failures.append(
                    (item["item_id"], lang, violations))
    check(not question_policy_failures,
          "user questions keep topic keywords but omit retrieval/API boilerplate",
          f"{len(question_policy_failures)} failures: {question_policy_failures[:4]}")
    bad = [i["item_id"] for i in items
           if i.get("scorable") is not False
           and isinstance((i.get("gold_derived") or {}).get("count"), int)
           and i["gold_derived"]["count"] != len(i.get("gold_docids") or [])]
    check(not bad, "gold_derived.count == len(gold_docids)", f"{len(bad)} mismatched")
    leak = meta.get("structid_leak_check", {})
    check(leak.get("leaks") == 0, "no structId leak in question text", json.dumps(leak))
    check(meta.get("by_condition", {}).get("ids_given", 0) == 0,
          "no item discloses structIds", json.dumps(meta.get("by_condition")))

    taxonomy = meta.get("taxonomy_target")
    if taxonomy:
        print("\n-- taxonomy contract --")
        missing_class = [i["item_id"] for i in items
                         if i.get("item_class") not in {"O", "H"}]
        check(not missing_class, "item_class is explicit on every item",
              f"{len(missing_class)} missing: {missing_class[:5]}")
        bad_contract = [
            i["item_id"] for i in items
            if ((i.get("item_class") == "O" and i.get("scorable") is not True)
                or (i.get("item_class") == "H"
                    and i.get("scorable") is not False))
        ]
        check(not bad_contract, "item_class and scorable agree",
              f"{len(bad_contract)} mismatched: {bad_contract[:5]}")

        by_class = collections.Counter(i.get("item_class") for i in items)
        check(len(items) == taxonomy.get("total"),
              f"exact release size is {taxonomy.get('total')}", str(len(items)))
        check(dict(by_class) == taxonomy.get("by_class"),
              "exact Class O/H quotas", str(dict(by_class)))

        observed_levels = {
            klass: dict(collections.Counter(
                i.get("oracle_steps") for i in items
                if i.get("item_class") == klass))
            for klass in ("O", "H")
        }
        check(observed_levels == taxonomy.get("by_class_by_oracle_steps"),
              "exact L1/L2/L3 quotas within both answer classes",
              str(observed_levels))

        strata = collections.Counter(
            "|".join((i.get("item_class", ""), i.get("oracle_steps", ""),
                      i.get("family", "")))
            for i in items)
        check(dict(strata) == taxonomy.get("by_stratum_family"),
              "exact per-family taxonomy quotas",
              f"{len(strata)} observed strata")

        annotation_units = sum(
            len(i.get("pool_keys") or [])
            for i in items if i.get("item_class") == "H")
        check(annotation_units == meta.get("class_h_annotation_units"),
              "Class-H annotation workload is recorded",
              f"{annotation_units} candidate-level decisions")
        check(annotation_units <= meta.get("class_h_max_annotation_units", 0),
              "Class-H workload stays within the preregistered cap",
              f"{annotation_units}/{meta.get('class_h_max_annotation_units')}")

        from halbench.panel import taxonomy as tx
        observed_diversity = tx.diversity_report(items)
        check(observed_diversity == meta.get("taxonomy_diversity"),
              "recorded taxonomy diversity matches the panel",
              f"{len(observed_diversity)} strata")
        cap_failures = []
        for stratum, row in observed_diversity.items():
            for kind, cap in tx.DIVERSITY_CAPS.items():
                if row[f"max_per_{kind}"] > cap:
                    cap_failures.append((stratum, kind,
                                         row[f"max_per_{kind}"], cap))
        check(not cap_failures, "all per-stratum entity caps hold",
              f"{len(cap_failures)} failures: {cap_failures[:4]}")
        observed_temporal = tx.temporal_report(items)
        check(observed_temporal == meta.get("temporal_diversity"),
              "recorded Class-O temporal distribution matches the panel",
              str(observed_temporal))
        temporal_error = None
        try:
            tx.require_temporal_balance(items)
        except ValueError as exc:
            temporal_error = str(exc)
        check(temporal_error is None,
              "Class O passes per-level temporal-diversity thresholds",
              temporal_error or "all thresholds pass")

    print("\n-- declared policy is reachable by the agent --")
    sp = meta.get("system_prompts", {})
    spid = next(iter(sp), "")
    from halbench.core.schema import SYSTEM_PROMPT_ID
    check(spid == SYSTEM_PROMPT_ID,
          f"system prompt is {SYSTEM_PROMPT_ID}", spid)
    en = sp.get(spid, {}).get("en", "")
    fr = sp.get(spid, {}).get("fr", "")
    for name, txt in (("EN", en), ("FR", fr)):
        check("indings" in txt, f"{name} prompt states the Findings rule")
        check(bool(re.search(r"Inria|inria", txt)),
              f"{name} prompt states the container exclusion")
        check(bool(re.search(r"title_t|titre_t", txt)) and "keyword_t" in txt,
              f"{name} prompt states the exact topic-field rule")
    rv = meta.get("ref_versions", {})
    check("venue-overrides" in str(rv.get("venues", "")),
          "ref_versions records the venue overrides", json.dumps(rv))

    print("\n-- volume floor, applied per emitted window --")
    from halbench.generation import generate as g
    small = [(i["item_id"], i["family"], len(i["gold_docids"]))
             for i in scorable
             if i["family"] != "negative" and len(i.get("gold_docids") or []) < g.MIN_GOLD_PER_ITEM]
    check(not small, f"every non-negative item has gold >= {g.MIN_GOLD_PER_ITEM}",
          f"{len(small)} below: {small[:6]}")
    negs = [i for i in scorable if i["family"] == "negative"]
    check(all(len(i["gold_docids"]) == 0 for i in negs),
          "negative controls are empty", f"{len(negs)} controls")

    print("\n-- venue correctness --")
    ov = g.load_venue_overrides()
    canon = ov["canon"] if ov else {}
    used = collections.Counter()
    for i in items:
        v = (i.get("slots") or {}).get("venue")
        if v:
            used[v] += 1
    off = {}
    for v, rx in canon.items():
        bad_forms = []
        for i in items:
            if (i.get("slots") or {}).get("venue") != v:
                continue
            for f in (i.get("oracle") or {}).get("venue_forms") or []:
                if not rx.search(f):
                    bad_forms.append(f)
        if bad_forms:
            off[v] = bad_forms
    check(not off, "no item ships a form its venue's canonical pattern rejects",
          f"{ {k: len(x) for k, x in off.items()} }")

    excl = ov["excl"] if ov else []
    keep = ov["keep"] if ov else []
    leaked = []
    for i in items:
        for f in (i.get("oracle") or {}).get("venue_forms") or []:
            if any(e.search(f) for e in excl) and not any(k.search(f) for k in keep):
                leaked.append((i["item_id"], f))
    check(not leaked, "no non-archival track form survives in any item",
          f"{len(leaked)}: {leaked[:3]}")

    print(f"       venues used: {len(used)}; top: {used.most_common(6)}")

    print("\n-- topk_labs soundness --")
    from halbench.generation.build_refs import NATIONAL_EXCLUDE_LABEL_RE
    tk = [i for i in items if i["family"] == "topk_labs"]
    contam, misalign = [], []
    for i in tk:
        gd = i["gold_derived"]
        for e in gd.get("top_lab_names", []):
            if NATIONAL_EXCLUDE_LABEL_RE.search(e["name"]):
                contam.append((i["item_id"], e["name"]))
        a, b = gd.get("top_lab_ids", []), gd.get("top_lab_names", [])
        if len(a) != len(b) or any(x["n"] != y["n"] for x, y in zip(a, b)):
            misalign.append(i["item_id"])
    check(not contam, "no institution-level container in any topk_labs answer",
          f"{len(contam)}: {contam[:4]}")
    check(not misalign, "topk_labs ids and names are aligned", str(misalign[:4]))
    print(f"       {len(tk)} topk_labs items; "
          f"{sum(len(i['gold_derived'].get('excluded_containers', [])) for i in tk)} "
          f"containers excluded and recorded")

    print("\n-- Class H: pool derived, labels pending --")
    if pending:
        bad = [i["item_id"] for i in pending
               if i.get("gold_docids") is not None]
        check(not bad, "a pending Class-H item has gold_docids = None, not []",
              f"{len(bad)}: {bad[:5]}")
        # [] means "the correct answer is none", which is a negative control.
        # Conflating the two would score an unlabelled item as solved by any
        # agent that answers nothing.
        nopool = [i["item_id"] for i in pending
                  if not (i.get("oracle") or {}).get("pool_query")]
        check(not nopool, "every Class-H item carries a re-derivable pool query",
              f"{len(nopool)}: {nopool[:5]}")
        nokeys = [i["item_id"] for i in pending if not i.get("pool_keys")]
        check(not nokeys, "every Class-H item carries pool keys (stable ids)",
              f"{len(nokeys)}: {nokeys[:5]}")
        haslabels = [i["item_id"] for i in pending
                     if i.get("labels_v1") is not None]
        check(not haslabels,
              "no Class-H item claims labels while marked unscorable",
              f"{len(haslabels)}: {haslabels[:5]}")
        if taxonomy:
            bad_size = [i["item_id"] for i in pending
                        if not (6 <= len(i.get("pool_keys") or []) <= 8)]
            check(not bad_size, "every H pool contains 6-8 candidates",
                  f"{len(bad_size)}: {bad_size[:5]}")
            no_candidate_steps = [i["item_id"] for i in pending
                                  if not (i.get("oracle") or {}).get(
                                      "candidate_steps")]
            check(not no_candidate_steps,
                  "every H level is derived from candidate_steps",
                  f"{len(no_candidate_steps)}: {no_candidate_steps[:5]}")
            bad_spec = []
            for i in pending:
                spec = i.get("annotation_spec") or {}
                if (spec.get("schema_version") != "halbench-h-annotation-v1"
                        or spec.get("unit") != "candidate"
                        or "unknown" not in (spec.get("labels") or [])
                        or spec.get("minimum_annotators", 0) < 2
                        or spec.get("adjudication_required") is not True):
                    bad_spec.append(i["item_id"])
            check(not bad_spec,
                  "every H item has a two-annotator candidate schema",
                  f"{len(bad_spec)}: {bad_spec[:5]}")
            candidate_diversity = tx.h_candidate_diversity(pending)
            check(candidate_diversity == meta.get("class_h_candidate_diversity"),
                  "recorded H candidate diversity matches the frozen pools",
                  f"{len(candidate_diversity)} families")
            candidate_cap_failures = []
            for family, row in candidate_diversity.items():
                cap = tx.H_CANDIDATE_KEY_CAPS.get(
                    family, tx.H_CANDIDATE_KEY_CAPS["default"])
                if row["max_candidate_key_occurrence"] > cap:
                    candidate_cap_failures.append((
                        family, row["max_candidate_key_occurrence"], cap))
            check(not candidate_cap_failures,
                  "H candidate keys satisfy family concentration caps",
                  f"{candidate_cap_failures[:5]}")
        print(f"       {len(pending)} pending; pool sizes "
              f"{[len(i.get('pool_keys') or []) for i in pending][:8]}")
        print(f"       EXCLUDED from every eval slice and headline number")
    else:
        print("       none in this panel")

    print("\n-- gold is a set of stable ids, never a scalar --")
    # Invariant 1. A count is a DERIVED metric computed on top of the set; if an
    # item ever ships a number as its answer the symmetric difference -- the only
    # thing that tells you whether a near-miss was the agent's fault or the
    # oracle's -- stops existing.
    notlist = [i["item_id"] for i in scorable
               if not isinstance(i.get("gold_docids"), list)]
    check(not notlist, "gold_docids is a list on every item",
          f"{len(notlist)}: {notlist[:5]}")
    notstr = [(i["item_id"], d) for i in scorable
              for d in (i.get("gold_docids") or [])[:200]
              if not isinstance(d, str)]
    check(not notstr, "every gold element is a string id",
          f"{len(notstr)}: {notstr[:5]}")
    dupg = [i["item_id"] for i in scorable
            if len(set(i.get("gold_docids") or [])) != len(i.get("gold_docids") or [])]
    check(not dupg, "gold_docids has no duplicates", f"{len(dupg)}: {dupg[:5]}")

    print("\n-- oracle_steps --")
    # Structural difficulty. Recomputed here from each item's recipe rather than
    # trusted from the file: a stored label that no longer matches the oracle is
    # exactly the failure this check exists to catch.
    missing = [i["item_id"] for i in items
               if i.get("oracle_steps") not in oracle_steps.LEVELS]
    check(not missing, "oracle_steps present and valid on every item",
          f"{len(missing)} missing: {missing[:5]}")

    stale = []
    unknown = []
    for i in items:
        try:
            want = oracle_steps.classify(i)
        except oracle_steps.UnknownOracleShape as exc:
            unknown.append(f"{i['item_id']}: {exc}")
            continue
        if i.get("oracle_steps") != want:
            stale.append((i["item_id"], i.get("oracle_steps"), want))
    check(not unknown, "every oracle shape is classifiable",
          f"{len(unknown)}: {unknown[:3]}")
    check(not stale, "stored oracle_steps matches the recipe",
          f"{len(stale)}: {stale[:5]}")

    # Over SCORABLE items only: a level histogram that counts unlabelled
    # Class-H items would report a mix the eval cannot actually draw from.
    h = oracle_steps.histogram(scorable)
    print("       " + oracle_steps.render_histogram(h).replace("\n", "\n       "))

    # THE MIX TARGET. A panel that is 100% L1 is measuring
    # natural-language-to-filters, not agentic work -- so the target has to be
    # enforceable. It is enforced against what the PANEL declares, not against a
    # constant in this file, so a panel built without the target is not failed
    # on a rule it was never built to meet. A panel that declares `_meta.oracle_steps_target` is held to
    # it and FAILS; one that does not is reported and warned.
    target = meta.get("oracle_steps_target")
    if target:
        check(h["pct_l2_plus"] >= target.get("min_pct_l2_plus", 0),
              f"at least {target.get('min_pct_l2_plus')}% of items are L2+",
              f"{h['pct_l2_plus']}%")
        check(h["pct_l3"] >= target.get("min_pct_l3", 0),
              f"at least {target.get('min_pct_l3')}% of items are L3",
              f"{h['pct_l3']}%")
    else:
        warn(h["pct_l2_plus"] > 0,
             "panel declares no oracle_steps_target and is all L1",
             f"L2+={h['pct_l2_plus']}%, L3={h['pct_l3']}% -- set "
             f"_meta.oracle_steps_target to enforce the level mix")

    print("\n-- answerable_without_refs --")
    # Set on EVERY item, and recomputed here rather than trusted. An item that
    # silently lacks it would be scored in the refs-off condition on a question whose
    # wording has no referent once the reference files are withdrawn -- which is
    # construction-infeasibility reported as model failure.
    missing_awr = [i["item_id"] for i in items
                   if not isinstance(i.get("answerable_without_refs"), bool)]
    check(not missing_awr, "answerable_without_refs set on every item",
          f"{len(missing_awr)} missing: {missing_awr[:5]}")
    stale_awr = [(i["item_id"], i.get("answerable_without_refs"))
                 for i in items
                 if i.get("answerable_without_refs") != g.answerable_without_refs(i)]
    check(not stale_awr, "answerable_without_refs matches the recipe",
          f"{len(stale_awr)}: {stale_awr[:5]}")
    n_off = sum(1 for i in items if not i.get("answerable_without_refs"))
    off_fams = collections.Counter(i["family"] for i in items
                                   if not i.get("answerable_without_refs"))
    print(f"       {len(items) - n_off} answerable with refs withdrawn; "
          f"{n_off} infeasible -> EXCLUDE from the OFF arm and report the count")
    print(f"       infeasible by family: {dict(off_fams)}")

    print("\n-- no reference tool returns a docid set --")
    # STRUCTURAL, on the tool schemas rather than on the items. A reference tool
    # that returns docids hands over the gold answer, and the refs-on condition
    # then measures whether a model can chain lookups to an oracle. Measured on a
    # former refs_venue_docids tool: the modal successful refs-on episode was four
    # calls with the third returning gold, and a 27B model at 4-bit scored 0.70
    # against 0.25 without. This check is why that cannot come back.
    from halbench.agent import agent_tools as at
    ex = at.ToolExecutor(refs=True)
    ref_tools = [t["function"]["name"] for t in at.TOOLS_T1]
    banned = {"docids", "docid", "gold_docids", "n_docids", "ids"}
    offenders = []
    for name in ref_tools:
        fn = getattr(ex, f"_t_{name}", None)
        if fn is None:
            offenders.append(f"{name}: no executor")
            continue
        src = (fn.__doc__ or "") + "".join(
            l for l in __import__("inspect").getsource(fn).splitlines()
            if '"' in l or "'" in l)
        hits = sorted(k for k in banned if f'"{k}"' in src)
        if hits:
            offenders.append(f"{name} returns {hits}")
    check(not offenders, "no reference tool returns a docid set",
          "; ".join(offenders))
    # And that tool must stay absent, by name.
    check("refs_venue_docids" not in ref_tools,
          "refs_venue_docids is deleted", str(ref_tools))
    print(f"       reference tools: {ref_tools}")

    print("\n-- oracle recipe cost is within the per-level ceiling --")
    from halbench.core import budget as bud
    infeasible = [(i["item_id"], i.get("oracle_steps"), i["n_api_calls"],
                   bud.ceiling_for(i.get("oracle_steps")))
                  for i in items
                  if i.get("n_api_calls", 0) > bud.ceiling_for(i.get("oracle_steps"))]
    # An oracle that costs more than the agent's whole budget leaves the agent
    # no way to win, so the item measures the ceiling and not the model. Flag
    # and exclude rather than score.
    report = check if taxonomy else warn
    report(not infeasible, "every oracle recipe fits its level's ceiling",
           f"{len(infeasible)} budget_infeasible: {infeasible[:5]}")

    print("\n-- families --")
    fam = collections.Counter(i["family"] for i in items)
    for f, n in fam.most_common():
        print(f"       {f:17s} {n:4d}")
    warn(fam.get("setdiff", 0) == 0 or fam.get("setdiff", 0) >= 3,
         "setdiff is either absent or non-trivial", f"{fam.get('setdiff', 0)} items")

    print()
    if FAILS:
        print(f"FAILED {len(FAILS)} check(s):")
        for f in FAILS:
            print(f"  - {f}")
    if WARNS:
        print(f"{len(WARNS)} warning(s):")
        for w in WARNS:
            print(f"  - {w}")
    if not FAILS:
        print("All acceptance checks passed.")
    return 1 if FAILS else 0


def cli() -> int:
    """Command-line entry point: `python -m halbench.panel.validate_panel [PATH]`."""
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", default="data/halbench_panel.jsonl",
                    help="panel to check, relative to the repository root (default: %(default)s)")
    a = ap.parse_args()
    return main(a.path)


if __name__ == "__main__":
    sys.exit(cli())
