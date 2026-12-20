"""Evaluation driver: panel -> agent -> verify.py -> report.

    # serving check only, no items
    uv run python -m halbench.runners.run_eval --model qwen3.8-27b --probe-only

    # tool layer reproduces gold, no model in the loop
    uv run python -m halbench.runners.run_eval --oracle-check

    # the frozen evaluation manifest, LIVE api, per-item budget
    uv run python -m halbench.runners.run_eval --model qwen3.8-27b --manifest data/halbench_manifest.json --refs on
    uv run python -m halbench.runners.run_eval --model qwen3.8-27b --manifest data/halbench_manifest.json --refs off

    # every scorable Class-O item (263)
    uv run python -m halbench.runners.run_eval --model qwen3.8-27b --all

Two design points:

1. LIVE BY DEFAULT. `hal.raw_search` is cache-first and the cache holds
   responses stored at oracle-generation time, so a cached run never touches
   HAL and cannot observe drift (and can hand the agent the oracle's own result
   set). `--cache replay` remains for deterministic harness debugging and is
   labelled in the report; it is not a benchmark mode.

2. THE BUDGET IS HAL REQUESTS, NOT TOOL CALLS. Local reference lookups and
   submit_answer are free, so refs-on and refs-off arms are squeezed equally
   and an agent at the cap can still answer. `hal.API_CALLS` counts real HTTP,
   and **exceeding the budget is a failure**.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from halbench.core import budget, hal
from halbench.core.panel_io import load_panel, system_prompt
from halbench.paths import OUTPUTS_DIR, REPO_ROOT
from halbench.scoring.verify import Score, rerun_variance, score_comparison, score_ratio, score_set

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

MODELS: dict[str, dict[str, Any]] = {
    "qwen3.8-27b": {
        "hf": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
        "served_name": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
        "params": "27B dense, hybrid Gated DeltaNet",
        "thinking": "off via chat_template_kwargs.enable_thinking=false",
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    },
    "qwen3.8-27b-think": {
        # Same GGUF as qwen3.8-27b -- thinking is a request-time param, so this
        # can share one llama-server. Qwen3 thinking-mode sampling per the model
        # card: temp 0.6 / top_p 0.95 / top_k 20 / min_p 0, and NEVER greedy;
        # larger max_tokens so a <think> trace before the tool call is not
        # truncated mid-reasoning.
        "hf": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
        "served_name": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
        "params": "27B dense, hybrid Gated DeltaNet",
        "thinking": "ON via chat_template_kwargs.enable_thinking=true "
                    "(Qwen3 thinking sampling 0.6/0.95/20)",
        # top_k / min_p are NOT OpenAI-standard kwargs -- the OpenAI client rejects
        # them at the top level (`Completions.create() got an unexpected keyword
        # argument 'top_k'`). llama.cpp reads them from the request body, so they
        # ride in extra_body; only the OpenAI-standard fields go in `sampling`.
        "extra_body": {"chat_template_kwargs": {"enable_thinking": True},
                       "top_k": 20, "min_p": 0},
        "sampling": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 16384},
    },
    "ornith-9b": {
        "hf": "ornith-ai/Ornith-1.5-9B-GGUF:Q4_K_M",
        "served_name": "ornith-ai/Ornith-1.5-9B-GGUF:Q4_K_M",
        "params": "9B dense",
        "thinking": "template default (on); no documented off switch",
    },
    "ornith-35b": {
        "hf": "ornith-ai/Ornith-1.5-35B-A3B-GGUF:Q4_K_M",
        "served_name": "ornith-ai/Ornith-1.5-35B-A3B-GGUF:Q4_K_M",
        "params": "35B MoE, 3B active",
        "thinking": "template default (on); no documented off switch",
    },
    "qwen3.6-35b-a3b": {
        "hf": "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M",
        "served_name": "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M",
        "params": "35B MoE, 3B active",
        "thinking": "off via chat_template_kwargs.enable_thinking=false",
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    },
    # Remote, rate-limited API (not local llama.cpp). `base_url`/`api_key_env`
    # route the OpenAI client to DeepSeek; `rate_limit` drives the harness token+
    # request bucket + 429 backoff (a no-op for the local models, which omit it).
    # Pass the provider's endpoint with --base-url (e.g. "$DEEPSEEK_BASE_URL"),
    # confirm `served_name` against its model list and export the key
    # (export DEEPSEEK_API_KEY=...) before running. Instruct-economical sampling to
    # conserve the token budget; standard OpenAI params only (top_k/min_p would need
    # extra_body, and DeepSeek may not honour them).
    "deepseek4-flash": {
        "hf": None,
        "served_name": "deepseek4-flash",
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
        "params": "DeepSeek4-Flash (remote API, > 27B)",
        # The provider recommends temperature 1.0. Without a reasoning param the
        # model emits NO reasoning channel (len(message.reasoning) == 0), so this
        # is the genuine non-thinking arm; -think below is the reasoning arm.
        "thinking": "OFF (no reasoning_effort param; reasoning channel empty)",
        "rate_limit": {"tpm": 246000, "rpm": 50},
        "sampling": {"temperature": 1.0, "top_p": 0.95, "max_tokens": 8192},
    },
    # On the remote OpenAI-compatible provider used for the paper (3 reps per
    # config, reading the RAW http response -- the OpenAI SDK drops the
    # non-standard `reasoning` field):
    #
    #   config                    len(message.reasoning)   tool_calls
    #   no param                  0, 0, 0                  yes
    #   thinking:{type:enabled}   0, 0, 0                  --      <- IGNORED
    #   thinking:{type:disabled}  0, 0, 0                  --      <- IGNORED
    #   reasoning_effort: low     297, 1181, 890           yes
    #   reasoning_effort: medium  220, 489, 900            yes
    #   reasoning_effort: high    1137, 892, 622           yes
    #
    # So `reasoning_effort` is the ONLY working switch, it survives tool calling,
    # and it is BINARY not graded -- low/medium/high overlap completely with no
    # monotone trend, so do not claim effort control. `thinking:{...}` does
    # nothing on this provider.
    "deepseek4-flash-think": {
        "hf": None, "served_name": "deepseek4-flash",
        "base_url": "https://api.deepseek.com/v1", "api_key_env": "DEEPSEEK_API_KEY",
        "params": "DeepSeek4-Flash (remote), reasoning ON",
        "thinking": "ON via reasoning_effort=high (the only switch the provider honours)",
        "extra_body": {"reasoning_effort": "high"},
        "rate_limit": {"tpm": 246000, "rpm": 50},
        "sampling": {"temperature": 1.0, "top_p": 0.95, "max_tokens": 16384},
    },
}

# Held constant across models and conditions. Not temperature 0: these are
# hybrid-thinking models that loop at greedy decoding, and temp 0 would make
# seed-to-seed rerun spread 0 by construction.
#
# max_tokens must not be small (2048 truncated episodes). Models build
# long arguments -- a submit_answer for an 80-docid item, or a verification query
# like `docid_s:(1158774 OR 1162550 OR ...)` over dozens of ids -- and truncating
# mid-string leaves invalid JSON, on which llama.cpp answers HTTP 500:
#
#   Failed to parse tool call arguments as JSON: ... missing closing quote
#
# So the cap has to clear the largest legitimate argument. Gold reaches 759
# docids in this slice; at ~8 tokens per docid a full list is ~6k tokens, and the
# 64K context affords it.
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "max_tokens": 8192}

# ---------------------------------------------------------------------------
# Slice
# ---------------------------------------------------------------------------

# Venues whose harvested surface-form list is measured mostly off-target, so
# their gold is known-wrong (99% / 93% / 87% off-target).
BAD_VENUES = {"SERVICES", "Networking", "CLOUD"}

# Families whose stored gold is sound and whose answer the tool surface can
# express. Selection counts are defined by a frozen manifest instead.
#
# Note on ratio/ratio_b/compare_labs: `generate.py`, which produced the stored
# gold, applies the CORE rank filter correctly, so the stored gold is fine to
# evaluate against.
#
# Excluded for want of a scorer or an expressible answer, not for want of gold:
# topk_labs / topk_authors (the answer is a ranking), cities (a city list),
# multilab_count (per-lab counts). submit_answer cannot express any of those.
FAMILIES = ["count", "collab", "compare_windows", "ratio", "ratio_b",
            "compare_labs",
            "negative",
            "chain_top_author", "author_multi_affil",
            "topic_top_lab", "topic_top_author", "topic_no_collab",
            "topic_lab_outsiders",
            "topic_peak_year", "lab_venue_peak_year",
            "topic_lab_cross_period", "topic_author_cross_period",
            "topic_author_cross_lab",
            # Thesis-supervision Class-O families (docType_s:THESE + director_s).
            # Docid-set answers, scored by exact_set_match like count/chain.
            "thesis_advisor_students", "thesis_top_advisor"]
# class_h_gender is deliberately absent: its labels do not exist, so it is
# unscorable and pick_by_level drops it anyway.

# Families score_item can actually produce a `solved` boolean for. The four
# missing ones -- cities, topk_labs, topk_authors, multilab_count -- have gold
# but no scorer, because submit_answer cannot express a city list, a ranking or
# a per-lab breakdown. Including them in a slice does not fail loudly: they
# return solved=None and quietly shrink the denominator of whatever level they
# land in, which is how a level accuracy becomes incomparable to another.
SCORED_FAMILIES = frozenset(FAMILIES)

# Ranking-answer families: score_item has no branch for an ordered answer and
# returns solved=None, so they are excluded from --all.
RANKING_FAMILIES = frozenset({"topk_labs", "topk_authors"})


def select_all_scorable(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The `--all` slice shared by every runner: every scorable Class-O item
    outside the ranking families, in panel order (263 items in the released
    panel)."""
    return [i for i in items
            if i.get("item_class") == "O" and i.get("scorable")
            and i["family"] not in RANKING_FAMILIES]


def resolve_path(path: str | Path) -> Path:
    """A relative path that does not exist from the current directory is
    resolved against this module's directory, so defaults such as
    data/halbench_panel.jsonl work from any working directory."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    return REPO_ROOT / p


def _cost_key(item: dict[str, Any]) -> tuple:
    """Cheapest-first. BIASED -- kept only for reproducibility.

    Ordering on the reference solution's n_api_calls makes a 30-request budget
    survivable, but it selects the easiest item in every family, so per-family
    numbers are optimistic by construction.
    """
    gd = item.get("gold_derived") or {}
    return (item.get("n_api_calls", 99),
            gd.get("denominator") or len(item["gold_docids"]),
            item["item_id"])


def _hardness_key(item: dict[str, Any]) -> tuple:
    """Order a family easy -> hard on what was MEASURED to drive failure.

    refs-off errors are dominated by missing docids, not spurious ones: the
    model writes correct queries and misses documents, because
    `conferenceTitle_s` is exact-match free text with a long surface-form tail.
    So the number of surface forms is the primary axis, then gold size.
    """
    slots = item.get("slots") or {}
    gd = item.get("gold_derived") or {}
    return (slots.get("n_venue_forms") or 0,
            gd.get("denominator") or len(item["gold_docids"]),
            item["item_id"])


def pick_by_level(items: list[dict[str, Any]], n_per_level: int,
                  levels: tuple[str, ...] = ("L1", "L2", "L3"),
                  ) -> list[dict[str, Any]]:
    """n items per oracle_steps level, stratified WITHIN each level.

    Sampling by LEVEL rather than by family is the whole point of recording
    oracle_steps: the question "does multi-step structure hurt" cannot be asked
    of a slice drawn per family, because families and levels are almost
    collinear here (every family without chained queries is L1).

    Two exclusions, both mandatory:
      * `scorable is False` -- Class-H items whose labels do not exist yet. They
        have gold_docids = None, and scoring them would be scoring nothing.
      * `budget_infeasible` -- an oracle costing more than the agent's whole
        budget leaves no way to win, so the item measures the ceiling.
      * families with no scorer -- they would return solved=None and shrink the
        level's denominator without saying so.

    Within a level, items are spread across families and ordered by the axis
    measured to drive failure (surface-form count, then gold size), not
    cheapest-first -- cheapest-first picks the easiest item in every family.
    """
    from halbench.core import budget as bud

    out: list[dict[str, Any]] = []
    for lv in levels:
        pool = [i for i in items
                if i.get("oracle_steps") == lv
                and i.get("scorable") is not False
                and i.get("gold_docids") is not None
                and i["family"] in SCORED_FAMILIES
                and i.get("n_api_calls", 0) <= bud.ceiling_for(lv)]
        pool.sort(key=_hardness_key)
        # Round-robin over families so one family cannot fill a level.
        by_fam: dict[str, list] = {}
        for i in pool:
            by_fam.setdefault(i["family"], []).append(i)
        max_neg = 2
        picked, exhausted = [], False
        while len(picked) < n_per_level and not exhausted:
            exhausted = True
            for fam in sorted(by_fam):
                if not by_fam[fam] or len(picked) >= n_per_level:
                    continue
                if fam == "negative" and sum(
                        1 for x in picked if x["family"] == "negative") >= max_neg:
                    continue
                picked.append(by_fam[fam].pop(0))
                exhausted = False
        if len(picked) < n_per_level:
            print(f"  WARNING: {lv} has only {len(picked)} scorable items, "
                  f"asked for {n_per_level}")
        out.extend(picked)
    return out


def pick_slice(items: list[dict[str, Any]], families: list[str],
               n_per_family: int = 5,
               strategy: str = "stratified") -> list[dict[str, Any]]:
    """n_per_family items per family, spanning the difficulty range.

    Evenly spaced indices over the hardness ordering (including both extremes),
    preferring an unused laboratory at each pick so a family is not five
    questions about IRISA. Deterministic: no RNG, no seed.
    """
    out: list[dict[str, Any]] = []
    for fam in families:
        cands = [i for i in items
                 if i["family"] == fam
                 and (i.get("slots") or {}).get("venue") not in BAD_VENUES]
        if strategy == "cheapest":
            cands.sort(key=_cost_key)
            out.extend(cands[:n_per_family])
            continue

        cands.sort(key=_hardness_key)
        k = min(n_per_family, len(cands))
        if k == 0:
            continue
        # Evenly spaced over the whole ordering, endpoints included.
        targets = ([0] if k == 1 else
                   [round(j * (len(cands) - 1) / (k - 1)) for j in range(k)])
        chosen: list[dict[str, Any]] = []
        labs: set[str] = set()
        for t in targets:
            # Walk outwards from the target index for the nearest candidate
            # whose lab is not already represented; fall back to the target.
            pick = None
            for d in range(len(cands)):
                for idx in (t - d, t + d):
                    if 0 <= idx < len(cands) and cands[idx] not in chosen:
                        lab = (cands[idx].get("slots") or {}).get("lab")
                        if lab is None or lab not in labs:
                            pick = cands[idx]
                            break
                if pick is not None:
                    break
            if pick is None:
                pick = next((c for c in cands if c not in chosen), None)
            if pick is not None:
                chosen.append(pick)
                lab = (pick.get("slots") or {}).get("lab")
                if lab:
                    labs.add(lab)
        out.extend(chosen)
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

RATIO_TOL = 0.01


def score_item(item: dict[str, Any], answer: dict[str, Any] | None) -> dict[str, Any]:
    """Score on the quantity the question asks for, per family.

    `solved` applies the family's answer checks: exact paper sets for lists,
    the winner and both counts for comparisons, and an exact numerator set
    plus a ratio within tolerance for ratios. Everything else is diagnostic.
    """
    gold = set(item["gold_docids"])
    gd = item.get("gold_derived") or {}
    pred = set(answer["docids"]) if answer else set()
    fam = item["family"]

    s: Score = score_set(item["item_id"], gold, pred,
                         reported_count=(answer or {}).get("count"))
    out: dict[str, Any] = {"family": fam, "set": s.to_json()}
    out["set"]["missing"] = s.missing[:20]
    out["set"]["spurious"] = s.spurious[:20]
    out["set"]["n_missing"] = len(s.missing)
    out["set"]["n_spurious"] = len(s.spurious)

    # The L2/L3 chain families answer with a docid set like `count` does, so
    # they use THE SAME set scorer -- no second scorer, per the design brief. What
    # is new is only the recipe that produced gold, not the answer type.
    if fam in ("count", "collab", "negative",
               "chain_top_author", "author_multi_affil",
               "topic_top_lab", "topic_top_author",
               "topic_no_collab", "topic_lab_outsiders",
               "topic_peak_year", "lab_venue_peak_year",
               "topic_lab_cross_period", "topic_author_cross_period",
               "topic_author_cross_lab",
               "thesis_advisor_students", "thesis_top_advisor"):
        out["primary_metric"] = "exact_set_match"
        out["solved"] = bool(s.exact_set_match)

    elif fam in ("ratio", "ratio_b"):
        # gold_docids IS the numerator set; the denominator is only stored as a
        # number, so score the ratio against gold_derived rather than
        # recomputing it from two sets.
        pr = (answer or {}).get("ratio")
        if pr is None and answer:
            n, d = answer.get("numerator"), answer.get("denominator")
            pr = (n / d) if n is not None and d not in (None, 0) else None
        gr = gd.get("ratio")
        out["ratio"] = {
            "gold_ratio": gr, "pred_ratio": pr,
            "gold_numerator": gd.get("numerator"),
            "gold_denominator": gd.get("denominator"),
            "pred_numerator": (answer or {}).get("numerator"),
            "pred_denominator": (answer or {}).get("denominator"),
            "within_tol": (pr is not None and gr is not None
                           and abs(gr - pr) <= RATIO_TOL),
            "abs_error": (abs(gr - pr) if pr is not None and gr is not None
                          else None),
            "tol": RATIO_TOL,
        }
        out["primary_metric"] = "numerator_set_exact AND ratio_within_tol"
        out["solved"] = bool(s.exact_set_match and out["ratio"]["within_tol"])

    elif fam in ("compare_windows", "compare_labs"):
        cmp_ = score_comparison(item["item_id"], gd,
                                (answer or {}).get("n_a"),
                                (answer or {}).get("n_b"),
                                (answer or {}).get("winner"),
                                allow_swapped_counts=(fam == "compare_windows"))
        out["comparison"] = cmp_
        # gold_docids is the UNION of both sides, so exact_set_match on it is
        # reported but is NOT the answer to the question.
        out["primary_metric"] = "winner_correct AND both_counts_exact"
        out["solved"] = bool(cmp_["winner_correct"] and cmp_["both_counts_exact"])
        out["set"]["note"] = ("gold_docids is the union of both sides; its size "
                              "is not what the question asks for")
    else:
        out["primary_metric"] = "none available"
        out["solved"] = None
    # No submission is never a solution, including for no-match controls whose
    # reference is the empty set.
    if answer is None and out.get("solved") is not None:
        out["solved"] = False
    return out


def _prose_diagnostic(item: dict[str, Any], text: str) -> dict[str, Any]:
    """Did an unsubmitted answer nonetheless appear in the model's prose?

    Deliberately crude -- a digit scan, not an answer parser. Its only job is to
    tell you whether a no_submission episode was a formatting failure or a task
    failure, so the two are not reported as one number.
    """
    import re
    gold = set(item["gold_docids"])
    gd = item.get("gold_derived") or {}
    nums = set(re.findall(r"\b\d{5,9}\b", text or ""))
    in_gold = nums & gold
    target = gd.get("count")
    if target is None:
        target = gd.get("numerator")
    return {
        "gold_n": len(gold),
        "docids_in_prose": len(nums),
        "docids_in_prose_that_are_gold": len(in_gold),
        "all_gold_docids_present": bool(gold) and gold <= nums,
        "derived_figure_present": (target is not None
                                   and str(target) in (text or "")),
    }


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Negative controls are reported apart from headline accuracy, on the
    items' own instruction ("an agent answering 0 to everything also passes")."""
    scored = [r for r in rows if r["family"] != "negative"]
    negs = [r for r in rows if r["family"] == "negative"]
    outcomes: dict[str, int] = {}
    for r in rows:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1

    def solved(rs):
        vals = [r["score"]["solved"] for r in rs if r["score"]["solved"] is not None]
        return (sum(vals) / len(vals)) if vals else None

    # Per family, a RATE. The previous {family: solved} comprehension kept only
    # the last item of each family and printed it as if it described the family.
    per_fam: dict[str, Any] = {}
    for r in rows:
        per_fam.setdefault(r["family"], []).append(r["score"]["solved"])
    # `rate` counts only items the family HAS a scorer for. Families whose
    # score_item returns solved=None (topk_*, cities, multilab_count, every
    # class_h_*) would otherwise report a fabricated 0.0 rather than
    # admitting there is nothing to score.
    by_family = {}
    for f, vs in per_fam.items():
        scored_vs = [v for v in vs if v is not None]
        by_family[f] = {
            "solved": sum(1 for v in scored_vs if v),
            "n": len(scored_vs),
            "n_unscorable": len(vs) - len(scored_vs),
            "rate": (sum(1 for v in scored_vs if v) / len(scored_vs)
                     if scored_vs else None),
        }

    return {
        "headline_solved": solved(scored),
        "headline_n_items": len(scored),
        "by_family": by_family,
        "solved_by_family": {f: f"{v['solved']}/{v['n']}"
                             for f, v in by_family.items()},
        "negative_controls_passed": solved(negs),
        "negative_controls_n": len(negs),
        "outcomes": outcomes,
        "n_over_budget": sum(bool(r.get("over_budget")) for r in rows),
        "api_calls_per_item": {r["item_id"]: r["n_api_calls"] for r in rows},
        "total_api_calls": sum(r["n_api_calls"] for r in rows),
        "oracle_api_calls": {r["item_id"]: r.get("oracle_n_api_calls")
                             for r in rows},
        "malformed_tool_calls_total": sum(r["malformed_tool_calls"] for r in rows),
        "total_wall_time_s": round(sum(r["wall_time_s"] for r in rows), 1),
        "total_tokens": sum(r["total_tokens"] or 0 for r in rows) or None,
    }


def oracle_check(slice_items: list[dict[str, Any]]) -> dict[str, Any]:
    from halbench.agent.agent_tools import rederive_single
    rows = []
    for it in slice_items:
        try:
            pred = rederive_single(it)
            s = score_set(it["item_id"], set(it["gold_docids"]), pred)
            rows.append({"item_id": it["item_id"], "family": it["family"],
                         "ok": s.exact_set_match, "gold_n": s.gold_n,
                         "pred_n": s.pred_n, "missing": s.missing[:10],
                         "spurious": s.spurious[:10]})
        except Exception as exc:                              # noqa: BLE001
            rows.append({"item_id": it["item_id"], "family": it["family"],
                         "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    n_ok = sum(r["ok"] for r in rows)
    return {"n_items": len(rows), "n_ok": n_ok, "all_ok": n_ok == len(rows),
            "caveat": ("Re-applies each oracle's OWN filters, so it passes by "
                       "construction. Proves the tool layer is CONSISTENT with "
                       "the stored gold; NOT verification -- it cannot see a "
                       "wrong alias list, and recall is invisible to it."),
            "rows": rows}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", default="data/halbench_panel.jsonl",
                    help="item panel (default: French-primary natural panel; "
                         "relative paths also resolve against this script's "
                         "directory)")
    ap.add_argument("--model", choices=sorted(MODELS), default=None)
    ap.add_argument("--refs", choices=["on", "off"], default="on")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--per-family", type=int, default=5)
    ap.add_argument("--per-level", type=int, default=None,
                    help="sample N items per oracle_steps level (L1/L2/L3) "
                         "instead of per family. Excludes unscorable Class-H "
                         "items and budget_infeasible items.")
    ap.add_argument("--manifest", default=None,
                    help="fixed JSON eval manifest produced by "
                         "make_eval_manifest.py; preserves item order, uses its "
                         "paired feasible subset for --refs off, and "
                         "overrides dynamic --per-level/--per-family sampling")
    ap.add_argument("--all", action="store_true",
                    help="run every scorable Class-O item in the panel (263), "
                         "excluding the ranking families topk_labs/topk_authors, "
                         "which score_item cannot score. Same selection as the "
                         "other runners' --all.")
    ap.add_argument("--levels", default="L1,L2,L3")
    ap.add_argument("--strategy", choices=["stratified", "cheapest"],
                    default="stratified",
                    help="stratified spans the difficulty range; cheapest is "
                         "biased easy and kept only for reproducibility")
    ap.add_argument("--max-api-calls", type=int, default=None,
                    help="flat per-item budget, overriding the per-item policy.")
    ap.add_argument("--budget-k", type=int, default=budget.K,
                    help=f"budget = clamp(k * oracle_n_api_calls, "
                         f"{budget.FLOOR}, ceiling[oracle_steps]). Default {budget.K}.")
    ap.add_argument("--uncensored", action="store_true",
                    help="lift the budget cap entirely. A hard cap right-censors "
                         "the cost distribution -- an episode that needed 32 "
                         "requests and one that needed 300 record identically. "
                         "Run this on a SMALL sample to recover the true tail.")
    ap.add_argument("--cache", choices=["live", "replay"], default="live",
                    help="live (default) bypasses the disk cache entirely")
    ap.add_argument("--base-url", default=None,
                    help="override the model's endpoint, e.g. a remote "
                         "OpenAI-compatible provider: --base-url "
                         "\"$DEEPSEEK_BASE_URL\".")
    ap.add_argument("--served-name", default=None,
                    help="override the served model id (the string the provider "
                         "expects), without editing MODELS.")
    ap.add_argument("--lang", choices=["en", "fr"], default="fr",
                    help="question/system-prompt language; the benchmark is French-primary")
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--oracle-check", action="store_true",
                    help="re-run stored single-query oracles (L1 count/collab only); "
                         "chain (L2/L3) and rank-scoped items are not supported")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: outputs/eval next to "
                         "this script)")
    args = ap.parse_args()

    # Set BEFORE anything queries HAL. Checked inside hal.raw_search, so it
    # reaches generate.py's import-time-bound reference too.
    hal.FORCE_LIVE = (args.cache == "live")

    meta, items = load_panel(resolve_path(args.panel))
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    manifest = None
    if args.all and args.manifest:
        ap.error("--all and --manifest are mutually exclusive")
    if args.all:
        sl = select_all_scorable(items)
        slice_desc = (f"all scorable Class-O items ({len(sl)}), ranking "
                      f"families excluded")
    elif args.manifest:
        from halbench.panel.make_eval_manifest import load_eval_manifest
        manifest, sl = load_eval_manifest(
            resolve_path(args.manifest), items, refs=args.refs)
        slice_desc = (f"fixed manifest {args.manifest} "
                      f"({manifest['manifest_id']}), refs-{args.refs}")
    elif args.per_level:
        levels = tuple(x.strip() for x in args.levels.split(",") if x.strip())
        sl = pick_by_level(items, args.per_level, levels)
        slice_desc = f"{args.per_level} per level {levels}"
    else:
        sl = pick_slice(items, fams, args.per_family, args.strategy)
        slice_desc = f"{args.strategy}, up to {args.per_family} per family"

    if args.cache != "live":
        print("\n*** --cache replay: responses may come from the gold-generation "
              "cache, so an agent can be handed the oracle's own result set. "
              "This run is harness debugging, NOT a benchmark result. ***\n")
    print(f"panel {args.panel}: {len(items)} items")
    print(f"cache policy: {args.cache.upper()}"
          f"{' (hal.FORCE_LIVE=True)' if hal.FORCE_LIVE else ''}")
    print(f"slice: {len(sl)} items, {slice_desc}")
    for it in sl:
        s = it.get("slots") or {}
        print(f"  [{it.get('oracle_steps','--')}] {it['item_id']:<56} "
              f"{it['family']:<20} "
              f"gold={len(it['gold_docids']):>4} forms={s.get('n_venue_forms') or 0:>5} "
              f"oracle={it['n_api_calls']:<3} budget={budget.budget_for(it)}")

    out_dir = Path(args.out_dir) if args.out_dir else OUTPUTS_DIR / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = date.today().isoformat()

    if args.oracle_check:
        rep = oracle_check(sl)
        print(f"\noracle self-check: {rep['n_ok']}/{rep['n_items']} reproduce gold")
        for r in rep["rows"]:
            flag = "ok  " if r["ok"] else "FAIL"
            detail = (r["error"] if r.get("error")
                      else f"gold={r['gold_n']} pred={r['pred_n']}")
            print(f"  {flag} {r['item_id']:<56} {detail}")
        p = out_dir / f"oracle_check_5fam_{stamp}.json"
        p.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
        print(f"wrote {p}")
        return 0 if rep["all_ok"] else 1

    if args.model is None:
        ap.error("--model is required unless --oracle-check is given")

    from halbench.agent.harness import (
        MAX_API_CALLS,
        RateLimiter,
        make_client,
        probe_tool_calling,
        run_item,
        trace_to_json,
    )

    cfg = MODELS[args.model]
    # Remote-API models carry their own base_url + api-key env var + rate limit;
    # local llama.cpp models use the default localhost URL and no key.
    base = args.base_url or cfg.get("base_url")
    key = os.environ.get(cfg["api_key_env"], "") if cfg.get("api_key_env") else "none"
    if cfg.get("api_key_env") and not key:
        ap.error(f"--model {args.model} needs ${cfg['api_key_env']} in the "
                 f"environment (the API key is not set)")
    client = make_client(base, key) if base else make_client(api_key=key)
    rl = cfg.get("rate_limit")
    rate_limiter = RateLimiter(tpm=rl.get("tpm"), rpm=rl.get("rpm")) if rl else None
    if rate_limiter:
        print(f"rate limiter: {rl['tpm']:,} tok/min, {rl['rpm']} req/min "
              f"(proactive bucket + 429 backoff)")
    served, extra = (args.served_name or cfg["served_name"]), cfg.get("extra_body")
    # Per-model sampling override (thinking-mode models need their own temp/top_p);
    # falls back to the shared SAMPLING for the instruct models.
    samp = cfg.get("sampling", SAMPLING)
    # Per item, not global. A flat ceiling was measured to be deciding scores
    # rather than measuring them and would make L3 loop items infeasible by
    # construction. --max-api-calls still pins a flat budget; --uncensored lifts
    # the cap entirely for a sample, so the cost distribution is not right-
    # censored at the ceiling.
    flat_budget = args.max_api_calls
    def budget_for(item):
        if args.uncensored:
            return None
        if flat_budget:
            return flat_budget
        return budget.budget_for(item, k=args.budget_k)

    print(f"\nprobing tool calling: {args.model} ({cfg['params']})")
    probe = probe_tool_calling(client, served, samp, extra)
    print("  " + json.dumps(probe, ensure_ascii=False)[:500])
    if not probe.get("ok"):
        print("\nTOOL CALLING IS BROKEN FOR THIS MODEL/SERVER -- a serving or "
              "chat-template fault, not a benchmark result. Check --jinja.")
        return 2
    if args.probe_only:
        return 0

    sp = system_prompt(meta, sl[0]["system_prompt_id"], args.lang)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    refs_on = args.refs == "on"
    run_id = f"{args.model}-refs{args.refs}-{args.cache}-{stamp}"

    scores_by_seed: dict[int, list[Score]] = {}
    per_seed: dict[str, Any] = {}
    traces_path = out_dir / f"traces_{run_id}.jsonl"
    tf = traces_path.open("w", encoding="utf-8")

    for seed in seeds:
        rows: list[dict[str, Any]] = []
        seed_scores: list[Score] = []
        pol = ("UNCENSORED (no cap)" if args.uncensored
               else (f"flat {flat_budget}" if flat_budget
                     else f"per-item, k={args.budget_k}"))
        print(f"\n=== seed {seed} | refs {args.refs} | budget {pol} ===")
        for n, it in enumerate(sl, 1):
            item_budget = budget_for(it)
            trace, rec = run_item(client, served, it, sp, refs=refs_on,
                                  run_id=run_id, seed=seed, lang=args.lang,
                                  max_api_calls=item_budget, sampling=samp,
                                  extra_body=extra, rate_limiter=rate_limiter)
            rec["score"] = score_item(it, rec["answer"])
            # An episode that never SUBMITTED -- because it blew the API budget,
            # hit the turn limit, exhausted context or crashed -- is a failure,
            # whatever its partial answer happens to match. harness relabels the
            # outcome but score_item never sees it, so a budget-blown episode
            # could otherwise reach the headline as a clean solve. This is the
            # enforcement `budget_semantics` below claims ("exceeding the
            # budget ... is a failure").
            if rec["outcome"] != "submitted" and rec["score"].get("solved"):
                rec["score"]["solved"] = False
                rec["score"]["invalidated_by_outcome"] = rec["outcome"]
            rec["oracle_n_api_calls"] = it["n_api_calls"]
            rec["oracle_steps"] = it.get("oracle_steps")
            rec["api_budget"] = item_budget
            # Reported ALONGSIDE accuracy, never instead of it. An agent that
            # solves an item in 40 requests where the oracle needs 4 has not
            # done the same thing as one that solved it in 5.
            rec["cost_regret"] = budget.cost_regret(rec["n_api_calls"],
                                                    it["n_api_calls"])
            rec["budget_censored"] = (item_budget is not None
                                      and rec["n_api_calls"] >= item_budget)
            # Diagnostic only. If an episode never submitted, did its prose
            # nonetheless contain the answer (e.g. every gold docid listed in a
            # markdown report)? Never folded into
            # `solved` -- the strict metric stays strict -- but without this the
            # cross-model gap silently conflates protocol adherence with skill.
            if rec["outcome"] == "no_submission":
                rec["prose_diagnostic"] = _prose_diagnostic(it, rec["final_text"])
            rows.append(rec)
            seed_scores.append(score_set(it["item_id"], set(it["gold_docids"]),
                                         set(trace.predicted_docids)))
            tf.write(json.dumps(trace_to_json(trace), ensure_ascii=False,
                                default=str) + "\n")
            tf.flush()
            print(f"  [{n}/{len(sl)}] {it['family']:<16} "
                  f"{rec['outcome']:<21} solved={rec['score']['solved']} "
                  f"api={rec['n_api_calls']}/{item_budget or 'inf'} "
                  f"(oracle {it['n_api_calls']}, regret "
                  f"{rec['cost_regret']}x) {rec['wall_time_s']}s")
        scores_by_seed[seed] = seed_scores
        per_seed[str(seed)] = {"summary": summarise(rows), "items": rows}
    tf.close()

    report: dict[str, Any] = {
        "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "oracle_rederivation_date": stamp,
        "cache_policy": args.cache,
        "live_api": hal.FORCE_LIVE,
        # replay reads responses captured at gold-generation time. An agent that
        # reconstructs the oracle's filters then gets the gold set back from disk,
        # drift-free. Useful for harness
        # debugging, never a benchmark result, so the report says so in-band.
        "headline_valid": args.cache == "live",
        "api_budget_per_item": ("uncensored" if args.uncensored
                                else (flat_budget or "per-item")),
        "budget_policy": (None if args.uncensored or flat_budget
                          else budget.describe(k=args.budget_k)),
        "uncensored": bool(args.uncensored),
        "slice_policy": slice_desc,
        "budget_semantics": ("real HAL HTTP requests; reference-file lookups and "
                             "submit_answer cost 0; exceeding the budget is "
                             "recorded as api_budget_exceeded and is a failure"),
        "model": {"key": args.model, **cfg},
        "quantization": "Q4_K_M",
        "sampling": samp,
        "refs": args.refs,
        "panel": args.panel,
        "panel_meta": {"anchor": meta["anchor"],
                       "venue_policy": meta["venue_policy"],
                       "ref_versions": meta["ref_versions"]},
        "slice": {"families": fams, "per_family": args.per_family,
                  "strategy": args.strategy,
                  "all_scorable": bool(args.all),
                  "item_ids": [i["item_id"] for i in sl],
                  "excluded_venues": sorted(BAD_VENUES),
                  "manifest": manifest},
        "seeds": seeds,
        "by_seed": per_seed,
        "total_hal_api_calls_process": hal.api_calls(),
    }
    if len(seeds) > 1:
        report["rerun_variance"] = rerun_variance(scores_by_seed)

    p = out_dir / f"eval_{run_id}.json"
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))

    for seed, blk in per_seed.items():
        s = blk["summary"]
        print(f"\nseed {seed}: solved={s['headline_solved']} over "
              f"{s['headline_n_items']} items (negatives "
              f"{s['negative_controls_passed']} of {s['negative_controls_n']}, "
              f"reported separately)")
        print(f"  per family: {s['solved_by_family']}")
        print(f"  outcomes: {s['outcomes']} | over budget: {s['n_over_budget']}")
        print(f"  API calls: {s['api_calls_per_item']}")
    print(f"\nlive HAL requests this process: {hal.api_calls()}")
    print(f"wrote {p}\nwrote {traces_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
