"""How many times must the agent look at a result before it knows what to ask?

This is `oracle_steps`, and it exists because the cost-based difficulty label
does not measure difficulty. That label is

    difficulty = n_api_calls + 2 * n_ref_joins        (generate.difficulty)

and n_api_calls is dominated by how many spelling variants a conference has,
because a venue name expands into hundreds of surface forms that must be sent in
byte-budget batches. So it grades ICASSP (718 forms) as harder than a question
requiring actual multi-step reasoning, and it produces 612 hard / 34 medium /
0 easy -- a measure with no discriminative power left.

THE LEVELS.

  L1  One shot. Every filter is readable from the question (plus the shipped
      reference files). One request, possibly sent in batches. Batching is not
      a step: the agent knows every batch before it sends the first.

  L2  One result-dependent step. Some query's RESULT becomes a later query's
      FILTER, and that intermediate value appears nowhere in the question.
      "Find the most prolific author, then query that author."

  L3  Loop of data-dependent length. The agent walks a list whose length is a
      property of the data, doing something per element. The number of steps is
      not derivable from the question.

DERIVED FROM THE RECIPE, NEVER FROM A MODEL. A pilot cannot set difficulty: if
`oracle_steps` were assigned by watching an agent, then "hard" would mean "this
model failed", the label would move whenever the model did, and any claim that
L3 items discriminate would be circular. The level is a structural property of
the oracle recipe and is computable with no network and no LLM.

FAILING LOUD IS THE POINT. An unrecognised oracle shape raises. The cheap
alternative -- default to L1 -- would silently mislabel exactly the new L2/L3
families this field exists to track, and the panel would go on reporting 100% L1
while containing loop items.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

L1, L2, L3 = "L1", "L2", "L3"
LEVELS = (L1, L2, L3)

# Flat oracle shapes and the filter lists each one carries. Every filter in
# these is a literal string frozen at generation time; none is produced by an
# earlier query. This mapping IS the L1 claim, written down so it can be
# checked rather than assumed.
FLAT_KINDS: dict[str, tuple[str, ...]] = {
    "single":     ("fq",),
    "difference": ("fq_minuend", "fq_subtrahend"),
    "ratio":      ("fq_denominator",),
    "comparison": ("fq_a", "fq_b"),
}

# An unresolved slot in a filter string would mean the value is filled in later,
# i.e. from a result -- which would make the recipe L2 whatever its `kind` says.
_PLACEHOLDER = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*\}|<[A-Z_]+>")


class UnknownOracleShape(ValueError):
    """The recipe is not a shape this classifier can reason about."""


def _flat_filters(oracle: dict[str, Any]) -> list[str]:
    keys = FLAT_KINDS[oracle["kind"]]
    missing = [k for k in keys if k not in oracle]
    if missing:
        raise UnknownOracleShape(
            f"oracle kind {oracle['kind']!r} is missing {missing}")
    out: list[str] = []
    for k in keys:
        out.extend(oracle[k])
    return out


def classify(item: dict[str, Any]) -> str:
    """The oracle_steps level of one item, from its recipe alone."""
    oracle = item.get("oracle") or {}
    kind = oracle.get("kind")

    # Future chained recipes declare their own structure. A step that consumes a
    # value an earlier step produced is the definition of result-dependence; a
    # step whose repetition count comes from the data is the definition of a
    # loop.
    # Class H levels describe construction of the HAL candidate pool only.
    # Human annotation is deliberately outside the oracle dependency depth.
    steps = oracle.get("candidate_steps", oracle.get("steps"))
    if steps is not None:
        if not isinstance(steps, list) or not steps:
            raise UnknownOracleShape("oracle.steps must be a non-empty list")
        produced: set[str] = set()
        dependent = False
        for n, step in enumerate(steps):
            if step.get("loop_over_result"):
                return L3
            if any(c in produced for c in step.get("consumes", [])):
                dependent = True
            if not step.get("produces") and n < len(steps) - 1:
                raise UnknownOracleShape(
                    f"step {n} produces nothing but is not the last step")
            if step.get("produces"):
                produced.add(step["produces"])
        return L2 if dependent else L1

    if kind not in FLAT_KINDS:
        raise UnknownOracleShape(
            f"unknown oracle kind {kind!r} on {item.get('item_id')!r}; add it to "
            f"FLAT_KINDS if it is genuinely one-shot, or give it oracle.steps")

    unresolved = [f for f in _flat_filters(oracle) if _PLACEHOLDER.search(f)]
    if unresolved:
        raise UnknownOracleShape(
            f"{item.get('item_id')!r} has kind {kind!r} but carries unresolved "
            f"filter slots {unresolved[:3]} -- a value filled in from a result "
            f"makes this at least L2, so it cannot be classified as flat")

    return L1


def histogram(items: list[dict[str, Any]]) -> dict[str, Any]:
    levels = [classify(i) for i in items]
    counts = Counter(levels)
    n = len(levels) or 1
    by_family: dict[str, dict[str, int]] = {}
    for item, lv in zip(items, levels):
        by_family.setdefault(item["family"], Counter())[lv] += 1
    return {
        "n_items": len(levels),
        "counts": {lv: counts.get(lv, 0) for lv in LEVELS},
        "pct": {lv: round(100 * counts.get(lv, 0) / n, 1) for lv in LEVELS},
        # The panel's acceptance targets, evaluated but not enforced
        # here -- validate_panel.py is where they fail the build.
        "pct_l2_plus": round(100 * (counts.get(L2, 0) + counts.get(L3, 0)) / n, 1),
        "pct_l3": round(100 * counts.get(L3, 0) / n, 1),
        "by_family": {f: dict(c) for f, c in sorted(by_family.items())},
    }


def render_histogram(h: dict[str, Any]) -> str:
    lines = [f"oracle_steps over {h['n_items']} items", ""]
    width = 46
    top = max(h["counts"].values()) or 1
    for lv in LEVELS:
        n = h["counts"][lv]
        bar = "#" * round(width * n / top)
        lines.append(f"  {lv}  {n:5d}  {h['pct'][lv]:5.1f}%  {bar}")
    lines += ["", f"  L2+ = {h['pct_l2_plus']}%   L3 = {h['pct_l3']}%", "",
              "  by family:"]
    for fam, c in h["by_family"].items():
        cell = "  ".join(f"{lv}={c.get(lv, 0)}" for lv in LEVELS if c.get(lv))
        lines.append(f"    {fam:17s} {cell}")
    return "\n".join(lines)
