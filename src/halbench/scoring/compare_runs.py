#!/usr/bin/env python3
"""Paired significance testing across eval runs.

WHY PAIRED. Two conditions are run over THE SAME items, so comparing two
independent headline rates throws away the pairing and inflates the variance by
item difficulty. Two models typically agree on most items and the delta rides
on a handful of discordant ones; an unpaired binomial interval hides that the
real question is about those items.

WHAT IT REPORTS
  * per-condition solve rate with a bootstrap CI over ITEMS
  * the paired delta, its bootstrap CI, and a sign-flip permutation p-value
  * McNemar's exact test when each condition has a single observation per item
  * protocol-vs-skill decomposition: an unsolved item that never submitted is a
    different failure from one that submitted a wrong answer
  * a NOISE FLOOR from items whose question text is byte-identical across the
    two panels -- run-to-run flips on identical input, which is the only honest
    yardstick for "is this effect bigger than noise"

    uv run python -m halbench.scoring.compare_runs \
        --a outputs/eval/eval_<run-A>.json \
        --b outputs/eval/eval_<run-B>.json \
        --label-a A --label-b B
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from math import comb, sqrt

RNG = random.Random(20260910)      # pinned: a p-value must not move between runs
N_BOOT = 20000
N_PERM = 20000


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load(paths: list[str], strict_outcome: bool = True) -> dict:
    """item_id -> {"obs": [bool...], "family":, "level":, "outcomes": [...]}.

    `strict_outcome` re-applies the rule that an episode which never submitted
    is a failure. Runs produced before that fix stored solved=True for some
    budget-blown episodes, so applying it HERE is what makes an old report
    comparable with a new one instead of silently mixing two scoring rules.
    """
    out: dict[str, dict] = {}
    for p in paths:
        d = json.load(open(p))
        for _seed, blk in d["by_seed"].items():
            for r in blk["items"]:
                sv = r["score"].get("solved")
                if sv is None:
                    continue
                if strict_outcome and r.get("outcome") != "submitted":
                    sv = False
                e = out.setdefault(r["item_id"], {
                    "obs": [], "outcomes": [],
                    "family": r["family"],
                    "level": r.get("oracle_steps")})
                e["obs"].append(bool(sv))
                e["outcomes"].append(r.get("outcome"))
    return out


def rate(e: dict) -> float:
    return sum(e["obs"]) / len(e["obs"])


# ---------------------------------------------------------------------------
# Statistics (no scipy: bootstrap + exact/permutation, dependency-free)
# ---------------------------------------------------------------------------

def boot_ci(vals: list[float], n=N_BOOT, alpha=0.05) -> tuple[float, float]:
    if not vals:
        return (float("nan"), float("nan"))
    n_v = len(vals)
    means = []
    for _ in range(n):
        means.append(sum(vals[RNG.randrange(n_v)] for _ in range(n_v)) / n_v)
    means.sort()
    return (means[int(alpha / 2 * n)], means[int((1 - alpha / 2) * n)])


def perm_p(diffs: list[float], n=N_PERM) -> float:
    """Two-sided sign-flip permutation test on paired differences.

    Under the null the two conditions are exchangeable within an item, so the
    sign of each per-item difference is a fair coin. Exact in spirit, needs no
    distributional assumption, and unlike a t-test it does not care that the
    per-item differences are discrete and heavily zero-inflated (which they are:
    most items are solved-by-both or failed-by-both).
    """
    nz = [d for d in diffs if d != 0]
    if not nz:
        return 1.0
    obs = abs(sum(nz) / len(diffs))
    hits = 0
    for _ in range(n):
        s = sum(d if RNG.random() < 0.5 else -d for d in nz)
        if abs(s / len(diffs)) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (n + 1)


def mcnemar_exact(a_only: int, b_only: int) -> float:
    m = a_only + b_only
    if m == 0:
        return 1.0
    k = min(a_only, b_only)
    return min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m)


# ---------------------------------------------------------------------------

def decompose(e: dict) -> str:
    """Why this item was not solved: protocol or skill."""
    if rate(e) > 0:
        return "solved"
    return ("skill" if all(o == "submitted" for o in e["outcomes"])
            else "protocol")


def block(A, B, keys, la, lb, title, panel_pair=None):
    keys = [k for k in keys if k in A and k in B]
    if not keys:
        print(f"\n{title}: no shared items"); return
    ra = [rate(A[k]) for k in keys]
    rb = [rate(B[k]) for k in keys]
    d = [x - y for x, y in zip(ra, rb)]
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    lo, hi = boot_ci(d)
    p = perm_p(d)

    print(f"\n{title}  (n={len(keys)} paired items)")
    print(f"  {la:<14} {ma:.4f}   {lb:<14} {mb:.4f}")
    print(f"  paired delta   {ma - mb:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]"
          f"   permutation p = {p:.4f}")

    # McNemar only when each side has exactly one observation per item -- with
    # several seeds the per-item value is a rate, not a binary, and the
    # discordant-pair count is no longer defined.
    if all(len(A[k]["obs"]) == 1 and len(B[k]["obs"]) == 1 for k in keys):
        ao = sum(1 for k in keys if A[k]["obs"][0] and not B[k]["obs"][0])
        bo = sum(1 for k in keys if B[k]["obs"][0] and not A[k]["obs"][0])
        print(f"  McNemar exact: {la}-only={ao}  {lb}-only={bo}  "
              f"p = {mcnemar_exact(ao, bo):.4f}")
    else:
        na = max(len(A[k]["obs"]) for k in keys)
        nb = max(len(B[k]["obs"]) for k in keys)
        print(f"  (per-item rates over up to {na}/{nb} observations; "
              f"McNemar not applicable)")

    for lbl, S in ((la, A), (lb, B)):
        c = {"solved": 0, "protocol": 0, "skill": 0}
        for k in keys:
            c[decompose(S[k])] += 1
        print(f"  {lbl:<14} solved={c['solved']:<3} "
              f"unsolved-protocol={c['protocol']:<3} unsolved-skill={c['skill']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="comma-separated eval json(s)")
    ap.add_argument("--b", required=True, help="comma-separated eval json(s)")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--panel-a", default=None,
                    help="panel for --a; with --panel-b, splits the report by "
                         "whether the question text actually differs")
    ap.add_argument("--panel-b", default=None)
    ap.add_argument("--no-strict-outcome", action="store_true",
                    help="score non-submitted episodes as their stored value "
                         "(reproduces pre-fix reports; not a benchmark mode)")
    ap.add_argument("--by-level", action="store_true")
    ap.add_argument("--by-family", action="store_true")
    a = ap.parse_args()

    strict = not a.no_strict_outcome
    A = load(a.a.split(","), strict)
    B = load(a.b.split(","), strict)
    la, lb = a.label_a, a.label_b

    neg = {k for k in A if A[k]["family"] == "negative"}
    keys = sorted(set(A) & set(B) - neg)
    print(f"strict_outcome={strict} "
          f"(non-submitted episodes scored as failures)")
    block(A, B, keys, la, lb, "HEADLINE (negative controls excluded)")

    if neg:
        nk = sorted(neg & set(B))
        print(f"\nnegative controls (reported apart: answering 'none' to "
              f"everything passes them)  n={len(nk)}")
        print(f"  {la}: {sum(rate(A[k]) for k in nk):.1f}/{len(nk)}   "
              f"{lb}: {sum(rate(B[k]) for k in nk):.1f}/{len(nk)}")

    if a.by_level:
        for lv in ("L1", "L2", "L3"):
            block(A, B, [k for k in keys if A[k]["level"] == lv], la, lb,
                  f"LEVEL {lv}")

    if a.by_family:
        for f in sorted({A[k]["family"] for k in keys}):
            block(A, B, [k for k in keys if A[k]["family"] == f], la, lb,
                  f"FAMILY {f}")

    # The noise floor. Items whose question is byte-identical across the two
    # panels cannot show a phrasing effect, so any flip on them is pure
    # run-to-run variance -- the yardstick every other delta must clear.
    if a.panel_a and a.panel_b:
        from halbench.core.panel_io import load_panel
        _, ia = load_panel(a.panel_a)
        _, ib = load_panel(a.panel_b)
        qa = {i["item_id"]: i.get("question_en") for i in ia}
        qb = {i["item_id"]: i.get("question_en") for i in ib}
        same = [k for k in keys if qa.get(k) == qb.get(k)]
        diff = [k for k in keys if k in qa and k in qb and qa[k] != qb[k]]
        block(A, B, same, la, lb,
              "NOISE FLOOR -- identical question text (any delta here is noise)")
        block(A, B, diff, la, lb, "REWORDED items only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
