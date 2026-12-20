"""Scoring.

Every score is computed on DOCID SETS. The derived count is reported alongside,
never in place of, the set metrics -- because exact-count accuracy is a lossy
summary that hides whether a near-miss was the agent's fault or the oracle's.

The symmetric difference is not diagnostic output you look at when something
goes wrong. It is the primary artifact. Read it when auditing a panel and you
will find oracle bugs; skip it and you will ship them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

COMPARISON_SCORING_VERSION = "period-count-order"


@dataclass
class Score:
    item_id: str
    exact_set_match: bool
    precision: float
    recall: float
    f1: float

    gold_n: int
    pred_n: int
    count_exact: bool          # did the agent's *reported number* match?
    count_abs_error: int

    missing: list[str]         # in gold, not predicted -> agent under-recalled
    spurious: list[str]        # predicted, not in gold -> agent erred OR
                               #   the oracle under-recalled. AUDIT THESE.

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def score_set(item_id: str, gold: set[str], pred: set[str],
              reported_count: int | None = None) -> Score:
    tp = len(gold & pred)
    if not gold and not pred:
        # Negative-control items have gold = the empty set by construction. The
        # usual formulas give precision = recall = f1 = 0 for a CORRECT empty
        # answer, which would report a right answer as maximally wrong. An empty
        # prediction against empty gold is a perfect match; an inhabited
        # prediction against empty gold is pure precision failure.
        precision = recall = f1 = 1.0
    else:
        precision = tp / len(pred) if pred else 0.0
        recall = tp / len(gold) if gold else (1.0 if not pred else 0.0)
        f1 = ((2 * precision * recall / (precision + recall))
              if (precision + recall) else 0.0)

    rc = reported_count if reported_count is not None else len(pred)
    return Score(
        item_id=item_id,
        exact_set_match=(gold == pred),
        precision=precision,
        recall=recall,
        f1=f1,
        gold_n=len(gold),
        pred_n=len(pred),
        count_exact=(rc == len(gold)),
        count_abs_error=abs(rc - len(gold)),
        missing=sorted(gold - pred),
        spurious=sorted(pred - gold),
    )


def score_ratio(item_id: str, gold_num: set[str], gold_den: set[str],
                pred_ratio: float, tol: float = 0.01) -> dict[str, Any]:
    gold_ratio = len(gold_num) / len(gold_den) if gold_den else 0.0
    return {
        "item_id": item_id,
        "gold_ratio": gold_ratio,
        "pred_ratio": pred_ratio,
        "within_tol": abs(gold_ratio - pred_ratio) <= tol,
        "abs_error": abs(gold_ratio - pred_ratio),
        "gold_num_n": len(gold_num),
        "gold_den_n": len(gold_den),
    }


def _norm_label(s: Any) -> str | None:
    """Normalise a side label before comparing it.

    MEASURED NECESSITY, not defensive coding. The rendered question writes year
    windows with an EN DASH ("in 2020-2024 than in 2015-2019", U+2013) while
    gold_derived.label_a/label_b carry an ASCII hyphen. An agent that copies the
    label out of the question -- the obvious, correct thing to do -- therefore
    fails exact string equality while being right about the answer. Measured on
    cmpwin-cedric-iwcmc: n_a and n_b both exact, winner semantically correct,
    scored wrong purely on U+2013 vs U+002D.

    A scorer that punishes the question's own punctuation is measuring itself.
    """
    if s is None:
        return None
    t = str(s).strip().casefold()
    for dash in ("–", "—", "−", "‒"):   # en/em/minus/figure
        t = t.replace(dash, "-")
    return " ".join(t.split())


def score_comparison(item_id: str, gold_derived: dict[str, Any],
                     pred_n_a: int | None, pred_n_b: int | None,
                     pred_winner: str | None, *,
                     allow_swapped_counts: bool = False) -> dict[str, Any]:
    """Score a two-sided item on the quantities the question actually asks for.

    NOT on len(gold_docids). For a comparison, gold_docids is the UNION of both
    sides -- the item's own gold_derived.caveat says so -- and no question asks
    for the size of that union. Running score_set's count_exact against it
    compares the agent's answer to a number nobody requested, which is worse
    than not scoring at all because it looks like a score.

    The winner is the primary metric: it is what the question asks ("say which
    period is higher") and it is what drift can silently invert, since the
    shipped margins go down to |delta| = 5.

    Period comparisons allow either count order when the named winning
    period is correct: the evaluated questions and stored references used
    different orders, while the tool described only a "first" and "second"
    side. Side letters alone cannot disambiguate a reversed answer.
    Laboratory comparisons retain fixed ordering.
    """
    gold_a, gold_b = gold_derived.get("n_a"), gold_derived.get("n_b")
    gold_winner = gold_derived.get("winner")
    gold_delta = gold_derived.get("delta")

    pred_delta = (pred_n_b - pred_n_a
                  if pred_n_a is not None and pred_n_b is not None else None)
    # Accept the winner either as the label or as the side letter, since "a"/"b"
    # is an equally unambiguous way to name the higher side.
    gw, pw = _norm_label(gold_winner), _norm_label(pred_winner)
    side = None
    if gold_a is not None and gold_b is not None:
        side = "a" if gold_a > gold_b else ("b" if gold_b > gold_a else None)
    winner_ok = pw is not None and (
        pw == gw
        or (side is not None and pw in {side, f"side {side}", f"label_{side}"})
    )
    counts_swapped = bool(
        allow_swapped_counts and gw is not None and pw == gw
        and gold_a is not None and gold_b is not None and gold_a != gold_b
        and pred_n_a == gold_b and pred_n_b == gold_a
    )
    aligned_a, aligned_b = ((pred_n_b, pred_n_a) if counts_swapped
                            else (pred_n_a, pred_n_b))
    n_a_exact = gold_a is not None and aligned_a == gold_a
    n_b_exact = gold_b is not None and aligned_b == gold_b

    return {
        "item_id": item_id,
        "scoring_version": COMPARISON_SCORING_VERSION,
        "winner_correct": bool(winner_ok),
        "winner_match_was_normalised": bool(
            winner_ok and pred_winner != gold_winner),
        # Guard the Nones. With gold_a/gold_b absent, `None == None` is True and
        # a bare {"winner": ...} with no counts and no docids scores solved.
        # Not exploitable in the shipped panel (every compare item carries
        # n_a/n_b, and there are no ties), but it is one generator change away
        # from being a coin-flip solve.
        "both_counts_exact": bool(n_a_exact and n_b_exact),
        "n_a_exact": bool(n_a_exact),
        "n_b_exact": bool(n_b_exact),
        "counts_matched_in_swapped_order": counts_swapped,
        "gold_n_a": gold_a, "gold_n_b": gold_b,
        "pred_n_a": pred_n_a, "pred_n_b": pred_n_b,
        "aligned_pred_n_a": aligned_a, "aligned_pred_n_b": aligned_b,
        "gold_winner": gold_winner, "pred_winner": pred_winner,
        "gold_delta": gold_delta, "pred_delta": pred_delta,
        "aligned_pred_delta": (aligned_b - aligned_a
                               if aligned_a is not None and aligned_b is not None
                               else None),
        # How close the item is to being inverted by drift. Small |delta| means
        # a correct winner today is not evidence of a correct winner next month.
        "gold_abs_delta": abs(gold_delta) if gold_delta is not None else None,
    }


# ---------------------------------------------------------------------------
# Reliability
# ---------------------------------------------------------------------------


def rerun_variance(scores_by_seed: dict[int, list[Score]]) -> dict[str, float]:
    """Same agent, same items, different seeds, ideally same day.

    Run this BEFORE comparing any two agents. If the spread here approaches the
    gap between your weak and strong baselines, the benchmark does not
    discriminate and no amount of extra items will fix it.
    """
    import statistics

    per_seed = {s: sum(x.exact_set_match for x in v) / len(v)
                for s, v in scores_by_seed.items() if v}
    vals = list(per_seed.values())
    return {
        "per_seed_accuracy": per_seed,
        "mean": statistics.mean(vals),
        "stdev": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "spread_pp": (max(vals) - min(vals)) * 100 if vals else 0.0,
    }
