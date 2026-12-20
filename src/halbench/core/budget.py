"""Per-item HAL request budgets, and the cost-regret metric.

WHY THIS IS NOT A CONSTANT. A single global ceiling of 30 requests per item
cannot work, for three measured reasons:

1. **It decides scores instead of measuring them.** Under a flat 30-request
   cap, P(solved | over budget) = 0.000 (n=24) against P(solved | in budget) =
   0.250 (n=36), and the over-budget rate is what moved between seeds (6 -> 7
   -> 13 of 23). The refs-off condition was then measuring whether a stochastic
   search converges inside 30 requests -- a race -- rather than capability.

2. **It right-censors the cost distribution.** Median agent spend in every
   refs-off seed was exactly 30. An episode that would have needed 32 requests
   and one that would have needed 300 record identically, so no cost claim is
   defensible from a capped run. `--uncensored` lifts the cap for a sample.

3. **A flat ceiling makes L3 infeasible by construction.** Loop items are
   precisely the ones whose step count is data-dependent. Giving them the same
   30 as a one-shot item turns a benchmark bug into apparent model
   difficulty.

So the budget is defined RELATIVE TO THE ORACLE, per item:

    budget(item) = clamp(K * oracle_n_api_calls, FLOOR, ceiling(oracle_steps))

K is reported in every run record, never hardcoded into a result. The oracle
reference cost is what the item actually takes when solved optimally, so K is
"how many times the oracle's cost may the agent spend before the episode is lost".
"""
from __future__ import annotations

from typing import Any

# How many times the oracle's own request cost an agent may spend. Reported with every run; changing it changes every budget,
# so it must never be silently tuned to make a number look better.
K = 5

# No item gets less than this regardless of how cheap its oracle is. An oracle
# that costs 1 request would otherwise give a budget of 5, which leaves no room
# for the structure resolution and venue discovery every question needs before
# the counting query can even be written.
#
# THE FLOOR IS PER LEVEL, and for a measured reason. k * oracle_cost is the
# wrong shape for a chain item, because the oracle's cost PRESUPPOSES knowing
# the answer path: topic_top_author's oracle is 2 requests (one facet, one
# query) only because it already knows which author to ask about. The agent has
# to discover that, and each result-dependent hop costs a round-trip the oracle
# never pays -- a cost that is roughly constant per hop and does not scale with
# the oracle's own total.
#
# Measured: Qwen3.8-27B on topicauthor-reinforcement-learning
# (oracle 2, floor 12): 8 successful requests, 0 rejected, the gold set EXACTLY
# right -- and it spent 12 of 12 and was refused once. It converged and hit the
# wall in the same episode. A budget that a correct run exhausts is measuring
# the ceiling, not the model.
#
# L1 stays at 12: L1 items with an oracle of 1 solved at 5-8 requests in the
# same run, so 12 is not binding there.
FLOOR_BY_LEVEL = {"L1": 12, "L2": 20, "L3": 30}
FLOOR = 12          # fallback when oracle_steps is absent

# Per-level ceilings. L1/L2 keep a ceiling of 30, so their numbers stay
# comparable with a flat-cap run. L3 gets its own documented, higher ceiling because its step count
# is a property of the data.
CEILING = {"L1": 30, "L2": 30, "L3": 50}
DEFAULT_CEILING = 30


def ceiling_for(oracle_steps: str | None) -> int:
    return CEILING.get(oracle_steps or "", DEFAULT_CEILING)


def floor_for(oracle_steps: str | None) -> int:
    return FLOOR_BY_LEVEL.get(oracle_steps or "", FLOOR)


def budget_for(item: dict[str, Any], k: int = K,
               floor: int | None = None) -> int:
    """The request budget for one item.

    `floor` overrides the per-level floor when given, for reproducing a run.
    """
    lv = item.get("oracle_steps")
    oracle_cost = item.get("n_api_calls")
    ceiling = ceiling_for(lv)
    fl = floor if floor is not None else floor_for(lv)
    if not oracle_cost:
        # No recorded oracle cost -- fall back to the ceiling rather than to a
        # tiny budget, so a missing field can never masquerade as model failure.
        return ceiling
    return max(fl, min(ceiling, k * int(oracle_cost)))


def cost_regret(agent_calls: int, oracle_calls: int | None) -> float | None:
    """Agent requests divided by oracle requests.

    Reported ALONGSIDE accuracy, never instead of it. An agent that solves an
    item in 40 requests where the oracle needs 4 has not done the same thing as
    one that solved it in 5, and a benchmark that reports only accuracy cannot
    tell them apart. Returns None when the oracle cost is unknown, so a missing
    denominator is visibly absent rather than silently 1.0.
    """
    if not oracle_calls:
        return None
    return round(agent_calls / oracle_calls, 3)


def describe(k: int = K, floor: int | None = None) -> dict[str, Any]:
    """The policy, for the run record. A cost number without this is unreadable."""
    return {
        "formula": "clamp(k * oracle_n_api_calls, floor[oracle_steps], "
                   "ceiling[oracle_steps])",
        "k": k,
        "floor_by_oracle_steps": dict(FLOOR_BY_LEVEL),
        "floor_override": floor,
        "ceiling_by_oracle_steps": dict(CEILING),
        "default_ceiling": DEFAULT_CEILING,
        "counted_in": ("real HAL HTTP requests; reference-file lookups and "
                       "submit_answer cost 0"),
    }
