"""Preregistered temporal regimes for the HALBench Class-O panel."""

from __future__ import annotations

import hashlib
from typing import Any, Iterable

# Keep the wide historical window for continuity, but do not let it define the
# panel. Five-year windows move through the archive and include one deliberately
# cutoff-sensitive condition ending in 2026.
O_WINDOWS: tuple[tuple[int, int], ...] = (
    (2015, 2024),
    (2015, 2019),
    (2016, 2020),
    (2017, 2021),
    (2019, 2023),
    (2020, 2024),
    (2021, 2025),
    (2022, 2026),
    (2016, 2025),
)

# Equal-length, adjacent comparisons. The last pair includes a partial 2026:
# the system prompt's 1 August 2026 deposit anchor remains authoritative.
CROSS_PERIODS: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
    ((2015, 2019), (2020, 2024)),
    ((2016, 2020), (2021, 2025)),
    ((2017, 2021), (2022, 2026)),
)

WIDE_WINDOW = (2015, 2024)
CUTOFF_YEAR = 2026


def choose(values: Iterable[Any], *parts: object) -> Any:
    """Stable score-independent assignment across a finite temporal grid."""
    options = tuple(values)
    if not options:
        raise ValueError("cannot choose from an empty temporal grid")
    payload = "\0".join(str(part) for part in parts)
    rank = int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], 16)
    return options[rank % len(options)]


def ordered(values: Iterable[Any], *parts: object) -> tuple[Any, ...]:
    """Stable rotation that tries every regime without favouring the first."""
    options = tuple(values)
    if not options:
        return ()
    first = options.index(choose(options, *parts))
    return options[first:] + options[:first]


def signature(item: dict[str, Any]) -> str:
    """Canonical user-visible time condition for diversity accounting."""
    slots = item.get("slots") or {}
    wa, wb = slots.get("window_a"), slots.get("window_b")
    if wa and wb:
        return f"compare:{wa[0]}-{wa[1]}|{wb[0]}-{wb[1]}"
    earlier, recent = slots.get("earlier"), slots.get("recent")
    if earlier and recent:
        return f"cross:{earlier[0]}-{earlier[1]}|{recent[0]}-{recent[1]}"
    if slots.get("year") is not None:
        return f"year:{slots['year']}"
    if slots.get("y0") is not None and slots.get("y1") is not None:
        return f"window:{slots['y0']}-{slots['y1']}"
    return "n/a"


def includes_year(item: dict[str, Any], year: int) -> bool:
    sig = signature(item)
    return bool(sig != "n/a" and str(year) in sig)


def is_legacy_h_source(item: dict[str, Any]) -> bool:
    """Keep deferred Class-H pools stable while Class O gains new windows."""
    return signature(item) in {
        "window:2015-2024", "window:2015-2019", "window:2020-2024",
        "cross:2015-2019|2020-2024",
        "compare:2015-2019|2020-2024",
        "year:2023", "year:2024", "year:2025", "n/a",
    }
