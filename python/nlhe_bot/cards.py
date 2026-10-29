"""Hand-class (169) and combo (1326) indexing shared by preflop tables, ranges and push/fold.

Class index = a*13 + b on the 13x13 grid (rank 12 = ace):
  a == b -> pocket pair,  a > b -> suited (a = high rank),  a < b -> offsuit (b = high rank).
"""
from __future__ import annotations

import itertools

from ._core_py import RANK_CHARS, card_from_str, card_to_str  # noqa: F401  (re-export)

COMBOS = [(a, b) for a, b in itertools.combinations(range(52), 2)]  # (lo, hi) ids, 1326
COMBO_INDEX = {c: i for i, c in enumerate(COMBOS)}


def class_of(c1: int, c2: int) -> int:
    r1, r2 = c1 >> 2, c2 >> 2
    hi, lo = max(r1, r2), min(r1, r2)
    if r1 == r2:
        return hi * 13 + hi
    if (c1 & 3) == (c2 & 3):
        return hi * 13 + lo
    return lo * 13 + hi


def class_name(idx: int) -> str:
    a, b = divmod(idx, 13)
    if a == b:
        return RANK_CHARS[a] * 2
    if a > b:
        return RANK_CHARS[a] + RANK_CHARS[b] + "s"
    return RANK_CHARS[b] + RANK_CHARS[a] + "o"


def class_from_name(name: str) -> int:
    hi, lo = RANK_CHARS.index(name[0]), RANK_CHARS.index(name[1])
    if hi == lo:
        return hi * 13 + hi
    return hi * 13 + lo if name[2] == "s" else lo * 13 + hi


def class_combos(idx: int):
    a, b = divmod(idx, 13)
    if a == b:
        cards = [a * 4 + s for s in range(4)]
        return list(itertools.combinations(cards, 2))
    hi, lo = (a, b) if a > b else (b, a)
    if a > b:
        return [(lo * 4 + s, hi * 4 + s) for s in range(4)]
    return [(lo * 4 + s1, hi * 4 + s2) for s1 in range(4) for s2 in range(4) if s1 != s2]


CLASS_OF_COMBO = [class_of(a, b) for a, b in COMBOS]
CLASS_WEIGHT = [6 if a == b else (4 if a > b else 12) for a, b in (divmod(i, 13) for i in range(169))]
