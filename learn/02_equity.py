"""LESSON 2 - Equity: how often do I win if all the cards get dealt?

Monte Carlo: deal the remaining cards at random many times and count wins. The error
shrinks like 1/sqrt(samples), so 4x the samples buys only 2x the accuracy.

Run:  python learn/02_equity.py
Code: engine/src/equity.rs  (parallel over CPU cores with rayon)
"""
import _setup  # noqa: F401
from nlhe_bot import engine
from nlhe_bot._core_py import card_from_str as c
from nlhe_bot.cards import COMBOS


def H(s):
    return [c(s[i:i + 2]) for i in range(0, len(s), 2)]


def vs_hand(hero, vill, board="", samples=20000):
    v = H(vill)
    return engine.equity_vs_ranges(H(hero), H(board), [[(v[0], v[1], 1.0)]], samples, 1)


print(f"AA vs KK preflop:            {vs_hand('AhAs', 'KdKc'):.3f}")
print(f"AK vs 22 (the 'coin flip'):  {vs_hand('AhKh', '2c2d'):.3f}")
print(f"flush draw vs top pair:      {vs_hand('9h8h', 'AsKd', 'Kh5h2c'):.3f}")

# Against a RANGE (a weighted list of hands the opponent might have) instead of one hand:
board = H("Kh5h2c")
dead = set(board + H("9h8h"))
jacks_up = [(a, b, 1.0) for a, b in COMBOS if not {a, b} & dead and (a >> 2) >= 9 and (b >> 2) >= 9]
print(f"flush draw vs every two-card hand of J or better ({len(jacks_up)} combos): "
      f"{engine.equity_vs_ranges(H('9h8h'), board, [jacks_up], 20000, 1):.3f}")

print("\naccuracy vs sample count:")
for n in (100, 1000, 10000, 100000):
    print(f"  {n:>6} samples: AA vs KK = {vs_hand('AhAs', 'KdKc', samples=n):.4f}   (exact: 0.81255)")
# TRY: what is your equity with 7h6h against AA? With two overcards against a small pair?
