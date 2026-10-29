"""LESSON 1 - How a computer reads a poker hand.

Every card is a number 0..51 (rank*4 + suit). For speed, a hand is stored as a 64-bit
"bitboard": 4 lanes of 13 bits, one lane per suit, one bit per rank. Then poker questions
become single CPU instructions:  "any flush?" = count the bits in one lane;
"quads?" = AND the four lanes together.

Run:  python learn/01_cards_and_evaluator.py
Code: python/nlhe_bot/_core_py.py (evaluate_mask)  and  engine/src/eval.rs
"""
import _setup  # noqa: F401
from nlhe_bot import engine
from nlhe_bot._core_py import card_from_str, mask_of

NAMES = ["high card", "pair", "two pair", "trips", "straight", "flush", "full house", "quads",
         "straight flush"]


def cards(s):
    return [card_from_str(s[i:i + 2]) for i in range(0, len(s), 2)]


def show(s):
    m = mask_of(cards(s))
    v = engine.evaluate(cards(s))
    print(f"{s:16s} -> {NAMES[v >> 20]:15s} strength={v:>9}")
    for suit, k in zip("cdhs", range(4)):
        print(f"      {suit}: {(m >> (16 * k)) & 0x1FFF:013b}   (left bit = ace ... right bit = deuce)")


show("AhKhQhJhTh2c3d")   # royal flush: five bits in the hearts lane
show("AsAdAcAh2c3d4s")   # quads: the ace bit is set in all four lanes
show("Ah2c3d4s5hKd9c")   # the wheel: the ace counts low

# Bigger number = better hand, so comparing two hands is one integer comparison:
print("\nAAKK2 beats AAQQK?", engine.evaluate(cards("AhAdKcKd2s")) > engine.evaluate(cards("AhAdQcQdKs")))
print("backend in use:", engine.BACKEND)
# TRY: show your own 7-card hands. Can you find one where the evaluator looks wrong?
#      (tests/test_core.py checks it against a brute-force evaluator on 3000 random hands.)
