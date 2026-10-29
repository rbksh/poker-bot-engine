"""Correctness tests for the core engine. Run against whichever backend is importable:

    python -m unittest discover -s tests            # default backend (Rust if built)
    NLHE_BACKEND=python python -m unittest discover -s tests
"""
import itertools
import os
import random
import sys
import unittest
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from nlhe_bot import engine as core  # noqa: E402
from nlhe_bot._core_py import card_from_str  # noqa: E402


def naive5(cards):
    """Independent textbook evaluator: returns a comparable tuple for exactly 5 cards."""
    ranks = sorted((c >> 2 for c in cards), reverse=True)
    suits = [c & 3 for c in cards]
    cnt = Counter(ranks)
    groups = sorted(cnt.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    flush = len(set(suits)) == 1
    uniq = sorted(set(ranks), reverse=True)
    straight_top = None
    if len(uniq) == 5:
        if uniq[0] - uniq[4] == 4:
            straight_top = uniq[0]
        elif uniq == [12, 3, 2, 1, 0]:
            straight_top = 3
    if straight_top is not None and flush:
        return (8, straight_top)
    if groups[0][1] == 4:
        return (7, groups[0][0], groups[1][0])
    if groups[0][1] == 3 and groups[1][1] == 2:
        return (6, groups[0][0], groups[1][0])
    if flush:
        return (5, *ranks)
    if straight_top is not None:
        return (4, straight_top)
    if groups[0][1] == 3:
        return (3, groups[0][0], *[r for r in ranks if r != groups[0][0]])
    if groups[0][1] == 2 and groups[1][1] == 2:
        return (2, groups[0][0], groups[1][0], groups[2][0])
    if groups[0][1] == 2:
        return (1, groups[0][0], *[r for r in ranks if r != groups[0][0]])
    return (0, *ranks)


def naive7(cards):
    return max(naive5(c) for c in itertools.combinations(cards, 5))


def H(s):
    return [card_from_str(s[i:i + 2]) for i in range(0, len(s), 2)]


class TestEvaluator(unittest.TestCase):
    def test_against_bruteforce(self):
        rng = random.Random(42)
        hands = [rng.sample(range(52), 7) for _ in range(3000)]
        fast = [core.evaluate(h) for h in hands]
        slow = [naive7(h) for h in hands]
        for i in range(0, len(hands) - 1):
            a, b = fast[i], fast[i + 1]
            x, y = slow[i], slow[i + 1]
            self.assertEqual((a > b) - (a < b), (x > y) - (x < y), (hands[i], hands[i + 1]))
            self.assertEqual(a >> 20, x[0])

    def test_edge_cases(self):
        wheel = core.evaluate(H("Ah2c3d4s5h") + H("Kd9c"))
        six_high = core.evaluate(H("2c3d4s5h6h") + H("Kd9c"))
        self.assertEqual(wheel >> 20, 4)
        self.assertGreater(six_high, wheel)
        steel_wheel = core.evaluate(H("Ah2h3h4h5h") + H("Kd9c"))
        self.assertEqual(steel_wheel >> 20, 8)
        # Two trips -> full house using the second trips as the pair.
        self.assertEqual(core.evaluate(H("AhAdAc") + H("KsKdKc") + H("2h")) >> 20, 6)
        # Three pairs -> best two pairs + best kicker (the third pair's rank may be the kicker).
        a = core.evaluate(H("AhAd") + H("KsKd") + H("QcQh") + H("2c"))
        b = core.evaluate(H("AhAd") + H("KsKd") + H("JcJh") + H("2c"))
        self.assertGreater(a, b)
        # Flush beats straight even when both present.
        self.assertEqual(core.evaluate(H("9h8h7h2h") + H("6c5d") + H("Kh")) >> 20, 5)

    def test_category_frequencies(self):
        # Known 7-card category frequencies (high card 17.4% .. straight flush 0.031%).
        rng = random.Random(7)
        n = 40000
        cats = Counter(core.evaluate(rng.sample(range(52), 7)) >> 20 for _ in range(n))
        expected = [0.174, 0.438, 0.235, 0.0483, 0.0462, 0.0303, 0.026, 0.00168]
        for cat, p in enumerate(expected):
            self.assertAlmostEqual(cats[cat] / n, p, delta=max(0.012, p * 0.25), msg=cat)


class TestEquity(unittest.TestCase):
    def test_known_matchups(self):
        aa, kk = H("AhAs"), H("KdKc")
        eq = core.equity_vs_ranges(aa, [], [[(kk[0], kk[1], 1.0)]], 6000, 3)
        self.assertAlmostEqual(eq, 0.82, delta=0.025)
        # AKs vs 22: classic coin flip (~50%)
        ak, tt = H("AhKh"), H("2c2d")
        eq = core.equity_vs_ranges(ak, [], [[(tt[0], tt[1], 1.0)]], 6000, 4)
        self.assertAlmostEqual(eq, 0.50, delta=0.03)

    def test_made_hand_river(self):
        board = H("AhKhQhJh2c")
        hero = H("Th3c")  # royal flush on board + hero completes it -> nut
        vill = [(a, b, 1.0) for a, b in itertools.combinations(range(52), 2)
                if not set((a, b)) & set(board + hero)]
        self.assertEqual(core.equity_vs_ranges(hero, board, [vill], 500, 1), 1.0)


class TestMCCFR(unittest.TestCase):
    def test_river_polarisation(self):
        """River, hero IP facing a check. Hero range = nuts + air, villain = bluff-catchers.

        Theory (indifference): hero should bet all nuts and bluff with some air; air should
        never be checked back *every* time and nuts should essentially always bet.
        """
        board = H("Ks8d4c2h3s")
        nuts = [H("KhKd"), H("8h8s"), H("4h4d")]
        air = [H("Jc9c"), H("Tc9d"), H("Jd7d"), H("Th6h")]
        catchers = [H("Ac8c"), H("Ad8h"), H("9h8c"), H("Qs8s"), H("Jh8d"), H("Ah4s")]
        r_hero = [(a, b, 1.0) for a, b in nuts + air]
        r_vill = [(a, b, 1.0) for a, b in catchers]
        common = dict(board=board, hero_seat=1, range0=r_vill, range1=r_hero, pot=10.0,
                      stacks=[50.0, 50.0], street_bets=[0.0, 0.0], bb=1.0,
                      iterations=int(os.environ.get("MCCFR_ITERS", 6000)), n_buckets=4,
                      root_samples=48, seed=11)
        acts, probs_nut, _ = core.mccfr_solve(hero_hand=nuts[0], **common)
        _, probs_air, _ = core.mccfr_solve(hero_hand=air[0], **common)
        bet_nut = sum(p for (k, _), p in zip(acts, probs_nut) if k >= 2)
        bet_air = sum(p for (k, _), p in zip(acts, probs_air) if k >= 2)
        self.assertGreater(bet_nut, 0.8)
        self.assertGreater(bet_air, 0.05)
        self.assertLess(bet_air, bet_nut)

    def test_legal_amounts(self):
        board = H("Ks8d4c")
        r = [(a, b, 1.0) for a, b in [H("AhAd"), H("7c6c"), H("QhJh")]]
        acts, probs, _ = core.mccfr_solve(board=board, hero_hand=H("AhAd"), hero_seat=0,
                                          range0=r, range1=[(x, y, 1.0) for x, y in
                                                            [H("KdQd"), H("9h9c")]],
                                          pot=6.0, stacks=[3.0, 97.0], street_bets=[0, 0],
                                          bb=1.0, iterations=200, seed=2)
        self.assertAlmostEqual(sum(probs), 1.0, places=5)
        for kind, amt in acts:
            self.assertLessEqual(amt, 3.0 + 1e-9)  # never more than effective stack behind


if __name__ == "__main__":
    unittest.main()
