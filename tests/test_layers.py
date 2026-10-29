"""Tests for ICM, push/fold, opponent model, ranges, legality and end-to-end play."""
import os
import random
import sys
import unittest

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "sim"))

from nlhe_bot.cards import CLASS_WEIGHT, class_from_name  # noqa: E402
from nlhe_bot.icm import ICMModel, TournamentContext, icm_exact, icm_player  # noqa: E402
from nlhe_bot.opponent import OpponentProfile  # noqa: E402
from nlhe_bot.pushfold import solve_hu  # noqa: E402
from nlhe_bot.ranges import Range, preflop_strength  # noqa: E402

W = np.array(CLASS_WEIGHT, float)


class TestICM(unittest.TestCase):
    def test_exact_known_values(self):
        # 3-handed, 50/30/20 payouts, stacks 50/30/20 -> textbook 38.39 / 32.75 / 28.86
        E = icm_exact([50, 30, 20], [50, 30, 20])
        for got, want in zip(E, [38.393, 32.75, 28.857]):
            self.assertAlmostEqual(got, want, places=2)

    def test_quadrature_matches_exact(self):
        r = random.Random(5)
        for _ in range(40):
            n = r.randint(2, 9)
            st = [r.choice([r.uniform(0.3, 3), r.uniform(5, 100)]) for _ in range(n)]
            pay = sorted((r.uniform(1, 50) for _ in range(r.randint(1, n))), reverse=True)
            E = icm_exact(st, pay)
            for i in range(n):
                self.assertAlmostEqual(icm_player(st, pay, i), E[i], delta=1e-5 * sum(pay))

    def test_winner_take_all_is_linear(self):
        st = [10, 20, 70]
        self.assertTrue(np.allclose(icm_exact(st, [100]), [10, 20, 70]))

    def test_bubble_factor_above_one(self):
        m = ICMModel(TournamentContext(payouts=[50, 30, 20]))
        self.assertGreater(m.bubble_factor([30, 30, 30, 10], 0, 1, 30), 1.2)

    def test_busted_players_get_their_place(self):
        E = icm_exact([60, 40, 0], [50, 30, 20])
        self.assertAlmostEqual(E[2], 20.0)
        self.assertAlmostEqual(sum(E), 100.0)


class TestPushFold(unittest.TestCase):
    def _pct(self, x):
        return (x * W).sum() / 1326 * 100

    def test_hu_10bb_chip_nash(self):
        # Published HU Nash at 10bb (no ante): SB pushes ~58%, BB calls ~37%.
        S = 10.0
        p, c = solve_hu(dict(fold=S - .5, steal=S + 1, win=2 * S, lose=0.0), dict(fold=S - 1, win=2 * S, lose=0.0))
        self.assertAlmostEqual(self._pct(p), 58, delta=3)
        self.assertAlmostEqual(self._pct(c), 37, delta=3)

    def test_icm_tightens_calls(self):
        """On a 3-way bubble with a big stack sitting out, both players should tighten."""
        m = ICMModel(TournamentContext(payouts=[50, 30, 20]))
        base = [10, 10, 60, 20]  # SB=0, BB=1 (posted .5 / 1 in units), two others

        def V(st, i):
            return m.equity(st, i)
        S = 10.0
        st_fold = [S - .5, S + .5, 60, 20]
        st_steal = [S + 1, S - 1, 60, 20]
        st_win = [2 * S, 0.0, 60, 20]
        st_lose = [0.0, 2 * S, 60, 20]
        vp = dict(fold=V(st_fold, 0), steal=V(st_steal, 0), win=V(st_win, 0), lose=V(st_lose, 0))
        vc = dict(fold=V(st_steal, 1), win=V(st_lose, 1), lose=V(st_win, 1))
        p, c = solve_hu(vp, vc)
        _, c_chip = solve_hu(dict(fold=S - .5, steal=S + 1, win=2 * S, lose=0.0),
                             dict(fold=S - 1, win=2 * S, lose=0.0))
        self.assertLess(self._pct(c), self._pct(c_chip) - 5)
        del base


class TestOpponent(unittest.TestCase):
    def test_posterior_shrinks_to_prior_then_data(self):
        p = OpponentProfile(kappa=12, gamma=1.0)
        m0 = p.freq("pf_unopened", "raise")
        self.assertAlmostEqual(m0, 0.25, places=6)
        self.assertEqual(p.signal("pf_unopened", "raise"), 0.0)
        for _ in range(60):
            p.new_hand()
            p.observe("pf_unopened", "raise")
        self.assertGreater(p.freq("pf_unopened", "raise"), 0.8)
        self.assertGreater(p.signal("pf_unopened", "raise"), 0.3)

    def test_forgetting(self):
        p = OpponentProfile(kappa=12, gamma=0.9)
        for _ in range(30):
            p.new_hand()
            p.observe("post_vs_bet", "fold")
        hi = p.freq("post_vs_bet", "fold")
        for _ in range(30):
            p.new_hand()
            p.observe("post_vs_bet", "call")
        self.assertGreater(hi, 0.65)  # (12*0.42 + ~10) / (12 + ~10) at effective N ~ 10
        # effective memory 1/(1-gamma) = 10 hands: the old folds are mostly forgotten
        self.assertLess(p.freq("post_vs_bet", "fold"), 0.42)


class TestRanges(unittest.TestCase):
    def test_raise_narrows_to_strong_hands(self):
        r = Range()
        r.update("aggr", {"aggr": 0.15, "passive": 0.0, "fold": 0.85}, preflop_strength())
        cp = r.class_probs()
        self.assertGreater(cp[class_from_name("AA")], 0.9)
        self.assertLess(cp[class_from_name("T7o")], 0.05)
        # polarised: some weight survives at the very bottom (bluff region), never exactly 0
        self.assertGreater(r.w.min(), 0)


class TestEndToEnd(unittest.TestCase):
    def test_no_illegal_actions_and_no_failsafes(self):
        import local_sim as ls
        agent = ls.make_agent(0.02)
        bots = [ls.AgentBot(agent), ls.TAG(1), ls.Maniac(2), ls.Nit(), ls.CallingStation(), ls.TAG(3)]
        t = ls.Table(bots, [100.0] * 6, 0.5, 1.0, seed=9, strict=True)
        for h in range(40):
            t.stacks = [100.0] * 6
            t.play_hand(h % 6)
        self.assertEqual(t.violations, 0)
        self.assertEqual(agent.tel.counters.get("failsafe", 0), 0)
        hu = ls.Table([ls.AgentBot(agent), ls.TAG(4)], [100.0, 100.0], 0.5, 1.0, seed=3, strict=True)
        for h in range(25):
            hu.stacks = [100.0, 100.0]
            hu.play_hand(h % 2)
        self.assertGreater(agent.tel.counters.get("mccfr", 0), 0)
        self.assertEqual(agent.tel.counters.get("failsafe", 0), 0)

    def test_short_stack_tournament_paths(self):
        import local_sim as ls
        agent = ls.make_agent(0.02)
        bots = [ls.AgentBot(agent), ls.TAG(1), ls.Nit(), ls.TAG(2)]
        t = ls.Table(bots, [12.0, 30.0, 8.0, 50.0], 0.5, 1.0, ante=0.1, seed=4,
                     tournament={"payouts": [50, 30, 20]})
        for h in range(30):
            if sum(s > 0 for s in t.stacks) < 2:
                break
            b = h % 4
            while t.stacks[b] <= 0:
                b = (b + 1) % 4
            t.play_hand(b)
        self.assertEqual(t.violations, 0)
        self.assertEqual(agent.tel.counters.get("failsafe", 0), 0)
        self.assertGreater(agent.tel.counters.get("pushfold", 0) + agent.tel.counters.get("allin_call", 0), 0)


if __name__ == "__main__":
    unittest.main()
