"""The web page's game sessions: legality, chip conservation, and no leaked cards."""
import json
import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in ("python", "sim", os.path.join("web", "py")):
    sys.path.insert(0, os.path.join(ROOT, d))

import session  # noqa: E402


def random_action(rng, legal):
    opts = [k for k, ok in (("fold", legal["can_fold"]), ("check", legal["can_check"]),
                            ("call", legal["call_amount"] > 0), ("raise", legal["max_raise_to"] > 0)) if ok]
    kind = rng.choice(opts)
    return kind, rng.uniform(legal["min_raise_to"], legal["max_raise_to"]) if kind == "raise" else 0


class TestHeadsUp(unittest.TestCase):
    def test_random_player_gets_complete_hands(self):
        rng = random.Random(5)
        s = session.HeadsUp(seed=3, budget=0.03)
        net = 0.0
        for _ in range(25):
            out = s.deal()
            while not out["done"]:
                for f in out["frames"]:
                    self.assertIsNone(f["seats"][1]["hole"], "bot's cards leaked mid-hand")
                self.assertNotIn("thoughts", out)
                out = s.act(*random_action(rng, out["legal"]))
            last = out["frames"][-1]
            self.assertEqual(len(last["seats"][1]["hole"]), 2)
            self.assertAlmostEqual(sum(p["stack"] for p in last["seats"]), 20_000)
            for d in out["thoughts"]:
                self.assertEqual(d["hole"], last["seats"][1]["hole"])
                self.assertIn("path", d)
            net += last["result"]
            json.dumps(out, default=float)
        self.assertAlmostEqual(out["net"], net)
        self.assertEqual(s.table.violations, 0)
        self.assertEqual(s.agent.tel.counters["failsafe"], 0)

    def test_illegal_input_is_rejected_and_recoverable(self):
        s = session.HeadsUp(seed=1, budget=0.03)
        with self.assertRaises(ValueError):
            s.act("call")
        out = s.deal()
        while out["done"]:
            out = s.deal()
        with self.assertRaises(ValueError):
            s.act("steal")
        with self.assertRaises(ValueError):
            s.deal()
        s.act("raise", 1e9)  # clamped to all-in
        self.assertEqual(s.table.violations, 0)


class TestSitAndGo(unittest.TestCase):
    def test_tournament_reaches_a_result(self):
        s = session.SitAndGo(seed=2, budget=0.03)
        for _ in range(20_000):
            f = s.step()
            if f["actor"] is None:
                self.assertAlmostEqual(sum(p["stack"] for p in f["seats"]), 16_000)
            if f["place"] is not None:
                break
        self.assertIn(f["place"], range(1, 9))
        self.assertEqual(f["played"], 1)
        self.assertEqual(s.agent.tel.counters["failsafe"], 0)
        self.assertIsNone(s.step()["place"])  # the next step opens a fresh table


if __name__ == "__main__":
    unittest.main()
