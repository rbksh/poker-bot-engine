"""LESSON 4 - Counterfactual Regret Minimization (CFR) on a toy river.

Hero has either the nuts or air. Villain holds only "bluff-catchers" (they beat air, lose
to the nuts). If hero bets only the nuts, villain always folds, so hero must bluff some.
If hero bluffs too much, villain always calls, so the bluffs lose money.
CFR finds the balance by self-play. On every iteration each decision point records how much
better each action WOULD have done ("regret") and then plays actions in proportion to their
positive regret. Averaged over iterations, this converges to equilibrium.

Theory for a bet of B into a pot of P: bluffs should be B / (P + 2B) of the betting range.

Run:  python learn/04_mccfr_river.py
Code: engine/src/mccfr.rs   (python/nlhe_bot/_core_py.py: mccfr_solve is the readable version)
"""
import _setup  # noqa: F401
from nlhe_bot import engine
from nlhe_bot._core_py import card_from_str as c


def H(s):
    return [c(s[i:i + 2]) for i in range(0, len(s), 2)]


def rng(hands):
    return [tuple(H(h)) + (1.0,) for h in hands]


board = H("Ks8d4c2h3s")
nuts = ["KhKd", "8h8s", "4h4d"]
air = ["Jc9c", "Tc9d", "Jd7d", "Th6h"]
catchers = ["Ac8c", "Ad8h", "9h8c", "Qs8s", "Jh8d", "Ah4s"]
stacks = [50.0, 50.0]

iters = 200_000 if engine.BACKEND == "rust" else 20_000
label = {0: "fold", 1: "check", 2: "bet", 3: "all-in"}
for hand in ("KhKd", "Jc9c"):
    acts, probs, _ = engine.mccfr_solve(board, H(hand), 1, rng(catchers), rng(nuts + air), pot=10.0,
                                        stacks=stacks, street_bets=[0.0, 0.0], bb=1.0,
                                        iterations=iters, n_buckets=4, seed=11)
    kind = "nuts" if hand in nuts else "air "
    print(f"{hand} ({kind}):  " + "  ".join(f"{label[k]} {a:g}: {p:.0%}" for (k, a), p in zip(acts, probs)))
B = stacks[0]
print(f"\nall-in of {B:g} into 10: theory says bluffs = {B:g}/{10 + 2 * B:g} = {B / (10 + 2 * B):.0%} of the shoving range")
# TRY: set stacks = [10.0, 10.0] (a pot-sized shove: theory says 33% bluffs) and rerun.
# TRY: give villain a hand that beats the nuts too (e.g. add "5d6d" to catchers: a straight).
