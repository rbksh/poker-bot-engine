"""LESSON 3 - A real game-theory solution: short-stack push/fold.

With ~10 big blinds or fewer, the only sensible preflop moves are all-in or fold. That game
is small enough to solve exactly: the shover picks which of the 169 hand types to shove,
the caller picks which to call, and "fictitious play" has each side repeatedly best-respond
to the other's average strategy until neither can improve: a Nash equilibrium.

Run:  python learn/03_push_fold_nash.py
Code: python/nlhe_bot/pushfold.py
"""
import _setup  # noqa: F401
import numpy as np
from nlhe_bot.cards import CLASS_WEIGHT, class_name
from nlhe_bot.pushfold import solve_hu

W = np.array(CLASS_WEIGHT)  # combos per hand type: pairs 6, suited 4, offsuit 12


def solve(S, ante=0.0):
    # chip payoffs: SB posts 0.5, BB posts 1, both start with S; antes are extra dead money
    return solve_hu(dict(fold=S - .5, steal=S + 1 + ante, win=2 * S + ante, lose=0.0),
                    dict(fold=S - 1, win=2 * S + ante, lose=0.0))


for S in (3, 6, 10, 15, 20):
    shove, call = solve(S)
    print(f"{S:>2}bb: SB shoves {(shove * W).sum() / 1326:5.1%}   BB calls {(call * W).sum() / 1326:5.1%}")

shove, call = solve(10)
print("\nat 10bb, hands the SB folds:", ", ".join(class_name(i) for i in range(169) if shove[i] < 0.5))
print("(published Nash charts for 10bb: SB shoves ~58%, BB calls ~37%)")
# Notice: the shallower the stacks, the wider BOTH ranges get. Shoving 72o at 3bb is correct!
# TRY: solve(10, ante=1.0). The pot is bigger, so stealing it is worth more: shoves widen.
