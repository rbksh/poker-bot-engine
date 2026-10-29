"""LESSON 6 - Learning an opponent in real time (Bayesian updating with a Dirichlet prior).

We start out believing the opponent plays "normally" (the prior), and that belief is worth
12 imaginary hands. Every real action we see pulls the estimate toward what they actually
do. With few hands we barely move (it could be luck); with many we trust the data and exploit.

Run:  python learn/06_opponent_model.py
Code: python/nlhe_bot/opponent.py
"""
import _setup  # noqa: F401
from nlhe_bot.opponent import OpponentProfile

p = OpponentProfile()
print("hands seen   P(folds to a bet)   +/- sd   exploit signal")
for hand in range(1, 61):
    p.new_hand()
    p.observe("post_vs_bet", "fold" if hand % 5 else "call")   # they really fold 80%
    if hand in (1, 3, 5, 10, 20, 40, 60):
        mean, sd, _ = p.posterior("post_vs_bet")
        print(f"{hand:>10}   {mean['fold']:>17.2f}   {sd['fold']:6.2f}   {p.signal('post_vs_bet', 'fold'):+.3f}")
print("\nThe 'normal' fold rate is 0.42. A positive signal means they over-fold: bluff them more.")
print("The signal stays 0 until the evidence is clear (a z-score gate): early noise is ignored.")
# TRY: make them a calling station: observe "call" unless hand % 5 == 0. The signal goes
#      negative, so the bot stops bluffing them and value-bets thinner instead.
