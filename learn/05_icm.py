"""LESSON 5 - Why tournament chips are not money (ICM).

In a cash game, 1 chip = 1 unit of money. In a tournament with payouts for 1st/2nd/3rd,
doubling your stack does NOT double your prize, but busting costs you everything.
The Independent Chip Model converts stacks into expected prize money.

Run:  python learn/05_icm.py
Code: python/nlhe_bot/icm.py
"""
import _setup  # noqa: F401
from nlhe_bot.icm import ICMModel, TournamentContext, icm_exact

payouts = [50, 30, 20]   # $ for 1st, 2nd, 3rd; 4th gets nothing ("the bubble")
stacks = [4000, 3000, 2000, 1000]
eq = icm_exact(stacks, payouts)
print("stacks:                      ", stacks)
print("chip share of the $100 pool: ", [round(100 * s / sum(stacks), 1) for s in stacks])
print("ICM $ value:                 ", [round(e, 1) for e in eq])
print("-> the big stack's chips are worth LESS each, the short stack's MORE.\n")

m = ICMModel(TournamentContext(payouts=payouts))
for hero in range(4):
    vill = (hero + 1) % 4
    bf = m.bubble_factor(stacks, hero, vill, 1000)
    print(f"player {hero} risking 1000 chips vs player {vill}: bubble factor {bf:.2f}"
          f" -> an even-money all-in call needs {bf / (1 + bf):.0%} equity (in chips it needs 50%)")
# TRY: set payouts = [100] (winner takes all). Every bubble factor becomes 1.0: ICM switches off.
