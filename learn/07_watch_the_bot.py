"""LESSON 7 - Watch the whole bot think, decision by decision.

Plays a few heads-up hands against a simple bot and prints every decision: which part of the
bot made it (preflop table / push-fold / MCCFR solver) and the strategy it sampled from.
Note the bot plays MIXED strategies: it rolls dice between actions, which keeps it unpredictable.

Run:  python learn/07_watch_the_bot.py
Code: python/nlhe_bot/agent.py -> strategy.py
"""
import _setup  # noqa: F401
import local_sim as ls
from nlhe_bot._core_py import card_to_str

agent = ls.make_agent(0.3)
NAMES = {0: "fold", 1: "check/call", 2: "bet", 3: "all-in"}


class Narrated(ls.AgentBot):
    def act(self, raw):
        out = super().act(raw)
        rec = agent.tel.ring[-1]
        hole = " ".join(card_to_str(x) for x in raw["hole"])
        board = " ".join(card_to_str(x) for x in raw["board"]) or "-"
        print(f"  {raw['street']:7s} hole {hole}  board {board:14s} pot {raw['pot']:5.1f}"
              f"  [{rec['path']}] -> {out['action']} {out['amount'] or ''}")
        if rec["path"] == "mccfr":
            print("            solver strategy: " + ", ".join(
                f"{NAMES[k]} {a:g} {p:.0%}" for (k, a), p in zip(rec["acts"], rec["probs"]) if p > 0.01))
        elif rec["path"] == "table":
            f, c, r, a = rec["probs"]
            print(f"            preflop table ({rec['sit']}, {rec['pos']}): fold {f:.0%} call {c:.0%} raise {r:.0%} all-in {a:.0%}")
        return out


t = ls.Table([Narrated(agent), ls.TAG(7)], [100.0, 100.0], 0.5, 1.0, seed=42)
for h in range(6):
    t.stacks = [100.0, 100.0]
    print(f"--- hand {h + 1}")
    t.play_hand(h % 2)
    print(f"    result: {t.stacks[0] - 100:+.1f} chips")
# TRY: replace ls.TAG(7) with ls.CallingStation() or ls.Maniac(1).
