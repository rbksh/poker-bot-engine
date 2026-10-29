# Learn how this poker bot works, in 7 runnable lessons

Run each from the project folder, e.g. `python learn/01_cards_and_evaluator.py`. Every file has a
docstring explaining the idea, points you at the real code, and ends with a `# TRY:` experiment.

| # | Lesson | The idea | Real code |
|---|---|---|---|
| 1 | `01_cards_and_evaluator.py` | Cards as bits; ranking any hand with a few CPU instructions | `engine/src/eval.rs` |
| 2 | `02_equity.py` | Monte Carlo: simulate the rest of the hand thousands of times | `engine/src/equity.rs` |
| 3 | `03_push_fold_nash.py` | An exact game-theory (Nash) solution for short stacks | `python/nlhe_bot/pushfold.py` |
| 4 | `04_mccfr_river.py` | CFR: the self-play algorithm behind superhuman poker AIs | `engine/src/mccfr.rs` |
| 5 | `05_icm.py` | Why tournament chips aren't money, and how that changes calls | `python/nlhe_bot/icm.py` |
| 6 | `06_opponent_model.py` | Learning an opponent's habits with Bayesian statistics | `python/nlhe_bot/opponent.py` |
| 7 | `07_watch_the_bot.py` | All of it together: watch the bot think, hand by hand | `python/nlhe_bot/agent.py` |

Then try:
- `python tools/bench.py`: how much faster Rust is than Python, and why the boundary between them matters.
- `python sim/local_sim.py --mode hu --opponent maniac --hands 300`: pit the bot against other styles.
- Write your own bot: copy the `TAG` class in `sim/local_sim.py`, change its rules, and play it against the agent.
