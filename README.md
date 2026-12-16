# nlhe-bot: tournament No-Limit Hold'em agent

> **Selected for the Pittsburgh regional** of
> [No Limit: A Bot Building Tournament](https://pokerbot.sequoiacap.com/), the 60-minute poker bot
> contest run by Sequoia Capital, OpenAI and Citadel Securities. I built this project to test myself for it.

**[Play against the bot in your browser](https://rbksh.github.io/poker-bot-engine/)**: no install, no
server. The real Python agent and Rust solver run on your device.

Rust core (bitboard evaluator, parallel Monte Carlo equity, MCCFR subgame solver) behind
PyO3, with a Python front end for state, ICM, opponent modelling and time control. A pure-Python
mirror of the core (`_core_py.py`) has the identical API. It is the executable spec, the test
oracle, and the fallback when the sandbox rejects native extensions.

**In plain words:** this is a computer program that plays No-Limit Texas Hold'em poker by itself. It
estimates what its opponents might hold, works out a strategy that is hard to beat, and adjusts when an
opponent shows a weakness. New to poker or to game theory? Start with the guide. Already know both? Skip
to the reference.

**Guide from the basics**

1. [Why this project exists](#why-this-project-exists)
2. [Poker from zero](#poker-from-zero)
3. [The maths behind one decision](#the-maths-behind-one-decision)
4. [What a poker bot is](#what-a-poker-bot-is)
5. [How a bot finds a good strategy](#how-a-bot-finds-a-good-strategy)
6. [How this bot trains](#how-this-bot-trains)
7. [Why tournament chips are not money](#why-tournament-chips-are-not-money)
8. [Learning an opponent's habits](#learning-an-opponents-habits)
9. [Try it yourself](#try-it-yourself)
10. [Glossary](#glossary)

**Technical reference**

1. [Directory structure](#directory-structure)
2. [Build & run](#build--run)
3. [The 6 layers](#the-6-layers)
4. [Postflop: real-time MCCFR](#postflop-real-time-mccfr)
5. [Preflop](#preflop)
6. [ICM: from chips to prize money](#icm-cev--ev)
7. [Exploitation: Dirichlet model](#exploitation-dirichlet-model)
8. [Verified vs. not](#verified-vs-not)

## Why this project exists

In November 2026, Sequoia Capital, OpenAI and Citadel Securities ran
[**No Limit: A Bot Building Tournament**](https://pokerbot.sequoiacap.com/) for university students
and recent graduates. Teams of one or two had 60 minutes to build a poker bot, and then the bots
played each other with no human involved.

I was selected for the Pittsburgh regional, one of three alongside the Bay Area and Boston. This
repository is how I tested myself for the contest: how strong, fast and reliable a poker bot can one
person put together, and which ideas matter most when the clock is running? It is an independent
practice project, not an official entry or starter kit.

### The contest in short

This summary comes from the [official rules](https://pokerbot.sequoiacap.com/rules.html):

| Topic | Rule |
|---|---|
| Build time | 60 minutes, for a Python bot |
| Game | A poker variant kept secret until the build phase begins |
| Starter kit | Agent template, local simulator, ICM calculator, payout structure, blind schedule |
| One scored tournament | 10,000 simulated sit-and-gos with 8 bots at each table |
| One table | 2,000 starting chips, blinds from 10/20 rising every 25 hands, at most 200 hands |
| Points | Based on finishing position; survivors at the hand limit split the remaining points by ICM |
| Final score | Six tournaments, with later ones weighted more heavily |
| Speed | One millisecond per decision |
| Error or timeout | The bot automatically checks if it can, otherwise folds |
| Environment | Isolated sandbox with no network access |
| Opponents | Anonymous, and bot state resets at every new table |

The final score $F$ combines the six tournament scores $T_1, \dots, T_6$:

```math
F = \sum_{r=1}^{6} r\, T_r
```

### How those rules relate to this design

| Contest pressure | What this bot does | Status |
|---|---|---|
| Finishing place matters, not raw chips | Values chips with ICM | Built |
| Any crash costs the hand | Catches every exception and checks or folds | Built |
| Opponents are anonymous and reset | Starts from a neutral profile and learns during the table | Built |
| The sandbox may reject compiled code | Falls back from Rust to pure Python | Built |
| 8 players at a table | Accepts up to 9, but the preflop table is 6-max, so extra early seats play as UTG | Approximate |
| Unknown variant | Assumes standard No-Limit Hold'em | Needs adapting on the day |
| One millisecond per decision | Defaults to a 1 second budget, because it solves postflop spots live | **Does not meet the limit** |

The last row is the important one. As configured, this bot is a study of *strong play with time to
think*. Meeting a one-millisecond limit would mean moving the expensive solving offline and shipping
the answers as lookup tables, as the preflop table already does.

## Poker from zero

No-Limit Texas Hold'em uses a standard 52-card deck. Each player gets two private cards (**hole
cards**), and up to five shared cards (**the board**) are dealt face up. You win the chips in the
middle (**the pot**) in one of two ways:

1. **Showdown:** you hold the best five-card hand made from your two cards and the board.
2. **Everyone else folds:** you win without showing your cards. This is why bluffing works.

### How a hand plays out

1. **Blinds.** Two players post forced bets, the **small blind** and the **big blind** (bb), so there
   is always something to fight for. Some games add a small forced **ante**.
2. **Preflop.** Everyone gets two hole cards, followed by a round of betting.
3. **Flop.** Three board cards are dealt, followed by betting.
4. **Turn.** A fourth board card is dealt, followed by betting.
5. **River.** The fifth and last board card is dealt, followed by a final round of betting.
6. **Showdown.** The remaining players compare hands.

On your turn you can:

| Action | Meaning |
|---|---|
| **Fold** | Give up the hand and any chips already put in |
| **Check** | Pass, when there is no bet to match |
| **Call** | Match the current bet |
| **Bet / raise** | Put in more, forcing the others to respond |
| **All-in (shove)** | Bet everything you have; "no-limit" means this is always allowed |

### Hand rankings

Strongest first, with the number of ways to make each from five cards:

| Hand | Example | Combinations |
|---|---|---|
| Straight flush | 9♥ 8♥ 7♥ 6♥ 5♥ | 40 |
| Four of a kind (quads) | A♠ A♥ A♦ A♣ 7♦ | 624 |
| Full house | K♠ K♥ K♦ 4♣ 4♠ | 3,744 |
| Flush | A♣ J♣ 8♣ 5♣ 2♣ | 5,108 |
| Straight | 10♠ 9♦ 8♣ 7♥ 6♠ | 10,200 |
| Three of a kind (trips) | Q♠ Q♥ Q♦ 9♣ 3♠ | 54,912 |
| Two pair | J♠ J♦ 6♥ 6♣ A♠ | 123,552 |
| One pair | 8♠ 8♣ K♦ 7♥ 2♠ | 1,098,240 |
| High card | A♦ J♠ 9♣ 6♥ 3♦ | 1,302,540 |

These add up to every possible five-card hand:

```math
\binom{52}{5} = 2{,}598{,}960
```

### Starting hands

There are 1,326 possible pairs of hole cards. Before the flop the specific suits don't matter, only
whether the two cards share one, so they collapse into 169 **classes**: 13 pairs, 78 suited hands and
78 offsuit hands.

```math
\binom{52}{2} = 1326, \qquad 13 + 78 + 78 = 169
```

Those two numbers appear throughout the code. "AKs" means ace-king suited and "AKo" means offsuit.

### Position

The **dealer button** moves one seat each hand. Acting later is an advantage, because you see what
others do first. Six-player seats, in preflop order, are UTG (first to act), HJ, CO, BTN (the
button), SB and BB. The same hand can be a fold from UTG and a raise from BTN.

### Cash games and tournaments

In a **cash game**, chips are money and you can buy more. In a **tournament**, you start with a fixed
stack, the blinds keep rising, and you are out when your chips are gone. Prizes depend on finishing
place. A **sit-and-go** (SNG) is a small tournament at one table. That difference changes correct
play, which is what the ICM section is about.

## The maths behind one decision

Luck decides single hands. Over thousands of hands, the player whose decisions are worth more on
average wins. That average is called **expected value**.

### Equity

Your **equity** $e$ is your share of the pot on average if the cards were simply dealt out. Pocket
aces against pocket kings (AhAs vs KdKc) have $e = 0.81255$, so aces still lose almost one time in
five.

Computers often estimate equity by **Monte Carlo simulation**: deal the unknown cards at random many
times and count. More samples give a steadier answer. One run of `learn/02_equity.py` gave:

| Samples | Estimate for aces vs kings |
|---|---|
| 100 | 0.8300 |
| 1,000 | 0.8175 |
| 10,000 | 0.8096 |
| 100,000 | 0.8130 |

The typical error shrinks with the square root of the number of samples $n$, so ten times the accuracy
costs a hundred times the work:

```math
\mathrm{SE} = \sqrt{\frac{e (1 - e)}{n}}
```

(This treats each sample as a win or a loss; ties make the real error slightly smaller.)

### Pot odds: when to call

Suppose the pot is $P$ (including the opponent's bet), calling costs $C$, and no more betting can
follow. The expected value of calling, compared with folding, is

```math
\mathrm{EV}(\text{call}) = e\, P - (1 - e)\, C
```

Calling is right when that is at least zero:

```math
e \ge \frac{C}{P + C}
```

**Example.** The pot holds 100 and your opponent bets 50. Now $P = 150$ and $C = 50$, so you need
$e \ge 50 / 200 = 0.25$. With four cards to a flush on the flop, nine cards complete it. Seeing both
remaining cards, you get there with probability

```math
1 - \frac{38}{47} \cdot \frac{37}{46} \approx 0.35
```

If the flush always wins and the opponent is already all-in, that is a clear call.

### Bluffing: how often

If you only bet strong hands, opponents fold and you win little. If you bluff too much, they call and
you lose. With a bet of $B$ into a pot of $P$, the caller risks $B$ to win $P + B$. The caller is
indifferent when the share of bluffs among your bets is

```math
\beta = \frac{B}{P + 2B}
```

Betting 50 into 10 gives $\beta = 50 / 110 \approx 0.45$. Nobody types this rule into the bot. Its
solver finds approximately the same answer by itself, as shown in
[Postflop: real-time MCCFR](#postflop-real-time-mccfr).

### Ranges: thinking in possibilities

You can't see an opponent's cards, so you consider every hand they might hold and how likely each one
is. That weighted list is their **range**. Each action changes it: a big raise makes strong hands (and
some bluffs) more likely. This is Bayes' rule, where $h$ is a hand and $a$ is the action just seen:

```math
P(h \mid a) = \frac{P(a \mid h)\, P(h)}{\sum_{h'} P(a \mid h')\, P(h')}
```

The bot keeps a weight for all 1,326 hands for every player at the table.

## What a poker bot is

A poker bot is a program that receives a description of the game and returns one legal action. It
doesn't look at a screen or touch real cards. A dealer program (the **simulator**) sends it data, the
bot replies, and the simulator applies the reply.

```
simulator: "your turn"  →  bot decides  →  {"action": "raise", "amount": 6.0}  →  simulator continues
```

The message contains only what a human player would know: your own cards, the board, the pot, everyone's
stacks, the legal actions, and what has happened so far. The bot never sees the opponents' cards. A
shortened example in this project's format:

```json
{
  "hand_id": "42", "hero_seat": 0, "button_seat": 0,
  "hole": ["Ah", "Kd"], "board": ["As", "7c", "2d"],
  "pot": 6.0, "sb": 0.5, "bb": 1.0,
  "players": [{"seat": 0, "stack": 97.0}, {"seat": 1, "stack": 97.0}],
  "legal": {"can_check": true, "call_amount": 0, "min_raise_to": 1.0, "max_raise_to": 97.0},
  "history": []
}
```

"Hero" is the usual poker term for the player whose point of view we take, so here it means the bot.

### Kinds of bots

| Kind | How it decides | Weakness |
|---|---|---|
| Rule-based | Fixed rules such as "raise with strong hands" | Predictable, so easy to exploit |
| Equity-based | Estimates its chance of winning and compares it with the pot odds | Ignores bluffing and future bets |
| Game-theory | Computes a balanced strategy that is hard to exploit | Expensive to compute |
| Exploitative | Learns an opponent's mistakes and attacks them | Can be exploited back if it guesses wrong |

This project is mainly a game-theory bot, with a careful exploitative adjustment on top. The simulator
includes simple rule-based bots to play against:

| Opponent | Style |
|---|---|
| `CallingStation` | Never folds and never raises |
| `Maniac` | Raises very often, whatever it holds |
| `Nit` | Plays only strong hands |
| `TAG` | "Tight-aggressive": selective, but bets its good hands |

### How this bot plays one turn

1. **Read** the message and convert it to the internal format.
2. **Update** what it knows: positions, each player's range, and each opponent's habits.
3. **Choose a method** for the situation (see the table below).
4. **Adjust** slightly if an opponent has shown a clear weakness.
5. **Pick** an action, then correct it if needed so that it is always legal.
6. **Log** the decision and reply.

| Situation | Method |
|---|---|
| Preflop, facing an all-in or a very large bet | Compare equity with the exact price of calling |
| Preflop, short stack, nobody has entered the pot | Solve the "all-in or fold" game |
| Preflop, anything else | Look up a precomputed table |
| After the flop, one opponent | Solve the rest of the hand live with MCCFR |
| After the flop, several opponents | Compare equity with the price of calling, or bet strong hands |
| Anything goes wrong | Check if free, otherwise fold |

### Why the bot rolls dice

The solver's answer is usually a set of probabilities, not one action. In one hand from
`learn/07_watch_the_bot.py`, the bot held 5♦ J♣ on a board of A♠ Q♦ 9♠ 8♦, facing a bet of 2.2:

| Action | Probability |
|---|---|
| Fold | 21% |
| Call 2.2 | 50% |
| Raise (three sizes) | 24% |
| All-in | 6% |

(The figures are rounded.) It drew a random number and folded. Mixing like this is deliberate: a player
who always does the same thing in the same spot gives away information.

## How a bot finds a good strategy

Chess programs can see the whole board. In poker the opponent's cards are hidden, so there is no
single "best move" for a position. What you should do with a strong hand depends on what you would do
with a weak one, because the opponent sees only your actions.

### The target: Nash equilibrium

A **strategy** $\sigma$ gives a probability to every action in every situation. Two strategies form a
**Nash equilibrium** when neither player can gain by changing theirs alone. Writing $u_1$ for player
1's average winnings and $u_2$ for player 2's:

```math
u_1(\sigma_1^{*}, \sigma_2^{*}) \ge u_1(\sigma_1, \sigma_2^{*}), \qquad
u_2(\sigma_1^{*}, \sigma_2^{*}) \ge u_2(\sigma_1^{*}, \sigma_2)
\qquad \text{for all } \sigma_1, \sigma_2
```

In rock-paper-scissors, the equilibrium is to play each option one third of the time. In a two-player
game where one side's win is the other's loss, an equilibrium strategy can't lose on average (when
both players take each seat equally often), whatever the opponent does. Poker players call this
**GTO**, for "game-theory optimal".

With three or more players that guarantee disappears, which is why this bot handles multiway pots
differently.

### The method: learning from regret

**Regret** asks: "how much better would I have done with another action?" The bot plays against itself,
adds up its regrets, and plays each action in proportion to its positive regret. This is **regret
matching**.

**Example.** In rock-paper-scissors a win is $+1$, a loss is $-1$ and a tie is $0$. You play rock and
your opponent plays paper, so you score $-1$.

| You could have played | Score | Regret |
|---|---|---|
| Rock | $-1$ | $-1 - (-1) = 0$ |
| Paper | $0$ | $0 - (-1) = 1$ |
| Scissors | $+1$ | $1 - (-1) = 2$ |

Next time you play rock, paper and scissors with probabilities $0$, $1/3$ and $2/3$. Your opponent
adapts too. Over many rounds the strategies keep chasing each other, but their *average* settles
towards one third each.

### From rock-paper-scissors to poker: CFR

**Counterfactual regret minimisation (CFR)** applies this at every decision point of a poker hand at
once. A decision point is called an **information set**: everything the player can see, with the hidden
cards left unknown.

The full game is far too large to solve directly, so practical bots use three shortcuts, and this one
uses all of them:

| Shortcut | Meaning | In this bot |
|---|---|---|
| **Sampling** (the "MC" in MCCFR) | Visit random deals instead of every possible deal | Samples cards and opponent actions |
| **Abstraction** | Group similar hands and allow only a few bet sizes | 8 strength buckets; three bet sizes plus all-in |
| **Subgame solving** | Solve only the rest of the current hand | Re-solves from the current postflop decision |

Why should regret lead to an equilibrium? In a two-player zero-sum game, if each player's average
regret after $T$ rounds is at most $\varepsilon$, their average strategies are within $2 \varepsilon$
of an equilibrium:

```math
\frac{R_1^T}{T} \le \varepsilon \ \text{ and } \ \frac{R_2^T}{T} \le \varepsilon
\quad \Longrightarrow \quad
(\bar{\sigma}_1, \bar{\sigma}_2) \text{ is a } 2 \varepsilon \text{-equilibrium}
```

That guarantee applies to the game actually being solved. Here that is a simplified game with estimated
ranges, so the result is a good approximation to real poker, not a perfect solution.

### Landmarks in poker AI

| Year | System | Result |
|---|---|---|
| 2007 | CFR | The algorithm is introduced at the University of Alberta |
| 2015 | Cepheus | Two-player *limit* hold'em is essentially solved |
| 2017 | DeepStack, Libratus | Professionals are beaten at two-player no-limit hold'em |
| 2019 | Pluribus | Elite professionals are beaten at six-player no-limit hold'em |

This project uses ideas from that line of work at a scale that runs on one ordinary computer. It makes
no claim to match those systems.

## How this bot trains

"Training" often means feeding a neural network millions of examples. This bot has **no neural network**
and has never studied human hands. Its knowledge comes from three places, at three different times.

| When | What happens | What is kept |
|---|---|---|
| **Before any game** | Tables are generated once and saved in `assets/` | Kept permanently |
| **During each postflop decision** | The solver plays the current spot against itself | Discarded after the decision |
| **During a match** | Opponents' actions are counted | Discarded at a new table |

**1. Before the game.** `tools/gen_tables.py` estimates how often each of the 169 starting-hand classes
beats each other class. `tools/gen_preflop.py` then builds the preflop table. The shipped table follows
published frequency targets, so it is a sensible baseline and not a solved strategy.

**2. During a postflop decision.** This is the self-play part. Every time it faces one opponent after the
flop, the bot starts with no strategy at all and repeats this loop until its time runs out:

1. Deal both players random hands from their estimated ranges, and deal the rest of the board.
2. Play the hand out using the current strategy for both sides.
3. For one player, measure how much better each alternative action would have been.
4. Add that to the regrets, so better actions are chosen more often next time.
5. After the loop, use the *average* strategy across all the repetitions.

On the Rust backend this reached about 563,000 repetitions per second in the benchmark below. Stopping
at any moment still gives a usable answer, and more time gives a better one.

**3. During the match.** The bot counts how often each opponent folds, calls and raises in each kind of
situation, and shifts its estimates accordingly.

### Seeing it work

`learn/04_mccfr_river.py` gives the bot either the best possible hand or a worthless one on the last
card, with 10 in the pot and 50 left to bet. Nobody tells it to bluff. One run produced:

| Hand | Check | Smaller bets | All-in |
|---|---|---|---|
| Best hand (K♥ K♦) | 0% | 17% | 83% |
| Worthless (J♣ 9♣) | 61% | 7% | 32% |

It discovered that strong hands should bet, and that *some* worthless hands should bet too.

## Why tournament chips are not money

In a tournament, doubling your chips does not double your expected prize, because you can't win more than
first place. Losing all your chips, however, costs you everything. The **Independent Chip Model (ICM)**
converts chip stacks into expected prize money.

For example, with four players left, a prize pool of 100 and payouts of 50, 30 and 20:

| Stack | Share of chips | ICM value |
|---|---|---|
| 4,000 | 40.0 | 33.6 |
| 3,000 | 30.0 | 29.5 |
| 2,000 | 20.0 | 23.6 |
| 1,000 | 10.0 | 13.3 |

The big stack's chips are worth less each and the short stack's are worth more. So a chip you might lose
is worth more than a chip you might win, and you need a better hand to risk your tournament. The ratio
between the two is the **bubble factor** $f$. For an even-money all-in, the equity you need is

```math
e \ge \frac{f}{1 + f}
```

With $f = 1$ (a cash game) that is 50%. In the example above, the shortest stack risking all 1,000
chips against the leader has $f = 1.57$, so it needs about 61%.

## Learning an opponent's habits

Suppose an opponent folds to your first three bets. Do they fold too much, or was it chance? The bot
starts by assuming everyone is roughly normal, then moves away from that assumption only as evidence
builds up. In `learn/06_opponent_model.py`, the normal fold rate is 0.42 and one simulated opponent folds
more often than that:

| Hands seen | Estimated fold rate | Uncertainty | Adjustment |
|---|---|---|---|
| 1 | 0.46 | 0.13 | 0 |
| 5 | 0.53 | 0.12 | 0 |
| 10 | 0.59 | 0.10 | 0.077 |
| 20 | 0.65 | 0.08 | 0.141 |
| 60 | 0.73 | 0.05 | 0.187 |

Early on the bot does nothing, because the evidence could be noise. Later it bluffs this opponent more.
The adjustment has a cap, because leaning too hard on a guess makes the bot itself easy to exploit.

## Try it yourself

The quickest way is the [live demo](https://rbksh.github.io/poker-bot-engine/): play the bot heads-up,
watch it in an eight-seat tournament, and read its reasoning for each decision. To build the same page
locally:

```bash
rustup target add wasm32-unknown-unknown
cd engine && cargo build --release --target wasm32-unknown-unknown --no-default-features && cd ..
python tools/build_site.py --serve      # then open http://localhost:8000
```

The `learn/` folder has seven short programs, one per idea. Run them from the project folder after
`pip install numpy`. They work without Rust, only more slowly.

| Idea from this guide | Run this | Full detail below |
|---|---|---|
| Reading and ranking hands | `python learn/01_cards_and_evaluator.py` | [Bitboards](#bitboards) |
| Equity by simulation | `python learn/02_equity.py` | [The 6 layers](#the-6-layers) |
| All-in or fold with a short stack | `python learn/03_push_fold_nash.py` | [Preflop](#preflop) |
| Self-play with MCCFR | `python learn/04_mccfr_river.py` | [Postflop](#postflop-real-time-mccfr) |
| Chips versus prize money | `python learn/05_icm.py` | [ICM](#icm-cev--ev) |
| Learning an opponent | `python learn/06_opponent_model.py` | [Exploitation](#exploitation-dirichlet-model) |
| Watching the whole bot think | `python learn/07_watch_the_bot.py` | [Verified vs. not](#verified-vs-not) |

### Why two programming languages?

Python is quick to write and easy to change, which suits the decision logic. Rust runs much faster,
which suits the parts repeated millions of times: ranking hands, simulating deals and solving. The same
core also exists in pure Python, so the bot still runs where compiled code isn't allowed.

## Glossary

| Term | Meaning |
|---|---|
| **bb** | Big blind, the usual unit for stack sizes. "15 bb" means 15 big blinds |
| **bb/100** | Average big blinds won per 100 hands, the usual measure of win rate |
| **3-bet** | The second raise preflop: one player opens, another re-raises |
| **Air** | A hand with almost no chance of winning at showdown |
| **Blocker** | A card in your hand that makes certain opposing hands less likely |
| **Bubble** | The stage just before the remaining players reach the prizes |
| **Card removal** | Accounting for the fact that a card you can see can't be in someone else's hand |
| **cEV / $EV** | Expected value in chips / in prize money |
| **Effective stack** | The smaller of two stacks: the most either player can lose to the other |
| **EHS** | Expected hand strength: the average chance of winning against a range |
| **Fictitious play** | Both sides repeatedly play their best reply to the other's average strategy |
| **Heads-up (HU)** | Only two players |
| **Infoset** | Everything a player can see at one decision point |
| **Nuts** | The best possible hand on the current board |
| **Push/fold** | Short-stack play where the only options are all-in or fold |
| **Range** | All the hands a player might hold, with a weight for each |
| **RM+** | Regret matching+, a version of regret matching that resets negative totals to zero |
| **Runout** | The board cards still to come |
| **SNG** | Sit-and-go, a small tournament that starts when the seats fill |
| **Steal** | Raising mainly to win the blinds when the others fold |

---

The rest of this document is the technical reference.

## Directory structure

```
poker-bot-engine-comp/
├── engine/                      Rust crate -> Python extension `nlhe_core` (PyO3 0.23, abi3-py39)
│   ├── Cargo.toml               rayon; pyo3 behind the `python` feature (cargo test runs without Python)
│   ├── pyproject.toml           maturin build
│   └── src/
│       ├── lib.rs               FFI: arg validation, GIL release (allow_threads), module init
│       ├── cards.rs             bitboard + id-set masks, xoshiro256++ RNG, weighted-range sampler
│       ├── eval.rs              table-free 5–7 card evaluator on 4×13-bit suit lanes
│       ├── clock.rs             solver deadline clock, native and in the browser
│       ├── wasm.rs              WebAssembly bindings for the browser demo
│       ├── equity.rs            chunked, deterministic, rayon-parallel MC equity vs N ranges
│       └── mccfr.rs             external-sampling MCCFR, RM+, linear averaging, arena infosets
├── python/nlhe_bot/
│   ├── engine.py                backend selector (NLHE_BACKEND=rust|python, auto-fallback)
│   ├── _core_py.py              reference implementation of nlhe_core (same signatures)
│   ├── protocol.py   [L1]       the only wire-format-aware module: from_raw / to_raw
│   ├── state.py      [L2]       hand reconstruction, positions, event → model/range updates
│   ├── ranges.py     [L2]       Bayesian 1326-combo ranges, quantile likelihoods
│   ├── cards.py                 169-class / 1326-combo indexing
│   ├── preflop.py    [L4]       compressed preflop table (format + O(1) lookup)
│   ├── pushfold.py   [L4]       ICM push/fold Nash (fictitious play, exact card removal)
│   ├── strategy.py   [L4]       router + exploitation tilt
│   ├── opponent.py   [L4]       Dirichlet-categorical opponent model
│   ├── icm.py        [L5]       Malmuth–Harville exact DP + exponential-race quadrature
│   ├── controls.py   [L5]       config, time manager, legalizer, failsafe
│   ├── telemetry.py  [L6]       JSONL decision log, counters, latency percentiles
│   └── agent.py                 Agent: wires L1→L6, exception-proof act()
├── assets/                      generated: preflop_equity.npy (169×169), hand_rank.json, preflop.bin
├── tools/gen_tables.py          equity matrix + hand ranking (Rust: seconds; Python: ~3 min)
├── tools/gen_preflop.py         preflop.bin from baseline or solver CSVs (--import DIR)
├── web/                         browser demo: page, styles, and py/session.py driving the real agent
├── tools/build_site.py          assembles the demo into _site/ (published by .github/workflows/pages.yml)
├── sim/local_sim.py             strict dealer (side pots, min-raise rules), cash/HU/SNG runners
└── tests/                       evaluator vs brute force, equity, MCCFR, ICM, push/fold, e2e legality
```

## Build & run

```bash
pip install numpy maturin
cd engine && python -m maturin build --release && pip install target/wheels/nlhe_core-*.whl
cd engine && cargo test --release --no-default-features                             # Rust unit tests, no Python needed
python -m unittest discover -s tests                     # uses Rust if importable, else Python
NLHE_BACKEND=python python -m unittest discover -s tests
python tools/gen_tables.py && python tools/gen_preflop.py   # regenerate assets (already committed)
python sim/local_sim.py --mode hu --opponent station --hands 300
python sim/local_sim.py --mode sng --tournaments 5
python tools/bench.py                                      # Rust vs Python speed
```

Do not build with `-C target-cpu=native` unless the build machine *is* the scoring machine. An
unsupported instruction raises SIGILL and the agent dies on its first hand. `x86-64-v3` is a safe
middle ground if the host is known to be AVX2-capable.

## The 6 layers

| # | Layer | Module(s) | Hot-path cost |
|---|---|---|---|
| 1 | Protocol | `protocol.py` | dict → dataclasses, $O(\text{players} + \text{history})$ |
| 2 | State | `state.py`, `ranges.py` | $O(1326)$ per new action event (numpy) |
| 3 | Equity | `eval.rs`, `equity.rs` | $\approx 25$ int ops/eval, rayon over 1024-sample chunks |
| 4 | Strategy | `strategy.py`, `mccfr.rs`, `preflop.py`, `pushfold.py`, `opponent.py` | table $O(1)$; push/fold $\approx 15$ ms; MCCFR = time budget |
| 5 | Controls | `icm.py`, `controls.py` | ICM curve: 17 points, each $O(n \cdot m \cdot Q)$ |
| 6 | Telemetry | `telemetry.py` | ring buffer + buffered JSONL; never touches stdio |

Data flow per decision: `raw → from_raw → HandState.observe (new events → Dirichlet counts and range
reweighting) → Strategy.decide → legalize → to_raw`. Every stage after `from_raw` sits inside a
`try`. Any exception becomes check/fold and increments `failsafe`. A crash or timeout forfeits
more than a passive action costs.

### FFI, memory, threads

* **Boundary shape.** Only flat Python primitives cross the FFI: `list[int]` cards, `list[tuple[int,int,float]]`
  ranges, floats. PyO3 converts them to `Vec`s once, and no Python object is touched inside the
  solve. Results come back as one tuple `(actions, probs, nodes)`. One FFI call per decision keeps
  boundary overhead in the microseconds, against solves of hundreds of milliseconds.
* **GIL.** `equity_vs_ranges` and `mccfr_solve` run inside `py.allow_threads`, so the interpreter
  stays live (watchdogs, telemetry flush) while rayon saturates the cores.
* **Threads.** One global rayon pool, sized once with `nlhe_core.init_threads(n)`. MCCFR runs one
  independent solver per worker with its own RNG and its own infoset table, so there are no locks,
  no atomics and no false sharing. Average-strategy accumulators are summed at the end (an ensemble
  of independent MCCFR runs). Equity uses fixed 1024-sample chunks seeded from `(seed, chunk)`, so
  results are bit-reproducible regardless of thread count.
* **Memory.** Infosets live in an arena `Vec<Node>`: 68 B each (`u8` action count, `[f32; 8]` regrets,
  `[f32; 8]` strategy sums), indexed by a `HashMap<u64, u32>` with an identity hasher (keys are
  already splitmix64-mixed). The traversal itself allocates nothing: actions, $\sigma$ and child values are
  stack arrays of `MAX_A = 8`. The arena can reallocate during recursion, so nodes are re-borrowed
  by index after child calls, never held by reference across them.
* **Hash collisions.** If a key reappears with a different action count, the node is reset (same
  rule in both backends) instead of indexing out of bounds.

### Bitboards

Card $c$, with $\mathrm{rank}(c) = c \gg 2$ and $\mathrm{suit}(c) = c \wedge 3$, sets bit
$16 \cdot \mathrm{suit}(c) + \mathrm{rank}(c)$ of the mask $m$. Each suit is a 13-bit lane. Below,
$\wedge$, $\vee$, $\oplus$ and $\neg$ are bitwise AND, OR, XOR and NOT, and $\ll$, $\gg$ are shifts.

Suit lanes, rank union and quads:

```math
s_i = (m \gg 16i) \wedge \mathtt{0x1FFF}, \qquad
r = \bigvee_{i=0}^{3} s_i, \qquad
\mathrm{quads} = \bigwedge_{i=0}^{3} s_i
```

Straight test, with the ace duplicated at bit 0 for the wheel:

```math
w = (r \ll 1) \vee \bigl( (r \gg 12) \wedge 1 \bigr), \qquad
\text{straight} \iff \bigwedge_{k=0}^{4} (w \gg k) \neq 0
```

Rank counts, from a bit-sliced 2-bit adder run across the lanes $s = s_0, \dots, s_3$ ($b_1$ is
updated before $b_0$):

```math
\begin{aligned}
b_1 &\leftarrow b_1 \oplus (b_0 \wedge s), & \qquad \mathrm{trips} &= b_0 \wedge b_1, \\
b_0 &\leftarrow b_0 \oplus s, & \qquad \mathrm{pairs} &= b_1 \wedge \neg b_0
\end{aligned}
```

A 5-flush among $\le 7$ cards leaves $\le 2$ other cards, so it rules out quads and full houses; the flush
test runs first. The result word is $(\mathrm{cat} \ll 20) \vee (\text{5 rank nibbles})$, so a single integer compare
orders any two hands. There are no lookup tables, so it doesn't evict the solver's working set
from L1/L2 (a 2+2-style table is over 100 MB).

## Postflop: real-time MCCFR

**Game.** At each heads-up postflop decision we re-solve the subgame rooted at the current node.
Inputs are both players' Bayesian ranges, effective stacks, and the bets already made on this street.

**External-sampling MCCFR.** Iteration $t$ samples chance (both hands card-removal-consistently,
then the full runout) and alternates the traverser $i$. At the traverser's nodes every action is expanded.
At opponent nodes one action is sampled from $\sigma^t$, and $\sigma^t$ is added to the average with weight $t$.

Current strategy, where $R^{+} = \max(0, R)$ (uniform if every $R(I,a) \le 0$):

```math
\sigma^t(I,a) = \frac{R^{+}(I,a)}{\sum_{b} R^{+}(I,b)}
```

Regret-matching+ update:

```math
R(I,a) \leftarrow \max\left( 0,\; R(I,a) + v(I \to a) - \sum_{b} \sigma^t(I,b)\, v(I \to b) \right)
```

Linear averaging, and the resulting average strategy:

```math
S(I,a) \leftarrow S(I,a) + t\, \sigma^t(I,a), \qquad
\bar{\pi}(I,a) = \frac{S(I,a)}{\sum_{b} S(I,b)}
```

**Information abstraction.**
* Root street: each combo's EHS vs the opposing range (MC), mapped to an equal-mass percentile
  bucket inside its own range. Ties share a bucket. Without that, identical-strength air gets
  split across buckets and one air combo inherits a nut bucket's betting line. The test suite
  caught exactly that bug.
* Later streets: hand strength vs a fixed 24-combo probe of the opposing range (imperfect recall,
  as in Pluribus).

**Action abstraction.** With $P$ the pot (raises are sized on the pot after calling), the action set is

```math
\mathcal{A} = \lbrace \text{fold},\ \text{check/call},\ 0.33P,\ 0.66P,\ 1.0P,\ \text{all-in} \rbrace
```

Bets are floored at min-raise, sizes within 2% of a shove collapse into all-in,
duplicates are removed, and raises are capped at 3 per street.

**ICM inside the solver.** In ICM mode, terminal utilities come from an ICM curve, not chips (see
below). The solver therefore finds the $EV equilibrium directly. A cEV strategy with a risk fudge
bolted on afterwards is not the same thing.

**Verified behaviour** (`tests/test_core.py::test_river_polarisation`). On a river where the hero
holds nuts or air against a bluff-catching range, nuts bet $\approx 100$% (83% shove) and air bluffs $\approx 40$%.
The indifference solution for a $5\times$ pot shove is $\text{bluffs} : \text{value} = 0.45 : 0.55$, and the result is
within abstraction and sampling error of that.

**Multiway pots** (3+ players) don't go through CFR, because 3-player CFR has no equilibrium
guarantee and the tree explodes. They use equity vs the joint ranges with value and pot-odds
thresholds, with calls priced under ICM when $\ge 30$% of the stack is at risk.

## Preflop

* `assets/preflop.bin` is 140 contexts (situation $\times$ hero position $\times$ opener position $\times$ 4 depth buckets)
  $\times$ 169 classes $\times$ 4 actions in u8. That is 95 KB raw and 2.6 KB zlib. Lookup is one dict hit plus a
  row index.
* **The shipped contents are a baseline, not a solve.** They are built from published 6-max
  frequency targets: hands ordered by equity vs the range they face, value 3-bets plus
  suited-blocker bluffs taken from the bottom of the continuing range. Drop solver output in with
  `tools/gen_preflop.py --import DIR` (CSV per context: `hand,fold,call,raise,allin`); the format
  and lookup stay the same. This is the single highest-leverage upgrade available.

**Unopened at $\le 15$ bb: push/fold.** For each player behind, solve the heads-up ICM Nash (hero shoves,
they call) by fictitious play on the $169 \times 169$ equity matrix $W \circ E$, with exact card removal
($W_{ij}$ is the number of compatible combo pairs). This takes $\approx 15$ ms. Their call range is shrunk
toward the Dirichlet-observed call frequency once there is evidence. Then

```math
\mathrm{EV}_{\$}(\text{shove}) = P(\text{all fold})\, V(\text{steal})
+ \sum_{j} P(j \text{ first caller}) \bigl[ e_j\, V(\text{win}_j) + (1 - e_j)\, V(\text{lose}_j) \bigr]
```

Verified: 10bb heads-up chip-EV gives SB push 58.2% / BB call 37.4%, against published Nash
$\approx 58/37$. On a bubble, the ICM calling range shrinks by more than 5 points.

**Facing all-in or commit-level bets** at any depth: an exact $EV call, requiring

```math
e \ge e^{*} = \frac{V_{\text{fold}} - V_{\text{lose}}}{V_{\text{win}} - V_{\text{lose}}}
```

with $e$ the MC equity vs the shover's Bayesian range.

## ICM: cEV → $EV

**Malmuth–Harville.** For stacks $s_i$ with total $S = \sum_i s_i$, a finishing order $\pi$ has probability

```math
P(\pi) = \prod_{k} \frac{s_{\pi_k}}{S - \sum_{j \lt k} s_{\pi_j}}
```

* `icm_exact` runs a forward DP over subsets of already-placed players, in
  $O\left( n \sum_{k \le m} \binom{n}{k} \right)$, for $n \le 10$.
* `icm_player` handles the whole field (100+ players, $\approx 2$ ms). MH is the same as an exponential
  race, $T_j \sim \mathrm{Exp}(s_j)$, where finishing earlier means a better place.

The exponential race gives each place probability as a one-dimensional integral:

```math
P(\mathrm{place}_i = k) = \int_{0}^{1} \mathrm{PoissonBinomial}_{k-1}\bigl( \lbrace p_j(u) \rbrace_{j \neq i} \bigr)\, du,
\qquad p_j(u) = 1 - (1 - u)^{s_j / s_i}
```

When $s_j \ll s_i$ the integrand has an unbounded derivative as $u \to 1$. Substituting
$1 - u = y^{\gamma}$ with $\gamma = 1 / \min_j (s_j / s_i)$ makes every exponent $\ge 1$. With 64-point
Gauss–Legendre the worst relative error is $4 \times 10^{-7}$ against the exact DP, even at $500:1$
stack ratios (tested).

**In the solver.** For a heads-up subgame with $T = \text{behind}_0 + \text{behind}_1 + \text{pot}$, every other stack is
fixed and the deeper player's surplus is not at risk. Each terminal is fully described by
player 0's final stack $x \in [0, T]$. We precompute, on a 17-point grid,

```math
u_p(x) = \frac{\mathrm{ICM}_p(x_0, x_1) - \mathrm{ICM}_p(\text{now})}{\lambda}, \qquad
\lambda = \frac{\sum \text{payouts}}{\sum \text{chips}}
```

where the two players' final stacks are

```math
x_0 = x + \text{surplus}_0, \qquad x_1 = T - x + \text{surplus}_1
```

and the Rust solver interpolates linearly at each terminal. Dividing by $\lambda$ puts utilities in
"ICM chips", the same scale as cEV, so RM+ regret magnitudes are comparable with ICM on or off.
The game is no longer zero-sum: chips lost by both players flow to the rest of the field, which
is the whole point of ICM. MCCFR still runs on it, and the result is the risk-averse play you want.

**Blind escalation** reaches the decision through three channels. (1) Effective stack in bb
selects the regime: the table's depth buckets, then push/fold at $\le 15$ bb. (2) Antes and blinds are
dead money in every push/fold and all-in EV, so steals widen as levels rise. (3) ICM is always
evaluated on current stacks, so bubble factors move as stacks shrink relative to the field.
Not implemented: future-game simulation (FGS), i.e. the cost of blinding down over the next orbits.

**Decision rule.** Every all-in and CFR terminal computes, over the outcomes $\omega$ of action $a$,

```math
\mathrm{EV}_{\$}(a) = \sum_{\omega} P(\omega \mid a)\, \mathrm{ICM}\bigl( \text{stacks after } \omega \bigr)
```

Call if and only if

```math
e \ge \frac{\mathrm{ICM}(\text{fold}) - \mathrm{ICM}(\text{lose})}{\mathrm{ICM}(\text{win}) - \mathrm{ICM}(\text{lose})}
```

The bubble factor is the ratio of what a loss costs to what a win gains:

```math
\text{bubble factor} = \frac{\text{loss}}{\text{gain}}
= \frac{\mathrm{ICM}(\text{fold}) - \mathrm{ICM}(\text{lose})}{\mathrm{ICM}(\text{win}) - \mathrm{ICM}(\text{fold})}
```

**Chip-scored events.** Pass no payouts, or a flat structure, and ICM switches off
(`TournamentContext.active`). If the competition scores total chips won rather than finishing
places, ICM *loses* money; confirm the scoring rule before enabling it.

## Exploitation: Dirichlet model

For each opponent and each context (unopened, vs-open, vs-3bet, vs-shove, postflop first-to-act,
postflop vs-bet), the action frequencies have the prior

```math
\theta \sim \mathrm{Dir}(\kappa\, b)
```

with a GTO-ish baseline $b$ and $\kappa = 12$ pseudo-observations. Counts decay by $\gamma = 0.997$
per hand, giving an effective memory of $1 / (1 - \gamma) \approx 333$ hands, which tracks bots that
adapt within a session.

**Posterior.** For action counts $n_k$ with $N = \sum_k n_k$, the posterior mean $m_k$ and variance are

```math
m_k = \mathbb{E}[\theta_k] = \frac{\kappa\, b_k + n_k}{\kappa + N}, \qquad
\mathrm{Var}[\theta_k] = \frac{m_k (1 - m_k)}{\kappa + N + 1}
```

**Signal.** Deviate only if $\lvert z \rvert \gt 1$, with weight $\lambda$, where

```math
\lvert z \rvert = \frac{\lvert m - b \rvert}{\mathrm{sd}}, \qquad
\lambda = \min\left( 0.6,\; \frac{N}{N + \kappa} \right)
```

This is a shrinkage estimator: unexploitable at $N = 0$, leaning in as evidence accumulates.

**Ranges.** Every observed action multiplies combo weights by a likelihood over the combo's
strength *quantile within the current range*, with cut-points from the posterior frequencies
(polarised for bets, a capped band plus traps for calls). Logistic edges keep weights from ever
reaching zero, so a mis-specified model stays recoverable. The same rule works on every street.

**Policy tilt.** The policy $\pi$ is reweighted as

```math
\pi'(a) \propto \bigl( \pi(a) + \varepsilon\, \mathbf{1}[\Delta_a \gt 0] \bigr) \exp(\eta\, \Delta_a)
```

where $\Delta$ is the fold-to-bet surplus on bluffs and
thin value; showdown bluff rate and aggression on bluff-catcher calls. Preflop: steal wider when
the players behind over-fold to opens, defend wider against loose openers.

## Verified vs. not

Both backends pass the full suite (`python -m unittest discover -s tests`, 19/19 on Rust and on
Python), and `cargo test --release --no-default-features` passes 6/6. Covered: evaluator vs
brute-force 5-of-7 on 3000 hands plus edge cases plus category frequencies; equity vs exact
enumeration (AhAs vs KdKc $= 0.81255$ over all 1,712,304 boards); MCCFR river polarisation and
legal amounts; ICM exact vs textbook and quadrature vs exact; HU push/fold vs published Nash;
ICM tightening; Dirichlet shrinkage/forgetting; range narrowing; end-to-end with zero illegal
actions and zero failsafes.

Speed (`python tools/bench.py`, 8 cores):

| | Python | Rust | |
|---|---|---|---|
| evaluate(), one FFI call per hand | 0.39 M/s | 3.3 M/s | $9\times$: the boundary crossing dominates |
| evaluator inside one Rust call | | 150 M/s | $390\times$: why the FFI is one call per *decision* |
| MC equity, 20k samples | 5 calls/s | 1,550 calls/s | $320\times$ |
| MCCFR, turn, 100-combo ranges | 970 it/s | 563,000 it/s | $580\times$ |

Time control: MCCFR is *anytime*. Workers check a wall-clock deadline every 256 iterations,
because iteration cost varies $\approx 10\times$ between a deep flop and a short river, so predicting an
iteration count overshot by up to $10\times$ (measured max 3.2 s on a 0.3 s budget; 259 ms after the fix).

Local sim on Rust (1000 hands HU, 100bb, 0.3 s budget): $+476$ bb/100 vs a calling station,
$+27$ to $+54$ bb/100 vs the TAG bot. These are small samples against weak bots: a smoke test, not
a strength claim.

The Rust toolchain used was the GNU host (`rustup-init --default-host x86_64-pc-windows-gnu`),
which avoids installing Visual Studio.

Known limits / next steps, highest value first:
1. Replace the baseline preflop table with real solver output (`--import`).
2. Wire `protocol.from_raw/to_raw` to the actual competition template (the only integration point).
3. Set `Config.time_budget` from the real per-action clock (the solver obeys it by itself).
4. Add depth-limited solving with leaf value estimates on the flop at 100bb (the full-depth
   re-solve is the right call for turn and river, and coarse on deep flops).
5. Add FGS for blind-escalation pressure, and a multiway solver if multiway pots turn out common.
