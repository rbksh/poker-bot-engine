"""Game sessions behind the web page: you against the bot, and the bot in a sit-and-go.

Both drive the repository's own dealer (`sim/local_sim.py`) and the real `Agent`. Each call
returns plain data ("frames") for the page to draw, so no poker rule lives in JavaScript.
"""
from __future__ import annotations

import json
import random

from local_sim import TAG, AgentBot, Bot, CallingStation, Maniac, Nit, Table, make_agent
from nlhe_bot.icm import icm_exact

# What the page may show about a decision. Stack traces stay in telemetry.
DECISION_KEYS = ("path", "ms", "action", "amount", "acts", "probs", "nodes", "eq", "req", "sit",
                 "pos", "ev_shove", "ev_fold", "icm", "failsafe")


def _decision(agent):
    rec = agent.tel.ring[-1]
    return {k: rec[k] for k in DECISION_KEYS if k in rec}


def _frame(table, names, show, actor=None, decision=None, **extra):
    """Public state of the table. Hole cards are included only for seats in `show`."""
    st = table.state
    hist = st["history"]
    return {
        "hand": table.hand_no, "street": st["street"], "board": list(st["board"]),
        "pot": sum(st["committed"]), "button": st["button"], "blinds": [table.sb, table.bb],
        "actor": actor, "event": dict(hist[-1]) if hist else None, "decision": decision,
        "seats": [{"name": nm, "stack": st["stack"][i], "bet": st["bet"][i],
                   "in": st["in_hand"][i], "folded": st["folded"][i],
                   "hole": list(st["hole"][i]) if i in show and st["hole"][i] else None}
                  for i, nm in enumerate(names)],
        **extra,
    }


class HeadsUp:
    """You (seat 0) against the bot (seat 1). Stacks reset every hand."""

    NAMES = ("YOU", "NLHE-BOT")
    STACK, SB, BB = 10_000.0, 50.0, 100.0

    def __init__(self, seed=None, budget=0.6):
        self.agent = make_agent(budget)
        self.table = Table([Bot(), AgentBot(self.agent)], [self.STACK] * 2, self.SB, self.BB,
                           seed=random.randrange(1 << 30) if seed is None else seed)
        self.hands, self.net = 0, 0.0
        self.steps = None

    def deal(self):
        if self.steps is not None:
            raise ValueError("finish the current hand first")
        self.table.stacks = [self.STACK] * 2
        self.thoughts = []
        self.steps = self.table.hand_steps(self.hands % 2)
        return self._run(None)

    def act(self, action, amount=0):
        if self.steps is None:
            raise ValueError("no hand in progress")
        L = self.legal
        allowed = {"fold": L["can_fold"], "check": L["can_check"], "call": L["call_amount"] > 0,
                   "raise": L["max_raise_to"] > 0}
        if not allowed.get(action):
            raise ValueError(f"cannot {action} here")
        if action == "raise":
            amount = min(max(float(amount), L["min_raise_to"]), L["max_raise_to"])
        return self._run({"action": action, "amount": amount})

    def _run(self, reply):
        """Feed `reply` to the dealer, then let the bot act until it is your turn or the end."""
        frames = []
        while True:
            try:
                seat, raw = self.steps.send(reply)
            except StopIteration as done:
                return self._finish(frames, done.value)
            frames.append(_frame(self.table, self.NAMES, {0}, actor=seat))
            if seat == 0:
                self.legal = raw["legal"]
                return {"frames": frames, "legal": self.legal, "done": False}
            reply = self.agent.act(raw)
            self.thoughts.append({"street": raw["street"], "board": raw["board"],
                                  "pot": raw["pot"], **_decision(self.agent)})

    def _finish(self, frames, showdown):
        self.steps = None
        self.hands += 1
        won = self.table.stacks[0] - self.STACK
        self.net += won
        # The hand is over, so the bot's cards and reasoning can be shown.
        frames.append(_frame(self.table, self.NAMES, {0, 1}, result=won, showdown=bool(showdown)))
        return {"frames": frames, "legal": None, "done": True, "hands": self.hands,
                "net": self.net, "thoughts": self.thoughts}


class SitAndGo:
    """The bot (seat 0) in an eight-seat tournament against simple rule-based bots."""

    NAMES = ("NLHE-BOT", "TAG-1", "STATION", "MANIAC", "NIT-1", "TAG-2", "NIT-2", "TAG-3")
    STACK, LEVEL_HANDS, HAND_LIMIT = 2000.0, 25, 200
    LEVELS = ((10, 20), (15, 30), (25, 50), (50, 100), (75, 150), (100, 200), (150, 300), (200, 400))
    PAYOUTS = (50.0, 30.0, 20.0)

    def __init__(self, seed=None, budget=0.15):
        self.rng = random.Random(seed)
        self.agent = make_agent(budget)
        self.results = []
        self._new_table()

    def _new_table(self):
        self.agent.new_table()
        s = [self.rng.randrange(1 << 30) for _ in range(5)]
        bots = [AgentBot(self.agent), TAG(s[0]), CallingStation(), Maniac(s[1]), Nit(), TAG(s[2]),
                Nit(), TAG(s[3])]
        self.table = Table(bots, [self.STACK] * 8, *self.LEVELS[0], seed=s[4])
        self.button = self.rng.randrange(8)
        self.place = None
        self.steps = self.pending = None

    def step(self):
        """Advance by one action (or deal the next hand) and return one frame."""
        if self.place is not None:
            self._new_table()
        decision = None
        try:
            if self.steps is None:
                self._deal()
                self.pending = next(self.steps)
            else:
                seat, raw = self.pending
                reply = self.table.bots[seat].act(raw)
                if seat == 0:
                    decision = {**_decision(self.agent), "hole": raw["hole"],
                                "street": raw["street"], "board": raw["board"], "pot": raw["pot"]}
                self.pending = self.steps.send(reply)
        except StopIteration:
            return self._finish(decision)
        return self._view(decision, actor=self.pending[0])

    def _deal(self):
        t = self.table
        while t.stacks[self.button] <= 0:
            self.button = (self.button + 1) % 8
        t.sb, t.bb = self.LEVELS[min(t.hand_no // self.LEVEL_HANDS, len(self.LEVELS) - 1)]
        alive = sum(s > 0 for s in t.stacks)
        t.tournament = {"payouts": list(self.PAYOUTS[:alive])}
        self.before = list(t.stacks)
        self.steps = t.hand_steps(self.button)

    def _finish(self, decision):
        t = self.table
        self.steps = self.pending = None
        self.button = (self.button + 1) % 8
        net = [a - b for a, b in zip(t.stacks, self.before)]
        left = [s for s in t.stacks if s > 0]
        if t.stacks[0] <= 0:
            # Players busting in the same hand rank by the chips they started it with.
            same = [i for i in range(1, 8) if t.stacks[i] <= 0 < self.before[i]]
            self.place = 1 + len(left) + sum(self.before[i] > self.before[0] for i in same)
            prize = self.PAYOUTS[self.place - 1] if self.place <= 3 else 0.0
        elif len(left) == 1:
            self.place, prize = 1, self.PAYOUTS[0]
        elif t.hand_no >= self.HAND_LIMIT:
            self.place = 1 + sum(s > t.stacks[0] for s in t.stacks)
            prize = float(icm_exact(left, list(self.PAYOUTS[:len(left)]))[0])
        if self.place is not None:
            self.results.append((self.place, prize))
        return self._view(decision, net=net)

    def _view(self, decision, actor=None, **extra):
        n = len(self.results)
        return _frame(self.table, self.NAMES, range(8), actor=actor, decision=decision,
                      left=sum(s > 0 for s in self.table.stacks), place=self.place,
                      played=n, avg_prize=sum(p for _, p in self.results) / n if n else None,
                      **extra)


_sessions = {}


def call(name, method, args="[]"):
    """Single JSON entry point for the page. `method` "new" (re)creates the session."""
    if method == "new":
        _sessions[name] = {"duel": HeadsUp, "sng": SitAndGo}[name](**(json.loads(args) or {}))
        return "null"
    if method not in {"deal", "act", "step"}:
        raise ValueError(f"unknown method {method}")
    return json.dumps(getattr(_sessions[name], method)(*json.loads(args)), default=float)
