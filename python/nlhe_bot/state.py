"""State layer: incremental hand reconstruction from the observation's action history.

Per hand it maintains positions, the preflop betting situation, and a Bayesian `Range` for
every seat (hero included -- the solver needs the hero's *perceived* range for balance).
Each new ActionEvent is classified into an opponent-model context, fed to that player's
Dirichlet profile, and used to reweight the actor's range. Work per event is O(1326).
"""
from __future__ import annotations

from .opponent import CONTEXTS, OpponentBook, OpponentProfile
from .preflop import position_names
from .ranges import _ID_MASK, Range, postflop_strength, preflop_strength

AGGR = {"bet", "raise", "allin"}
STREET_LEN = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}


class HandState:
    def __init__(self, obs, book: OpponentBook):
        self.hand_id = obs.hand_id
        self.book = book
        self.hero_seat = obs.hero_seat
        self._baseline = OpponentProfile()  # prior-only profile used for the hero's own range
        dealt = [p for p in obs.players if p.stack + p.committed > 0]
        seats = [p.seat for p in dealt]
        n = len(seats)
        k = seats.index(obs.button_seat) if obs.button_seat in seats else 0
        cw = seats[k:] + seats[:k]  # clockwise from the button
        names = position_names(n)
        self.pos = {}
        if n == 2:
            self.pos = {cw[0]: "HU_SB", cw[1]: "BB"}
        else:
            self.pos = {cw[0]: "BTN", cw[1]: "SB", cw[2]: "BB"}
            for i, nm in enumerate(names[:-3]):
                self.pos[cw[3 + i]] = nm
        self.post_order = cw[1:] + cw[:1]  # first to act postflop -> last
        self.pid = {p.seat: p.pid for p in obs.players}
        self.ranges = {s: Range() for s in seats}
        for s in seats:
            if s != self.hero_seat:
                book.get(self.pid[s]).new_hand()
        self.n_events = 0
        self._street = None
        self.level = 0.0
        self.raises = 0
        self.opener = None          # first voluntary raiser preflop
        self.last_aggressor = None
        self.limpers = 0
        self.shove_seat = None
        self._strength_cache = {}

    # ------------------------------------------------------------------ events
    def _strength(self, street, board):
        """Strength of every board-compatible combo; cached per (street, board), shared by seats."""
        b = board[:STREET_LEN[street]]
        key = (street, tuple(b))
        s = self._strength_cache.get(key)
        if s is None:
            if street == "preflop":
                s = preflop_strength()
            else:
                dead = 0
                for c in b:
                    dead |= 1 << c
                s = postflop_strength(b, (_ID_MASK & dead) == 0)
            self._strength_cache[key] = s
        return s

    def _context(self, ev):
        if ev.street == "preflop":
            if self.shove_seat is not None and ev.kind in ("fold", "call"):
                return "pf_vs_shove", "call" if ev.kind == "call" else "fold"
            if self.raises == 0:
                if ev.kind == "check":
                    return None, None  # BB option: uninformative
                return "pf_unopened", {"fold": "fold", "call": "limp"}.get(ev.kind, "raise")
            ctx = "pf_vs_open" if self.raises == 1 else "pf_vs_3bet"
            agg = "3bet" if ctx == "pf_vs_open" else "4bet"
            return ctx, {"fold": "fold", "call": "call", "check": "call"}.get(ev.kind, agg)
        if self.level == 0:
            return "post_first", "check" if ev.kind == "check" else "bet"
        return "post_vs_bet", {"fold": "fold", "call": "call"}.get(ev.kind, "raise")

    def observe(self, obs):
        """Consume history events not yet seen (call on every observation)."""
        board = obs.board
        for ev in obs.history[self.n_events:]:
            self.n_events += 1
            if ev.street != self._street:
                self._street = ev.street
                self.level = 0.0
                self.raises = 0
            if ev.kind == "post":
                self.level = max(self.level, ev.amount)
                continue
            ctx, label = self._context(ev)
            if ctx is not None:
                prof = self._baseline if ev.seat == self.hero_seat else self.book.get(self.pid[ev.seat])
                if ev.seat != self.hero_seat:
                    prof.observe(ctx, label)
                self._update_range(ev.seat, ctx, label, prof, ev.street, board)
            if ev.kind in AGGR and ev.amount > self.level:
                self.level = ev.amount
                self.raises += 1
                self.last_aggressor = ev.seat
                if ev.street == "preflop" and self.opener is None:
                    self.opener = ev.seat
                if ev.kind == "allin" and ev.street == "preflop":
                    self.shove_seat = ev.seat
            elif ev.street == "preflop" and ev.kind == "call" and self.raises == 0:
                self.limpers += 1

    def _update_range(self, seat, ctx, label, prof, street, board):
        labels, _ = CONTEXTS[ctx]
        mean, _, _ = prof.posterior(ctx)
        aggr_lab = [a for a in labels if a not in ("fold", "call", "limp", "check")]
        pas_lab = [a for a in labels if a in ("call", "limp", "check")]
        freqs = {"aggr": sum(mean[a] for a in aggr_lab), "passive": sum(mean[a] for a in pas_lab),
                 "fold": mean.get("fold", 0.0)}
        kind = "aggr" if label in aggr_lab else ("fold" if label == "fold" else "passive")
        if kind == "fold":
            return  # folded ranges never matter again
        r = self.ranges[seat]
        dead = 0
        for c in board[:STREET_LEN[street]]:
            dead |= 1 << c
        r.remove_dead(dead)
        strength = self._strength(street, board)
        r.update(kind, freqs, strength, beta=0.15 if street == "preflop" else 0.25)

    # ------------------------------------------------------------------ queries
    def situation(self):
        """Preflop situation for the hero right now."""
        if self.raises == 0:
            return "rfi"
        if self.raises == 1:
            return "vs_open"
        if self.raises == 2:
            return "vs_3bet" if self.opener == self.hero_seat else "vs_open_3bet"
        return "vs_4bet"
