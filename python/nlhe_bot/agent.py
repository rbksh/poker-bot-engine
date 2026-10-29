"""The competition-facing Agent: wires Protocol -> State -> Strategy -> Controls -> Telemetry.

Integration: subclass/rename to match the template's class and method names, and adapt
`protocol.from_raw` / `protocol.to_raw`. The agent is resilient by construction: any
exception inside the pipeline degrades to check/fold and is counted in telemetry.
"""
from __future__ import annotations

import time
import traceback

from . import engine as core
from .controls import Config, TimeManager, safe_default
from .icm import ICMModel, TournamentContext
from .opponent import OpponentBook
from .protocol import from_raw, to_raw
from .state import HandState
from .strategy import Strategy
from .telemetry import Telemetry


class Agent:
    def __init__(self, config: Config | None = None, tournament: TournamentContext | None = None):
        self.cfg = config or Config()
        self.tel = Telemetry()
        self.tm = TimeManager(self.cfg, core.BACKEND)
        self.book = OpponentBook()
        self.strategy = Strategy(self.cfg, self.tm, self.tel)
        self.tournament = tournament
        self.hand = None
        self._table_key = None

    # -------------------------------------------------------------- lifecycle hooks
    def new_table(self):
        """Call when moved to a new table: opponents are anonymous, so forget them."""
        self.book.reset()

    def _sync(self, obs):
        table_key = tuple(sorted(p.pid for p in obs.players))
        if self._table_key is not None and table_key != self._table_key:
            # a new set of opponents -> the old profiles describe nobody here
            overlap = len(set(table_key) & set(self._table_key)) / max(1, len(table_key))
            if overlap < 0.5:
                self.book.reset()
        self._table_key = table_key
        if self.hand is None or self.hand.hand_id != obs.hand_id:
            self.hand = HandState(obs, self.book)
        self.hand.observe(obs)

    def observe(self, raw):
        """Optional: feed observations where the hero does not act (keeps the model current)."""
        try:
            self._sync(from_raw(raw))
        except Exception:  # noqa: BLE001
            self.tel.count("observe_error")

    def hand_over(self, raw, showdown=None):
        """Optional: final observation + {seat: [c1, c2]} of revealed hands."""
        try:
            obs = from_raw(raw)
            self._sync(obs)
            if showdown:
                self._learn_showdown(obs, showdown)
        except Exception:  # noqa: BLE001
            self.tel.count("hand_over_error")

    def _learn_showdown(self, obs, showdown):
        from ._core_py import evaluate
        river_aggr = {e.seat for e in obs.history if e.street == "river" and e.kind in ("bet", "raise", "allin")}
        for seat, cards in showdown.items():
            if seat == obs.hero_seat or seat not in river_aggr or len(obs.board) < 5:
                continue
            cat = evaluate(list(cards) + list(obs.board)) >> 20
            self.book.get(obs.player(seat).pid).observe_showdown(was_bluff=cat <= 1)

    # -------------------------------------------------------------- decision
    def act(self, raw):
        t0 = time.perf_counter()
        obs = None
        try:
            obs = from_raw(raw)
            self._sync(obs)
            icm = self._icm(obs)
            d = self.strategy.decide(obs, self.hand, self.book, icm)
        except Exception as e:  # noqa: BLE001
            self.tel.count("failsafe")
            if obs is None:
                return {"action": "fold", "amount": 0}
            d = safe_default(obs, f"{type(e).__name__}: {e}")
            d.info["trace"] = traceback.format_exc(limit=3)
        d.info["ms"] = round((time.perf_counter() - t0) * 1e3, 2)
        d.info.setdefault("path", "?")
        self.tel.decision({"hand": obs.hand_id, "street": obs.street, "action": d.kind,
                           "amount": d.amount, **d.info})
        return to_raw(d)

    def _icm(self, obs):
        ctx = self.tournament
        if obs.tournament:
            ctx = TournamentContext(payouts=list(obs.tournament.get("payouts", [])),
                                    off_table_stacks=list(obs.tournament.get("off_table_stacks", [])))
        return ICMModel(ctx) if ctx is not None else None
