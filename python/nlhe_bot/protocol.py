"""Protocol layer: the *only* module that knows the competition's wire format.

Everything downstream consumes `Observation` and returns `Decision`. To target the real
competition template, edit `from_raw` / `to_raw` (and nothing else). The defaults accept a
plain dict with the field names below, with cards as ints (rank*4+suit) or strings ("Ah").
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .cards import card_from_str

STREETS = ("preflop", "flop", "turn", "river")


@dataclass
class PlayerView:
    seat: int
    pid: str              # stable within a session (name or seat); anonymous across tables
    stack: float          # chips behind (not counting chips already bet)
    bet: float = 0.0      # chips committed on the current street
    committed: float = 0.0  # chips committed this hand (incl. blinds/antes)
    folded: bool = False
    all_in: bool = False


@dataclass
class ActionEvent:
    seat: int
    street: str
    kind: str             # post | fold | check | call | bet | raise | allin
    amount: float = 0.0   # street total for that player after the action ("raise to")


@dataclass
class Legal:
    can_fold: bool
    can_check: bool
    call_amount: float    # chips to add to call (0 if check)
    min_raise_to: float   # street total; 0 if raising is impossible
    max_raise_to: float


@dataclass
class Observation:
    hand_id: str
    hero_seat: int
    button_seat: int
    players: list         # [PlayerView] in seat order, including busted/folded seats
    hole: list
    board: list
    street: str
    pot: float            # everything in the middle, including current-street bets
    sb: float
    bb: float
    ante: float
    legal: Legal
    history: list = field(default_factory=list)   # [ActionEvent] for this hand, in order
    time_left: Optional[float] = None             # seconds for this decision, if provided
    tournament: Optional[dict] = None             # {"payouts": [...], "off_table_stacks": [...]}

    def player(self, seat):
        for p in self.players:
            if p.seat == seat:
                return p
        raise KeyError(seat)

    @property
    def hero(self):
        return self.player(self.hero_seat)


@dataclass
class Decision:
    kind: str             # fold | check | call | raise
    amount: float = 0.0   # raise-to street total when kind == raise
    info: dict = field(default_factory=dict)


def _card(c):
    return c if isinstance(c, int) else card_from_str(c)


def from_raw(raw) -> Observation:
    """Map the competition's observation to `Observation`. Adjust field names here."""
    if isinstance(raw, Observation):
        return raw
    players = [PlayerView(seat=p["seat"], pid=str(p.get("pid", p.get("name", p["seat"]))),
                          stack=float(p["stack"]), bet=float(p.get("bet", 0)),
                          committed=float(p.get("committed", p.get("bet", 0))),
                          folded=bool(p.get("folded", False)), all_in=bool(p.get("all_in", False)))
               for p in raw["players"]]
    lg = raw["legal"]
    legal = Legal(can_fold=bool(lg.get("can_fold", True)), can_check=bool(lg.get("can_check", False)),
                  call_amount=float(lg.get("call_amount", 0)), min_raise_to=float(lg.get("min_raise_to", 0)),
                  max_raise_to=float(lg.get("max_raise_to", 0)))
    hist = [ActionEvent(seat=e["seat"], street=e["street"], kind=e["kind"], amount=float(e.get("amount", 0)))
            for e in raw.get("history", [])]
    return Observation(hand_id=str(raw.get("hand_id", "")), hero_seat=raw["hero_seat"],
                       button_seat=raw["button_seat"], players=players,
                       hole=[_card(c) for c in raw["hole"]], board=[_card(c) for c in raw.get("board", [])],
                       street=raw.get("street") or STREETS[{0: 0, 3: 1, 4: 2, 5: 3}[len(raw.get("board", []))]],
                       pot=float(raw["pot"]), sb=float(raw["sb"]), bb=float(raw["bb"]),
                       ante=float(raw.get("ante", 0)), legal=legal, history=hist,
                       time_left=raw.get("time_left"), tournament=raw.get("tournament"))


def to_raw(d: Decision):
    """Map a `Decision` to the competition's action format. Adjust here."""
    if d.kind == "raise":
        return {"action": "raise", "amount": d.amount}
    return {"action": d.kind, "amount": 0}
