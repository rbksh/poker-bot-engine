"""Controls layer, part 2: configuration, time management, legality, failsafe.

ICM (part 1) lives in icm.py. This module guarantees two invariants regardless of what the
Strategy layer does: (1) every emitted action is legal, (2) a decision is always returned
inside the time budget (the MCCFR solver is anytime and stops at its deadline, and any
exception degrades to a safe action instead of a crash/timeout forfeit).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

from .protocol import Decision


@dataclass
class Config:
    time_budget: float = float(os.environ.get("NLHE_TIME_BUDGET", 1.0))  # s per decision
    safety: float = 0.35          # fraction of budget held back (GC, IPC, Python overhead)
    pushfold_bb: float = 15.0     # effective stack at/below which preflop is push/fold
    bet_fracs: tuple = (0.33, 0.66, 1.0)
    max_raises: int = 3
    n_buckets: int = 8
    max_iters: int = 2_000_000    # MCCFR upper bound; normally the deadline stops it first
    max_combos_rust: int = 1000
    max_combos_python: int = 120
    exploit: bool = True
    exploit_eta: float = 8.0
    icm: bool = True
    seed: int = 0x5EED


class TimeManager:
    """Per-decision time budget. The solver is anytime (it stops at the deadline itself), so
    this only decides *how much* time to hand it; no throughput prediction is needed."""

    def __init__(self, cfg: Config, backend: str):
        self.cfg = cfg
        self.backend = backend

    def budget(self, time_left=None):
        b = self.cfg.time_budget
        if time_left is not None:
            b = min(b, 0.5 * float(time_left))
        return max(0.02, b * (1 - self.cfg.safety))


def _chip_round(x, integral):
    return float(math.floor(x + 1e-9)) if integral else round(x, 2)


def legalize(obs, kind, raise_to=None, info=None) -> Decision:
    """Map an intended action onto the legal action set."""
    L = obs.legal
    info = info or {}
    integral = all(float(p.stack).is_integer() and float(p.bet).is_integer() for p in obs.players) \
        and float(obs.bb).is_integer()
    if kind == "fold":
        if L.can_check or L.call_amount <= 0:
            return Decision("check", 0.0, info)  # never fold when checking is free
        return Decision("fold", 0.0, info)
    if kind in ("check", "call"):
        return Decision("check" if L.call_amount <= 0 and L.can_check else "call", 0.0, info)
    # raise
    if L.max_raise_to <= 0 or L.min_raise_to <= 0 or L.max_raise_to < L.min_raise_to:
        return legalize(obs, "call", info=info)
    rt = L.max_raise_to if raise_to is None else raise_to
    rt = min(max(rt, L.min_raise_to), L.max_raise_to)
    if rt >= 0.97 * L.max_raise_to:  # don't leave a sliver behind
        rt = L.max_raise_to
    rt = _chip_round(rt, integral)
    rt = min(max(rt, L.min_raise_to), L.max_raise_to)
    return Decision("raise", rt, info)


def safe_default(obs, reason="") -> Decision:
    return legalize(obs, "check" if obs.legal.call_amount <= 0 else "fold", info={"failsafe": reason})
