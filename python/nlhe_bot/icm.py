r"""Controls layer, part 1: Independent Chip Model and the cEV -> $EV transform.

Malmuth-Harville: P(order pi) = prod_k s_{pi_k} / (S - sum_{j<k} s_{pi_j}).

Two exact evaluators:
  * icm_exact  - forward DP over "already placed" subsets, O(C(n, <=m) * n). Use for n <= 10.
  * icm_player - exponential-race quadrature for any field size. MH is equivalent to each
    player j finishing at an independent time T_j ~ Exp(s_j); earlier = better place. Then

        P(place_i = k) = \int_0^\infty s_i e^{-s_i t} Pr[exactly k-1 of the others have T_j < t] dt

    Substituting u = 1 - e^{-s_i t} (du = s_i e^{-s_i t} dt) maps it to [0, 1] with
    p_j(u) = 1 - (1 - u)^{s_j / s_i}; the inner term is a Poisson-binomial computed by an
    O(n*m) DP. After the 1-u = y^g change of variables below, 64-node Gauss-Legendre is accurate to ~1e-9. Cost
    O(Q*n*m), deterministic, vectorised: full-field ICM (100+ players) in ~1 ms.

Busted players (stack 0) are placed below every live player and split the payouts of the
places they jointly occupy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np


def icm_exact(stacks, payouts):
    stacks = [float(s) for s in stacks]
    n = len(stacks)
    live = [i for i in range(n) if stacks[i] > 0]
    E = [0.0] * n
    m = min(len(payouts), len(live))
    layer = {0: 1.0}
    sums = {0: 0.0}
    total = sum(stacks)
    for k in range(m):
        nxt = {}
        for mask, p in layer.items():
            rem = total - sums[mask]
            for i in live:
                if (mask >> i) & 1:
                    continue
                q = p * stacks[i] / rem
                E[i] += q * payouts[k]
                nm = mask | (1 << i)
                if nm not in nxt:
                    nxt[nm] = 0.0
                    sums[nm] = sums[mask] + stacks[i]
                nxt[nm] += q
        layer = nxt
    _assign_busted(stacks, payouts, E, len(live))
    return E


def _assign_busted(stacks, payouts, E, n_live):
    busted = [i for i, s in enumerate(stacks) if s <= 0]
    if busted:
        places = payouts[n_live:n_live + len(busted)]
        share = sum(places) / len(busted)
        for i in busted:
            E[i] = share


@lru_cache(maxsize=8)
def _legendre(q):
    x, w = np.polynomial.legendre.leggauss(q)
    return (x + 1) / 2, w / 2


def icm_player(stacks, payouts, i, nodes=64):
    """$EV of player i (exponential-race quadrature)."""
    s = np.asarray(stacks, float)
    if s[i] <= 0:
        E = [0.0] * len(s)
        _assign_busted(list(s), list(payouts), E, int((s > 0).sum()))
        return E[i]
    others = np.delete(s, i)
    others = others[others > 0]
    m = min(len(payouts), len(others) + 1)
    y, w = _legendre(nodes)
    # (1-u)^r has an unbounded derivative at u->1 when r = s_j/s_i < 1. Substituting
    # 1-u = y^g with g = max(1, 1/min r) makes every exponent g*r >= 1 (smooth integrand);
    # the Jacobian g*y^(g-1) folds into the weights.
    ratio = others / s[i]
    g = max(1.0, 1.0 / ratio.min()) if len(ratio) else 1.0
    w = w * g * np.power(y, g - 1)
    # p[j, q] = Pr(other j finished ahead of hero) at quadrature node q
    p = 1.0 - np.power(y[None, :], g * ratio[:, None])
    # Poisson-binomial DP truncated at m places: dist[k, q] = Pr(exactly k others ahead)
    dist = np.zeros((m, len(y)))
    dist[0] = 1.0
    for pj in p:
        dist[1:] = dist[1:] * (1 - pj) + dist[:-1] * pj
        dist[0] *= 1 - pj
    place_prob = dist @ w  # [m]
    return float(np.dot(place_prob, np.asarray(payouts[:m], float)))


def icm_equity(stacks, payouts):
    n_live = sum(1 for s in stacks if s > 0)
    if n_live <= 10:
        return icm_exact(stacks, payouts)
    return [icm_player(stacks, payouts, i) for i in range(len(stacks))]


@dataclass
class TournamentContext:
    """What the bot knows about the prize structure.

    payouts: remaining prizes, 1st place first, in $ (or any unit). Empty/None => chip EV mode.
    off_table_stacks: stacks of players at other tables (unknown -> model as n_off * avg_stack).
    """
    payouts: list = field(default_factory=list)
    off_table_stacks: list = field(default_factory=list)
    icm_enabled: bool = True

    @property
    def active(self):
        return self.icm_enabled and len(self.payouts) > 1 and len(set(self.payouts)) > 1


class ICMModel:
    """Maps chip outcomes at this table to tournament $EV, including the rest of the field."""

    def __init__(self, ctx: TournamentContext):
        self.ctx = ctx

    def _field(self, table_stacks):
        return list(table_stacks) + list(self.ctx.off_table_stacks)

    def equity(self, table_stacks, i):
        f = self._field(table_stacks)
        if len(f) <= 10:
            return icm_exact(f, self.ctx.payouts)[i]
        return icm_player(f, self.ctx.payouts, i)

    def dollars_per_chip(self, table_stacks):
        """Average $ per chip; used to express $EV back in chip-equivalent units."""
        return sum(self.ctx.payouts) / max(1e-9, sum(self._field(table_stacks)))

    def bubble_factor(self, table_stacks, hero, villain, risk):
        """Chen-Ankenman bubble factor for hero risking `risk` chips against `villain`."""
        risk = min(risk, table_stacks[hero], table_stacks[villain])
        now = self.equity(table_stacks, hero)
        win = list(table_stacks)
        lose = list(table_stacks)
        win[hero] += risk
        win[villain] -= risk
        lose[hero] -= risk
        lose[villain] += risk
        gain = self.equity(win, hero) - now
        loss = now - self.equity(lose, hero)
        return loss / gain if gain > 1e-12 else float("inf")

    def required_equity(self, fold_stacks, win_stacks, lose_stacks, hero):
        """Minimum equity to call/shove: e* = ($fold - $lose) / ($win - $lose)."""
        f = self.equity(fold_stacks, hero)
        w = self.equity(win_stacks, hero)
        lo = self.equity(lose_stacks, hero)
        return (f - lo) / (w - lo) if w > lo else 1.0

    def subgame_curves(self, table_stacks_behind, p0, p1, behind0, behind1, pot,
                       surplus=(0.0, 0.0), grid=17):
        """Terminal-utility curves for the MCCFR subgame between table indices p0 (OOP), p1.

        The subgame plays with *effective* stacks behind0/behind1; the deeper player's
        surplus is never at risk and is added back. Returns (u0, u1): each player's utility
        when p0 finishes the subgame with x = T*g/(grid-1) chips and p1 with T - x
        (T = behind0 + behind1 + pot; every other stack fixed). Utilities are $EV deltas
        divided by $/chip, i.e. "ICM chips": same scale as cEV, so regret magnitudes and
        the RM+ dynamics are comparable with ICM on or off.
        """
        T = behind0 + behind1 + pot
        lam = self.dollars_per_chip(table_stacks_behind)
        base = list(table_stacks_behind)
        e0 = self.equity(base, p0)
        e1 = self.equity(base, p1)
        u0, u1 = [], []
        for g in range(grid):
            x = T * g / (grid - 1)
            st = list(table_stacks_behind)
            st[p0], st[p1] = x + surplus[0], T - x + surplus[1]
            f = self._field(st)
            if len(f) <= 10:
                E = icm_exact(f, self.ctx.payouts)
                a, b = E[p0], E[p1]
            else:
                a, b = icm_player(f, self.ctx.payouts, p0), icm_player(f, self.ctx.payouts, p1)
            u0.append((a - e0) / lam)
            u1.append((b - e1) / lam)
        return u0, u1
