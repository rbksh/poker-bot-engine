"""Strategy layer: routes each decision to the right solver and applies exploitation.

    preflop  facing all-in / commit-level bet  -> direct $EV all-in decision (ICM)
             eff <= pushfold_bb, unopened       -> push/fold vs per-player ICM Nash callers
             otherwise                          -> compressed GTO table (+ Dirichlet widen/tighten)
    postflop heads-up                           -> real-time MCCFR re-solve (ICM terminal curves)
             multiway                           -> equity-vs-ranges policy with ICM-priced calls
    then     exploit tilt  pi'(a) ~ pi(a) exp(eta * Delta_a)  (confidence-weighted signals)
"""
from __future__ import annotations

import random
import time

import numpy as np

from . import engine as core
from . import preflop as pft
from .cards import CLASS_WEIGHT, class_of
from .controls import legalize
from .icm import ICMModel
from .pushfold import compat_matrix, equity_matrix, solve_hu, top_fraction

FOLD, CALL, BET, ALLIN = 0, 1, 2, 3
_W = np.array(CLASS_WEIGHT, float)


class Valuer:
    """V(stacks, i): tournament $ (ICM) when active, else chips. Stacks indexed like obs.players."""

    def __init__(self, icm: ICMModel | None):
        self.icm = icm if icm is not None and icm.ctx.active else None

    def __call__(self, stacks, i):
        return self.icm.equity(stacks, i) if self.icm else float(stacks[i])


class Strategy:
    def __init__(self, cfg, tm, telemetry):
        self.cfg = cfg
        self.tm = tm
        self.tel = telemetry

    # ================================================================= entry point
    def decide(self, obs, hs, book, icm):
        self.obs, self.hs, self.book = obs, hs, book
        self.icm = icm if (icm is not None and self.cfg.icm and icm.ctx.active) else None
        self.V = Valuer(self.icm)
        self.idx = {p.seat: k for k, p in enumerate(obs.players)}
        self.rng = random.Random(hash((obs.hand_id, len(obs.history), self.cfg.seed)))
        self.hero = obs.hero
        self.opps = [p for p in obs.players if p.seat != obs.hero_seat and not p.folded
                     and (p.stack + p.committed) > 0]
        if obs.street == "preflop":
            return self._preflop()
        return self._postflop()

    # ================================================================= helpers
    def _behind(self):
        return [p.stack for p in self.obs.players]

    def _dead_ids(self, cards):
        d = 0
        for c in cards:
            d |= 1 << c
        return d

    def _eq(self, ranges, samples=None):
        samples = samples or (4000 if core.BACKEND == "rust" else 700)
        return core.equity_vs_ranges(list(self.obs.hole), list(self.obs.board), ranges, samples,
                                     self.rng.randrange(1 << 30))

    def _opp_range(self, seat, max_combos=None):
        dead = self._dead_ids(self.obs.board) | self._dead_ids(self.obs.hole)
        return self.hs.ranges[seat].as_list(dead, max_combos)

    def _sample(self, probs):
        x = self.rng.random()
        for k, p in enumerate(probs):
            x -= p
            if x <= 0:
                return k
        return len(probs) - 1

    # ================================================================= preflop
    def _preflop(self):
        obs, hero = self.obs, self.hero
        L = obs.legal
        bb = obs.bb
        hero_total = hero.stack + hero.bet
        max_opp = max((p.stack + p.bet for p in self.opps), default=0.0)
        eff_bb = min(hero_total, max_opp) / bb
        sit = self.hs.situation()

        # 1) all-in / commit decisions are solved exactly in $EV, not looked up
        if L.call_amount > 0 and (L.call_amount >= 0.45 * hero.stack or self.hs.shove_seat is not None):
            return self._allin_call()
        # 2) push/fold zone
        if eff_bb <= self.cfg.pushfold_bb and sit == "rfi":
            return self._push_fold()
        # 3) table
        return self._table(sit, eff_bb)

    def _allin_call(self):
        obs, hero = self.obs, self.hero
        v = self.hs.last_aggressor if self.hs.last_aggressor is not None else self.opps[0].seat
        vp = obs.player(v)
        call_amt = min(obs.legal.call_amount, hero.stack)
        excess = max(0.0, obs.legal.call_amount - call_amt)
        pot_after = obs.pot + call_amt - excess
        h, vi = self.idx[hero.seat], self.idx[v]
        base = self._behind()
        fold = list(base)
        fold[vi] += obs.pot
        win = list(base)
        win[h] = hero.stack - call_amt + pot_after
        win[vi] = vp.stack + excess
        lose = list(base)
        lose[h] = hero.stack - call_amt
        lose[vi] = vp.stack + excess + pot_after
        f, w, lo = self.V(fold, h), self.V(win, h), self.V(lose, h)
        req = (f - lo) / (w - lo) if w > lo else 1.0
        eq = self._eq([self._opp_range(v, 400)])
        info = {"path": "allin_call", "eq": round(eq, 3), "req": round(req, 3), "icm": self.icm is not None}
        if eq >= req:
            # re-shove if we cover a non-all-in commit bet and are a clear favourite
            if obs.legal.max_raise_to > 0 and eq > 0.62 and not vp.all_in:
                return legalize(obs, "raise", obs.legal.max_raise_to, info)
            return legalize(obs, "call", info=info)
        return legalize(obs, "fold", info=info)

    def _preflop_order(self):
        cw_post = self.hs.post_order               # SB, BB, ..., BTN
        if len(cw_post) == 2:
            return [cw_post[1], cw_post[0]]        # HU: button (SB) acts first preflop
        return cw_post[2:] + cw_post[:2]           # UTG .. BTN, SB, BB

    def _push_fold(self):
        """Shove-or-fold by comparing $EV(shove) vs $EV(fold) against each player behind,
        whose calling range is their HU ICM-Nash call range vs our shove (shrunk toward the
        Dirichlet-observed call frequency when there is evidence)."""
        obs, hero = self.obs, self.hero
        order = self._preflop_order()
        k = order.index(hero.seat)
        behind = [obs.player(s) for s in order[k + 1:] if not obs.player(s).folded]
        hcls = class_of(*obs.hole)
        h = self.idx[hero.seat]
        E, W = equity_matrix(), compat_matrix()
        base = self._behind()
        hero_total = hero.stack + hero.bet
        v_fold = self.V(base, h)
        steal = list(base)
        steal[h] += obs.pot
        p_none, ev = 1.0, 0.0
        for j in behind:
            jt = j.stack + j.bet
            eff = min(hero_total, jt)
            ji = self.idx[j.seat]
            dead = obs.pot - hero.bet - j.bet
            # terminal stacks for the hero-vs-j all-in
            win, lose, jfold = list(base), list(base), list(steal)
            pot_f = 2 * eff + dead
            win[h] = hero_total - eff + pot_f
            win[ji] = jt - eff
            lose[h] = hero_total - eff
            lose[ji] = jt - eff + pot_f
            vp = {"fold": v_fold, "steal": self.V(steal, h), "win": self.V(win, h), "lose": self.V(lose, h)}
            jf = list(base)
            jf[h] += obs.pot  # j folds -> hero takes pot (others assumed to fold too)
            vc = {"fold": self.V(jf, ji), "win": self.V(lose, ji), "lose": self.V(win, ji)}
            _, call = solve_hu(vp, vc, iters=250)
            prof = self.book.get(j.pid)
            mean, _, n = prof.posterior("pf_vs_shove")
            if self.cfg.exploit and n > 0:
                lam = min(0.6, n / (n + prof.kappa))
                call = (1 - lam) * call + lam * top_fraction(mean["call"])
            wrow = W[hcls] * call
            q = wrow.sum() / W[hcls].sum()                     # P(j calls | our hand)
            eq = (wrow * E[hcls]).sum() / max(wrow.sum(), 1e-12)  # our equity vs j's calls
            ev += p_none * q * (eq * vp["win"] + (1 - eq) * vp["lose"])
            p_none *= 1 - q
        ev += p_none * self.V(steal, h)
        info = {"path": "pushfold", "ev_shove": round(ev, 4), "ev_fold": round(v_fold, 4),
                "callers": len(behind), "icm": self.icm is not None}
        if ev > v_fold:
            return legalize(obs, "raise", obs.legal.max_raise_to, info)
        return legalize(obs, "fold", info=info)

    def _table(self, sit, eff_bb):
        obs, hs, hero = self.obs, self.hs, self.hero
        pos = hs.pos[hero.seat]
        hcls = class_of(*obs.hole)
        bb = obs.bb
        opener_pos = hs.pos.get(hs.opener) if hs.opener is not None else None
        probs = None
        if sit == "rfi":
            if pos == "BB":  # limped/folded to BB: raise with an SB-like range, else check
                probs = pft.lookup("rfi", "SB", None, eff_bb, hcls)
            else:
                probs = pft.lookup("rfi", pos, None, eff_bb, hcls)
        elif sit == "vs_open":
            for hp, op in ((pos, opener_pos), ("BTN", opener_pos), ("BB", opener_pos), (pos, "UTG")):
                try:
                    probs = pft.lookup("vs_open", hp, op, eff_bb, hcls)
                except KeyError:
                    probs = None
                if probs is not None:
                    break
        elif sit == "vs_3bet":
            probs = pft.lookup("vs_3bet", pos, None, eff_bb, hcls)
        else:  # vs_4bet, or cold facing a 3bet: continue only with the 4bet-jam/call range
            probs = pft.lookup("vs_4bet", pos, None, eff_bb, hcls)
        probs = np.array(probs if probs is not None else [1, 0, 0, 0], float)
        probs = self._preflop_exploit(sit, probs, hcls, eff_bb)
        a = pft.ACTIONS[self._sample(probs)]
        info = {"path": "table", "sit": sit, "pos": pos, "probs": [round(float(x), 3) for x in probs]}
        if a == "fold":
            return legalize(obs, "fold", info=info)
        if a == "call":
            return legalize(obs, "call", info=info)
        if a == "allin":
            return legalize(obs, "raise", obs.legal.max_raise_to, info)
        level = hs.level
        if sit == "rfi":
            mult = {"SB": 3.0, "HU_SB": 2.2, "BTN": 2.2, "CO": 2.3}.get(pos, 2.5)
            rt = mult * bb + hs.limpers * bb
        elif sit == "vs_open":
            oop = pos in ("SB", "BB")
            rt = level * (4.0 if oop else 3.0)
        else:
            rt = level * 2.3
        if rt >= 0.35 * (hero.stack + hero.bet):
            rt = obs.legal.max_raise_to
        return legalize(obs, "raise", rt, info)

    def _preflop_exploit(self, sit, probs, hcls, eff_bb):
        """Widen/tighten the marginal band of the table range using Dirichlet signals."""
        if not self.cfg.exploit:
            return probs
        rank_pos = _class_rank()[hcls]  # 0 = AA
        hs = self.hs
        if sit == "rfi":
            order = self._preflop_order()
            k = order.index(self.hero.seat)
            behind = [s for s in order[k + 1:] if not self.obs.player(s).folded]
            if not behind:
                return probs
            s = np.mean([self.book.get(self.obs.player(x).pid).signal("pf_vs_open", "fold") for x in behind])
            open_frac = _range_frac_from_probs(hs, sit, self.obs, eff_bb)
            if s > 0 and probs[0] > 0.5 and _in_top(rank_pos, open_frac * (1 + 3 * s)):
                return np.array([1 - min(1, 4 * s), 0, min(1, 4 * s), 0])
            if s < 0 and probs[2] > 0 and not _in_top(rank_pos, open_frac * (1 + 2 * s)):
                cut = min(1.0, -4 * s)
                return np.array([probs[0] + probs[2] * cut, probs[1], probs[2] * (1 - cut), probs[3]])
        elif sit == "vs_open" and hs.opener is not None:
            prof = self.book.get(self.obs.player(hs.opener).pid)
            s = prof.signal("pf_unopened", "raise")
            if s > 0 and probs[0] > 0.5 and _in_top(rank_pos, 0.25 + 2 * s):
                w = min(1, 4 * s)
                return np.array([1 - w, w * 0.7, w * 0.3, 0])
        return probs

    # ================================================================= postflop
    def _postflop(self):
        if len(self.opps) == 1:
            return self._solve_hu()
        return self._multiway()

    def _solve_hu(self):
        obs, hs, hero = self.obs, self.hs, self.hero
        v = self.opps[0]
        if v.all_in and obs.legal.call_amount <= 0:
            return legalize(obs, "check", info={"path": "runout"})
        order = [s for s in hs.post_order if s in (hero.seat, v.seat)]
        P = [obs.player(order[0]), obs.player(order[1])]
        hero_pos = 0 if P[0].seat == hero.seat else 1
        eff_total = min(P[0].stack + P[0].bet, P[1].stack + P[1].bet)
        behind = [eff_total - P[0].bet, eff_total - P[1].bet]
        surplus = [P[0].stack - behind[0], P[1].stack - behind[1]]
        board = list(obs.board)
        mc = self.cfg.max_combos_rust if core.BACKEND == "rust" else self.cfg.max_combos_python
        bdead = self._dead_ids(board)
        r_hero = hs.ranges[hero.seat].as_list(bdead, mc)
        r_vill = self._opp_range(v.seat, mc)
        ranges = [r_hero, r_vill] if hero_pos == 0 else [r_vill, r_hero]
        curves = (None, None)
        if self.icm is not None:
            curves = self.icm.subgame_curves(self._behind(), self.idx[P[0].seat], self.idx[P[1].seat],
                                             behind[0], behind[1], obs.pot, surplus)
        iters = self.cfg.max_iters                     # upper bound; the deadline decides
        budget = self.tm.budget(obs.time_left)
        t0 = time.perf_counter()
        acts, probs, nodes = core.mccfr_solve(
            board, list(obs.hole), hero_pos, ranges[0], ranges[1], obs.pot, behind,
            [P[0].bet, P[1].bet], obs.bb, list(self.cfg.bet_fracs), self.cfg.max_raises,
            iters, self.cfg.n_buckets, 48 if core.BACKEND == "rust" else 12,
            curves[0], curves[1], 0, self.rng.randrange(1 << 30), budget)
        dt = time.perf_counter() - t0
        probs = np.array(probs, float)
        if self.cfg.exploit:
            probs = self._postflop_exploit(acts, probs, v, r_vill)
        k = self._sample(probs)
        kind, amt = acts[k]
        info = {"path": "mccfr", "budget_ms": round(budget * 1e3), "solve_ms": round(dt * 1e3, 1), "nodes": nodes,
                "acts": [(int(a), round(x, 2)) for a, x in acts], "probs": [round(float(p), 3) for p in probs],
                "icm": self.icm is not None, "ranges": (len(ranges[0]), len(ranges[1]))}
        if kind == FOLD:
            return legalize(obs, "fold", info=info)
        if kind == CALL:
            return legalize(obs, "call", info=info)
        return legalize(obs, "raise", hero.bet + amt, info)

    def _postflop_exploit(self, acts, probs, v, r_vill):
        prof = self.book.get(v.pid)
        s_fold = prof.signal("post_vs_bet", "fold")
        n_sd = prof.bluff_a + prof.bluff_b - 4
        s_bluff = (prof.bluff_rate - 0.25) * min(0.6, n_sd / (n_sd + 8)) if n_sd > 0 else 0.0
        s_bluff += 0.5 * prof.signal("post_first", "bet")
        if abs(s_fold) < 1e-9 and abs(s_bluff) < 1e-9:
            return probs
        eq = self._eq([r_vill], 2000 if core.BACKEND == "rust" else 300)
        delta = np.zeros(len(acts))
        facing = any(k == FOLD for k, _ in acts)
        for i, (k, _) in enumerate(acts):
            if k in (BET, ALLIN):
                delta[i] = s_fold if eq < 0.4 else (-0.5 * s_fold if eq > 0.6 else 0.0)
            elif k == CALL and facing and 0.25 < eq < 0.75:
                delta[i] = s_bluff
            elif k == FOLD:
                delta[i] = -s_bluff
        floor = np.where(delta > 0, 0.02, 0.0)  # let exploitation open lines CFR never took
        p = (probs + floor) * np.exp(self.cfg.exploit_eta * delta)
        return p / p.sum()

    def _multiway(self):
        obs, hero = self.obs, self.hero
        L = obs.legal
        ranges = [self._opp_range(p.seat, 300) for p in self.opps]
        eq = self._eq(ranges)
        n = len(self.opps)
        pot = obs.pot
        info = {"path": "multiway", "eq": round(eq, 3), "n": n}
        if L.call_amount <= 0:
            if eq > 0.55 + 0.06 * (n - 2):
                frac = 1.0 if eq > 0.8 else 0.66
                return legalize(obs, "raise", hero.bet + frac * pot, info)
            return legalize(obs, "check", info=info)
        call = min(L.call_amount, hero.stack)
        req = call / (pot + call)
        if self.icm is not None and call >= 0.3 * hero.stack:
            h = self.idx[hero.seat]
            base = self._behind()
            win, lose = list(base), list(base)
            win[h] = hero.stack - call + pot + call
            lose[h] = hero.stack - call
            f, w, lo = self.V(base, h), self.V(win, h), self.V(lose, h)
            req = (f - lo) / (w - lo) if w > lo else 1.0
        info["req"] = round(req, 3)
        if eq > max(0.7, req + 0.25) and L.max_raise_to > 0:
            return legalize(obs, "raise", hero.bet + L.call_amount + 1.0 * (pot + L.call_amount), info)
        if eq >= req:
            return legalize(obs, "call", info=info)
        return legalize(obs, "fold", info=info)


_RANK = None


def _class_rank():
    global _RANK
    if _RANK is None:
        from .pushfold import hand_order
        _RANK = np.empty(169, int)
        for k, c in enumerate(hand_order()):
            _RANK[c] = k
    return _RANK


def _in_top(rank_pos, frac):
    """Is a class at `rank_pos` (0 = best) inside the top `frac` of combos?"""
    from .pushfold import hand_order
    acc = 0.0
    for k, c in enumerate(hand_order()):
        if k == rank_pos:
            return acc < frac * 1326
        acc += _W[c]
    return False


def _range_frac_from_probs(hs, sit, obs, eff_bb):
    pos = hs.pos[obs.hero_seat]
    p = pos if pos != "BB" else "SB"
    t = pft.load()
    row = t.get((pft.SIT["rfi"], pft.POS[p], pft.NA, pft.stack_bucket(eff_bb)))
    if row is None:
        return 0.2
    return float(((row[:, 2] + row[:, 3]) * _W).sum() / 1326)

