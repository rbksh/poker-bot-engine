"""Local NLHE simulator speaking the normalised protocol (see python/nlhe_bot/protocol.py).

Not the competition simulator: a strict, independent dealer used to (1) prove the agent
never emits an illegal action, (2) measure win-rate vs baseline bots, and (3) run SNG
tournaments with escalating blinds and payouts to exercise the ICM paths.

    python sim/local_sim.py --mode cash --hands 300
    python sim/local_sim.py --mode hu --opponent station --hands 200
    python sim/local_sim.py --mode sng --tournaments 5
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from nlhe_bot._core_py import evaluate  # noqa: E402

STREETS = ("preflop", "flop", "turn", "river")


# ----------------------------------------------------------------------------- bots
class Bot:
    def act(self, raw):
        raise NotImplementedError

    def hand_over(self, raw, showdown=None):
        pass


def _strength(raw):
    """Crude 0..1 hand strength for baseline bots."""
    h = raw["hole"]
    if not raw["board"]:
        r1, r2 = sorted((h[0] >> 2, h[1] >> 2), reverse=True)
        s = (r1 + r2) / 24 + (0.25 if r1 == r2 else 0) + (0.05 if (h[0] & 3) == (h[1] & 3) else 0)
        return min(1.0, s * 0.8)
    v = evaluate(h + raw["board"]) >> 20
    return min(1.0, 0.15 + 0.17 * v)


class CallingStation(Bot):
    def act(self, raw):
        L = raw["legal"]
        if L["call_amount"] <= 0:
            return {"action": "check", "amount": 0}
        return {"action": "call", "amount": 0}


class Maniac(Bot):
    def __init__(self, seed=0):
        self.r = random.Random(seed)

    def act(self, raw):
        L = raw["legal"]
        if L["max_raise_to"] > 0 and self.r.random() < 0.45:
            pot = raw["pot"]
            return {"action": "raise", "amount": min(L["max_raise_to"], max(L["min_raise_to"], pot))}
        return {"action": "check" if L["call_amount"] <= 0 else "call", "amount": 0}


class Nit(Bot):
    def act(self, raw):
        L = raw["legal"]
        s = _strength(raw)
        if s > 0.75 and L["max_raise_to"] > 0:
            return {"action": "raise", "amount": min(L["max_raise_to"], max(L["min_raise_to"], raw["pot"] * 0.75))}
        if L["call_amount"] <= 0:
            return {"action": "check", "amount": 0}
        if s > 0.55 and L["call_amount"] < 0.3 * raw["pot"] + raw["bb"] * 3:
            return {"action": "call", "amount": 0}
        return {"action": "fold", "amount": 0}


class TAG(Bot):
    def __init__(self, seed=0):
        self.r = random.Random(seed)

    def act(self, raw):
        L = raw["legal"]
        s = _strength(raw) + self.r.uniform(-0.08, 0.08)
        pot = raw["pot"]
        if s > 0.62 and L["max_raise_to"] > 0:
            return {"action": "raise", "amount": min(L["max_raise_to"], max(L["min_raise_to"], pot * 0.66))}
        if L["call_amount"] <= 0:
            if s < 0.3 and self.r.random() < 0.25 and L["max_raise_to"] > 0:
                return {"action": "raise", "amount": max(L["min_raise_to"], min(L["max_raise_to"], pot * 0.5))}
            return {"action": "check", "amount": 0}
        price = L["call_amount"] / (pot + L["call_amount"])
        if s > price + 0.15:
            return {"action": "call", "amount": 0}
        return {"action": "fold", "amount": 0}


# ----------------------------------------------------------------------------- dealer
class IllegalAction(Exception):
    pass


class Table:
    def __init__(self, bots, stacks, sb, bb, ante=0.0, seed=0, strict=True, tournament=None):
        self.bots = bots
        self.stacks = list(stacks)
        self.sb, self.bb, self.ante = sb, bb, ante
        self.rng = random.Random(seed)
        self.strict = strict
        self.violations = 0
        self.hand_no = 0
        self.tournament = tournament
        self.state = None
        self.pids = [f"p{i}" for i in range(len(bots))]

    def _raw(self, seat, st):
        L = self._legal(seat, st)
        return {
            "hand_id": f"h{self.hand_no}", "hero_seat": seat, "button_seat": st["button"],
            "players": [{"seat": i, "pid": self.pids[i], "stack": st["stack"][i], "bet": st["bet"][i],
                         "committed": st["committed"][i], "folded": st["folded"][i],
                         "all_in": st["in_hand"][i] and st["stack"][i] <= 0 and not st["folded"][i]}
                        for i in range(len(self.bots))],
            "hole": list(st["hole"][seat]), "board": list(st["board"]), "street": st["street"],
            "pot": sum(st["committed"]), "sb": self.sb, "bb": self.bb, "ante": self.ante,
            "legal": L, "history": [dict(e) for e in st["history"]], "tournament": self.tournament,
        }

    def _legal(self, seat, st):
        bet, stack = st["bet"][seat], st["stack"][seat]
        cur = max(st["bet"])
        call = min(cur - bet, stack)
        total = bet + stack
        mr = cur + max(st["last_raise"], self.bb)
        can_raise = total > cur and st["raise_open"][seat]
        return {"can_fold": cur > bet, "can_check": cur <= bet, "call_amount": max(0.0, call),
                "min_raise_to": (min(mr, total) if can_raise else 0.0),
                "max_raise_to": (total if can_raise else 0.0)}

    def _put(self, st, seat, amt):
        amt = min(amt, st["stack"][seat])
        st["stack"][seat] -= amt
        st["bet"][seat] += amt
        st["committed"][seat] += amt

    def _apply(self, seat, st, a):
        L = self._legal(seat, st)
        kind, amount = a.get("action"), float(a.get("amount", 0) or 0)
        cur = max(st["bet"])
        ev = {"seat": seat, "street": st["street"]}
        ok = True
        if kind == "fold":
            ok = L["can_fold"]
            st["folded"][seat] = True
            ev["kind"] = "fold"
        elif kind == "check":
            ok = L["can_check"]
            ev["kind"] = "check"
        elif kind == "call":
            ok = L["call_amount"] > 0
            self._put(st, seat, L["call_amount"])
            ev["kind"] = "allin" if st["stack"][seat] <= 0 else "call"
        elif kind == "raise":
            ok = L["max_raise_to"] > 0 and L["min_raise_to"] - 1e-9 <= amount <= L["max_raise_to"] + 1e-9
            if ok:
                inc = amount - cur
                self._put(st, seat, amount - st["bet"][seat])
                if inc >= max(st["last_raise"], self.bb) - 1e-9:
                    st["last_raise"] = inc
                    for j in range(len(self.bots)):
                        st["raise_open"][j] = True  # a full raise reopens the action
                else:
                    for j in range(len(self.bots)):  # short all-in: no reopening for others
                        st["raise_open"][j] = st["raise_open"][j] and j != seat
                ev["kind"] = "allin" if st["stack"][seat] <= 0 else ("bet" if cur == 0 else "raise")
        else:
            ok = False
        if not ok:
            self.violations += 1
            if self.strict:
                raise IllegalAction(f"seat {seat}: {a} legal={L}")
            st["folded"][seat] = not L["can_check"]
            ev["kind"] = "check" if L["can_check"] else "fold"
        ev["amount"] = st["bet"][seat]
        st["history"].append(ev)
        st["raise_open"][seat] = False
        return ev["kind"] in ("bet", "raise", "allin") and st["bet"][seat] > cur

    def _round(self, st, order):
        """One betting round, as a generator: yields (seat, observation), expects the action back."""
        live = lambda i: st["in_hand"][i] and not st["folded"][i]  # noqa: E731
        can_act = lambda i: live(i) and st["stack"][i] > 0  # noqa: E731
        for i in order:
            st["raise_open"][i] = True
        acted = set()
        k = 0
        while True:
            if sum(1 for i in order if live(i)) <= 1:
                return
            cur = max(st["bet"])
            pending = [i for i in order if can_act(i) and (i not in acted or st["bet"][i] < cur)]
            if not pending or (sum(1 for i in order if can_act(i)) <= 1 and all(st["bet"][i] >= cur for i in order if can_act(i))):
                return
            i = order[k % len(order)]
            k += 1
            if i not in pending:
                continue
            a = yield i, self._raw(i, st)
            if self._apply(i, st, a):
                acted = {i}
            else:
                acted.add(i)

    def play_hand(self, button):
        """Play one full hand, asking `self.bots` for every action."""
        steps = self.hand_steps(button)
        reply = None
        while True:
            try:
                seat, raw = steps.send(reply)
            except StopIteration as done:
                return done.value
            reply = self.bots[seat].act(raw)

    def hand_steps(self, button):
        """Deal one hand as a generator, pausing at every decision.

        Yields (seat, observation) and expects the action dict via `send`; returns the showdown.
        This lets a caller that cannot answer synchronously (a person at a UI) drive the same
        dealer. `self.state` exposes the full table state for viewers.
        """
        n = len(self.bots)
        self.hand_no += 1
        in_hand = [s > 0 for s in self.stacks]
        seats = [i for i in range(n) if in_hand[i]]
        deck = list(range(52))
        self.rng.shuffle(deck)
        st = {"button": button, "stack": list(self.stacks), "bet": [0.0] * n, "committed": [0.0] * n,
              "folded": [not x for x in in_hand], "in_hand": in_hand, "hole": [[] for _ in range(n)],
              "board": [], "street": "preflop", "history": [], "last_raise": self.bb,
              "raise_open": [True] * n}
        self.state = st
        for i in seats:
            st["hole"][i] = [deck.pop(), deck.pop()]
        k = seats.index(button)
        cw = seats[k:] + seats[:k]
        sb_seat, bb_seat = (cw[0], cw[1]) if len(seats) == 2 else (cw[1], cw[2])
        for i in seats:
            if self.ante:
                self._put(st, i, self.ante)
        st["bet"] = [0.0] * n  # antes are dead money, not street bets
        for seat, amt in ((sb_seat, self.sb), (bb_seat, self.bb)):
            self._put(st, seat, amt)
            st["history"].append({"seat": seat, "street": "preflop", "kind": "post", "amount": st["bet"][seat]})
        pre = (cw[2:] + cw[:2]) if len(seats) > 2 else cw
        post = cw[1:] + cw[:1]
        yield from self._round(st, pre)
        for street, ncards in (("flop", 3), ("turn", 1), ("river", 1)):
            if sum(1 for i in seats if not st["folded"][i]) <= 1:
                break
            st["street"] = street
            st["bet"] = [0.0] * n
            st["last_raise"] = self.bb
            for _ in range(ncards):
                st["board"].append(deck.pop())
            if sum(1 for i in seats if not st["folded"][i] and st["stack"][i] > 0) >= 2:
                yield from self._round(st, post)
        while len(st["board"]) < 5 and sum(1 for i in seats if not st["folded"][i]) > 1:
            st["board"].append(deck.pop())
        showdown = self._settle(st, seats)
        for i in seats:
            raw = self._raw(i, st)
            self.bots[i].hand_over(raw, showdown)
        self.stacks = st["stack"]
        return showdown

    def _settle(self, st, seats):
        alive = [i for i in seats if not st["folded"][i]]
        if len(alive) == 1:
            st["stack"][alive[0]] += sum(st["committed"])
            return None
        vals = {i: evaluate(st["hole"][i] + st["board"]) for i in alive}
        levels = sorted(set(st["committed"][i] for i in seats if st["committed"][i] > 0))
        prev = 0.0
        for lv in levels:
            slice_pot = sum(min(st["committed"][i], lv) - min(st["committed"][i], prev) for i in range(len(self.bots)))
            elig = [i for i in alive if st["committed"][i] >= lv]
            if not elig:  # only folded players reached this level: refund to the highest live
                elig = [max(alive, key=lambda i: st["committed"][i])]
            best = max(vals[i] for i in elig)
            win = [i for i in elig if vals[i] == best]
            for i in win:
                st["stack"][i] += slice_pot / len(win)
            prev = lv
        return {i: st["hole"][i] for i in alive}


# ----------------------------------------------------------------------------- runners
def make_agent(budget):
    os.environ["NLHE_TIME_BUDGET"] = str(budget)
    from nlhe_bot.agent import Agent
    from nlhe_bot.controls import Config
    return Agent(Config(time_budget=budget))


class AgentBot(Bot):
    def __init__(self, agent):
        self.a = agent

    def act(self, raw):
        return self.a.act(raw)

    def hand_over(self, raw, showdown=None):
        self.a.hand_over(raw, showdown)


def run_cash(hands, budget, seed):
    agent = make_agent(budget)
    bots = [AgentBot(agent), TAG(seed + 1), CallingStation(), Maniac(seed + 2), Nit(), TAG(seed + 3)]
    start = 100.0
    t = Table(bots, [start] * 6, 0.5, 1.0, seed=seed)
    totals = [0.0] * 6
    t0 = time.time()
    for h in range(hands):
        t.stacks = [start] * 6  # cash game: reset stacks every hand (100bb deep)
        t.play_hand(h % 6)
        for i in range(6):
            totals[i] += t.stacks[i] - start
    dt = time.time() - t0
    names = ["AGENT", "TAG", "Station", "Maniac", "Nit", "TAG2"]
    print(f"{hands} hands in {dt:.0f}s, illegal actions: {t.violations}")
    for nm, x in zip(names, totals):
        print(f"  {nm:8s} {x / hands * 100:+8.1f} bb/100")
    print("  paths:", dict(agent.tel.counters), "latency ms:", agent.tel.latency_summary())
    return agent, totals


def run_hu(hands, budget, seed, opponent="tag"):
    agent = make_agent(budget)
    opp = {"tag": TAG(seed), "station": CallingStation(), "maniac": Maniac(seed), "nit": Nit()}[opponent]
    t = Table([AgentBot(agent), opp], [100.0, 100.0], 0.5, 1.0, seed=seed)
    total = 0.0
    t0 = time.time()
    for h in range(hands):
        t.stacks = [100.0, 100.0]
        t.play_hand(h % 2)
        total += t.stacks[0] - 100.0
    print(f"HU vs {opponent}: {hands} hands in {time.time() - t0:.0f}s, {total / hands * 100:+.1f} bb/100, "
          f"illegal={t.violations}")
    print("  paths:", dict(agent.tel.counters), "latency ms:", agent.tel.latency_summary())
    return agent, total


def run_sng(n_tourn, budget, seed, payouts=(50.0, 30.0, 20.0)):
    agent = make_agent(budget)
    results = []
    for k in range(n_tourn):
        agent.new_table()
        bots = [AgentBot(agent), TAG(seed + k), CallingStation(), Maniac(seed + 7 * k), Nit(), TAG(seed + 3 * k)]
        t = Table(bots, [150.0] * 6, 5, 10, seed=seed + k)
        finish = {}
        level, h = 0, 0
        blinds = [(5, 10, 0), (10, 20, 0), (15, 30, 3), (25, 50, 5), (50, 100, 10), (75, 150, 15), (100, 200, 25),
                  (200, 400, 50)]
        button = 0
        while sum(s > 0 for s in t.stacks) > 1:
            if h and h % 12 == 0:
                level = min(level + 1, len(blinds) - 1)
            t.sb, t.bb, t.ante = blinds[level]
            alive_before = [i for i in range(6) if t.stacks[i] > 0]
            t.tournament = {"payouts": list(payouts[:len(alive_before)])}
            while t.stacks[button] <= 0:
                button = (button + 1) % 6
            t.play_hand(button)
            busted = [i for i in alive_before if t.stacks[i] <= 0]
            place = len(alive_before)
            for i in sorted(busted, key=lambda i: -t.stacks[i]):
                finish[i] = place
                place -= 1
            button = (button + 1) % 6
            h += 1
        winner = next(i for i in range(6) if t.stacks[i] > 0)
        finish[winner] = 1
        prize = payouts[finish[0] - 1] if finish[0] <= len(payouts) else 0.0
        results.append((finish[0], prize))
        print(f"  SNG {k + 1}: agent finished {finish[0]} (${prize:.0f}) after {h} hands, illegal={t.violations}")
    avg = sum(p for _, p in results) / len(results)
    print(f"avg prize ${avg:.1f} (fair share ${sum(payouts) / 6:.1f}); paths {dict(agent.tel.counters)}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cash", "hu", "sng"), default="cash")
    ap.add_argument("--opponent", default="tag")
    ap.add_argument("--hands", type=int, default=200)
    ap.add_argument("--tournaments", type=int, default=3)
    ap.add_argument("--budget", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.mode == "cash":
        run_cash(a.hands, a.budget, a.seed)
    elif a.mode == "hu":
        run_hu(a.hands, a.budget, a.seed, a.opponent)
    else:
        run_sng(a.tournaments, a.budget, a.seed)
