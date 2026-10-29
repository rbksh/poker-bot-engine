"""Pure-Python reference implementation of the `nlhe_core` Rust extension.

Every public function here has the *exact* signature and semantics of its Rust
counterpart in `engine/src/`. It exists for three reasons:
  1. The competition sandbox may refuse native extensions -> the bot still runs.
  2. It is the executable spec the Rust port is tested against (tests/).
  3. It runs on machines without a Rust toolchain.

Card encoding (shared with Rust): card id c in 0..52, rank = c >> 2 (0=deuce .. 12=ace),
suit = c & 3. Bitboard: card c lives at bit (suit*16 + rank) of a u64, so each suit is a
13-bit rank mask in its own 16-bit lane and `(m >> 16*s) & 0x1FFF` extracts it.
"""
from __future__ import annotations

import random

RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = "cdhs"
LANE = 0x1FFF
BIT = [(c & 3) * 16 + (c >> 2) for c in range(52)]

# Hand categories (high nibble of the 24-bit strength word).
HIGH, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = range(9)

# Action kinds shared with Rust.
FOLD, CALL, BET, ALLIN = 0, 1, 2, 3


def card_from_str(s: str) -> int:
    return RANK_CHARS.index(s[0].upper()) * 4 + SUIT_CHARS.index(s[1].lower())


def card_to_str(c: int) -> str:
    return RANK_CHARS[c >> 2] + SUIT_CHARS[c & 3]


def mask_of(cards) -> int:
    m = 0
    for c in cards:
        m |= 1 << BIT[c]
    return m


# --------------------------------------------------------------------------- evaluator

def _top(m: int) -> int:
    return m.bit_length() - 1


def _straight_top(m: int) -> int:
    """Highest rank index topping a 5-straight in rank mask m, or -1. Handles the wheel."""
    w = ((m << 1) | ((m >> 12) & 1)) & 0x3FFF  # bit0 = ace-low, bit r+1 = rank r
    s = w & (w >> 1) & (w >> 2) & (w >> 3) & (w >> 4)
    return _top(s) + 3 if s else -1


def _pack(cat: int, ranks) -> int:
    v = cat << 20
    sh = 16
    for r in ranks:
        v |= r << sh
        sh -= 4
    return v


def _top_k(m: int, k: int):
    out = []
    for _ in range(k):
        b = _top(m)
        out.append(b)
        m ^= 1 << b
    return out


def evaluate_mask(m: int) -> int:
    """Strength of the best 5-card hand in a 5..7 card bitboard. Higher is better."""
    s0, s1, s2, s3 = m & LANE, (m >> 16) & LANE, (m >> 32) & LANE, (m >> 48) & LANE
    ranks = s0 | s1 | s2 | s3
    # With <= 7 cards a flush excludes quads/full house, so test it first.
    for s in (s0, s1, s2, s3):
        if s.bit_count() >= 5:
            st = _straight_top(s)
            if st >= 0:
                return _pack(STRAIGHT_FLUSH, (st,))
            return _pack(FLUSH, _top_k(s, 5))
    quads = s0 & s1 & s2 & s3
    if quads:
        q = _top(quads)
        return _pack(QUADS, (q, _top(ranks & ~(1 << q))))
    # Bit-sliced per-rank counter (counts 0..3 since quads are gone): b0 = 1s bit, b1 = 2s bit.
    b0 = b1 = 0
    for s in (s0, s1, s2, s3):
        b1 ^= b0 & s
        b0 ^= s
    trips = b0 & b1
    pairs = b1 & ~b0
    if trips:
        t = _top(trips)
        rest = (trips & ~(1 << t)) | pairs
        if rest:
            return _pack(FULL_HOUSE, (t, _top(rest)))
    st = _straight_top(ranks)
    if st >= 0:
        return _pack(STRAIGHT, (st,))
    if trips:
        t = _top(trips)
        return _pack(TRIPS, [t] + _top_k(ranks & ~(1 << t), 2))
    if pairs:
        p1 = _top(pairs)
        rest = pairs & ~(1 << p1)
        if rest:
            p2 = _top(rest)
            return _pack(TWO_PAIR, (p1, p2, _top(ranks & ~((1 << p1) | (1 << p2)))))
        return _pack(PAIR, [p1] + _top_k(ranks & ~(1 << p1), 3))
    return _pack(HIGH, _top_k(ranks, 5))


def evaluate(cards) -> int:
    return evaluate_mask(mask_of(cards))


# --------------------------------------------------------------------------- equity

def _sample_combo(rng, combos, cum, total, dead):
    for _ in range(64):
        x = rng.random() * total
        lo, hi = 0, len(cum) - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if cum[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        a, b = combos[lo][0], combos[lo][1]
        if not (dead >> a) & 1 and not (dead >> b) & 1:
            return a, b
    return None


def _cum(rng_list):
    cum, t = [], 0.0
    for r in rng_list:
        t += r[2]
        cum.append(t)
    return cum, t


def equity_vs_ranges(hero, board, ranges, samples=2000, seed=0):
    """Monte Carlo all-in equity of `hero` (c1, c2) vs one or more weighted ranges.

    ranges: list of lists of (c1, c2, weight). Ties are split. Returns float in [0, 1].
    """
    rng = random.Random(seed)
    prepared = [(r, *_cum(r)) for r in ranges]
    base_dead = 0
    for c in list(hero) + list(board):
        base_dead |= 1 << c
    win = 0.0
    n = 0
    for _ in range(samples):
        dead = base_dead
        opp = []
        ok = True
        for combos, cum, tot in prepared:
            h = _sample_combo(rng, combos, cum, tot, dead)
            if h is None:
                ok = False
                break
            dead |= (1 << h[0]) | (1 << h[1])
            opp.append(h)
        if not ok:
            continue
        run = list(board)
        while len(run) < 5:
            c = rng.randrange(52)
            if not (dead >> c) & 1:
                dead |= 1 << c
                run.append(c)
        bm = mask_of(run)
        hv = evaluate_mask(bm | mask_of(hero))
        best, ties = 0, 0
        for h in opp:
            v = evaluate_mask(bm | mask_of(h))
            if v > best:
                best, ties = v, 1
            elif v == best:
                ties += 1
        if hv > best:
            win += 1.0
        elif hv == best:
            win += 1.0 / (ties + 1)
        n += 1
    return win / n if n else 0.0


# --------------------------------------------------------------------------- MCCFR

def _mix(x: int) -> int:
    """splitmix64 finalizer; identical constants in Rust."""
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


class _Node:
    __slots__ = ("regret", "strat")

    def __init__(self, n):
        self.regret = [0.0] * n
        self.strat = [0.0] * n


def _regret_match(reg):
    pos = [r if r > 0 else 0.0 for r in reg]
    s = sum(pos)
    if s <= 0:
        return [1.0 / len(reg)] * len(reg)
    return [p / s for p in pos]


class _Subgame:
    """Two-player postflop subgame rooted at the hero's current decision.

    State tuple: (street_len, pot, behind0, behind1, sb0, sb1, to_act, raises, acted, min_inc, key)
    p0 is out of position (acts first on every new street).
    """

    def __init__(self, board, pot, stacks, street_bets, to_act, bb, bet_fracs, max_raises,
                 icm_curve0, icm_curve1):
        self.board = list(board)
        self.bb = bb
        self.fracs = list(bet_fracs)
        self.max_raises = max_raises
        self.root_behind = list(stacks)
        self.total = stacks[0] + stacks[1] + pot
        self.c0 = list(icm_curve0) if icm_curve0 else None
        self.c1 = list(icm_curve1) if icm_curve1 else None
        to_call = abs(street_bets[0] - street_bets[1])
        acted = 1 if (to_call == 0 and to_act == 1) else (1 if to_call > 0 else 0)
        last_inc = max(bb, to_call)
        self.root = (len(board), pot, stacks[0], stacks[1], street_bets[0], street_bets[1],
                     to_act, 1 if to_call > 0 else 0, acted, last_inc, 0)

    def legal(self, st):
        _, pot, b0, b1, s0, s1, p, raises, _, min_inc, _ = st
        me_b, op_b = (b0, b1) if p == 0 else (b1, b0)
        me_s, op_s = (s0, s1) if p == 0 else (s1, s0)
        to_call = op_s - me_s
        if to_call < 1e-9:
            to_call = 0.0
        acts = []
        if to_call > 0:
            acts.append((FOLD, 0.0))
        acts.append((CALL, min(to_call, me_b)))
        if me_b > to_call and op_b > 0 and raises < self.max_raises:
            seen = set()
            for f in self.fracs:
                put = f * pot if to_call == 0 else to_call + f * (pot + to_call)
                put = max(put, to_call + min_inc)
                if put >= me_b * 0.98:  # within 2% of shove -> just shove
                    continue
                key = round(put, 2)
                if key in seen:
                    continue
                seen.add(key)
                acts.append((BET, put))
            acts.append((ALLIN, me_b))
        return acts

    def utility(self, final0, i):
        if self.c0 is None:
            return (final0 if i == 0 else self.total - final0) - self.root_behind[i]
        curve = self.c0 if i == 0 else self.c1
        g = len(curve) - 1
        x = final0 / self.total * g if self.total > 0 else 0.0
        k = min(int(x), g - 1)
        fr = x - k
        return curve[k] * (1 - fr) + curve[k + 1] * fr


def mccfr_solve(board, hero_hand, hero_seat, range0, range1, pot, stacks, street_bets, bb,
                bet_fracs=(0.33, 0.66, 1.0), max_raises=3, iterations=2000, n_buckets=8,
                root_samples=64, icm_curve0=None, icm_curve1=None, threads=1, seed=1,
                time_limit=0.0):
    """External-sampling MCCFR (RM+, linear averaging) on the abstracted subgame.

    Returns (actions, probs, buckets_hit) where actions is a list of (kind, amount) for the
    hero's root decision and probs is the average strategy of the hero's root infoset.
    `threads` is accepted for signature parity with Rust and ignored here. `time_limit` (s, 0 =
    none) makes the solve anytime: `iterations` is then an upper bound.
    """
    del threads
    import time as _time
    deadline = _time.perf_counter() + time_limit if time_limit > 0 else None
    rng = random.Random(seed)
    game = _Subgame(board, pot, stacks, street_bets, hero_seat, bb, bet_fracs, max_raises,
                    icm_curve0, icm_curve1)
    # Combos are normalised to (lo, hi) so they can key dicts; dead sets use card-id bits.
    ranges = [[(min(a, b), max(a, b), w) for a, b, w in R] for R in (range0, range1)]
    hero_hand = (min(hero_hand), max(hero_hand))
    board_dead = 0
    for c in board:
        board_dead |= 1 << c
    ranges = [[r for r in R if not (board_dead >> r[0]) & 1 and not (board_dead >> r[1]) & 1
               and r[2] > 0] for R in ranges]
    if not any((r[0], r[1]) == hero_hand for r in ranges[hero_seat]):
        ranges[hero_seat].append((hero_hand[0], hero_hand[1], 1e-3))

    # Information abstraction at the root street: EHS of each combo vs the opposing range,
    # converted to a percentile *within its own range* so buckets carry equal mass.
    root_bucket = [{}, {}]
    for p in (0, 1):
        R = ranges[p]
        ehs = [equity_vs_ranges((a, b), board, [ranges[1 - p]], root_samples, seed + 7 * p + i)
               for i, (a, b, _) in enumerate(R)]
        order = sorted(range(len(R)), key=lambda j: ehs[j])
        tot = sum(r[2] for r in R)
        acc = 0.0
        g = 0
        while g < len(order):  # tie groups (equal EHS) share the mid-percentile of the group
            e = g
            mass = 0.0
            while e < len(order) and ehs[order[e]] - ehs[order[g]] < 1e-9:
                mass += R[order[e]][2]
                e += 1
            b = min(n_buckets - 1, int((acc + mass * 0.5) / tot * n_buckets))
            for j in order[g:e]:
                root_bucket[p][(R[j][0], R[j][1])] = b
            acc += mass
            g = e

    # Fixed opponent-range sample per player for later-street hand-strength buckets.
    probe = []
    for p in (0, 1):
        R = ranges[1 - p]
        cum, tot = _cum(R)
        probe.append([R[_bisect(cum, rng.random() * tot)][:2] for _ in range(24)])

    nodes = {}
    cum0, tot0 = _cum(ranges[0])
    cum1, tot1 = _cum(ranges[1])
    root_len = len(board)

    def bucket_for(p, hand, run, street_len):
        if street_len == root_len:
            return root_bucket[p][hand]
        bm = mask_of(run[:street_len])
        dead = (1 << hand[0]) | (1 << hand[1])
        for c in run[:street_len]:
            dead |= 1 << c
        hv = evaluate_mask(bm | mask_of(hand))
        score = n = 0
        for a, b in probe[p]:
            if (dead >> a) & 1 or (dead >> b) & 1:
                continue
            v = evaluate_mask(bm | (1 << BIT[a]) | (1 << BIT[b]))
            score += 2 if hv > v else (1 if hv == v else 0)
            n += 2
        hs = score / n if n else 0.5
        return min(n_buckets - 1, int(hs * n_buckets))

    t_iter = [0]

    def run_traversal(hands, run, buckets, traverser):
        bm = mask_of(run)  # the deal is fixed for the iteration: evaluate showdown once
        v0 = evaluate_mask(bm | mask_of(hands[0]))
        v1 = evaluate_mask(bm | mask_of(hands[1]))
        def node_key(p, st):
            return _mix(st[10] ^ (buckets[p][st[0] - 3] << 8) ^ (p << 4) ^ st[0])

        def rec(st):
            street_len, pot_, b0, b1, s0, s1, p, raises, acted, min_inc, key = st
            acts = game.legal(st)
            k = node_key(p, st)
            node = nodes.get(k)
            if node is None or len(node.regret) != len(acts):  # new, or 64-bit hash collision
                node = nodes[k] = _Node(len(acts))
            sigma = _regret_match(node.regret)
            if p == traverser:
                vals = [rec_child(st, a, idx) for idx, a in enumerate(acts)]
                ev = sum(s * v for s, v in zip(sigma, vals))
                for idx in range(len(acts)):
                    r = node.regret[idx] + vals[idx] - ev
                    node.regret[idx] = r if r > 0 else 0.0
                return ev
            w = t_iter[0]
            for idx in range(len(acts)):
                node.strat[idx] += w * sigma[idx]
            x, idx = rng.random(), 0
            while idx < len(acts) - 1 and x > sigma[idx]:
                x -= sigma[idx]
                idx += 1
            return rec_child(st, acts[idx], idx)

        def showdown(pot_, b0):
            if v0 > v1:
                f0 = b0 + pot_
            elif v1 > v0:
                f0 = b0
            else:
                f0 = b0 + pot_ / 2
            return game.utility(f0, traverser)

        def rec_child(st, a, idx):
            street_len, pot_, b0, b1, s0, s1, p, raises, acted, min_inc, key = st
            kind, amt = a
            nkey = _mix(key * 31 + idx + 1)
            if kind == FOLD:
                f0 = b0 if p == 0 else b0 + pot_
                return game.utility(f0, traverser)
            bs = [b0, b1]
            ss = [s0, s1]
            to_call = ss[1 - p] - ss[p]
            bs[p] -= amt
            ss[p] += amt
            pot_ += amt
            if kind == CALL:
                if to_call > amt:  # short all-in call: refund the uncalled part
                    ref = to_call - amt
                    bs[1 - p] += ref
                    ss[1 - p] -= ref
                    pot_ -= ref
                closes = to_call > 0 or acted >= 1
                if not closes:
                    return rec((street_len, pot_, bs[0], bs[1], ss[0], ss[1], 1 - p, raises,
                                acted + 1, min_inc, nkey))
                if bs[0] <= 0 or bs[1] <= 0 or street_len == 5:
                    return showdown(pot_, bs[0])
                return rec((street_len + 1, pot_, bs[0], bs[1], 0.0, 0.0, 0, 0, 0, game.bb,
                            _mix(nkey ^ 0xA5A5)))
            inc = ss[p] - ss[1 - p]
            return rec((street_len, pot_, bs[0], bs[1], ss[0], ss[1], 1 - p, raises + 1,
                        acted + 1, max(min_inc, inc), nkey))

        return rec(game.root)

    for it in range(1, iterations + 1):
        if deadline is not None and (it & 15) == 0 and _time.perf_counter() > deadline:
            break
        t_iter[0] = it
        # chance sampling: both private hands (card-removal consistent) + full runout
        h0 = _sample_combo(rng, ranges[0], cum0, tot0, board_dead)
        if h0 is None:
            continue
        d = board_dead | (1 << h0[0]) | (1 << h0[1])
        h1 = _sample_combo(rng, ranges[1], cum1, tot1, d)
        if h1 is None:
            continue
        d |= (1 << h1[0]) | (1 << h1[1])
        run = list(board)
        while len(run) < 5:
            c = rng.randrange(52)
            if not (d >> c) & 1:
                d |= 1 << c
                run.append(c)
        hands = (h0, h1)  # already (lo, hi) ordered
        buckets = [[bucket_for(p, hands[p], run, sl) for sl in (3, 4, 5)] for p in (0, 1)]
        run_traversal(hands, run, buckets, it & 1)

    # Read the hero's root infoset.
    hb = root_bucket[hero_seat].get(hero_hand, n_buckets // 2)
    acts = game.legal(game.root)
    st = game.root
    k = _mix(st[10] ^ (hb << 8) ^ (hero_seat << 4) ^ st[0])
    node = nodes.get(k)
    if node is None or sum(node.strat) <= 0:
        probs = [1.0 / len(acts)] * len(acts)
    else:
        s = sum(node.strat)
        probs = [x / s for x in node.strat]
    return acts, probs, len(nodes)


def _bisect(cum, x):
    lo, hi = 0, len(cum) - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if cum[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


BACKEND = "python"
