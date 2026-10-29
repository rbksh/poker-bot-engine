r"""State layer: Bayesian range tracking over the 1326 hole-card combos.

On every observed action a in context c, each combo h is reweighted by a likelihood
w(h) <- w(h) * L_a(q(h)), where q(h) in [0,1] is h's strength quantile *within the current
range* and the cut-points come from the opponent model's posterior action frequencies:

    aggressive (bet/raise, freq f_a):  value region q > 1 - (1-beta) f_a  plus a bluff region
                                       q < beta f_a (polarised; beta = bluff share)
    passive    (call/check, f_p):      q in [1 - f_a - f_p, 1 - f_a]  plus a trap share tau of
                                       the value region
    fold:                              q < f_fold

Edges are logistic (width sigma) so a mis-specified frequency never zeroes a combo outright
(robust to model error; a hard zero would make Bayes' rule unrecoverable). Because q is
range-relative, the same rule works on every street and at any depth of the action tree.
"""
from __future__ import annotations

import numpy as np

from ._core_py import BIT, evaluate_mask
from .cards import CLASS_OF_COMBO, COMBOS
from .pushfold import hand_order

_PRE_RANK = None
_ID_MASK = np.array([(1 << a) | (1 << b) for a, b in COMBOS], dtype=np.int64)


def preflop_strength():
    """Per-combo preflop strength in [0, 1] from the generated 169-class ordering."""
    global _PRE_RANK
    if _PRE_RANK is None:
        order = hand_order()
        score = np.empty(169)
        for k, c in enumerate(order):
            score[c] = 1.0 - k / 168.0
        _PRE_RANK = score[np.asarray(CLASS_OF_COMBO)]
    return _PRE_RANK


def postflop_strength(board, live):
    """Made-hand strength + draw equity proxy for each live combo on `board` (3..5 cards).

    Score = evaluator rank (monotone) blended with a draw bonus on flop/turn: 4-flush +0.18,
    open-ended straight draw +0.12 (scaled by cards to come). Returned as raw scores; only
    their order matters because the likelihood works on quantiles.
    """
    bm = 0
    for c in board:
        bm |= 1 << BIT[c]
    to_come = 5 - len(board)
    out = np.zeros(1326)
    idx = np.nonzero(live)[0]
    for i in idx:
        a, b = COMBOS[i]
        m = bm | (1 << BIT[a]) | (1 << BIT[b])
        v = evaluate_mask(m) / float(9 << 20)
        if to_come:
            lanes = [(m >> (16 * s)) & 0x1FFF for s in range(4)]
            bonus = 0.18 if max(x.bit_count() for x in lanes) == 4 else 0.0
            r = lanes[0] | lanes[1] | lanes[2] | lanes[3]
            w = ((r << 1) | ((r >> 12) & 1)) & 0x3FFF
            if (w & (w >> 1) & (w >> 2) & (w >> 3)) & ~(1 | (1 << 10)):  # 4 in a row, not end-capped
                bonus += 0.12
            v += bonus * to_come / 2
        out[i] = v
    return out


def _sig(x, sigma):
    return 1.0 / (1.0 + np.exp(-x / sigma))


class Range:
    def __init__(self):
        self.w = np.ones(1326)

    def remove_dead(self, dead_ids: int):
        self.w[(_ID_MASK & dead_ids) != 0] = 0.0

    def quantiles(self, strength):
        """Weighted quantile of each combo's strength within the current range."""
        live = self.w > 0
        q = np.zeros(1326)
        if not live.any():
            return q
        idx = np.nonzero(live)[0]
        order = idx[np.argsort(strength[idx], kind="stable")]
        cw = np.cumsum(self.w[order])
        q[order] = (cw - 0.5 * self.w[order]) / cw[-1]
        return q

    def update(self, kind, freqs, strength, beta=0.2, tau=0.15, sigma=0.04):
        """kind in {'aggr','passive','fold'}; freqs = dict(aggr=, passive=, fold=)."""
        q = self.quantiles(strength)
        fa, fp = freqs.get("aggr", 0.0), freqs.get("passive", 0.0)
        if kind == "aggr":
            L = _sig(q - (1 - (1 - beta) * fa), sigma) + _sig(beta * fa - q, sigma)
        elif kind == "passive":
            lo, hi = 1 - fa - fp, 1 - fa
            L = _sig(q - lo, sigma) * _sig(hi - q, sigma) + tau * _sig(q - hi, sigma)
        else:
            L = _sig(freqs.get("fold", 0.5) - q, sigma)
        self.w *= np.maximum(L, 1e-4)
        s = self.w.sum()
        if s > 0:
            self.w *= 1326.0 / s

    def as_list(self, dead_ids=0, max_combos=None, floor=1e-3):
        """[(c1, c2, w)] for the engine; drops dead combos, optionally keeps the heaviest."""
        w = np.where((_ID_MASK & dead_ids) != 0, 0.0, self.w)
        idx = np.nonzero(w > floor * w.max())[0] if w.max() > 0 else np.array([], int)
        if max_combos and len(idx) > max_combos:
            idx = idx[np.argsort(-w[idx])[:max_combos]]
        return [(COMBOS[i][0], COMBOS[i][1], float(w[i])) for i in idx]

    def class_probs(self):
        out = np.zeros(169)
        np.add.at(out, CLASS_OF_COMBO, self.w)
        cnt = np.zeros(169)
        np.add.at(cnt, CLASS_OF_COMBO, 1.0)
        return out / np.maximum(cnt, 1) / max(self.w.max(), 1e-12)
