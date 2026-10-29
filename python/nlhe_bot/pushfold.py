"""Short-stack (<= ~15bb) push/fold Nash under ICM, solved per decision by fictitious play.

Game (HU, pusher P vs caller C): P shoves or folds each of 169 classes; C calls or folds.
All payoffs are *tournament* values: each of the 4 terminal stack vectors (P folds,
C folds, call&P wins, call&P loses) is valued by the ICM model (or chips in cEV mode), so
the equilibrium automatically tightens on the bubble and loosens with dead money/antes.

  EV_P(push i) = sum_j W_ij [ (1-c_j) V_P(steal) + c_j (e_ij V_P(win) + (1-e_ij) V_P(lose)) ] / sum_j W_ij
  EV_C(call j) = sum_i W_ji p_i [ e_ji V_C(win) + (1-e_ji) V_C(lose) ] / sum_i W_ji p_i

W_ij = number of card-compatible combo pairs (exact card removal), e_ij = all-in equity.
Fictitious play (averaged best responses) converges in 2-player zero-sum games and is
well-behaved here; 400 iterations of 4 precomputed 169x169 mat-vecs take ~10 ms in numpy.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np

from .cards import CLASS_OF_COMBO, COMBOS

ASSETS = os.environ.get("NLHE_ASSETS", os.path.join(os.path.dirname(__file__), "..", "..", "assets"))


@lru_cache(maxsize=1)
def equity_matrix():
    return np.load(os.path.join(ASSETS, "preflop_equity.npy")).astype(np.float64) / 65535.0


@lru_cache(maxsize=1)
def hand_order():
    with open(os.path.join(ASSETS, "hand_rank.json")) as f:
        return json.load(f)["order"]


@lru_cache(maxsize=1)
def compat_matrix():
    ids = np.array([(1 << a) | (1 << b) for a, b in COMBOS], dtype=np.int64)
    ok = ((ids[:, None] & ids[None, :]) == 0).astype(np.float64)  # 1326 x 1326
    onehot = np.zeros((169, 1326))
    onehot[CLASS_OF_COMBO, np.arange(1326)] = 1.0
    return onehot @ ok @ onehot.T  # W[i, j] = compatible (combo_i, combo_j) pairs


def solve_hu(v_p, v_c, iters=400):
    """v_p / v_c: dicts with keys fold, steal, win, lose -> value for pusher / caller.

    For the caller, `fold` is its value when it folds to the shove (== pusher's steal state),
    `win` / `lose` are from the caller's perspective. Returns (push[169], call[169]) in [0,1].
    """
    E = equity_matrix()
    W = compat_matrix()
    # Payoff-weighted matrices are loop-invariant -> each iteration is 4 mat-vecs (~20 us).
    Mp = W * (E * v_p["win"] + (1 - E) * v_p["lose"])           # [i, j]
    Wt = W.T
    Mc = Wt * ((1 - E.T) * v_c["win"] + E.T * v_c["lose"])      # [j, i], caller equity 1 - e_ij
    Wsum = W.sum(1)
    push = np.ones(169)
    call = np.full(169, 0.5)
    for t in range(1, iters + 1):
        ev_push = (v_p["steal"] * (W @ (1 - call)) + Mp @ call) / Wsum
        br_p = (ev_push > v_p["fold"]).astype(float)
        den = Wt @ push
        ev_call = (Mc @ push) / np.maximum(den, 1e-12)
        br_c = np.where(den > 0, (ev_call > v_c["fold"]).astype(float), 0.0)
        a = 1.0 / (t + 1)  # push/call hold the running average of all best responses
        push = push + a * (br_p - push)
        call = call + a * (br_c - call)
    return push, call


def range_from_class_probs(probs, dead_ids=0):
    """169 class probabilities -> weighted combo list [(c1, c2, w)] excluding dead cards."""
    out = []
    for (a, b), cls in zip(COMBOS, CLASS_OF_COMBO):
        w = probs[cls]
        if w > 1e-6 and not (dead_ids >> a) & 1 and not (dead_ids >> b) & 1:
            out.append((a, b, float(w)))
    return out


def top_fraction(frac):
    """169 class weights in [0,1] selecting the top `frac` of combos by preflop strength,
    with a fractional edge class (smooth range boundary)."""
    W = [6 if i // 13 == i % 13 else (4 if i // 13 > i % 13 else 12) for i in range(169)]
    target = max(0.0, min(1.0, frac)) * 1326
    out = np.zeros(169)
    acc = 0.0
    for c in hand_order():
        if acc >= target:
            break
        take = min(1.0, (target - acc) / W[c])
        out[c] = take
        acc += take * W[c]
    return out
