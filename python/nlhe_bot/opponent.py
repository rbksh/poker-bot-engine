r"""Exploitation: intra-session Dirichlet-categorical opponent model.

For each (opponent, context) the action is Categorical(theta), theta ~ Dir(alpha0), with the
prior centred on a GTO-ish baseline b and concentration kappa (pseudo-observations):

    alpha0 = kappa * b,      posterior  alpha = alpha0 + n,      E[theta_k] = alpha_k / sum(alpha)
    Var[theta_k] = m_k (1 - m_k) / (sum(alpha) + 1)

Opponents are anonymous across tables, so the model is keyed by in-session seat/name and
starts from the prior on every new table. Counts decay by gamma per hand (exponential
forgetting), so a bot that adapts mid-session is tracked at an effective memory of
1/(1-gamma) hands.

Exploit signal per action: z_k = (m_k - b_k) / sd_k. We only deviate on |z| > z_gate and with
weight lambda = N_eff / (N_eff + kappa), capped by lambda_max. This is a shrinkage
estimator: with few hands we stay at baseline (unexploitable), with evidence we lean in.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# Context -> (action labels, baseline frequencies). Baselines are population-GTO-ish
# 6-max numbers; they define the prior mean, not a strategy.
CONTEXTS = {
    "pf_unopened": (("fold", "limp", "raise"), (0.72, 0.03, 0.25)),
    "pf_vs_open": (("fold", "call", "3bet"), (0.70, 0.20, 0.10)),
    "pf_vs_3bet": (("fold", "call", "4bet"), (0.50, 0.38, 0.12)),
    "pf_vs_shove": (("fold", "call"), (0.75, 0.25)),
    "post_first": (("check", "bet"), (0.55, 0.45)),       # first to act or checked to
    "post_vs_bet": (("fold", "call", "raise"), (0.42, 0.46, 0.12)),
}


@dataclass
class _Ctx:
    labels: tuple
    base: tuple
    counts: list = field(default_factory=list)


class OpponentProfile:
    def __init__(self, kappa=12.0, gamma=0.997):
        self.kappa = kappa
        self.gamma = gamma
        self.hands = 0.0
        self.ctx = {k: _Ctx(lab, base, [0.0] * len(lab)) for k, (lab, base) in CONTEXTS.items()}
        # showdown memory: bluff evidence for river big bets (Beta(1,3) prior: 25% bluffs)
        self.bluff_a, self.bluff_b = 1.0, 3.0

    def new_hand(self):
        self.hands = self.hands * self.gamma + 1
        for c in self.ctx.values():
            c.counts = [x * self.gamma for x in c.counts]

    def observe(self, context, action):
        c = self.ctx[context]
        c.counts[c.labels.index(action)] += 1.0

    def observe_showdown(self, was_bluff):
        if was_bluff:
            self.bluff_a += 1
        else:
            self.bluff_b += 1

    def posterior(self, context):
        c = self.ctx[context]
        alpha = [self.kappa * b + n for b, n in zip(c.base, c.counts)]
        s = sum(alpha)
        mean = [a / s for a in alpha]
        sd = [math.sqrt(m * (1 - m) / (s + 1)) for m in mean]
        return dict(zip(c.labels, mean)), dict(zip(c.labels, sd)), sum(c.counts)

    def freq(self, context, action):
        return self.posterior(context)[0][action]

    def signal(self, context, action, z_gate=1.0, lambda_max=0.6):
        """Signed, confidence-weighted deviation of `action` frequency from baseline."""
        mean, sd, n = self.posterior(context)
        c = self.ctx[context]
        b = c.base[c.labels.index(action)]
        z = (mean[action] - b) / max(sd[action], 1e-9)
        if abs(z) < z_gate:
            return 0.0
        lam = min(lambda_max, n / (n + self.kappa))
        return lam * (mean[action] - b)

    # HUD-style summaries (posterior means, so they are defined from hand 1)
    @property
    def vpip(self):
        m, _, _ = self.posterior("pf_unopened")
        v, _, _ = self.posterior("pf_vs_open")
        return 0.5 * (m["limp"] + m["raise"]) + 0.5 * (v["call"] + v["3bet"])

    @property
    def pfr(self):
        return self.posterior("pf_unopened")[0]["raise"]

    @property
    def three_bet(self):
        return self.posterior("pf_vs_open")[0]["3bet"]

    @property
    def fold_to_bet(self):
        return self.posterior("post_vs_bet")[0]["fold"]

    @property
    def aggression(self):
        return self.posterior("post_first")[0]["bet"]

    @property
    def bluff_rate(self):
        return self.bluff_a / (self.bluff_a + self.bluff_b)

    def summary(self):
        return {"hands": round(self.hands, 1), "vpip": round(self.vpip, 3), "pfr": round(self.pfr, 3),
                "3bet": round(self.three_bet, 3), "ftb": round(self.fold_to_bet, 3),
                "agg": round(self.aggression, 3), "bluff": round(self.bluff_rate, 3)}


class OpponentBook:
    """All opponents at the current table (session-scoped; reset on table change)."""

    def __init__(self, **kw):
        self.kw = kw
        self.players = {}

    def get(self, pid):
        p = self.players.get(pid)
        if p is None:
            p = self.players[pid] = OpponentProfile(**self.kw)
        return p

    def reset(self):
        self.players.clear()
