"""Offline asset generation. Writes into assets/:

  preflop_equity.npy   uint16[169,169]  P(row class beats col class) all-in preflop * 65535
  hand_rank.json       169 classes sorted by equity vs a random hand (+ the equities)

Usage:  python tools/gen_tables.py [--samples 3000] [--procs 8]
Uses the Rust core when built (seconds); otherwise the Python core in parallel (~1 min).
"""
import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from nlhe_bot import engine as core  # noqa: E402
from nlhe_bot.cards import COMBOS, class_combos  # noqa: E402

ALL = [(a, b, 1.0) for a, b in COMBOS]


def _row(args):
    i, samples = args
    rng = random.Random(1000 + i)
    out = {}
    ci = class_combos(i)
    for j in range(i, 169):
        cj = class_combos(j)
        # Card-removal-correct class-vs-class equity: hero combo uniform over its class,
        # villain range = every non-conflicting combo of class j (engine rejects conflicts).
        tot = n = 0.0
        per = max(1, samples // len(ci))
        for h in ci:
            vill = [(a, b, 1.0) for a, b in cj if a not in h and b not in h]
            if not vill:
                continue
            tot += core.equity_vs_ranges(list(h), [], [vill], per, rng.randrange(1 << 30)) * per
            n += per
        out[j] = tot / n if n else 0.5
    return i, out


def _vs_random(args):
    i, samples = args
    tot = 0.0
    cs = class_combos(i)
    for k, h in enumerate(cs):
        tot += core.equity_vs_ranges(list(h), [], [ALL], samples // len(cs) + 1, 77 + 31 * i + k)
    return i, tot / len(cs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=3000)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "assets"), exist_ok=True)
    t0 = time.time()
    with Pool(a.procs) as pool:
        vr = dict(pool.map(_vs_random, [(i, a.samples * 4) for i in range(169)]))
        order = sorted(range(169), key=lambda i: -vr[i])
        with open(os.path.join(ROOT, "assets", "hand_rank.json"), "w") as f:
            json.dump({"order": order, "eq_vs_random": [vr[i] for i in range(169)]}, f)
        print(f"hand ranking done {time.time() - t0:.1f}s  (top: {order[:5]})", flush=True)

        m = np.zeros((169, 169))
        for i, row in pool.imap_unordered(_row, [(i, a.samples) for i in range(169)]):
            for j, e in row.items():
                m[i, j] = e
                m[j, i] = 1.0 - e
            m[i, i] = 0.5
    np.save(os.path.join(ROOT, "assets", "preflop_equity.npy"),
            np.round(m * 65535).astype(np.uint16))
    print(f"equity matrix done {time.time() - t0:.1f}s  backend={core.BACKEND}")


if __name__ == "__main__":
    main()
