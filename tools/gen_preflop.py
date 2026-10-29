"""Build assets/preflop.bin.

Two sources, same output format:

  --import DIR   Solver exports (recommended). One CSV per context named
                 <situation>_<heroPos>_<villainPos|NA>_<bucket>.csv with header
                 hand,fold,call,raise,allin  (hand like AKs / T9o / 77, freqs in [0,1]).
  (default)      A *baseline* derived from the generated equity matrix: ranges are built
                 from published 6-max 100bb frequency targets, with hands ordered by
                 equity vs the range they face. It is a sane, balanced-ish starting point,
                 NOT an equilibrium. Replace it with solver output via --import.
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from nlhe_bot import preflop as pf  # noqa: E402
from nlhe_bot.cards import CLASS_WEIGHT, class_from_name  # noqa: E402
from nlhe_bot.pushfold import equity_matrix, hand_order, top_fraction  # noqa: E402

W = np.array(CLASS_WEIGHT, float)

# Raise-first-in % of all combos (6-max, 100bb). Shallower stacks open slightly tighter.
RFI = {"UTG": 0.17, "HJ": 0.21, "CO": 0.28, "BTN": 0.45, "SB": 0.40, "HU_SB": 0.80}
DEPTH_RFI = [0.85, 0.92, 1.0, 1.0]
# (3bet %, flat %) by hero position vs opener position.
VS_OPEN = {
    ("HJ", "UTG"): (0.06, 0.04), ("CO", "UTG"): (0.065, 0.05), ("CO", "HJ"): (0.07, 0.06),
    ("BTN", "UTG"): (0.07, 0.10), ("BTN", "HJ"): (0.08, 0.12), ("BTN", "CO"): (0.10, 0.14),
    ("SB", "UTG"): (0.07, 0.0), ("SB", "HJ"): (0.08, 0.0), ("SB", "CO"): (0.10, 0.0),
    ("SB", "BTN"): (0.13, 0.02), ("BB", "UTG"): (0.07, 0.22), ("BB", "HJ"): (0.08, 0.26),
    ("BB", "CO"): (0.10, 0.32), ("BB", "BTN"): (0.13, 0.42), ("BB", "SB"): (0.15, 0.40),
    ("BB", "HU_SB"): (0.18, 0.55),
}


def strength_vs(range_probs):
    """Equity of each class vs a 169-class range (combo-weighted)."""
    E = equity_matrix()
    w = range_probs * W
    return (E * w[None, :]).sum(1) / max(w.sum(), 1e-9)


def band(order, start_frac, size_frac, pool=None):
    """Classes covering combos in [start, start+size) of `order` (fractions of 1326)."""
    out = np.zeros(169)
    lo, hi = start_frac * 1326, (start_frac + size_frac) * 1326
    acc = 0.0
    for c in order:
        if pool is not None and not pool[c]:
            continue
        a, b = acc, acc + W[c]
        ov = max(0.0, min(b, hi) - max(a, lo))
        out[c] = ov / W[c]
        acc = b
        if acc >= hi:
            break
    return out


def baseline():
    table = {}
    suited = np.array([i // 13 > i % 13 for i in range(169)])
    for bucket in range(4):
        shallow = bucket == 0
        # --- RFI
        for pos, f in RFI.items():
            r = top_fraction(f * DEPTH_RFI[bucket])
            p = np.zeros((169, 4))
            p[:, 0] = 1 - r
            p[:, 3 if shallow and pos != "HU_SB" else 2] = r * (0.35 if shallow else 0.0)
            p[:, 2] += r * (0.65 if shallow else 1.0)
            table[(pf.SIT["rfi"], pf.POS[pos], pf.NA, bucket)] = p
        # --- facing an open
        for (hero, opener), (tb, fl) in VS_OPEN.items():
            opener_rng = top_fraction(RFI[opener])
            order = list(np.argsort(-strength_vs(opener_rng)))
            value = band(order, 0, tb * 0.65)
            call = band(order, tb * 0.65, fl * (0.6 if shallow else 1.0))
            # bluff 3bets: weakest *suited* hands of the continuing range that hold a T+
            # blocker are moved from flat to 3bet (blocks villain's continues, plays well)
            blockers = suited & (np.arange(169) // 13 >= 8)
            cont = band(order, tb * 0.65, fl + tb * 0.35)
            pool = blockers & (cont > 0) & (value < 1)
            bluff = band(order[::-1], 0, tb * 0.35, pool=pool)
            call = np.maximum(0, cont - bluff) if fl > 0 else np.zeros(169)
            p = np.zeros((169, 4))
            three = np.minimum(1, value + bluff)
            p[:, 1] = np.minimum(call, 1 - three)
            p[:, 3 if shallow else 2] = three
            p[:, 0] = 1 - p[:, 1:].sum(1)
            table[(pf.SIT["vs_open"], pf.POS[hero], pf.POS[opener], bucket)] = p
        # --- opened, facing a 3bet (continue ~45% of opening range: 20% 4bet, 25% call)
        for pos, f in RFI.items():
            order = list(np.argsort(-strength_vs(top_fraction(0.10))))
            r = top_fraction(f)
            inside = [c for c in order if r[c] > 0]
            fb = band(inside, 0, f * 0.2 * (1.0 if not shallow else 1.6))
            cl = band(inside, f * 0.2, f * 0.25 * (0.0 if shallow else 1.0))
            p = np.zeros((169, 4))
            p[:, 3 if bucket <= 1 else 2] = fb
            p[:, 1] = np.minimum(cl, 1 - fb)
            p[:, 0] = 1 - p[:, 1:].sum(1)
            table[(pf.SIT["vs_3bet"], pf.POS[pos], pf.NA, bucket)] = p
        # --- facing a 4bet: jam QQ+/AK-ish, flat a sliver deep
        for pos in pf.POSITIONS:
            order = list(np.argsort(-strength_vs(top_fraction(0.04))))
            jam = band(order, 0, 0.034)
            cl = band(order, 0.034, 0.012 if bucket == 3 else 0.0)
            p = np.zeros((169, 4))
            p[:, 3] = jam
            p[:, 1] = cl
            p[:, 0] = 1 - p[:, 1:].sum(1)
            table[(pf.SIT["vs_4bet"], pf.POS[pos], pf.NA, bucket)] = p
    return table


def import_dir(d):
    table = {}
    for path in glob.glob(os.path.join(d, "*.csv")):
        sit, hero, vill, bucket = os.path.basename(path)[:-4].split("_", 3)
        if hero == "HU":  # HU_SB contains an underscore
            hero, rest = "HU_SB", vill + "_" + bucket
            vill, bucket = rest.split("_")
        p = np.zeros((169, 4))
        p[:, 0] = 1
        with open(path) as f:
            for row in csv.DictReader(f):
                p[class_from_name(row["hand"])] = [float(row[a]) for a in pf.ACTIONS]
        key = (pf.SIT[sit], pf.POS[hero], pf.NA if vill == "NA" else pf.POS[vill], int(bucket))
        table[key] = p
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--import", dest="imp")
    a = ap.parse_args()
    table = baseline()
    if a.imp:
        table.update(import_dir(a.imp))  # solver contexts override the baseline
    blob = pf.pack(table)
    with open(os.path.join(ROOT, "assets", "preflop.bin"), "wb") as f:
        f.write(blob)
    print(f"{len(table)} contexts, {len(blob)} bytes  (top hand {hand_order()[0]})")


if __name__ == "__main__":
    main()
