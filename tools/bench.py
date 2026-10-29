"""Benchmark the Rust core against the Python reference on the three hot paths.

    python tools/bench.py
"""
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from nlhe_bot import _core_py as py  # noqa: E402
from nlhe_bot.cards import COMBOS, card_from_str  # noqa: E402

try:
    import nlhe_core as rs
except ImportError:
    sys.exit("nlhe_core not built: cd engine && python -m maturin build --release, then pip install the wheel")


def H(s):
    return [card_from_str(s[i:i + 2]) for i in range(0, len(s), 2)]


def timed(fn, min_time=0.5):
    """Run fn repeatedly for >= min_time seconds; return (seconds per call, last result)."""
    n, t0 = 0, time.perf_counter()
    while True:
        out = fn()
        n += 1
        dt = time.perf_counter() - t0
        if dt >= min_time:
            return dt / n, out


def row(name, unit, py_rate, rs_rate):
    print(f"  {name:34s} python {py_rate:>12,.0f} {unit:8s}  rust {rs_rate:>14,.0f} {unit:8s}  x{rs_rate / py_rate:,.0f}")


def main():
    r = random.Random(1)
    hands = [r.sample(range(52), 7) for _ in range(20000)]
    print("1) hand evaluation (7 cards)")
    tp, _ = timed(lambda: [py.evaluate(h) for h in hands[:2000]])
    tr, _ = timed(lambda: [rs.evaluate(h) for h in hands])
    row("evaluate() incl. FFI per call", "evals/s", 2000 / tp, len(hands) / tr)
    tr, _ = timed(lambda: rs.equity_vs_ranges(H("AhAs"), [], [[(H("KdKc")[0], H("KdKc")[1], 1.0)]], 1_000_000, 1))
    print(f"  {'(inside one Rust call: 1M runouts)':34s} {2_000_000 / tr:>27,.0f} evals/s  <- FFI cost amortised away")

    print("2) Monte Carlo equity, AKs vs a random hand, 20k samples")
    rand = [(a, b, 1.0) for a, b in COMBOS if a not in H("AhKh") and b not in H("AhKh")]
    tp, ep = timed(lambda: py.equity_vs_ranges(H("AhKh"), [], [rand], 20000, 3), 1.0)
    tr, er = timed(lambda: rs.equity_vs_ranges(H("AhKh"), [], [rand], 20000, 3))
    row("equity_vs_ranges", "calls/s", 1 / tp, 1 / tr)
    print(f"  {'equity (both should be ~0.67)':34s} python {ep:.4f}   rust {er:.4f}")

    print("3) MCCFR, turn spot, 100-combo ranges each")
    board = H("Ks8d4c2h")
    dead = set(board)
    pool = [(a, b, 1.0) for a, b in COMBOS if a not in dead and b not in dead]
    r.shuffle(pool)
    r0, r1 = pool[:100], pool[100:200]
    hero = list(r1[0][:2])
    spec = dict(board=board, hero_hand=hero, hero_seat=1, range0=r0, range1=r1, pot=10.0,
                stacks=[90.0, 90.0], street_bets=[0.0, 0.0], bb=1.0, n_buckets=8, root_samples=24)
    it_py = 300
    t0 = time.perf_counter()
    py.mccfr_solve(iterations=it_py, **spec)
    tp = time.perf_counter() - t0
    it_rs = 400_000
    t0 = time.perf_counter()
    acts, probs, nodes = rs.mccfr_solve(iterations=it_rs, **spec)
    tr = time.perf_counter() - t0
    row("mccfr_solve (end to end)", "iters/s", it_py / tp, it_rs / tr)
    print(f"  {'rust: 400k iterations took':34s} {tr * 1e3:,.0f} ms, {nodes:,} infosets per thread")
    print("  hero root strategy:", ", ".join(f"{['fold', 'call', 'bet', 'allin'][k]} {a:g}: {p:.2f}"
                                             for (k, a), p in zip(acts, probs)))


if __name__ == "__main__":
    main()
