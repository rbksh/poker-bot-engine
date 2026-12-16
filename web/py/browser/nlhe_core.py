"""Stand-in for the compiled `nlhe_core` extension when the bot runs inside a web page.

Same signatures as the PyO3 module, backed by the same Rust code built for WebAssembly, so
`nlhe_bot` runs unmodified. It lives in its own folder because it must only be importable in
the browser: on a desktop it would shadow the real extension.
"""
import numpy as np
from _nlhe_wasm import equity, evaluate as _evaluate, solve  # registered by web/js/worker.js
from pyodide.ffi import to_js

BACKEND = "rust"


def _pack(*parts):
    return to_js(np.concatenate([np.asarray(p, dtype=np.float64).ravel() for p in parts]))


def _sized(values):
    return [len(values), *values]


def _range(combos):
    return np.concatenate([[len(combos)], np.asarray(combos, dtype=np.float64).ravel()])


def evaluate(cards):
    return int(_evaluate(_pack(_sized(cards))))


def equity_vs_ranges(hero, board, ranges, samples=2000, seed=0):
    return float(equity(_pack([samples, seed], _sized(hero), _sized(board), [len(ranges)],
                              *[_range(r) for r in ranges])))


def mccfr_solve(board, hero_hand, hero_seat, range0, range1, pot, stacks, street_bets, bb,
                bet_fracs=(0.33, 0.66, 1.0), max_raises=3, iterations=2000, n_buckets=8,
                root_samples=64, icm_curve0=None, icm_curve1=None, threads=0, seed=1,
                time_limit=0.0):
    out = solve(_pack(
        _sized(board), _sized(hero_hand), [hero_seat, pot], stacks, street_bets,
        [bb, max_raises, iterations, n_buckets, root_samples, seed, time_limit],
        _sized(bet_fracs),
        _sized([] if icm_curve0 is None else list(icm_curve0)),
        _sized([] if icm_curve1 is None else list(icm_curve1)),
        _range(range0), _range(range1))).to_py()
    rows = np.asarray(out[1:]).reshape(-1, 3)
    return [(int(k), float(a)) for k, a in rows[:, :2]], rows[:, 2].tolist(), int(out[0])
