"""Backend selector. `from nlhe_bot import engine as core` gives the fastest available core.

Resolution order: NLHE_BACKEND env var ("rust" | "python") -> compiled `nlhe_core` -> Python.
Both backends expose: evaluate, equity_vs_ranges, mccfr_solve, BACKEND.
"""
import os

from . import _core_py

_want = os.environ.get("NLHE_BACKEND", "").lower()
_impl = _core_py
if _want != "python":
    try:
        import nlhe_core as _impl  # type: ignore[no-redef]
    except ImportError:
        if _want == "rust":
            raise
        _impl = _core_py

BACKEND = _impl.BACKEND
evaluate = _impl.evaluate
equity_vs_ranges = _impl.equity_vs_ranges
mccfr_solve = _impl.mccfr_solve
