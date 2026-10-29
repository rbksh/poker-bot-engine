"""Telemetry layer: buffered JSONL decision log + latency/fallback counters.

Never writes to stdout/stderr (many harnesses use stdio as the protocol channel). Enable by
setting NLHE_LOG=/path/to/file.jsonl; otherwise records stay in a bounded ring buffer that
tests and the local simulator can inspect.
"""
from __future__ import annotations

import atexit
import json
import os
import time
from collections import Counter, deque


class Telemetry:
    def __init__(self, path=None, ring=2000, flush_every=64):
        self.path = path or os.environ.get("NLHE_LOG")
        self.ring = deque(maxlen=ring)
        self.counters = Counter()
        self.latencies = deque(maxlen=5000)
        self._buf = []
        self._flush_every = flush_every
        atexit.register(self.flush)

    def decision(self, rec: dict):
        rec["t"] = round(time.time(), 3)
        self.ring.append(rec)
        self.counters[rec.get("path", "?")] += 1
        if "ms" in rec:
            self.latencies.append(rec["ms"])
        if self.path:
            self._buf.append(rec)
            if len(self._buf) >= self._flush_every:
                self.flush()

    def count(self, key, n=1):
        self.counters[key] += n

    def flush(self):
        if self.path and self._buf:
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    for r in self._buf:
                        f.write(json.dumps(r, default=str) + "\n")
            except OSError:
                pass
            self._buf.clear()

    def latency_summary(self):
        if not self.latencies:
            return {}
        xs = sorted(self.latencies)
        q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]  # noqa: E731
        return {"n": len(xs), "p50": q(0.5), "p95": q(0.95), "p99": q(0.99), "max": xs[-1]}
