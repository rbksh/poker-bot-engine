"""Preflop strategy table: compressed lookup keyed by (situation, hero pos, villain pos, depth).

Binary format (assets/preflop.bin), little-endian:
    b"NLPF" | u16 version | u16 n_ctx | zlib( n_ctx*4 B keys | n_ctx*169*4 B probs )
key = (situation, hero_pos, villain_pos, stack_bucket) as u8; villain_pos = 255 if N/A.
probs = u8 quantised P(fold, call, raise, allin) per hand class (renormalised on load).
96 contexts * 676 B = 65 KB raw -> ~6 KB zlib; loaded once into a dict of uint8 arrays.
Lookup is a dict hit + one row index: O(1), no allocation on the hot path.
"""
from __future__ import annotations

import os
import struct
import zlib
from functools import lru_cache

import numpy as np

POSITIONS = ("UTG", "HJ", "CO", "BTN", "SB", "BB", "HU_SB")
POS = {p: i for i, p in enumerate(POSITIONS)}
SITUATIONS = ("rfi", "vs_open", "vs_3bet", "vs_4bet")
SIT = {s: i for i, s in enumerate(SITUATIONS)}
STACK_EDGES = (25.0, 40.0, 80.0)  # bb; buckets [<25, 25-40, 40-80, 80+]
ACTIONS = ("fold", "call", "raise", "allin")
NA = 255
MAGIC = b"NLPF"
VERSION = 1

ASSETS = os.environ.get("NLHE_ASSETS", os.path.join(os.path.dirname(__file__), "..", "..", "assets"))


def stack_bucket(eff_bb: float) -> int:
    return sum(eff_bb >= e for e in STACK_EDGES)


def position_names(n_players: int):
    """Seat order starting left of the button... ending with BB, for n players."""
    if n_players == 2:
        return ["HU_SB", "BB"]
    base = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]
    if n_players <= 6:
        return base[6 - n_players:]
    return ["UTG"] * (n_players - 6) + base  # 7-9 handed: extra early seats play UTG


def pack(table: dict) -> bytes:
    keys = sorted(table)
    body = b"".join(bytes(k) for k in keys)
    for k in keys:
        q = np.clip(np.round(np.asarray(table[k], float) * 255), 0, 255).astype(np.uint8)
        body += q.reshape(169, 4).tobytes()
    return MAGIC + struct.pack("<HH", VERSION, len(keys)) + zlib.compress(body, 9)


def unpack(blob: bytes) -> dict:
    assert blob[:4] == MAGIC, "not a preflop table"
    ver, n = struct.unpack("<HH", blob[4:8])
    assert ver == VERSION
    body = zlib.decompress(blob[8:])
    keys = [tuple(body[i * 4:i * 4 + 4]) for i in range(n)]
    probs = np.frombuffer(body, np.uint8, offset=n * 4).reshape(n, 169, 4).astype(np.float32)
    s = probs.sum(2, keepdims=True)
    probs = np.where(s > 0, probs / np.maximum(s, 1), np.array([1, 0, 0, 0], np.float32))
    return {k: probs[i] for i, k in enumerate(keys)}


@lru_cache(maxsize=1)
def load(path=None):
    with open(path or os.path.join(ASSETS, "preflop.bin"), "rb") as f:
        return unpack(f.read())


def lookup(situation: str, hero_pos: str, villain_pos, eff_bb: float, hand_class: int):
    """-> np.array P(fold, call, raise, allin), or None if the context is not in the table."""
    t = load()
    vp = NA if villain_pos is None else POS[villain_pos]
    b = stack_bucket(eff_bb)
    for bb in (b, b - 1, b + 1, 3, 2, 1, 0):  # nearest depth that exists
        row = t.get((SIT[situation], POS[hero_pos], vp, bb)) if 0 <= bb <= 3 else None
        if row is not None:
            return row[hand_class]
    return None
