"""Hash-based lattice noise with no random state (split from dunes.py in v6.2 R2 so dunes.py and dunes_gen.py no longer import each other).

Uniform numbers from integer cell coordinates, and smooth noise at arbitrary points built from them.
"""

from __future__ import annotations

import numpy as np


_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def _mix(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = (x + np.uint64(0x9E3779B97F4A7C15))
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def _u01(ix: np.ndarray, iy: np.ndarray, seed: int, level: int, salt: int) -> np.ndarray:
    """Uniform [0, 1) per cell (float64), a pure function of (cell, seed, size class, salt)."""
    with np.errstate(over="ignore"):
        a = ix.astype(np.int64).astype(np.uint64)
        b = iy.astype(np.int64).astype(np.uint64)
        h = _mix(a * np.uint64(0x632BE59BD9B4E019) + _mix(b + np.uint64(seed) * np.uint64(0x9E3779B1) + np.uint64(level * 1000 + salt)))
    return (h >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


def noise_at(x: np.ndarray, y: np.ndarray, seed: int, cell_m: float = 400.0) -> np.ndarray:
    """Smooth noise in about [-1, 1] at arbitrary points (any matching shapes): two octaves of lattice noise (smoothstep-weighted), hashed from integer cell coordinates."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    out = np.zeros(np.broadcast(x, y).shape)
    amp, tot = 1.0, 0.0
    for oct_ in range(2):
        cm = cell_m / (2**oct_)
        fx, fy = x / cm, y / cm
        IX, IY = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
        TX, TY = fx - IX, fy - IY
        TX, TY = TX * TX * (3 - 2 * TX), TY * TY * (3 - 2 * TY)

        def v(a, b, _o=oct_):
            return _u01(IX + a, IY + b, seed, 50 + _o, 7) * 2.0 - 1.0

        n = (v(0, 0) * (1 - TX) + v(1, 0) * TX) * (1 - TY) + (v(0, 1) * (1 - TX) + v(1, 1) * TX) * TY
        out = out + amp * n
        tot += amp
        amp *= 0.5
    return out / tot


def value_noise(x: np.ndarray, y: np.ndarray, seed: int, cell_m: float = 400.0) -> np.ndarray:
    """noise_at on the grid of the 1-D vectors x (columns) and y (rows): shape (len(y), len(x))."""
    X, Y = np.meshgrid(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    return noise_at(X, Y, seed, cell_m)
