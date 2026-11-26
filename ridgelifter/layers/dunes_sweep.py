"""The slope-limiting sweep that relaxes a dune surface, numba-compiled when available (the design notes: split out of dunes.py)."""

from __future__ import annotations

import math
import threading
import numpy as np


# a tuple, not a list: numba treats a tuple global as a constant and refuses a list one (with a list the compiled sweep never built and every run fell back to the slow numpy clamp)
_MOVES = ((-1, -1, math.sqrt(2.0)), (-1, 0, 1.0), (-1, 1, math.sqrt(2.0)), (0, -1, 1.0), (-2, -1, math.sqrt(5.0)), (-2, 1, math.sqrt(5.0)), (-1, -2, math.sqrt(5.0)), (-1, 2, math.sqrt(5.0)))


def _sweep_py(S: np.ndarray, drop_cell: float, passes: int) -> np.ndarray:
    """Chamfer sweeps (forward then backward) with a 16-neighbour mask: S[x] <= S[y] + drop_cell * |x - y| for every pair. Plain loops: numba compiles this when present."""
    nr, nc = S.shape
    mr = np.array([m[0] for m in _MOVES], dtype=np.int64)
    mc = np.array([m[1] for m in _MOVES], dtype=np.int64)
    md = np.array([m[2] * drop_cell for m in _MOVES], dtype=np.float64)
    nm = len(mr)
    for _ in range(passes):
        for r in range(nr):
            for c in range(nc):
                v = S[r, c]
                for k in range(nm):
                    rr, cc = r + mr[k], c + mc[k]
                    if 0 <= rr < nr and 0 <= cc < nc:
                        t = S[rr, cc] + md[k]
                        if t < v:
                            v = t
                S[r, c] = v
        for r in range(nr - 1, -1, -1):
            for c in range(nc - 1, -1, -1):
                v = S[r, c]
                for k in range(nm):
                    rr, cc = r - mr[k], c - mc[k]
                    if 0 <= rr < nr and 0 <= cc < nc:
                        t = S[rr, cc] + md[k]
                        if t < v:
                            v = t
                S[r, c] = v
    return S


_JIT = None


_JIT_LOCK = threading.Lock()


def _sweep(S: np.ndarray, drop_cell: float, passes: int = 2) -> np.ndarray:
    """In-place on a float64 array. numba when it is installed and compiles, else the numpy iteration."""
    global _JIT
    if _JIT is None:
        with _JIT_LOCK:  # built once, even when two threads arrive together
            if _JIT is None:
                try:
                    import numba

                    _JIT = numba.njit(cache=True)(_sweep_py)
                except Exception:  # noqa: BLE001: numba is optional
                    _JIT = False
    if _JIT:
        try:
            for _ in range(200):  # sweep until nothing moves: the same fixed point the numpy clamp reaches, so the two paths agree
                before = S.copy()
                _JIT(S, drop_cell, passes)
                if not (S < before - 1e-9).any():
                    break
            return S
        except Exception:  # noqa: BLE001: a compile problem must not break the evaluation
            _JIT = False
    return clamp_numpy(S, drop_cell)


def clamp_numpy(S: np.ndarray, drop_cell: float, max_iter: int = 400) -> np.ndarray:
    """The same Lipschitz clamp by repeated shifted minima (slow for big fields, exact in the limit). In place."""
    nr, nc = S.shape
    moves = list(_MOVES) + [(-m[0], -m[1], m[2]) for m in _MOVES]
    for _ in range(max_iter):
        changed = False
        for dr, dc, d in moves:
            r0, r1 = max(dr, 0), nr + min(dr, 0)
            c0, c1 = max(dc, 0), nc + min(dc, 0)
            if r1 <= r0 or c1 <= c0:
                continue
            dst = S[r0:r1, c0:c1]
            src = S[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
            cand = src + drop_cell * d
            m = cand < dst - 1e-9
            if m.any():
                dst[m] = cand[m]
                changed = True
        if not changed:
            break
    return S


def relax(Hb: np.ndarray, T: np.ndarray, slip_deg: float, mpp: float) -> np.ndarray:
    """Sand thickness after the talus limiter: the surface Hb + T is made no steeper than slip_deg (sand is trimmed from steep places), never below the ground."""
    S = (Hb.astype(np.float64) + T)
    # 0.95 of the slip tangent: the chamfer metric of the grid and the central-difference slope a reader measures can overshoot the true Euclidean limit by a few percent
    S = _sweep(S, math.tan(math.radians(slip_deg)) * mpp * 0.95)
    return np.maximum(S - Hb, 0.0).astype(np.float32)
