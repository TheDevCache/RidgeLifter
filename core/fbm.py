# core/fbm.py: copied from ridgelifter/fbm.py in v6.2 R1 (5.3d section 4); unchanged apart from the import lines. The v2 original is deleted in R7.
"""Shared fractal-noise helper.

Both the island mask's coastline warp (stage 1) and the noise-dressing
stage (stage 3) need multi-octave value noise with domain warping, so it
lives here once rather than duplicated per stage.

the design notes says to implement noise directly with numba rather than add a
dependency ("a @njit 2D simplex is ~60 lines and removes a package that
must be installed on the user's machine"). This is value noise (smooth
interpolated lattice noise), not true simplex — simpler to implement
correctly, still gives the domain-warped multi-octave look the spec asks
for, and avoids the well-known simplex-in-numba correctness traps. If the
visual result ever needs simplex's more isotropic look, swap the lattice
function only; fbm()'s octave-summing logic is unaffected.

Determinism: value noise here is a *fixed* hash-based lattice (no RNG
state), so it is deterministic by construction and needs no stage_rng —
same (seed-derived) offset always gives the same field. The seed enters
through a coordinate offset derived from stage_rng, see callers.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, fastmath=True)
def _hash2(ix: np.int64, iy: np.int64, seed: np.int64) -> np.float64:
    # Cheap, well-mixed integer hash -> [0, 1). No Python-level RNG
    # involved, so this is deterministic purely as a function of its inputs.
    h = ix * np.int64(374761393) + iy * np.int64(668265263) + seed * np.int64(2246822519)
    h = (h ^ (h >> np.int64(13))) * np.int64(1274126177)
    h = h ^ (h >> np.int64(16))
    return (h & np.int64(0xFFFFFFFF)) / np.float64(0xFFFFFFFF)


@njit(cache=True, fastmath=True)
def _fade(t: np.float64) -> np.float64:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


@njit(cache=True, fastmath=True)
def _value_noise2(x: np.float64, y: np.float64, seed: np.int64) -> np.float64:
    x0 = np.int64(np.floor(x))
    y0 = np.int64(np.floor(y))
    x1 = x0 + np.int64(1)
    y1 = y0 + np.int64(1)
    tx = _fade(x - x0)
    ty = _fade(y - y0)

    v00 = _hash2(x0, y0, seed)
    v10 = _hash2(x1, y0, seed)
    v01 = _hash2(x0, y1, seed)
    v11 = _hash2(x1, y1, seed)

    a = v00 + tx * (v10 - v00)
    b = v01 + tx * (v11 - v01)
    return a + ty * (b - a)


@njit(parallel=True, cache=True, fastmath=True)
def fbm(
    xs: np.ndarray,
    ys: np.ndarray,
    seed: np.int64,
    octaves: np.int64,
    lacunarity: np.float64,
    gain: np.float64,
) -> np.ndarray:
    """Multi-octave value noise over coordinate arrays xs, ys (same shape,
    already scaled by frequency and any domain warp by the caller).
    Returns values roughly in [-1, 1]."""
    h, w = xs.shape
    out = np.zeros((h, w), dtype=np.float32)
    for row in prange(h):
        for col in range(w):
            amp = np.float64(1.0)
            freq = np.float64(1.0)
            total = np.float64(0.0)
            norm = np.float64(0.0)
            x = xs[row, col]
            y = ys[row, col]
            for o in range(octaves):
                n = _value_noise2(x * freq, y * freq, seed + np.int64(o) * np.int64(1013))
                total += (n * 2.0 - 1.0) * amp
                norm += amp
                amp *= gain
                freq *= lacunarity
            out[row, col] = np.float32(total / norm if norm > 0 else 0.0)
    return out


def fbm_grid(
    height: int,
    width: int,
    freq_x: float,
    freq_y: float,
    seed: int,
    octaves: int = 4,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> np.ndarray:
    """Convenience wrapper: builds a [0,1)-normalised coordinate grid,
    scales by frequency, offsets (e.g. by a seed-derived jitter so
    different seeds don't reuse the exact same lattice alignment), and
    evaluates fbm(). Returns float32 [height, width] roughly in [-1, 1].
    """
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    xs = xs / width * freq_x + offset_x
    ys = ys / height * freq_y + offset_y
    return fbm(xs, ys, np.int64(seed), np.int64(octaves), np.float64(lacunarity), np.float64(gain))
