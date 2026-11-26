"""The river cross-section: channel below the waterline, bank, approach. Pure numpy, no layer or project types.

Everything is measured from the WATERLINE `W` (the river's graded water surface), outward from the centreline:

    channel   |lateral| <= half width: `W - depth * F(tau)`, tau = 0 at the deepest line, 1 at the water's edge
    bank      a shelf `bank_height` above the water (the channel wall carries on up at `wall_deg` to the shelf)
    approach  from the shelf's outer edge up to the local ground, over `approach_width` or at `approach_deg`

`profile` returns the height the section wants at each cell; the caller combines it with the ground by cutting only.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from ridgelifter import profiles as P
from ridgelifter.kernel import ModelError
from ridgelifter.validate import _num

CHANNEL_SHAPES = ("box", "u", "v", "flat_bottom")
BANK_SHAPES = ("flat", "beach", "reeds", "cut")
APPROACH_SHAPES = ("smooth", "v", "u", "terraced", "cliff", "rough")
SIDED = ("wall_deg", "bank_width_m", "bank_height_m", "bank_shape", "approach_width_m", "approach_deg", "approach_shape", "approach_fade_m", "levee")  # each also as <name>_l / <name>_r
SIDE_KEYS = tuple(k + s for k in SIDED for s in ("_l", "_r"))
SHARED = ("channel_width_m", "depth_m", "shape", "thalweg", "bank_auto", *SIDED)
_CATEGORY = {"shape": CHANNEL_SHAPES, "bank_shape": BANK_SHAPES, "approach_shape": APPROACH_SHAPES}
_RANGE = {"channel_width_m": (0.1, 100000.0), "depth_m": (0.0, 5000.0), "wall_deg": (20.0, 89.0), "bank_width_m": (0.0, 100000.0), "bank_height_m": (0.0, 200.0),
          "approach_width_m": (0.0, 100000.0), "approach_deg": (5.0, 89.0), "approach_fade_m": (0.0, 100000.0), "valley_depth_m": (0.0, 5000.0)}


def section_defaults() -> dict:
    return {"channel_width_m": 30.0, "depth_m": 6.0, "shape": "u", "wall_deg": 75.0, "thalweg": 0.0,
            "bank_width_m": 25.0, "bank_height_m": 1.5, "bank_shape": "flat", "bank_auto": False,
            "approach_width_m": 60.0, "approach_deg": None, "approach_shape": "smooth", "approach_fade_m": 60.0, "levee": False}


def _base(key: str) -> str:
    return key[:-2] if key.endswith(("_l", "_r")) and key[:-2] in SIDED else key


def check_field(key: str, value, where: str):
    """One section setting validated (shared, or with a _l / _r suffix); None means 'inherit' where the caller allows it."""
    b = _base(key)
    if b in _CATEGORY:
        if value not in _CATEGORY[b]:
            raise ModelError(f"{where}{key} must be one of {list(_CATEGORY[b])}, got {value!r}")
        return value
    if b in ("levee", "bank_auto"):
        return bool(value)
    if key == "thalweg":
        if value == "auto":
            return "auto"
        return _num({key: value}, key, -0.8, 0.8, where)
    lo, hi = _RANGE[b]
    return _num({key: value}, key, lo, hi, where)


def smooth_noise(x: np.ndarray, y: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Deterministic roughness (about -1..1) from world coordinates only, so the editing grid and the export grid agree. scale > 1 stretches it (wavelengths 23, 9 and 3.7 m times scale)."""
    x, y = x / scale, y / scale
    out = 0.0
    for f, a in ((1 / 23.0, 0.55), (1 / 9.0, 0.30), (1 / 3.7, 0.15)):
        out = out + a * np.sin(x * f * 6.2832 + np.sin(y * f * 4.1) * 2.0) * np.cos(y * f * 5.84 + np.cos(x * f * 3.7) * 2.0)
    return out


def approach_shape_fn(code: np.ndarray, u: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fraction (0..1) of the approach's rise reached at u = 0..1 across its width. code indexes APPROACH_SHAPES."""
    u = np.clip(u, 0.0, 1.0)
    g = 3.0 * u
    stairs = (np.floor(g) + P.smoothstep(np.clip((g - np.floor(g)) / 0.5, 0.0, 1.0))) / 3.0
    rough = np.clip(P.smoothstep(u) + 0.14 * smooth_noise(x, y) * np.sin(np.pi * u), 0.0, 1.0)
    out = P.smoothstep(u)
    out = np.where(code == 1, u, out)
    out = np.where(code == 2, u * u, out)
    out = np.where(code == 3, stairs, out)
    out = np.where(code == 4, P.smoothstep(np.clip(u / 0.12, 0.0, 1.0)), out)
    return np.where(code == 5, rough, out)


def channel_depth_fraction(shape: np.ndarray, tau: np.ndarray, bed_frac: np.ndarray) -> np.ndarray:
    """How deep (1 = the full depth, 0 = the waterline) at tau = 0 (deepest line) .. 1 (water's edge). shape indexes CHANNEL_SHAPES; bed_frac is the box bed's share of the half width."""
    t = np.clip(tau, 0.0, 1.0)
    box = np.where(t <= bed_frac, 1.0, (1.0 - t) / np.maximum(1.0 - bed_frac, 1e-6))
    out = np.where(shape == 0, box, 1.0 - t**3)
    out = np.where(shape == 2, 1.0 - t, out)
    return np.where(shape == 3, 1.0 - P.smoothstep((t - 0.45) / 0.55), out)


def bank_geometry(shape: np.ndarray, width: np.ndarray, height: np.ndarray, wall_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(height of the shelf above the water, run of the wall up to it, x of the shelf's outer edge), x measured outward from the water's edge.
    A bank of width 0 is none: the approach starts at the water. shape indexes BANK_SHAPES (flat, beach, reeds, cut)."""
    has = (width > 1e-6) & (height > 1e-6)
    h = np.where(shape == 2, np.maximum(height * 0.35, 0.2), np.where(shape == 3, height * 1.4, height))
    wall = np.where(shape == 3, np.maximum(wall_deg, 82.0), wall_deg)
    run = np.where(shape == 1, 0.0, h / np.tan(np.radians(wall)))
    h = np.where(has, h, 0.0)
    run = np.where(has, run, 0.0)
    x1 = np.where(has, run + width, 0.0)
    return h, run, x1


def bank_height_at(shape: np.ndarray, x: np.ndarray, h1: np.ndarray, run: np.ndarray, x1: np.ndarray, width: np.ndarray, wall_deg: np.ndarray) -> np.ndarray:
    """The ground the bank makes at x metres outward from the water's edge (0 at the water): the wall rising at wall_deg, then the shelf; a beach slopes all the way."""
    wall = np.where(shape == 3, np.maximum(wall_deg, 82.0), wall_deg)
    rising = np.minimum(np.maximum(x, 0.0) * np.tan(np.radians(wall)), h1)
    beach = h1 * np.clip(x / np.maximum(width, 1e-6), 0.0, 1.0)
    return np.where(shape == 1, beach, rising)


APPROACH_DEG_MAX_M = 300.0  # an approach given by angle reaches at most this far
EXT_SLOPE = float(np.tan(np.radians(35.0)))  # beyond its end the section rises at least this steeply (or as steeply as the hillside), so its cut dies away


def ground_along(Hb: np.ndarray, X: np.ndarray, Y: np.ndarray, grid, sx: np.ndarray, sy: np.ndarray, ux: np.ndarray, uy: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """The ground (window Hb) at the point `dist` metres from (sx, sy) along the unit vector (ux, uy): where a bank ends, seen from a pixel beyond it."""
    col = (sx + ux * dist - X[0, 0]) / grid.mpp
    row = (Y[0, 0] - (sy + uy * dist)) / grid.mpp
    return ndimage.map_coordinates(Hb.astype(np.float64), [row, col], order=1, mode="nearest")


def fade_cut(h0: np.ndarray, S: np.ndarray, ext: np.ndarray, cap) -> np.ndarray:
    """min(h0, S), with the amount cut below h0 faded to nothing over `cap` metres beyond the section's end (`ext` = distance past it, 0 inside)."""
    w = np.where(ext > 0.0, 1.0 - P.smoothstep(np.clip(ext / np.maximum(cap, 1e-3), 0.0, 1.0)), 1.0)
    return h0 - (h0 - np.minimum(h0, S)) * w


def approach_width(aw: np.ndarray, deg: np.ndarray, base: np.ndarray, ground_at, d1: np.ndarray) -> np.ndarray:
    """How wide the approach is: its set width, or (deg not NaN) the width that climbs from `base` to the ground at that angle. ground_at(dist): the ground `dist` metres out along the same line."""
    by_angle = ~np.isnan(deg)
    if not by_angle.any():
        return aw
    slope = np.tan(np.radians(np.where(by_angle, deg, 45.0)))
    w = np.zeros_like(aw)
    for _ in range(3):  # the ground at the approach's end depends on how far it reaches: settle in three steps
        w = np.minimum(np.maximum(ground_at(d1 + w) - base, 0.0) / slope, APPROACH_DEG_MAX_M)
    return np.where(by_angle, w, aw)


def outside_profile(x, W, bank: tuple, approach: tuple, ground_at, steep_at, d_off, px, py):
    """The bank and the approach at x metres out from the waterline (W = the water's height). Shared by rivers and lakes.
    bank = (shape code, width, height, wall_deg); approach = (shape code, set width, angle or NaN); ground_at(dist) / steep_at(dist): the ground and its slope `dist` metres out
    along the same line; d_off = how far from that line's origin the waterline lies (a river: its half width; a lake: 0).
    Returns (S, ext, end, h1): the section's height, how far x is past the approach's end, the approach's end (x1 + width) and the shelf height above the water."""
    bshape, bw, bh, wall = bank
    ashape, aw_set, adeg = approach
    h1, run, x1 = bank_geometry(bshape, bw, bh, wall)
    base = W + h1
    d1 = d_off + x1
    aw = approach_width(aw_set, adeg, base, ground_at, d1)
    g_end = ground_at(d1 + aw)
    rise = np.maximum(g_end - base, 0.0)
    f = approach_shape_fn(ashape, (x - x1) / np.maximum(aw, 1e-6), px, py)
    ext = np.maximum(x - x1 - aw, 0.0)
    S = np.where(x <= x1, W + bank_height_at(bshape, x, h1, run, x1, bw, wall), base + rise * f + ext * np.maximum(EXT_SLOPE, steep_at(d1 + aw)))
    return S, ext, x1 + aw, h1, g_end, base
