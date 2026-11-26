"""v7.2 E: curves that keep their bends: resampling and smoothing a traced line without flattening it (E3), and meanders laid on a straight or curved
link (E2). Pure numpy / shapely: nothing here knows about layers."""

from __future__ import annotations

import zlib

import numpy as np
from scipy.spatial import cKDTree

from ridgelifter.kernel import ModelError


def arc_length(pts: np.ndarray) -> np.ndarray:
    """Distance along the polyline at every point (0 at the first)."""
    seg = np.hypot(*np.diff(pts, axis=0).T) if len(pts) > 1 else np.zeros(0)
    return np.concatenate([[0.0], np.cumsum(seg)])


def resample(pts, spacing: float) -> np.ndarray:
    """Points an equal distance apart along the line (no further apart than `spacing`), both ends kept exactly."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    s = arc_length(pts)
    if len(pts) < 2 or s[-1] < 1e-9:
        return pts.copy()
    n = max(int(np.ceil(s[-1] / max(spacing, 1e-6))), 1) + 1
    t = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])])


def taubin(pts: np.ndarray, iterations: int = 6, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Smoothing that takes out the small kinks and does not shrink the bends: each pass moves every inner point toward the middle of its neighbours (lam) and then back out (mu), so
    wavelengths of ten or more point spacings keep their size to a few per cent while a zig-zag of two or three is gone. The two ends stay where they are. The points should be evenly spaced."""
    p = np.asarray(pts, dtype=np.float64).copy()
    if len(p) < 3:
        return p
    for _ in range(max(int(iterations), 0)):
        for f in (lam, mu):
            mid = 0.5 * (p[:-2] + p[2:])
            p[1:-1] += f * (mid - p[1:-1])
    return p


def smooth_keep_bends(pts, spacing: float, iterations: int = 6) -> np.ndarray:
    """A traced line as nodes no further apart than `spacing`, its kinks removed and its bends kept (resample, then Taubin)."""
    return taubin(resample(pts, spacing), iterations)


def curvature(pts: np.ndarray) -> np.ndarray:
    """Signed curvature (1/m, + turning left) at each point of a polyline."""
    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 3:
        return np.zeros(len(p))
    s = arc_length(p) + np.arange(len(p)) * 1e-9
    dx, dy = np.gradient(p[:, 0], s), np.gradient(p[:, 1], s)
    ddx, ddy = np.gradient(dx, s), np.gradient(dy, s)
    return (dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-12)


# ---------------------------------------------------------------------------
# meanders
# ---------------------------------------------------------------------------

MEANDER_KEYS = ("amplitude_m", "wavelength_m", "seed")


def normalise_meander(m, where: str = "meander") -> dict | None:
    """null (none) or {amplitude_m: how far the course swings to each side, wavelength_m: the distance from one bend to the next-but-one, seed: integer}."""
    if m is None:
        return None
    if not isinstance(m, dict):
        raise ModelError(f"{where} must be null or {{amplitude_m, wavelength_m, seed}}")
    extra = set(m) - set(MEANDER_KEYS)
    if extra:
        raise ModelError(f"{where} has unknown field(s) {sorted(extra)}; it takes {list(MEANDER_KEYS)}")
    for k in ("amplitude_m", "wavelength_m"):
        v = m.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
            raise ModelError(f"{where}.{k} must be a number")
    amp, wl = float(m["amplitude_m"]), float(m["wavelength_m"])
    if not 0.0 <= amp <= 100000.0:
        raise ModelError(f"{where}.amplitude_m must be between 0 and 100000 metres, got {amp}")
    if not 5.0 <= wl <= 1000000.0:
        raise ModelError(f"{where}.wavelength_m must be between 5 and 1000000 metres, got {wl}")
    seed = m.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ModelError(f"{where}.seed must be an integer")
    return {"amplitude_m": amp, "wavelength_m": wl, "seed": int(seed)}


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def meander_profile(s: np.ndarray, length: float, wavelength: float, seed: int, key: str) -> np.ndarray:
    """A unit sideways offset (peak 1) along a link of the given length: a few sine waves around `wavelength` with phases from the seed, faded to nothing (and flat) at both ends."""
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(key.encode())])
    ratios = np.array([1.0, rng.uniform(0.55, 0.8), rng.uniform(1.5, 2.1)])
    weights = np.array([1.0, rng.uniform(0.2, 0.4), rng.uniform(0.15, 0.3)])
    phases = rng.uniform(0.0, 2.0 * np.pi, 3)
    f = np.zeros_like(s)
    for r, w, ph in zip(ratios, weights, phases):
        f += w * np.sin(2.0 * np.pi * s / (wavelength * r) + ph)
    ramp = min(0.75 * wavelength, length / 2.0)
    env = _smoothstep(s / max(ramp, 1e-9)) * _smoothstep((length - s) / max(ramp, 1e-9))
    f = f * env
    peak = float(np.abs(f).max())
    return f / peak if peak > 1e-9 else f


def _folds(pts: np.ndarray, half_width: float) -> bool:
    """True when the course crosses itself, turns tighter than the channel can follow, or comes closer to another stretch of itself than a channel's width."""
    from shapely.geometry import LineString

    if not LineString(pts).is_simple:
        return True
    k = np.abs(curvature(pts))
    if len(k) > 4 and float(k[2:-2].max()) * 1.25 * half_width > 1.0:
        return True
    s = arc_length(pts)
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=1.8 * half_width, output_type="ndarray")
    if len(pairs):
        sep = np.abs(s[pairs[:, 0]] - s[pairs[:, 1]])
        if bool((sep > 5.0 * half_width).any()):
            return True
    return False


def apply_meander(pl: np.ndarray, m: dict, half_width: float, key: str) -> tuple[np.ndarray, dict]:
    """Lay a meander on a link's centreline. The offset is along the line's own normal, zero (and flat) at both ends, so the ends stay on their nodes exactly; the same
    (amplitude_m, wavelength_m, seed) and the same link always give the same curve. The amplitude is cut down until the course does not cross itself, nor turn tighter than
    a channel `half_width` wide can follow, nor pass another stretch of itself closer than a channel: the amplitude actually used is returned."""
    pl = np.asarray(pl, dtype=np.float64)
    amp = float(m["amplitude_m"])
    info = {"amplitude_m": amp, "capped": False}
    L = float(arc_length(pl)[-1])
    if amp <= 0.0 or L < 1e-6 or len(pl) < 2:
        return pl, info
    wl = float(m["wavelength_m"])
    base = resample(pl, max(min(wl / 24.0, 60.0), 2.0))
    s = arc_length(base)
    tx, ty = np.gradient(base[:, 0], s + np.arange(len(s)) * 1e-9), np.gradient(base[:, 1], s + np.arange(len(s)) * 1e-9)
    nrm = np.maximum(np.hypot(tx, ty), 1e-12)
    nx, ny = -ty / nrm, tx / nrm
    prof = meander_profile(s, float(s[-1]), wl, int(m["seed"]), key)
    a = amp
    out = base
    for _ in range(40):
        d = a * prof
        out = np.column_stack([base[:, 0] + nx * d, base[:, 1] + ny * d])
        out[0], out[-1] = pl[0], pl[-1]
        if not _folds(out, half_width):
            break
        a *= 0.85
    else:
        out, a = base.copy(), 0.0
        out[0], out[-1] = pl[0], pl[-1]
    info.update({"amplitude_m": round(a, 3), "capped": a < amp - 1e-9})
    return out, info
