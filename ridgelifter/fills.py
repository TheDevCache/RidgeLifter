"""Zone fills that need geometry beyond a distance field: mountain, hills. Also the hill profiles.

Every function is deterministic in (parameters, seed, grid): randomness comes from a numpy Generator seeded by the
layer's seed, never from global state, and is drawn in a fixed order, so the same project gives a byte-identical
result at any time and in any process.

All lengths are metres; X, Y are world metres of each cell (x east, y NORTH).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ridgelifter.profiles import smoothstep
from core.fbm import fbm
from ridgelifter.validate import normalise_hill_profile


def _rng(seed: int, salt: int = 0) -> np.random.Generator:
    return np.random.default_rng((int(seed) * 1_000_003 + salt) & 0xFFFFFFFF)


def _fbm(X: np.ndarray, Y: np.ndarray, wavelength_m: float, seed: int, octaves: int = 4) -> np.ndarray:
    shape = np.shape(X)
    xs = np.ascontiguousarray(np.atleast_2d(X / wavelength_m), dtype=np.float64)
    ys = np.ascontiguousarray(np.atleast_2d(Y / wavelength_m), dtype=np.float64)
    out = fbm(xs, ys, np.int64(seed), np.int64(octaves), np.float64(2.0), np.float64(0.5))
    return out.reshape(shape)


# ---------------------------------------------------------------------------
# Hill footprint and profile curves
# ---------------------------------------------------------------------------


def hill_r(X: np.ndarray, Y: np.ndarray, center, radius_m: float, elongation: float, rotation_deg: float, asymmetry: float) -> np.ndarray:
    """Normalised radius: 0 at the peak, exactly 1 on the footprint's boundary (an ellipse), for an
    off-centre peak when asymmetry != 0 (a gentle side where the peak is far from the boundary, a steep side where it is near)."""
    th = np.radians(rotation_deg)
    eu = (np.sin(th), np.cos(th))  # compass bearing -> (x east, y north)
    ev = (np.cos(th), -np.sin(th))
    dx, dy = X - center[0], Y - center[1]
    u = dx * eu[0] + dy * eu[1]
    v = dx * ev[0] + dy * ev[1]
    a = radius_m * np.sqrt(elongation)
    b = radius_m / np.sqrt(elongation)
    pu, pv = u / a, v / b
    c = 0.45 * float(np.clip(asymmetry, -1.0, 1.0))
    px, py = pu - c, pv
    n = np.hypot(px, py)
    cosphi = np.where(n > 1e-12, px / np.maximum(n, 1e-12), 1.0)
    R = -(c * cosphi) + np.sqrt((c * cosphi) ** 2 + 1.0 - c * c)
    return n / R


def hill_profile(profile: dict, r: np.ndarray, radius_m: float = 1.0, height_m: float = 1.0) -> np.ndarray:
    """Height fraction (1 at the peak, 0 at the foot r = 1) of a hill preset."""
    r = np.clip(r, 0.0, 1.0)
    t = profile["type"]
    if t == "cone":
        return 1.0 - r
    if t == "dome" or t == "drumlin":
        return 1.0 - smoothstep(r) if t == "dome" else (1.0 - r) ** 1.35 * (1.0 - 0.35 * smoothstep(r * 2.0))
    if t == "gaussian":
        g = np.exp(-((r / 0.38) ** 2))
        g1 = np.exp(-((1.0 / 0.38) ** 2))
        return (g - g1) / (1.0 - g1)
    if t == "mesa":
        f = float(profile["flat_fraction"])
        return 1.0 - smoothstep((r - f) / max(1.0 - f, 1e-6))
    if t == "volcanic":
        rho = min(float(profile["crater_radius_m"]) / max(radius_m, 1e-6), 0.9)
        flank = ((1.0 - r) / max(1.0 - rho, 1e-6)) ** 1.25
        depth = float(profile["crater_depth_m"]) / max(abs(height_m), 1e-6)
        bowl = 1.0 - depth * (1.0 - (r / max(rho, 1e-6)) ** 2)
        return np.where(r < rho, bowl, flank)
    if t == "custom":
        c = np.asarray(profile["curve"], dtype=np.float64)
        return np.interp(r, c[:, 0], c[:, 1])
    raise ValueError(f"unknown hill profile {t!r}")


def hill_effective(layer: dict) -> tuple[float, float]:
    """(elongation, asymmetry) actually used: the drumlin preset stretches and skews on top of the layer's own values."""
    el, asy = float(layer["elongation"]), float(layer["asymmetry"])
    if layer["profile"]["type"] == "drumlin":
        el, asy = el * 2.5, float(np.clip(asy + 0.4, -1.0, 1.0))
    return el, asy


def hill_delta(layer: dict, X: np.ndarray, Y: np.ndarray, height_m: float) -> tuple[np.ndarray, np.ndarray]:
    """(delta metres, r) of a Hill layer over the given cells, for a given effective height."""
    el, asy = hill_effective(layer)
    r = hill_r(X, Y, layer["center"], layer["radius_m"], el, layer["rotation_deg"], asy)
    return (height_m * hill_profile(layer["profile"], r, layer["radius_m"], height_m)).astype(np.float32), r


# ---------------------------------------------------------------------------
# Scattered hills (fill type "hills")
# ---------------------------------------------------------------------------


def _hill_profile_dict(name: str, cache: dict) -> dict:
    """A hill profile dict with every parameter of that preset filled in. ONE place builds these (B1: a mesa or volcanic
    hill scattered without its defaults used to crash every evaluation); the same function validates `add_layer type=hill`."""
    if name not in cache:
        cache[name] = normalise_hill_profile(name, "hills fill profile_mix ")
    return cache[name]


def scatter_candidates(fill: dict, seed: int, x0: float, y0: float, x1: float, y1: float) -> list[dict]:
    """World-anchored hill candidates over the box (x0, y0)-(x1, y1).

    The world is cut into square cells of side 1000 / sqrt(density) metres. Every cell holds ONE candidate whose position, size,
    rotation, profile and priority are drawn from a hash of (layer seed, cell index): they do not depend on the footprint, the
    window, or how many other hills exist, so reshaping a zone only adds or removes hills near the edge that moved.
    A candidate is dropped when a candidate of HIGHER priority overlaps it (spacing rule, local and non-cascading)."""
    dens = float(fill["density"])
    if dens <= 0:
        return []
    cell = 1000.0 / np.sqrt(dens)
    lo, hi = fill.get("radius_range_m") or fill["size_range_m"]
    names = list(fill["profile_mix"])
    w = np.array([fill["profile_mix"][k] for k in names], dtype=np.float64)
    w /= w.sum()
    cw = np.cumsum(w)
    reach = 1.1 * hi * np.sqrt(fill["elongation_max"]) * 1.2  # largest centre distance at which two hills can conflict
    pad = reach + cell
    i0, i1 = int(np.floor((x0 - pad) / cell)), int(np.ceil((x1 + pad) / cell))
    j0, j1 = int(np.floor((y0 - pad) / cell)), int(np.ceil((y1 + pad) / cell))
    s32 = int(seed) & 0xFFFFFFFF
    out: list[dict] = []
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            rng = np.random.default_rng([s32, i + (1 << 24), j + (1 << 24), 11])
            u = rng.random(9)
            rad = lo + (hi - lo) * float(u[2]) ** 1.7  # sizes lean small
            ratio = fill["height_ratio"][0] + (fill["height_ratio"][1] - fill["height_ratio"][0]) * float(u[6])
            out.append({
                "x": (i + float(u[0])) * cell, "y": (j + float(u[1])) * cell, "radius_m": rad,
                "elongation": 1.0 + (fill["elongation_max"] - 1.0) * float(u[3]), "rotation_deg": float(u[4] * 360.0),
                "asymmetry": float((u[5] - 0.5) * 0.6), "height_m": ratio * rad,
                "profile": names[min(int(np.searchsorted(cw, u[7], side="right")), len(names) - 1)], "priority": float(u[8]),
            })
    if len(out) < 2:
        return out
    pos = np.array([[p["x"], p["y"]] for p in out])
    tree = cKDTree(pos)
    dropped = set()
    for a, b in tree.query_pairs(r=reach):
        pa, pb = out[a], out[b]
        if (pa["x"] - pb["x"]) ** 2 + (pa["y"] - pb["y"]) ** 2 < (0.55 * (pa["radius_m"] + pb["radius_m"])) ** 2:
            dropped.add(a if (pa["priority"], a) > (pb["priority"], b) else b)
    return [p for k, p in enumerate(out) if k not in dropped]


def scatter_hills(fill: dict, X: np.ndarray, Y: np.ndarray, d_in: np.ndarray, inside: np.ndarray, mpp: float, area_m2: float, seed: int) -> tuple[np.ndarray, list[dict]]:
    """Scatter of small hills inside the footprint (world-anchored, see scatter_candidates). Returns (offset >= 0, the hills placed)."""
    out = np.zeros(d_in.shape, dtype=np.float32)
    if fill["density"] <= 0 or not inside.any():
        return out, []
    x0, x1 = float(X[0, 0]), float(X[0, -1])
    y1, y0 = float(Y[0, 0]), float(Y[-1, 0])  # row 0 is the north edge of the window
    cache: dict = {}
    placed: list[dict] = []
    for p in scatter_candidates(fill, seed, min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)):
        c0 = int(round((p["x"] - X[0, 0]) / mpp))
        r0 = int(round((Y[0, 0] - p["y"]) / mpp))
        if not (0 <= r0 < d_in.shape[0] and 0 <= c0 < d_in.shape[1]) or not inside[r0, c0]:
            continue
        if d_in[r0, c0] < max(fill["margin_m"], 0.4 * p["radius_m"]):
            continue
        placed.append(p)
    for p in placed:
        rr = p["radius_m"] * np.sqrt(p["elongation"]) * 1.15
        cmin = int(np.floor((p["x"] - rr - X[0, 0]) / mpp))
        cmax = int(np.ceil((p["x"] + rr - X[0, 0]) / mpp)) + 1
        rmin = int(np.floor((Y[0, 0] - p["y"] - rr) / mpp))
        rmax = int(np.ceil((Y[0, 0] - p["y"] + rr) / mpp)) + 1
        cmin, rmin = max(cmin, 0), max(rmin, 0)
        cmax, rmax = min(cmax, X.shape[1]), min(rmax, X.shape[0])
        if cmax <= cmin or rmax <= rmin:
            continue
        sub = (slice(rmin, rmax), slice(cmin, cmax))
        r = hill_r(X[sub], Y[sub], (p["x"], p["y"]), p["radius_m"], p["elongation"], p["rotation_deg"], p["asymmetry"])
        prof = _hill_profile_dict(p["profile"], cache)
        d = p["height_m"] * hill_profile(prof, r, p["radius_m"], p["height_m"])
        out[sub] = np.maximum(out[sub], d.astype(np.float32))
    return out * inside.astype(np.float32), placed


# ---------------------------------------------------------------------------
# Mountain massif
# ---------------------------------------------------------------------------


def long_axis(geom, margin_frac: float = 0.0) -> np.ndarray:
    """The shape's long axis as a polyline through its centroid (clipped to the shape)."""
    import shapely
    from shapely.geometry import LineString

    mrr = geom.minimum_rotated_rectangle
    c = np.asarray(mrr.exterior.coords)[:4]
    e0, e1 = c[1] - c[0], c[2] - c[1]
    d = e0 if np.hypot(*e0) >= np.hypot(*e1) else e1
    L = float(np.hypot(*d))
    d = d / max(L, 1e-9)
    cen = np.asarray(geom.centroid.coords[0])
    line = LineString([cen - d * L, cen + d * L])
    inter = geom.intersection(line)
    parts = [inter] if inter.geom_type == "LineString" else [g for g in getattr(inter, "geoms", []) if g.geom_type == "LineString"]
    if not parts:
        return np.array([cen - d * L / 2, cen + d * L / 2])
    best = max(parts, key=lambda g: g.length)
    pts = np.asarray(best.coords)
    if margin_frac > 0 and len(pts) >= 2:
        a, b = pts[0], pts[-1]
        pts = np.array([a + (b - a) * margin_frac, b - (b - a) * margin_frac])
    return pts


def _densify(poly: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    seg = np.hypot(*np.diff(poly, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(cum[-1] / step), 2)
    s = np.linspace(0.0, cum[-1], n)
    return np.stack([np.interp(s, cum, poly[:, 0]), np.interp(s, cum, poly[:, 1])], axis=1), s


def mountain(fill: dict, X: np.ndarray, Y: np.ndarray, d_in: np.ndarray, d_max: float, inside: np.ndarray, geom, mpp: float, seed: int) -> tuple[np.ndarray, dict]:
    """A massif: a ridge along the spine with peaks of different heights, spur ridges off it, ridged-noise crags.
    Returns (offset in metres, about 0..rise_m, zero at the boundary and outside; info)."""
    out = np.zeros(d_in.shape, dtype=np.float32)
    if not inside.any():
        return out, {"note": "empty footprint"}
    rng = _rng(seed, 3)
    spine = np.asarray(fill["spine"], dtype=np.float64) if fill["spine"] else long_axis(geom, 0.08)
    sp, s_m = _densify(spine, max(mpp, 10.0))
    L = float(s_m[-1])
    HW = max(d_max, 2 * mpp)
    # peaks along the spine
    n = fill["peak_count"]
    spacing = 1.0 / n
    t = (np.arange(n) + 0.5) * spacing + (rng.random(n) - 0.5) * spacing * fill["peak_jitter"]
    t = np.clip(t, 0.05, 0.95)
    ph = 0.62 + 0.38 * rng.random(n)
    ph[int(rng.integers(0, n))] = 1.0
    sig = (0.30 + 0.35 * rng.random(n)) * spacing
    rr, cc = np.nonzero(inside)
    px, py = X[rr, cc], Y[rr, cc]
    tree = cKDTree(sp)
    # the ridge meanders: the distance to the spine is measured on a gently warped copy of the ground
    wamp = (0.18 + 0.30 * fill["jaggedness"]) * HW
    qx = px + wamp * _fbm(px, py, 1.7 * HW, seed + 31, 3)
    qy = py + wamp * _fbm(px, py, 1.7 * HW, seed + 32, 3)
    ds, idx = tree.query(np.stack([qx, qy], axis=1))
    s_frac = s_m[idx] / max(L, 1e-9)
    # along-spine profile: peaks plus a saddle floor that fades to the ends
    A = np.zeros_like(s_frac)
    for tk, hk, sk in zip(t, ph, sig):
        A = np.maximum(A, hk * np.exp(-(np.abs(s_frac - tk) / sk) ** 1.35))
    floor = 0.34 * np.sin(np.pi * np.clip(s_frac, 0, 1)) ** 0.6
    A = np.maximum(A, floor)
    across = (1.0 - smoothstep(ds / (1.5 * HW))) ** 1.35
    core = A * across
    # spurs
    sr = fill["side_ridges"]
    n_sp = int(round(sr["density"] * L / 300.0))
    spur = np.zeros_like(core)
    spurs = []
    if n_sp > 0:
        tang = np.gradient(sp, axis=0)
        tang /= np.maximum(np.hypot(*tang.T), 1e-9)[:, None]
        for k in range(n_sp):
            # spurs fan out mostly from the peaks, as real massifs do
            tk = float(t[int(rng.integers(0, n))] + rng.normal(0.0, 0.08)) if rng.random() < 0.7 else float(rng.random())
            i = int(np.clip(round(np.clip(tk, 0.03, 0.97) * (len(sp) - 1)), 2, max(len(sp) - 3, 2)))
            side = 1.0 if k % 2 == 0 else -1.0
            ang = np.radians(side * (90.0 + sr["angle_spread_deg"] * (rng.random() * 2 - 1)) + float(rng.normal(0.0, 6.0)))
            ca, sa = np.cos(ang), np.sin(ang)
            dvec = np.array([tang[i, 0] * ca - tang[i, 1] * sa, tang[i, 0] * sa + tang[i, 1] * ca])
            length = sr["length_m"] * (0.6 + 0.6 * rng.random())
            base = sp[i]
            hb = float(A[np.argmin(np.abs(s_frac - s_m[i] / L))]) if len(A) else 0.5
            hb = max(hb, 0.3) * (0.5 + 0.35 * rng.random())
            w0 = max(0.16 * HW, 3.0 * mpp)
            a = base
            b = base + dvec * length
            ab = b - a
            tt = np.clip(((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / max(ab @ ab, 1e-9), 0.0, 1.0)
            dist = np.hypot(px - (a[0] + tt * ab[0]), py - (a[1] + tt * ab[1]))
            width = w0 * (1.0 - 0.55 * tt)
            v = hb * (1.0 - tt) ** 1.2 * (1.0 - smoothstep(dist / np.maximum(width, 1e-6))) ** 1.5
            spur = np.maximum(spur, v)
            spurs.append({"from": [float(a[0]), float(a[1])], "to": [float(b[0]), float(b[1])]})
    prof = np.maximum(core, spur)
    # crags: ridged noise modulates heights; the edge fade keeps the boundary at zero
    jag = fill["jaggedness"]
    rn = 1.0 - np.abs(_fbm(px, py, fill["wavelength_m"], seed + 21, 5))  # 0..1, creases along ridges
    rn = rn * rn
    m = 1.0 + jag * 0.9 * (rn - 0.55)
    edge = smoothstep(d_in[rr, cc] / max(0.3 * HW, 2 * mpp))
    val = fill["rise_m"] * (prof * m + 0.06 * jag * rn * np.minimum(prof * 1.5, 1.0)) * edge
    out[rr, cc] = np.maximum(val, 0.0 if fill["rise_m"] >= 0 else val).astype(np.float32)
    info = {"spine": [[round(float(a), 1), round(float(b), 1)] for a, b in (sp[0], sp[-1])], "spine_length_m": round(L, 1),
            "peaks": [{"at_fraction": round(float(a), 3), "relative_height": round(float(b), 2)} for a, b in zip(t, ph)], "spurs": len(spurs)}
    return out, info
