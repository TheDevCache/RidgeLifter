"""v6.1 (5u): dune fields. A Dunes layer is ONE sand body with crests you trace, not a set of placed shapes.

Three parts, evaluated in this order:
  1. the SAND BODY: a depth that grows with the size gradient s, thinned over ground that stands well above its surroundings, thinner in the lee of high ground,
     faded at the footprint edge, draped over the terrain (S = ground + smoothed sand), plus sand piled against steep ground (X1's piling, kept).
  2. the CREST NETWORK: nodes and links like a Ridge layer; every crest line is smoothed and each pixel takes the nearest point on it (exact distance), shedding a slip
     face downwind and a long windward back up-wind. Crests combine by a smooth maximum over the sand surface: their flanks meet ABOVE S, so the ground between crests
     is a bowl, never bare flat ground.
  3. the FINISH: bowl floors and windward backs smoothed, brinks and the upper slip faces left sharp, then the talus limiter so no slope exceeds the angle of repose.

The generator that writes crest lines (D1) lives in dunes_gen.py. Deterministic: the same project gives the same bytes (hashes and world-seeded noise, no random state)."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
from scipy import ndimage
from core.blur import blur
from scipy.spatial import cKDTree

from ridgelifter import graph as G
from ridgelifter.cache import BoundedCache
from ridgelifter.kernel import LayerResult
from ridgelifter.lattice import value_noise
from ridgelifter.geom import Grid
from ridgelifter.model import Project
from ridgelifter.layers.paint import footprint_weight
from ridgelifter.layers.dunes_polish import centre, erased, ramp, steepest
from ridgelifter.layers.ridge import land_mask

STEP_M = 4.0  # spacing of the points a crest line is sampled at (the metres-per-pixel is used when it is coarser)
END_CAP_DEG = 26.0  # a free crest end falls away along the line at this angle
ALONG_WIND_DEG = 24.0  # a crest running along the wind has two steep sides at about this angle
SMALL_BLEND_M = 8.0  # smooth-maximum width between two crests
N_CLASSES = 3  # a crest's sample points are dealt out in blocks to this many classes; each pixel takes its nearest point of each class and the highest result
MIN_FEATHER_M = 60.0  # the sand depth always falls to zero over at least this at the footprint edge


# ---------------------------------------------------------------------------
# The talus limiter: the highest surface below S whose slope never exceeds tan(slip)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Wind, size gradient
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Piling against obstacles
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Coarse grids (the sand body is broad: it is computed on cells of about 24 m and interpolated up)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 1. The sand body
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 2. The crest network
# ---------------------------------------------------------------------------


def chains_of(layer: dict) -> list[list[str]]:
    return G.chains(layer)


def graph_info(layer: dict) -> dict:
    """Degrees, junction nodes and the connected components of the crest graph."""
    deg = G.degrees(layer)
    return {"deg": deg, "junctions": [n for n, d in deg.items() if d >= 3], "comp": G.components(layer)}


def densify(pts: np.ndarray, attrs: dict[str, np.ndarray], step: float, smooth_m: float = 30.0) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Catmull-Rom through the traced points (a smooth crest); every attribute is linear between nodes; tangents are smoothed along the line.
    Returns (points (m, 2), unit tangents (m, 2), attributes (m,))."""
    Pn = np.asarray(pts, dtype=float)
    at = {k: np.asarray(v, dtype=float) for k, v in attrs.items()}
    if len(Pn) == 2:  # a Catmull-Rom needs a middle: add the midpoint
        Pn = np.vstack([Pn[0], (Pn[0] + Pn[1]) / 2.0, Pn[1]])
        at = {k: np.array([v[0], v.mean(), v[1]]) for k, v in at.items()}
    Q = np.vstack([2 * Pn[0] - Pn[1], Pn, 2 * Pn[-1] - Pn[-2]])
    out: list[np.ndarray] = []
    oat: dict[str, list[np.ndarray]] = {k: [] for k in at}
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        n = max(2, int(np.linalg.norm(p2 - p1) / step))
        t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
        c = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3)
        out.append(c)
        for k, v in at.items():
            oat[k].append(v[i - 1] + (v[i] - v[i - 1]) * t[:, 0])
    out.append(Pn[-1][None])
    for k, v in at.items():
        oat[k].append(v[-1:])
    C = np.concatenate(out)
    A = {k: np.concatenate(v) for k, v in oat.items()}
    Tg = np.gradient(C, axis=0)
    sg = max(smooth_m / step, 1.5)
    Tg = np.stack([ndimage.gaussian_filter1d(Tg[:, 0], sg, mode="nearest"), ndimage.gaussian_filter1d(Tg[:, 1], sg, mode="nearest")], 1)
    Tg /= np.maximum(np.linalg.norm(Tg, axis=1, keepdims=True), 1e-9)
    return C, Tg, A


def smooth_step_arr(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


def crest_surface(C: np.ndarray, Tg: np.ndarray, at: dict[str, np.ndarray], wind: np.ndarray, free0: bool, free1: bool, xs: np.ndarray, ys: np.ndarray) -> tuple | None:
    """One crest's RISE over the part of the window it reaches: (r0, r1, c0, c1, z, lee, d, h) or None, where z is the height above the sand surface (the crest rides on the sand body). `at` holds per curve point: h (its height
    above the sand surface), ang_w (windward angle, radians), tan_s (tangent of the slip angle), brink (m). `wind` is the unit wind vector (blowing toward) per curve point.
    The surface is measured EXACTLY from the line: the nearest curve point decides the distance, the side (lee / windward) and the profile."""
    h_max = float(at["h"].max())
    reach = h_max / max(float(np.tan(at["ang_w"].min() * 0.9)), 0.05) + h_max / max(float(at["tan_s"].min()), 0.2) + 20.0
    dx = float(xs[1] - xs[0]) if len(xs) > 1 else 1.0
    x0, y0 = C.min(0) - reach
    x1, y1 = C.max(0) + reach
    c0, c1 = max(int(math.floor((x0 - xs[0]) / dx)), 0), min(int(math.ceil((x1 - xs[0]) / dx)) + 1, len(xs))
    dy = float(ys[0] - ys[1]) if len(ys) > 1 else dx
    r0, r1 = max(int(math.floor((ys[0] - y1) / dy)), 0), min(int(math.ceil((ys[0] - y0) / dy)) + 1, len(ys))
    if c1 <= c0 or r1 <= r0:
        return None
    X, Y = np.meshgrid(xs[c0:c1], ys[r0:r1])
    shp = X.shape
    pts_all = np.stack([X.ravel(), Y.ravel()], 1)
    # only the pixels within reach of the line are measured: a coarse look first (every 4th pixel), then the cells it marks
    st = 4
    pc = pts_all.reshape(shp[0], shp[1], 2)[::st, ::st].reshape(-1, 2)
    dd, _ = cKDTree(C).query(pc, workers=-1)
    near_c = (dd <= reach + st * dx * 1.5).reshape(-1, (shp[1] + st - 1) // st)
    sel = np.kron(near_c, np.ones((st, st), dtype=bool))[: shp[0], : shp[1]].ravel()
    if not sel.any():
        return r0, r1, c0, c1, np.zeros(shp), np.zeros(shp, dtype=bool), np.full(shp, 1e9), np.zeros(shp)
    pts = pts_all[sel]
    m = len(C)
    block = max(6, int(round(120.0 / max(float(np.hypot(*(C[1] - C[0]))), 1.0))))
    cls = (np.arange(m) // block) % N_CLASSES
    best = None

    def one(k):
        # the exact distance: project onto the two segments around the nearest sample point and keep the nearer; every number is interpolated along the segment
        j0 = np.clip(k - 1, 0, m - 2)
        j1 = np.clip(k, 0, m - 2)

        def proj(j):
            a_, ab = C[j], C[j + 1] - C[j]
            t_ = np.clip(((pts - a_) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
            q_ = a_ + ab * t_[:, None]
            return t_, q_, np.hypot(*(pts - q_).T)

        t0, q0, d0 = proj(j0)
        t1, q1, d1 = proj(j1)
        use1 = d1 < d0
        j = np.where(use1, j1, j0)
        tt = np.where(use1, t1, t0)
        q = np.where(use1[:, None], q1, q0)
        d = np.where(use1, d1, d0)

        def lerp(a_):
            return a_[j] * (1.0 - tt) + a_[j + 1] * tt

        t = Tg[j] * (1.0 - tt)[:, None] + Tg[j + 1] * tt[:, None]
        t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        h = lerp(at["h"])
        nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        w = np.stack([lerp(wind[:, 0]), lerp(wind[:, 1])], 1)
        sgn = np.sign((nrm * w).sum(1))
        sgn[sgn == 0] = 1.0
        nrm = nrm * sgn[:, None]  # the normal points downwind
        across = np.abs((nrm * w).sum(1)) / np.maximum(np.linalg.norm(w, axis=1), 1e-9)  # 1: transverse crest, 0: along the wind
        v = pts - q
        side = (v * nrm).sum(1)  # >= 0: the lee side
        b = np.maximum(lerp(at["brink"]), 0.5)
        dr = np.where(d < b, d * d / (2.0 * b), d - b / 2.0)  # a rounded brink, then the straight slip face
        tan_lee = lerp(at["tan_s"]) * across + 1.35 * math.tan(math.radians(ALONG_WIND_DEG)) * (1.0 - across)  # a crest along the wind has two equally steep sides
        z_lee = np.maximum(h - tan_lee * dr, 0.0)  # the rise above the sand surface
        ang = lerp(at["ang_w"]) * across + math.radians(ALONG_WIND_DEG) * (1.0 - across)
        ta = np.tan(ang)
        Lst = h / np.maximum(ta, 1e-6)
        u = d / np.maximum(Lst, 1e-6)
        frac = np.clip(1.0 - u, 0.0, 1.0) ** 1.35 * (1.0 + 0.35 * u * (1.0 - u))
        z_st = h * frac  # a long convex back that meets the sand surface tangentially
        sd = side / np.maximum(d, 1e-9)  # +1 / -1 beside the line, near 0 straight beyond an end: blend the two profiles there so there is no cliff on the line's extension
        wl = smooth_step_arr(np.clip((sd + 0.35) / 0.7, 0.0, 1.0))
        z = wl * z_lee + (1.0 - wl) * z_st
        tcap = math.tan(math.radians(END_CAP_DEG))
        for free, mask, tdir in ((free0, (j == 0) & (tt <= 0.0), -1.0), (free1, (j == m - 2) & (tt >= 1.0), 1.0)):
            if free and mask.any():
                e = np.maximum((v[mask] * (t[mask] * tdir)).sum(1), 0.0)
                z[mask] = np.minimum(z[mask], np.maximum(h[mask] - e * tcap, 0.0))
        return z, side >= 0.0, d, h

    for ci in range(N_CLASSES):
        idxs = np.nonzero(cls == ci)[0]
        if len(idxs) < 2 and ci > 0:
            continue
        if len(idxs) == 0:
            continue
        _, kk = cKDTree(C[idxs]).query(pts, workers=-1)
        got = one(idxs[kk])
        if best is None:
            best = got
        else:  # the pixel takes the highest of the candidate parts of the line (this removes the cliff on the inside of a tight bend, where the nearest part switches)
            win = got[0] > best[0]
            best = tuple(np.where(win, g_, b_) for g_, b_ in zip(got, best))
    z_s, lee_s, d_s, h_s = best
    z = np.zeros(shp[0] * shp[1])
    lee_ = np.zeros(shp[0] * shp[1], dtype=bool)
    d = np.full(shp[0] * shp[1], 1e9)
    h = np.zeros(shp[0] * shp[1])
    z[sel], lee_[sel], d[sel], h[sel] = z_s, lee_s, d_s, h_s
    return r0, r1, c0, c1, z.reshape(shp), lee_.reshape(shp), d.reshape(shp), h.reshape(shp)


def _psmax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth maximum: max(a, b) + (k - |a - b|)^2 / 4k where they are within k; a value of -inf (nothing there yet) just loses."""
    hi = np.maximum(a, b)
    live = np.minimum(a, b) > -1e8
    bump = np.where(live, np.maximum(k - np.abs(a - b), 0.0) ** 2 / (4.0 * k) * np.clip(hi / k, 0.0, 1.0), 0.0)  # no bump where both are about zero (that would lift a flat sand floor)
    return hi + bump


def node_values(layer: dict, n: dict, S_at: float, s_at: float, sea: float) -> dict:
    """The numbers one crest node asks for: height above the sand surface (the size-gradient height when it gives none), the pinned elevation, the angles, the brink."""
    h0, h1 = layer["height_m"]
    if n.get("absolute_m") is not None:
        h = max(float(n["absolute_m"]) + sea - S_at, 0.5)
    elif n.get("height_m") is not None:
        h = float(n["height_m"])
    else:
        h = h0 + (h1 - h0) * s_at
    return {
        "h": h,
        "ang_w": math.radians(float(n.get("windward_deg") if n.get("windward_deg") is not None else layer["windward_deg"])),
        "tan_s": math.tan(math.radians(float(n.get("slip_deg") if n.get("slip_deg") is not None else layer["slip_deg"]))),
        "brink": float(n.get("brink_m") if n.get("brink_m") is not None else layer["brink_m"]),
        "abs": n.get("absolute_m") is not None,
    }


def _cached_surface(C, Tg, at, wind, free0, free1, xs, ys):
    """crest_surface through the per-crest cache: an edit to one crest recomputes that crest only."""
    key = _sha(C, Tg, at["h"], at["ang_w"], at["tan_s"], at["brink"], wind, free0, free1, float(xs[0]), float(ys[0]), float(xs[1] - xs[0]) if len(xs) > 1 else 0.0, len(xs), len(ys), N_CLASSES)
    hit = _CREST_CACHE.get(key)
    if hit is not None:
        return hit if hit != () else None
    res = crest_surface(C, Tg, at, wind, free0, free1, xs, ys)
    nb = sum(a.nbytes for a in res[4:]) if res is not None else 0
    _CREST_CACHE.put(key, res if res is not None else (), nb)
    return res


def build_crests(layer: dict, S: np.ndarray, xs: np.ndarray, ys: np.ndarray, mpp: float, sea: float, wind_fn, s_fn) -> dict:
    """Every crest chain of the layer over the window, combined: R (the highest crest rise above the sand surface, -1e9 where no crest reaches), lee (the winner's side), d (distance to the
    winner's crest), h (its height). `wind_fn(x, y)` gives the unit wind per point; `s_fn(x, y)` the size gradient. Also the sampled crest lines and per-crest numbers."""
    nodes = {n["id"]: n for n in layer["nodes"]}
    gi = graph_info(layer)
    shape = (len(ys), len(xs))
    R = np.full(shape, -1e9)
    lee = np.zeros(shape, dtype=bool)
    dwin = np.full(shape, 1e9)
    hwin = np.zeros(shape)
    lines: list[dict] = []
    dx = float(xs[1] - xs[0]) if len(xs) > 1 else mpp
    step = max(STEP_M, dx * 0.75)
    for ch in chains_of(layer):
        if len(ch) < 2:
            continue
        pts = np.array([[nodes[i]["x"], nodes[i]["y"]] for i in ch], dtype=float)
        if np.allclose(pts[0], pts[-1]) and len(ch) == 2:
            continue
        rr = (ys[0] - pts[:, 1]) / (float(ys[0] - ys[1]) if len(ys) > 1 else mpp)
        cc = (pts[:, 0] - xs[0]) / dx
        S_n = ndimage.map_coordinates(S, [rr, cc], order=1, mode="nearest")
        s_n = np.asarray(s_fn(pts[:, 0], pts[:, 1]), dtype=float)
        nv = [node_values(layer, nodes[i], float(S_n[j]), float(s_n[j]), sea) for j, i in enumerate(ch)]
        attrs = {"h": np.array([v["h"] for v in nv]), "ang_w": np.array([v["ang_w"] for v in nv]), "tan_s": np.array([v["tan_s"] for v in nv]), "brink": np.array([v["brink"] for v in nv]), "Sn": S_n}
        C, Tg, at = densify(pts, attrs, step)
        wx, wy = wind_fn(C[:, 0], C[:, 1])
        wind = np.stack([wx, wy], 1)
        ramped = ramp(S, xs, ys, mpp, C, wx, wy, at, layer)  # C2: low ramps where the crest runs up rising ground
        free0, free1 = gi["deg"][ch[0]] == 1, gi["deg"][ch[-1]] == 1
        res = _cached_surface(C, Tg, at, wind, free0, free1, xs, ys)
        length = float(np.hypot(*np.diff(C, axis=0).T).sum())
        lines.append({"chain": list(ch), "points": C[:: max(1, int(round(20.0 / step)))].tolist() + [C[-1].tolist()], "length_m": length, "h_max": float(at["h"].max()), "h_at_max": [round(float(C[int(np.argmax(at["h"]))][0]), 1), round(float(C[int(np.argmax(at["h"]))][1]), 1)], "h_min": float(at["h"].min()), "component": gi["comp"][ch[0]], "C": C, "ramped": ramped, "node_h": [v["h"] for v in nv], "node_s": [float(x) for x in s_n]})
        if res is None:
            continue
        r0, r1, c0, c1, z, lee_c, d_c, h_c = res
        cur = R[r0:r1, c0:c1]
        new = _psmax(cur, z, SMALL_BLEND_M)
        win = z > cur
        lee[r0:r1, c0:c1] = np.where(win, lee_c, lee[r0:r1, c0:c1])
        dwin[r0:r1, c0:c1] = np.where(win, d_c, dwin[r0:r1, c0:c1])
        hwin[r0:r1, c0:c1] = np.where(win, h_c, hwin[r0:r1, c0:c1])
        R[r0:r1, c0:c1] = new
    return {"R": R, "lee": lee, "d": dwin, "h": hwin, "lines": lines, "graph": gi}


# ---------------------------------------------------------------------------
# 3. The finish
# ---------------------------------------------------------------------------


def finish_surface(S: np.ndarray, cr: dict, mpp: float, layer: dict) -> np.ndarray:
    """The surface of sand body + crests, with bowl floors and windward backs smoothed and brinks and the upper slip faces kept sharp."""
    R = np.maximum(cr["R"], 0.0)
    z = S + R
    has = cr["R"] > -1e8
    if not has.any():
        return z
    sg = layer["smooth_m"] / mpp
    if sg < 0.3:
        return z
    zs = blur(z, sg, mode="nearest")
    frac_up = np.clip(R / np.maximum(cr["h"], 1.0), 0.0, 1.5)
    steep_lee = cr["lee"] & (frac_up > 0.3)  # the upper slip face stays sharp; its foot is rounded into the bowl
    band = cr["d"] < np.maximum(layer["brink_m"] * 2.0, 2.0 * mpp)
    keep = ndimage.gaussian_filter(((steep_lee | band) & has).astype(np.float64), max(0.6, 8.0 / mpp), mode="nearest")
    keep = np.clip(keep * 1.4, 0.0, 1.0)
    soft = np.minimum(zs, z + layer["bowl_round_m"])
    out = keep * z + (1.0 - keep) * soft
    return np.maximum(out, S)


def spacing_and_warnings(layer: dict, lines: list[dict]) -> tuple[list[dict], list[float]]:
    """For each crest, its spacing to the nearest crest that is not joined to it (median over its length), and a warning when it is taller than max_height_ratio of that spacing.
    Crests that share a node (a junction) are neighbours in the network, not rivals for the space, so they are left out of each other's spacing."""
    warns: list[dict] = []
    spac: list[float] = []
    if len(lines) < 2:
        return warns, spac
    allp = np.concatenate([ln["C"][::2] for ln in lines])
    owner = np.concatenate([[i] * len(ln["C"][::2]) for i, ln in enumerate(lines)])
    tree = cKDTree(allp)
    sets = [set(ln["chain"]) for ln in lines]
    for i, ln in enumerate(lines):
        if len(ln["C"]) < 6 or ln["length_m"] < 60.0:
            continue
        joined = np.array([j == i or bool(sets[i] & sets[j]) for j in range(len(lines))])
        P_i = ln["C"][::6]
        dist, idx = tree.query(P_i, k=min(80, len(allp)))
        dist, idx = np.atleast_2d(dist), np.atleast_2d(idx)
        other = ~joined[owner[idx]]
        near = np.where(other, dist, np.inf).min(axis=1)
        near = near[np.isfinite(near)]
        if near.size:
            sp = float(np.median(near))
            spac.append(sp)
            if ln["h_max"] > layer["max_height_ratio"] * max(sp, 1.0):
                warns.append({"code": "W_DUNE_TOO_TALL", "crest": ln["chain"][:3], "at": ln["h_at_max"], "height_m": round(ln["h_max"], 1), "spacing_m": round(sp, 1), "limit_m": round(layer["max_height_ratio"] * sp, 1)})
    warns.sort(key=lambda w: -(w["height_m"] / max(w["limit_m"], 1e-6)))
    return warns[:12], spac


# ---------------------------------------------------------------------------
# World-seeded value noise (the sand's patchiness): a pure function of position and seed
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------


def _empty(layer: dict, H_before: np.ndarray, why: str) -> LayerResult:
    return LayerResult(layer["id"], layer["name"], "dunes", H_before, None, info={"rule": "dunes", "problem": why, "dunes": 0})


class Ctx:
    """Everything the evaluation and the generator share for one Dunes layer: the window, the footprint weight, the coarse fields and the sand surface (before crests)."""


_BODY_CACHE = BoundedCache(max_items=3)  # the sand body of the last few layers evaluated: an edit to a crest does not recompute it
_CACHE_MAX_PX = 3_000_000
_CREST_CACHE_LIMIT = 400 * 1024 * 1024
_CREST_CACHE = BoundedCache(limit_bytes=_CREST_CACHE_LIMIT)  # one crest's rise over its window, keyed by everything that decides it
_BODY_SETTINGS = ("shape", "wind_from", "wind_smooth_m", "grow_from", "grow_distance_m", "grow_curve", "grow_line", "grow_paint", "height_m", "slip_deg", "windward_deg", "edge_fade_m", "clip_to_island", "supply", "depth_start_m", "depth_full_m",
                  "thin_over_m", "thin_radius_m", "drape_m", "shelter_factor", "pile_distance_m", "pile_fraction", "pile_min_slope_deg")


def _sha(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(np.ascontiguousarray(p).tobytes())
        else:
            h.update(str(p).encode())
        h.update(b"|")
    return h.hexdigest()


def _body_key(layer: dict, seed: int, sea: float, grid: Grid, win: tuple, w0: np.ndarray, Hb: np.ndarray, land: np.ndarray, results: list) -> str:
    paint = ""
    if layer["grow_from"] == "paint":
        for r in results:
            if r.layer_id == layer["grow_paint"] and r.crop is not None and "weight" in r.extras:
                paint = _sha(np.asarray(r.extras["weight"]), r.crop)
    ceiling = math.ceil(max(max(layer["height_m"]), max((n.get("height_m") or 0.0 for n in layer["nodes"]), default=0.0)) / 50.0)  # the window margin
    return _sha(json.dumps({k: layer[k] for k in _BODY_SETTINGS}, sort_keys=True), seed, sea, grid.resolution, grid.mpp, win, w0, Hb, land, paint, ceiling)


def prepare(project: Project, layer: dict, H_before: np.ndarray, grid: Grid, seed: int, results: list) -> "Ctx | str":
    """The shared first half. Returns a Ctx, or a string that says why there is nothing to build."""

    res, mpp = grid.resolution, grid.mpp
    shim = {"id": layer["id"], "shape": layer["shape"], "strokes": [], "feather_m": max(layer["edge_fade_m"], MIN_FEATHER_M)}
    w0, crop, finfo = footprint_weight(project, shim, grid)
    if w0 is None or crop is None:
        return "no footprint: draw the area the dune field covers"
    land = land_mask(results, grid)
    r0, r1, c0, c1 = crop
    if layer["clip_to_island"]:
        w0 = w0 * land[r0:r1, c0:c1]
    if not (w0 > 0.0).any():
        return "the footprint is outside the island (clip_to_island) or off the map"
    h0, h1 = layer["height_m"]
    hmax = math.ceil(max(h0, h1, max((n.get("height_m") or 0.0 for n in layer["nodes"]), default=0.0)) / 50.0) * 50.0 * 1.25  # in steps of 50 m, so an edit to one crest's height does not move the window
    reach_face = hmax / math.tan(math.radians(layer["slip_deg"]))
    margin = int(math.ceil((reach_face + layer["pile_distance_m"]) / mpp)) + 4
    R0, R1, C0, C1 = max(r0 - margin, 0), min(r1 + margin, res), max(c0 - margin, 0), min(c1 + margin, res)
    ps = max(1, int(round(24.0 / mpp)))  # the coarse passes sample every ps-th cell: keep the window on that lattice so the result does not depend on where the footprint starts
    R0, C0 = (R0 // ps) * ps, (C0 // ps) * ps
    key = _body_key(layer, seed, float(project.world["sea_level_m"]), grid, (R0, R1, C0, C1), w0, H_before[R0:R1, C0:C1], land, results)
    hit = _BODY_CACHE.get(key)
    if hit is not None:
        hit.layer, hit.project = layer, project
        return hit
    c = Ctx()
    c.layer, c.project, c.grid, c.seed, c.mpp, c.sea = layer, project, grid, seed, mpp, float(project.world["sea_level_m"])
    c.crop, c.win = crop, (R0, R1, C0, C1)
    c.Hb = H_before[R0:R1, C0:C1].astype(np.float64)
    c.w = np.zeros(c.Hb.shape, dtype=np.float64)
    c.w[r0 - R0:r1 - R0, c0 - C0:c1 - C0] = w0
    c.xs, c.ys = grid.xs(C0, C1), grid.ys(R0, R1)
    c.F = Fields(project, layer, grid, results, land)
    c.finfo = finfo
    rr = (grid.extent - c.ys) / c.F.cs
    cc = c.xs / c.F.cs
    c.s = map_grid(c.F.s, rr, cc).astype(np.float64)
    wind_from = layer["wind_from"]
    if wind_from == "onshore":
        wx, wy = c.F.wind_at(np.array([float(c.xs[len(c.xs) // 2])]), np.array([float(c.ys[len(c.ys) // 2])]))
        wind_from = math.degrees(math.atan2(-wx[0], -wy[0])) % 360.0
    x0, y0 = float(c.xs[0]), float(c.ys[0])
    nfn = lambda xo, yo: value_noise(x0 + np.asarray(xo), y0 - np.asarray(yo), seed, 400.0)  # noqa: E731
    T = sand_depth(c.Hb, c.w, c.s, float(wind_from), mpp, c.sea, layer, nfn)
    pl = np.zeros_like(T)
    c.n_piled = 0
    if layer["pile_fraction"] > 0 and layer["pile_distance_m"] > 0:
        wxp = map_grid(c.F.ex, rr, cc)
        wyp = map_grid(c.F.ny, rr, cc)
        mg = np.hypot(wxp, wyp)
        mg = np.where(mg < 1e-6, 1.0, mg)
        pl = piling(c.Hb, c.w, wxp / mg, wyp / mg, mpp, layer) * (c.w > 0)
        c.n_piled = int((pl > 0.5).sum())
    c.pl = pl
    c.Tbody = np.maximum(drape(c.Hb, T, mpp, layer["drape_m"]), pl)
    c.S = c.Hb + c.Tbody
    c.thin = _thin_window(H_before, (R0, R1, C0, C1), ps, mpp, layer, c.sea)
    if c.Hb.size <= _CACHE_MAX_PX:  # the export-size windows are computed once and not kept
        _BODY_CACHE.put(key, c)
    return c


def _thin_window(H_before: np.ndarray, win: tuple, ps: int, mpp: float, layer: dict, sea: float) -> np.ndarray:
    """The thin mask over the window, computed on a wider area (3 radii of `thin_radius_m` each side, on the same lattice) so it does not depend on where the footprint is drawn."""
    R0, R1, C0, C1 = win
    pad = int(math.ceil(3.0 * float(layer["thin_radius_m"]) / mpp))
    PR0, PC0 = max((R0 - pad) // ps, 0) * ps, max((C0 - pad) // ps, 0) * ps
    PR1, PC1 = min(R1 + pad, H_before.shape[0]), min(C1 + pad, H_before.shape[1])
    t = thin_factor(H_before[PR0:PR1, PC0:PC1].astype(np.float64), mpp, layer, sea)
    return t[R0 - PR0:R1 - PR0, C0 - PC0:C1 - PC0]


def build(c: "Ctx", layer: dict, nodes: list, links: list) -> tuple[np.ndarray, dict]:
    """The second half: crests over the sand body, the finish, the footprint weight and the talus limiter. Returns (sand thickness T over the window, the crest result)."""
    lay = dict(layer)
    lay["nodes"], lay["links"] = nodes, links
    F = c.F
    wind_fn = F.wind_at
    s_fn = lambda x, y: F.at(F.s, x, y)  # noqa: E731
    cr = build_crests(lay, c.S, c.xs, c.ys, c.mpp, c.sea, wind_fn, s_fn)
    z = finish_surface(c.S, cr, c.mpp, lay)
    T = np.maximum(np.maximum(z - c.Hb, 0.0) * c.thin, c.pl) * c.w
    T = relax(c.Hb, T, layer["slip_deg"], c.mpp).astype(np.float64)
    if layer.get("datum") == "centred":  # C1: dunes rise above AND fall below the ground around them
        T, cr["centred"] = centre(T, c.w, c.Hb, c.mpp, c.sea, layer, c.xs, c.ys)
    return T, cr


def _slopes_in(Hb: np.ndarray, T: np.ndarray, mask: np.ndarray, mpp: float, band: int = 0) -> np.ndarray:
    """Slope (degrees) of Hb+T at the masked cells, in row bands with a one-row halo (same values as one gradient over the whole window, without its full-size temporaries)."""
    h, w = Hb.shape
    step = band or max(1, 2_000_000 // max(w, 1))
    out = []
    for a in range(0, h, step):
        b = min(a + step, h)
        lo, hi = max(a - 1, 0), min(b + 1, h)
        gy, gx = np.gradient(Hb[lo:hi] + T[lo:hi], mpp)
        sl = np.degrees(np.arctan(np.hypot(gx, gy)))
        out.append(sl[a - lo:b - lo][mask[a:b]])
    return np.concatenate(out) if out else np.zeros(0)


def _range(v: list) -> list | None:
    return [round(float(min(v)), 1), round(float(max(v)), 1)] if v else None


def eval_dunes(project: Project, layer: dict, H_before: np.ndarray, grid: Grid, seed: int, results: list) -> LayerResult:
    info: dict = {"rule": "dunes"}
    c = prepare(project, layer, H_before, grid, seed, results)
    if isinstance(c, str):
        return _empty(layer, H_before, c)
    info.update(c.finfo)
    mpp = c.mpp
    nodes, links = layer["nodes"], layer["links"]
    T, cr = build(c, layer, nodes, links)
    R0, R1, C0, C1 = c.win
    r0, r1, c0, c1 = c.crop
    H = H_before.copy()
    H[R0:R1, C0:C1] = (c.Hb + T).astype(np.float32)

    w = c.w
    inside = w > 0.5
    extras = {"sand": (w * (1.0 if layer["paint_sand"] else 0.0)).astype(np.float32)}
    if layer["crisp"]:
        extras["protect"] = w.astype(np.float32)
    sl_in = _slopes_in(c.Hb, T, inside & (T > 0.5), mpp)
    F = c.F
    bx0, bx1, by0, by1 = c0 * mpp, (c1 - 1) * mpp, grid.extent - (r1 - 1) * mpp, grid.extent - r0 * mpp
    mx, my = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    wxm, wym = F.wind_at(np.array([mx]), np.array([my]))
    n = 24
    gxs, gys = np.linspace(bx0, bx1, n), np.linspace(by1, by0, n)
    gX, gY = np.meshgrid(gxs, gys)
    gs = F.at(F.s, gX.ravel(), gY.ravel()).reshape(n, n)
    wind_to = float(math.degrees(math.atan2(wxm[0], wym[0])) % 360.0)
    info["wind_toward_deg"] = round(wind_to, 1)
    lines = cr["lines"]
    gen_ids = {nd["id"] for nd in nodes if nd.get("generated")}
    data = {
        "crests": [{"chain": ln["chain"], "points": [[round(p[0], 1), round(p[1], 1)] for p in ln["points"]], "generated": all(i in gen_ids for i in ln["chain"]), "length_m": round(ln["length_m"], 1), "h_max": round(ln["h_max"], 1)} for ln in lines],
        "wind": {"at": [round(mx, 1), round(my, 1)], "toward_deg": round(wind_to, 1)},
        "grow": {"bbox": [round(bx0, 1), round(by0, 1), round(bx1, 1), round(by1, 1)], "n": n, "s": np.round(gs, 3).tolist()},
    }
    gi = cr["graph"]
    chains_per = {}
    for ln in lines:
        chains_per.setdefault(ln["component"], []).append(ln)
    total_len = sum(ln["length_m"] for ln in lines)
    linked = sum(ln["length_m"] for grp in chains_per.values() if len(grp) >= 2 for ln in grp)
    warns, spac = spacing_and_warnings(layer, lines)
    warns = warns + erased(lines, c.thin, c.xs, c.ys, mpp)
    inT = T[inside]
    info.update(cr.get("centred", {}))
    info.update(steepest(c.Hb + T, c.Hb, T, inside, mpp, c.xs, c.ys, layer["slip_deg"]))
    if lines:
        info["ramped_share"] = round(sum(ln["ramped"] * ln["length_m"] for ln in lines) / max(total_len, 1e-9), 3)
    info.update({
        "crests": len(lines), "junctions": len(gi["junctions"]), "crest_length_m": round(total_len, 1),
        "linked_share": round(linked / total_len, 3) if total_len > 0 else None,
        "height_min_m": round(min(ln["h_min"] for ln in lines), 2) if lines else None,
        "height_max_m": round(max(ln["h_max"] for ln in lines), 2) if lines else None,
        "height_near_start_m": _range([h for ln in lines for h, sv in zip(ln["node_h"], ln["node_s"]) if sv <= 0.15]),
        "height_at_full_size_m": _range([h for ln in lines for h, sv in zip(ln["node_h"], ln["node_s"]) if sv >= 0.85]),
        "median_spacing_m": round(float(np.median(spac)), 1) if spac else None,
        "sand_depth_min_m": round(float(inT.min()), 2) if inT.size else None, "sand_depth_max_m": round(float(T.max()), 2),
        "steepest_slope_deg": round(float(sl_in.max()), 2) if sl_in.size else None,
        "p99_slope_deg": round(float(np.percentile(sl_in, 99)), 2) if sl_in.size else None,
        "piled_cells": c.n_piled, "wind": layer["wind_from"], "area_km2": round(float(inside.sum()) * mpp * mpp / 1e6, 3),
        "warnings": warns,
    })
    if not lines:
        info["note"] = "no crest lines yet: the layer is a sand body only; trace crests (Dune crest tool) or press Generate crests"
    return LayerResult(layer["id"], layer["name"], "dunes", H, None, (R0, R1, C0, C1), inside, w.astype(np.float32), None, info, extras=extras, data=data)


# --- registration (v6.2 R2) ---

from ridgelifter.registry import LayerType, fld, register  # noqa: E402


def _inputs(project: Project, layer: dict, results: list, grid: Grid) -> str:
    """v7.2 B2: what the dunes read from the layers below besides the running height: the island's coast (distance inland, onshore wind, clipping) and the paint weight they grow from."""
    paint = ""
    if layer["grow_from"] == "paint":
        for r in results:
            if r.layer_id == layer["grow_paint"] and r.crop is not None and "weight" in r.extras:
                paint = _sha(np.asarray(r.extras["weight"]), r.crop)
    return _sha(land_mask(results, grid), paint)


def _margin(project: Project, layer: dict, grid: Grid) -> int:
    """v7.2 B2: how far past the window the running height is read: the thin mask is computed over a pad of three radii and smoothed with a filter that reaches four radii further, and the window sits on a lattice."""
    return int(math.ceil(7.0 * float(layer["thin_radius_m"]) / grid.mpp)) + max(1, int(round(24.0 / grid.mpp))) + 2


def _evaluate(ctx, layer):
    return eval_dunes(ctx.project, layer, ctx.H_before, ctx.grid, ctx.seed, ctx.results)


# --- validation and defaults (moved out of model.py in v6.2 R2) ---

from ridgelifter.model import normalise_shape
from ridgelifter.layers.dunes_sweep import clamp_numpy, relax  # noqa: F401  (moved there to keep this file short; the tests call them as dunes.relax)
from ridgelifter.layers.dunes_body import Fields, drape, map_grid, piling, sand_depth, thin_factor  # noqa: F401  (moved there to keep this file short)
from ridgelifter.layers.dunes_norm import _normalise_dunes  # noqa: F401  (moved there to keep this file short)


def _defaults() -> dict:
    return {
                "shape": {"kind": "polygon", "points": [], "holes": []},
                "wind_from": "onshore",
                "wind_spread_deg": 0.0,
                "wind_smooth_m": 600.0,
                "form": "crescent",
                "supply": 0.7,
                "grow_from": "shore",
                "grow_distance_m": 3000.0,
                "grow_curve": [[0.0, 0.0], [1.0, 1.0]],
                "grow_line": [],
                "grow_paint": None,
                "height_m": [10.0, 100.0],
                "windward_deg": 12.0,
                "slip_deg": 33.0,
                "sheet_m": 0.0,

                "depth_start_m": 3.0,
                "depth_full_m": 60.0,
                "thin_over_m": 35.0,
                "thin_radius_m": 1500.0,
                "datum": "ground",
                "centre_strength": 1.0,
                "upslope_ramp": 1.0,
                "ramp_slope_deg": 14.0,
                "drape_m": 50.0,
                "shelter_factor": 0.3,
                "brink_m": 4.0,
                "max_height_ratio": 0.15,
                "junction_blend_m": 25.0,
                "bowl_round_m": 3.0,
                "smooth_m": 15.0,
                "nodes": [],
                "links": [],
                "generator": {
                    "spacing_start_m": 200.0, "spacing_full_m": 700.0, "sinuosity": 0.25, "horn": 0.45, "link_ratio": 0.4, "foredune": True, "foredune_m": 150.0, "seed_offset": 0,
                    "max_crest_length_m": 1500.0, "variety": 0.5,
                },
                "pile_distance_m": 400.0,
                "pile_fraction": 0.6,
                "pile_min_slope_deg": 20.0,
                "edge_fade_m": 150.0,
                "clip_to_island": True,
                "paint_sand": True,
                "crisp": True,
                "noise_scale": 0.2,
                "erosion_scale": 0.0,
            }


FIELDS = {
    "shape": fld("the footprint: a polygon (or partition cell), clipped to the island"),
    "wind_from": fld("where the wind comes from: 'onshore' (from the sea inward, per stretch of coast) or a compass bearing in degrees (0 = N, clockwise)"),
    "wind_spread_deg": fld("scatter of the dunes' direction (linear dunes: bimodal, +/- this)", units='degrees'),
    "wind_smooth_m": fld("onshore: the coast's direction is smoothed over this, so small headlands do not swing the dunes around", units='m'),
    "form": fld("the dune shape the generator makes", values={"crescent": "barchan-like crescents, horns pointing downwind", "linear": "long straight ridges along the wind", "mixed": "both, by wind and supply"}),
    "supply": fld("sand supply 0..1: scales the sand depth; the generator links crests into networks when it is high"),
    "grow_from": fld("what the size gradient is measured from", values={"shore": "size grows with distance inland from the coast", "line": "size grows with distance from grow_line", "paint": "size follows a 0..1 paint layer (grow_paint)"}, related=['grow_distance_m', 'grow_line', 'grow_paint']),
    "grow_distance_m": fld("distance over which the dunes grow from their smallest to their full size", units='m'),
    "grow_curve": fld("distance fraction -> size s, 0..1"),
    "grow_line": fld("[[x, y], ...] world metres, for grow_from 'line'"),
    "grow_paint": fld("id of a paint layer BELOW this one, for grow_from 'paint'"),
    "height_m": fld("[dune height where s = 0, where s = 1]", units='m'),
    "windward_deg": fld("slope of the gentle back", units='degrees'),
    "slip_deg": fld("slope of the slip face = the angle of repose, also the limit no slope in the field exceeds", units='degrees'),
    "sheet_m": fld("unused since 6.1: the sand body's depth_start_m / depth_full_m replace it; kept so older projects load)", units='m'),
    "depth_start_m": fld("sand thickness where the size gradient s = 0 ...", units='m'),
    "depth_full_m": fld("... and where s = 1 (times supply)", units='m'),
    "thin_over_m": fld("ground standing this much above its surroundings (smoothed over thin_radius_m) stays bare", units='m'),
    "thin_radius_m": fld("the radius that 'surroundings' is measured over; the sea floor counts as sea level, so a coastal slope is not high ground", units='m'),
    "datum": fld("how the sand sits on the ground", values={"ground": "the dunes only add sand on top of the ground", "centred": "the field's local mean is taken out, so dunes rise above and fall below the old ground"}, related=['centre_strength']),
    "centre_strength": fld("how much of the mean a centred field removes, 0..1"),
    "upslope_ramp": fld("0..1: where a crest runs up rising ground its height falls and its slip face rounds into a ramp; 0 = off"),
    "ramp_slope_deg": fld("a ground rise this steep downwind gives the full ramp", units='degrees'),
    "drape_m": fld("the sand surface is the ground + sand smoothed over this, so it follows the land without copying its small bumps", units='m'),
    "shelter_factor": fld("the fraction of the sand depth kept in the lee of high ground (soaring shelter angle); 1 = no shelter effect"),
    "brink_m": fld("the rounded brink at the top of a slip face", units='m'),
    "max_height_ratio": fld("a crest taller than this fraction of its spacing to the next crest draws a warning"),
    "junction_blend_m": fld("(reserved) where two crests meet they merge by a smooth maximum", units='m'),
    "bowl_round_m": fld("the most the finish may soften a bowl floor / windward back", units='m'),
    "smooth_m": fld("the finish smooths bowls and windward backs over this (brinks and upper slip faces stay sharp)", units='m'),
    "nodes": fld("[{'id', 'x', 'y', 'height_m', 'windward_deg', 'slip_deg', 'brink_m', 'absolute_m', 'generated'}]: the crest lines' nodes"),
    "links": fld("[[from_id, to_id]]"),
    "generator": fld("settings for generate_dune_crests"),
    "pile_distance_m": fld("sand ramps up against steep ground this far downwind (0 = off)", units='m'),
    "pile_fraction": fld("... to at most this fraction of the obstacle's rise"),
    "pile_min_slope_deg": fld("ground at least this steep counts as an obstacle", units='degrees'),
    "edge_fade_m": fld("the sand depth falls to zero over this distance at the footprint edge (never less than 60 m is used)", units='m'),
    "clip_to_island": fld("true: the sand is built on land only (not over the sea)"),
    "paint_sand": fld("paint the sand surface over the field"),
    "crisp": fld("protect the dunes from detail noise and droplet erosion"),
    "noise_scale": fld("multiplies the detail noise inside the footprint (0 = none, 1 = the world setting)"),
    "erosion_scale": fld("multiplies the droplet erosion inside the footprint (0 = none, 1 = the world setting)"),
}


def _normalise(d: dict, layer: dict) -> None:
    """Validate and complete `d` in place (`layer` is what the caller passed in, before defaults)."""
    d["shape"] = normalise_shape(d["shape"])
    _normalise_dunes(d, layer)


from ridgelifter.layers.dunes_items import GRAPH as _GRAPH, ITEMS as _ITEMS  # noqa: E402
from ridgelifter.layers.shape_items import VERTICES as _VERTICES  # noqa: E402

register(LayerType("dunes", _evaluate, defaults=_defaults, local=lambda l: True, inputs=_inputs, margin_px=_margin, fields=FIELDS, normalise=_normalise, items={**_ITEMS, "vertices": _VERTICES}, graph=_GRAPH, tools=('dunecrest',), creates=('dunes',), group='Terrain'))
