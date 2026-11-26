"""v7 phase C: dune polish. Pure helpers the Dunes layer and its generator call.

    centre      C1  `datum: "centred"`: the field's local mean is taken out, so dunes rise above AND fall below the ground around them
    ramp        C2  where a crest runs up rising ground its height falls and its slip face rounds off: a low ramp of sand pushed up the slope
    vary_chains C3  `max_crest_length_m` and a mix of shapes (crescents, sinuous pieces, en-echelon offsets) for the generated crests
    cap_heights C5  generated heights are capped by the spacing to the nearest crest that is really there
    erased      C6  a crest the thin mask still suppresses is reported with its id and place
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from core.blur import blur
from scipy.spatial import cKDTree

CENTRE_FLOOR_M = 0.3  # a centred field never digs the land below this height above the sea
ERASED_SHARE = 0.25  # a crest is "erased" when this share of its length lies where the thin mask is below 0.5
GAP_SP = 0.3  # the gap a split crest leaves, in crest spacings


# ---------------------------------------------------------------------------
# C1: the centred datum
# ---------------------------------------------------------------------------


def centre(T: np.ndarray, w: np.ndarray, Hb: np.ndarray, mpp: float, sea: float, layer: dict, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, dict]:
    """(the sand thickness with its local mean removed, a report). The mean is taken over about one crest spacing, weighted by the footprint, so a field that only added now
    rises and falls about the ground. The land is never dug below CENTRE_FLOOR_M above the sea; the report says how many cells that held back, and where."""
    g = layer["generator"]
    sg = max(0.5 * 0.5 * (g["spacing_start_m"] + g["spacing_full_m"]) / mpp, 1.0)
    ww = blur(w, sg, mode="constant")
    mean = blur(T, sg, mode="constant") / np.maximum(ww, 1e-3)
    mean = np.minimum(mean, T.max() if T.size else 0.0)
    Tc = T - float(layer.get("centre_strength", 1.0)) * mean * w
    floor = np.minimum(0.0, sea + CENTRE_FLOOR_M - Hb)  # land stands above this; shallower than the floor is left as it was
    held = (Tc < floor - 1e-6) & (w > 0.01)
    Tc = np.where(held, floor, Tc)
    rep = {"centred_mean_m": round(float(mean[w > 0.5].mean()), 2) if (w > 0.5).any() else 0.0, "centred_held_cells": int(held.sum())}
    if held.any():
        ry, rx = np.nonzero(held)
        rep["centred_held_at"] = [round(float(xs[int(rx.mean())]), 1), round(float(ys[int(ry.mean())]), 1)]
    return Tc, rep


# ---------------------------------------------------------------------------
# C2: up-slope ramps
# ---------------------------------------------------------------------------


def ramp(S: np.ndarray, xs: np.ndarray, ys: np.ndarray, mpp: float, C: np.ndarray, wx: np.ndarray, wy: np.ndarray, at: dict, layer: dict) -> float:
    """Change `at` (h, tan_s, brink, per curve point) in place where the crest runs up rising ground, and return the share of the line that was ramped.
    t = how steeply the sand surface rises DOWNWIND (0 flat or falling, 1 at ramp_slope_deg or more): the height falls to 30% of itself, the slip face eases towards the windward back, the brink rounds."""
    strength = float(layer.get("upslope_ramp", 1.0))
    if strength <= 0.0:
        return 0.0
    gy_row, gx = np.gradient(S, mpp)
    dy = float(ys[0] - ys[1]) if len(ys) > 1 else mpp
    rr = (ys[0] - C[:, 1]) / dy
    cc = (C[:, 0] - xs[0]) / mpp
    gxs = ndimage.map_coordinates(gx, [rr, cc], order=1, mode="nearest")
    gys = -ndimage.map_coordinates(gy_row, [rr, cc], order=1, mode="nearest")
    up = gxs * wx + gys * wy  # rise per metre downwind
    t = np.clip(up / math.tan(math.radians(float(layer.get("ramp_slope_deg", 14.0)))), 0.0, 1.0) * strength
    if len(t) > 3:
        t = ndimage.gaussian_filter1d(t, 2.0, mode="nearest")
    at["h"] *= 1.0 - 0.7 * t
    low = np.tan(at["ang_w"]) * 1.25
    at["tan_s"] = np.maximum(at["tan_s"] * (1.0 - t) + low * t, low)
    at["brink"] = at["brink"] * (1.0 + 3.0 * t)
    return float((t > 0.3).mean())


# ---------------------------------------------------------------------------
# C3: generator variety
# ---------------------------------------------------------------------------


def resample(pts: np.ndarray, step: float) -> np.ndarray:
    """Equally spaced points along the polyline (both ends kept), about `step` apart; at least the two ends."""
    d = np.hypot(*np.diff(pts, axis=0).T)
    L = float(d.sum())
    if L < 1e-9:
        return pts[:1]
    n = max(2, int(round(L / step)) + 1)
    t = np.concatenate([[0.0], np.cumsum(d)])
    tt = np.linspace(0.0, L, n)
    return np.stack([np.interp(tt, t, pts[:, 0]), np.interp(tt, t, pts[:, 1])], 1)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.hypot(v[..., 0], v[..., 1])[..., None], 1e-9)


def _length(p: np.ndarray) -> float:
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def _split(p: np.ndarray, rng: np.random.Generator, max_len: float, gap: float) -> list[np.ndarray]:
    """A crest cut into pieces no longer than about max_len (each 70 to 130% of it), with a gap between them."""
    if max_len <= 0 or _length(p) <= max_len * 1.3:
        return [p]
    dense = resample(p, 10.0)
    seg = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(dense, axis=0).T))])
    out, a = [], 0.0
    while a < seg[-1]:
        b = a + max_len * float(rng.uniform(0.7, 1.3))
        if seg[-1] - b < 0.4 * max_len:
            b = seg[-1]
        i0, i1 = int(np.searchsorted(seg, a)), int(np.searchsorted(seg, b, side="right"))
        if i1 - i0 >= 2:
            out.append(dense[i0:i1])
        a = b + gap
    return out or [p]


def _shape(p: np.ndarray, kind: int, rng: np.random.Generator, sp: float, down: np.ndarray) -> np.ndarray:
    """One piece reshaped: 0 as traced, 1 crescent (the ends bend downwind), 2 short sinuous, 3 offset sideways (en echelon)."""
    if len(p) < 3 or kind == 0:
        return p
    t = np.linspace(0.0, 1.0, len(p))
    tan = _unit(np.gradient(p, axis=0))
    nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
    if kind == 1:
        bend = (2.0 * t - 1.0) ** 2 * 0.25 * min(_length(p), 3.0 * sp)
        return p + down[None, :] * bend[:, None]
    if kind == 2:
        ph = float(rng.uniform(0, 2 * math.pi))
        return p + nrm * (0.12 * sp * np.sin(2 * math.pi * t * max(_length(p) / (2.0 * sp), 1.0) + ph))[:, None]
    return p + nrm * float(rng.choice([-1.0, 1.0]) * rng.uniform(0.15, 0.35) * sp)


def vary_chains(chains: list[np.ndarray], g: dict, seed: int, sp_at, down: np.ndarray) -> list[np.ndarray]:
    """C3: the traced crest chains, split at `max_crest_length_m` and reshaped by `variety` (0 = as traced). Deterministic for a given seed.
    `down` is the unit wind vector (blowing toward); `sp_at(x, y)` the crest spacing there."""
    variety, max_len = float(g.get("variety", 0.0)), float(g.get("max_crest_length_m", 0.0))
    if variety <= 0.0 and max_len <= 0.0:
        return chains
    rng = np.random.default_rng(seed + 101)
    out: list[np.ndarray] = []
    for ch in chains:
        mid = ch[len(ch) // 2]
        sp = float(sp_at(float(mid[0]), float(mid[1])))
        for piece in _split(ch, rng, max_len, GAP_SP * sp * (0.5 + variety)):
            kind = 0
            if variety > 0 and rng.uniform() < variety:
                kind = int(rng.integers(1, 4))
            piece = _shape(piece, kind, rng, sp, down)
            if _length(piece) >= 0.6 * sp:
                out.append(piece)
    return out


# ---------------------------------------------------------------------------
# C5: heights follow the real spacing
# ---------------------------------------------------------------------------


def cap_heights(nodes: list[dict], links: list[list[str]], ratio: float, others: list[np.ndarray] | None = None) -> int:
    """Lower every generated node whose height exceeds `ratio` times the distance to the nearest crest it is not joined to (the test W_DUNE_TOO_TALL applies). Returns how many were lowered.
    Joined = the two crests share a node, as in spacing_and_warnings. Heights are only ever lowered."""
    by = {n["id"]: n for n in nodes}
    chain_of: dict[str, int] = {}
    adj: dict[str, list[str]] = {}
    for a, b in links:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    cid = 0
    for nid in by:
        if nid in chain_of:
            continue
        stack = [nid]
        while stack:  # the connected network (a junction joins its crests)
            cur = stack.pop()
            if cur in chain_of:
                continue
            chain_of[cur] = cid
            stack.extend(adj.get(cur, []))
        cid += 1
    pts = np.array([[n["x"], n["y"]] for n in by.values()])
    ids = list(by)
    own = np.array([chain_of[i] for i in ids])
    foreign = [np.asarray(o) for o in (others or []) if len(o)]
    tree = cKDTree(pts) if len(pts) else None
    ftree = cKDTree(np.concatenate(foreign)) if foreign else None
    lowered = 0
    for j, nid in enumerate(ids):
        n = by[nid]
        if n.get("height_m") is None:
            continue
        d = np.inf
        if tree is not None:
            dist, idx = tree.query(pts[j], k=min(40, len(pts)))
            dist, idx = np.atleast_1d(dist), np.atleast_1d(idx)
            d = float(np.min(np.where(own[idx] != own[j], dist, np.inf)))
        if ftree is not None:
            d = min(d, float(ftree.query(pts[j])[0]))
        if not np.isfinite(d):
            continue
        cap = max(ratio * d, 0.5)
        if n["height_m"] > cap:
            n["height_m"] = round(cap, 2)
            lowered += 1
    return lowered


# ---------------------------------------------------------------------------
# C6: erased crests, the steepest cell
# ---------------------------------------------------------------------------


def erased(lines: list[dict], thin: np.ndarray, xs: np.ndarray, ys: np.ndarray, mpp: float) -> list[dict]:
    """A warning for each crest whose line runs where the thin mask suppresses the sand (high ground): the crest is drawn but the sand under it is not there."""
    out = []
    dy = float(ys[0] - ys[1]) if len(ys) > 1 else mpp
    for ln in lines:
        C = ln["C"]
        v = ndimage.map_coordinates(thin, [(ys[0] - C[:, 1]) / dy, (C[:, 0] - xs[0]) / mpp], order=1, mode="nearest")
        bad = v < 0.5
        if bad.mean() >= ERASED_SHARE:
            out.append({"code": "W_DUNE_ERASED", "crest": ln["chain"][:3], "share": round(float(bad.mean()), 2), "at": [round(float(C[bad, 0].mean()), 1), round(float(C[bad, 1].mean()), 1)],
                        "note": "the ground here stands well above its surroundings (thin_over_m), so no sand lies under this crest; raise thin_over_m or move the crest"})
    return out


def steepest(S: np.ndarray, Hb: np.ndarray, T: np.ndarray, inside: np.ndarray, mpp: float, xs: np.ndarray, ys: np.ndarray, slip_deg: float) -> dict:
    """The steepest slope of the sand surface where the SAND makes it (not the ground's own cliffs under or beside it), and where that is."""
    h, w = Hb.shape
    step = max(1, 1_000_000 // max(w, 1))
    best, at = -1.0, None
    for a in range(0, h, step):  # row bands with a one-row halo: the same values as one gradient over everything
        b = min(a + step, h)
        lo, hi = max(a - 1, 0), min(b + 1, h)
        gy, gx = np.gradient(S[lo:hi], mpp)
        sl = np.degrees(np.arctan(np.hypot(gx, gy)))
        gy0, gx0 = np.gradient(Hb[lo:hi], mpp)
        ground = np.degrees(np.arctan(np.hypot(gx0, gy0)))
        ok = inside[a:b] & (T[a:b] > 0.5) & (ground[a - lo:b - lo] < slip_deg - 3.0)
        if not ok.any():
            continue
        k = np.where(ok, sl[a - lo:b - lo], -1.0)
        r, c = np.unravel_index(int(np.argmax(k)), k.shape)
        if k[r, c] > best:
            best, at = float(k[r, c]), (a + r, c)
    if at is None:
        return {}
    r, c = at
    return {"steepest_sand_slope_deg": round(best, 2), "steepest_at": [round(float(xs[c]), 1), round(float(ys[r]), 1)]}
