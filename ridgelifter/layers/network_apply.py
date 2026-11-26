"""Applying a network to a window of the height field (the design notes: split out of network.py).

A path holds its grade by cut and fill. A river or canyon is cut as a cross-section measured from the WATERLINE:
channel below the water, bank shelf, approach up to the ground. The result only ever cuts (`min(ground, section)`), except
where `levee` is on, and the water is exactly the part of the channel that lies below the waterline.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ridgelifter import profiles as P
from ridgelifter.geom import Grid
import ridgelifter.layers.section as SEC
from ridgelifter.layers.network_data import EXT_CAP_M, NetData

WET_BELOW_M = 0.5  # a cell counts as water only where the ground is at least this far below the waterline

_ground_along = SEC.ground_along
_fade_cut = SEC.fade_cut


def _select(nd: NetData, X: np.ndarray, Y: np.ndarray, Hb: np.ndarray, grid: Grid):
    """The cells near the sampled line and, for each, its nearest sample: (iy, ix, px, py, d, idx), or None when the window holds none."""
    R = nd.reach_m() + grid.mpp
    smp = np.zeros(Hb.shape, dtype=bool)
    cc = np.round((nd.X - X[0, 0]) / grid.mpp).astype(int)
    rr = np.round((Y[0, 0] - nd.Y) / grid.mpp).astype(int)
    ok = (cc >= 0) & (cc < Hb.shape[1]) & (rr >= 0) & (rr < Hb.shape[0])
    if not ok.any():
        return None
    smp[rr[ok], cc[ok]] = True
    near = ndimage.distance_transform_edt(~smp) * grid.mpp <= R
    iy, ix = np.nonzero(near)
    if len(iy) == 0:
        return None
    px, py = X[iy, ix], Y[iy, ix]
    tree = cKDTree(np.stack([nd.X, nd.Y], axis=1))
    d, idx = tree.query(np.stack([px, py], axis=1), distance_upper_bound=R)
    keep = np.isfinite(d)
    return iy[keep], ix[keep], px[keep], py[keep], d[keep], idx[keep]


def apply(nd: NetData, X: np.ndarray, Y: np.ndarray, Hb: np.ndarray, grid: Grid, exact_core: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(new height, water level (NaN dry), cut mask, core mask) over the window. Pixels the network does not reach are unchanged.
    exact_core: the channel is SET to the designed section (the re-carve after erosion, which must not leave a bump in the bed)."""
    new = Hb.astype(np.float32).copy()
    level = np.full(Hb.shape, np.nan, dtype=np.float32)
    zero = np.zeros(Hb.shape, dtype=bool)
    sel = _select(nd, X, Y, Hb, grid) if nd.n else None
    if sel is None:
        return new, level, zero, zero.copy()
    if nd.kind == "path":
        return _apply_path(nd, Hb, new, level, zero, sel)
    return _apply_river(nd, X, Y, Hb, grid, new, level, zero, sel, exact_core)


def _apply_path(nd: NetData, Hb: np.ndarray, new: np.ndarray, level: np.ndarray, zero: np.ndarray, sel) -> tuple:
    iy, ix, px, py, d, idx = sel
    h0 = Hb[iy, ix].astype(np.float64)
    hw, bank, bed = nd.hw[idx], nd.bank[idx], nd.bed[idx]
    alpha = np.where(d <= hw, 1.0, 1.0 - P.smoothstep((d - hw) / np.maximum(bank, 1e-6)))
    alpha = np.where((d > hw) & (bank <= 1e-6), 0.0, alpha)
    target = h0 + (bed - h0) * alpha
    mode = nd.params["mode"]
    if mode == "none":
        res = h0
    elif mode == "cut":
        res = np.minimum(h0, target)
    elif mode == "fill":
        res = np.maximum(h0, target)
    else:
        res = target
    new[iy, ix] = res.astype(np.float32)
    core = zero.copy()
    core[iy, ix] = d <= hw
    cut = zero.copy()
    cut[iy, ix] = np.abs(res - h0) > 1e-3
    return new, level, cut, core


def _channel(nd: NetData, idx: np.ndarray, d: np.ndarray, left: np.ndarray, side) -> tuple[np.ndarray, np.ndarray]:
    """(the channel's surface, the wall angle used) at each cell: the bed up to the water's edge, deepest line shifted by `thalweg`; wall angle and thalweg follow the bend with bank_auto."""
    sec = nd.sec
    W, D, hw = nd.water[idx], nd.dch[idx], nd.hw[idx]
    bend = nd.bend[idx]
    outer = np.where(left, bend < 0, bend > 0)
    b = np.abs(bend) * sec["bank_auto"][idx]
    o, inner = np.where(outer, b, 0.0), np.where(outer, 0.0, b)
    wall0 = side("wall_deg")
    wall = np.clip(wall0 + (88.0 - wall0) * 0.8 * o - wall0 * 0.4 * inner, 20.0, 89.0)
    th = np.where(sec["thal_auto"][idx], -np.sign(bend) * 0.35 * np.abs(bend), sec["thal"][idx])
    c = np.clip(th, -0.8, 0.8) * hw  # the deepest line's offset from the centreline, + = to the left
    pos = np.where(left, d, -d)
    hs = np.where(pos >= c, hw - c, hw + c)
    tau = np.where(pos >= c, pos - c, c - pos) / np.maximum(hs, 1e-6)
    run = D / np.tan(np.radians(wall))
    bed_frac = np.clip(1.0 - run / np.maximum(hs, 1e-6), 0.1, 1.0)
    F = SEC.channel_depth_fraction(nd.prof[idx], tau, bed_frac)
    return W - D * F, wall, o, inner


def _apply_river(nd: NetData, X: np.ndarray, Y: np.ndarray, Hb: np.ndarray, grid: Grid, new: np.ndarray, level: np.ndarray, zero: np.ndarray, sel, exact_core: bool) -> tuple:
    iy, ix, px, py, d, idx = sel
    sec = nd.sec
    h0 = Hb[iy, ix].astype(np.float64)
    left = (nd.tx[idx] * (py - nd.Y[idx]) - nd.ty[idx] * (px - nd.X[idx])) > 0.0

    def side(key: str) -> np.ndarray:
        return np.where(left, sec[key + "_l"][idx], sec[key + "_r"][idx])

    W, hw = nd.water[idx], nd.hw[idx]
    S_ch, wall, o, inner = _channel(nd, idx, d, left, side)
    x = np.maximum(d - hw, 0.0)  # metres outward from the water's edge
    ux, uy = (px - nd.X[idx]) / np.maximum(d, 1e-9), (py - nd.Y[idx]) / np.maximum(d, 1e-9)
    gy_, gx_ = np.gradient(Hb.astype(np.float64), grid.mpp)
    slope = np.hypot(gx_, gy_)  # the hillside's own slope: the section is never carried on gentler than it
    ground_at = lambda dist: SEC.ground_along(Hb, X, Y, grid, nd.X[idx], nd.Y[idx], ux, uy, dist)  # noqa: E731 - the ground out along this cell's own radial line
    steep_at = lambda dist: SEC.ground_along(slope, X, Y, grid, nd.X[idx], nd.Y[idx], ux, uy, dist)  # noqa: E731
    bank = (side("bank_shape").astype(int), side("bank_width_m") * (1.0 - 0.4 * o + 0.8 * inner), side("bank_height_m") * (1.0 + 0.6 * o - 0.5 * inner), wall)
    S_out, ext, end, h1, g_end, base = SEC.outside_profile(x, W, bank, (side("approach_shape").astype(int), side("approach_width_m"), side("approach_deg")), ground_at, steep_at, hw, px, py)
    c = (nd.X[idx], nd.Y[idx], ux, uy)
    in_ch = d <= hw
    S = np.where(in_ch, S_ch, S_out)
    res = _fade_cut(h0, S, ext, side("approach_fade_m"))
    lev = side("levee").astype(bool) & ~in_ch & (x <= end)  # a levee may raise the ground to the section; nothing else does
    res = np.where(lev, np.maximum(res, np.minimum(S, np.maximum(g_end, base))), res)
    if nd.kind == "canyon":
        S, res = _canyon(nd, idx, d, h0, W + h1, S, res, Hb, X, Y, grid, c)
    if exact_core:
        res = np.where(in_ch, S, res)
    new[iy, ix] = res.astype(np.float32)
    wet = in_ch & (res <= W - WET_BELOW_M)
    level[iy, ix] = np.where(wet, W, np.nan).astype(np.float32)
    cut = zero.copy()
    cut[iy, ix] = np.abs(res - h0) > 1e-3
    core = zero.copy()
    core[iy, ix] = in_ch
    return new, level, cut, core


def _canyon(nd: NetData, idx, d, h0, floor, S, res, Hb, X, Y, grid, c) -> tuple[np.ndarray, np.ndarray]:
    """A canyon is a river with a valley around it: a flat floor out to the valley's half width, then walls up to the ground (the valley profile)."""
    T = nd.T[idx]
    Dv = np.maximum(T - floor, 1e-3)
    Fw, W_ = nd.valley_hw[idx], np.maximum(nd.valley_wall[idx], 1.0)
    dd = d - Fw
    prof = nd.params["valley_profile"]
    s = np.clip((W_ - dd) / W_, 0.0, 1.0)
    if prof["type"] == "cliff":
        u = P.cliff_drop(prof, np.clip(W_ - dd, 0.0, W_), Dv, W_)
        u = np.where(W_ - dd >= W_, 1.0, u)
    else:
        u = P.drop_curve(prof, s)
    wall = floor + Dv * (1.0 - u)
    gy_, gx_ = np.gradient(Hb.astype(np.float64), grid.mpp)
    g_v = _ground_along(Hb, X, Y, grid, c[0], c[1], c[2], c[3], Fw + W_)
    slope_v = np.maximum(np.tan(np.radians(60.0)), _ground_along(np.hypot(gx_, gy_), X, Y, grid, c[0], c[1], c[2], c[3], Fw + W_))
    S_v = np.where(dd <= 0, floor, np.where(dd <= W_, wall, np.maximum(g_v, floor) + (dd - W_) * slope_v))
    res = np.minimum(res, _fade_cut(h0, S_v, np.maximum(dd - W_, 0.0), EXT_CAP_M))
    return np.minimum(S, S_v), res


def apply_pools(nd: NetData, X: np.ndarray, Y: np.ndarray, new: np.ndarray, level: np.ndarray) -> None:
    """Plunge pools at the foot of waterfalls: a bowl in the ground and a water level over it (in place)."""
    for p in nd.pools:
        d = np.hypot(X - p["x"], Y - p["y"])
        inside = d <= p["r"] * 1.6
        if not inside.any():
            continue
        bowl = p["bed"] - p["depth"] * (1.0 - P.smoothstep(d / p["r"]))
        bowl = np.where(d <= p["r"], bowl, p["bed"] + (d - p["r"]) * 0.7 + 0.0)
        new[inside] = np.minimum(new[inside], bowl[inside].astype(np.float32))
        wet = d <= p["r"] * 0.85
        lv = np.where(np.isnan(level), -1e9, level)
        level[wet] = np.maximum(lv[wet], np.float32(p["level"]))
