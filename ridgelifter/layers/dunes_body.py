"""Dune body fields: wind, piling, sand depth, draping (the design notes: split out of dunes.py)."""

from __future__ import annotations

import math
import numpy as np
from scipy import ndimage
from core.blur import blur
from ridgelifter import graph as G
from ridgelifter import profiles as P
from ridgelifter.geom import Grid
from ridgelifter.model import Project
from ridgelifter.layers.paint import _dist_to_polyline
from ridgelifter import soaring as SO


def wind_vector(bearing_deg: float) -> tuple[float, float]:
    """Compass bearing the wind comes FROM -> (east, north) unit vector of the way it blows."""
    b = math.radians(bearing_deg)
    return -math.sin(b), -math.cos(b)


class Fields:
    """The coarse fields the dunes read: distance inland, size s, wind direction. Held on a grid no finer than ~700 cells so the cost does not grow with the export resolution."""

    def __init__(self, project: Project, layer: dict, grid: Grid, results: list, land: np.ndarray | None):
        res = grid.resolution
        self.grid = grid
        self.st = max(1, int(math.ceil(res / 700.0)))
        self.cs = self.st * grid.mpp
        sub = (slice(None, None, self.st), slice(None, None, self.st))
        self.shape = land[sub].shape if land is not None else (len(range(0, res, self.st)),) * 2
        nr, nc = self.shape
        X = (np.arange(nc) * self.cs)[None, :]
        Y = (grid.extent - np.arange(nr) * self.cs)[:, None]
        have_coast = land is not None and bool(land.min() < 0.5) and bool(land.max() > 0.5)
        if have_coast:
            land_c = land[sub] > 0.5
            self.dist = (ndimage.distance_transform_edt(land_c) * self.cs).astype(np.float32)  # metres inland (0 at the coast and at sea)
        else:
            self.dist = np.full(self.shape, 1e9, dtype=np.float32)
        self.have_coast = have_coast
        gf = layer["grow_from"]
        if gf == "shore":
            t = self.dist / max(layer["grow_distance_m"], 1.0)
        elif gf == "line":
            pts = np.asarray(layer["grow_line"], dtype=np.float64)
            if len(pts) >= 2:
                Xg, Yg = np.broadcast_arrays(X, Y)
                t = _dist_to_polyline(pts, Xg, Yg) / max(layer["grow_distance_m"], 1.0)
            else:
                t = np.ones(self.shape)
        else:  # paint: a 0..1 weight from a paint layer below
            t = np.zeros(self.shape)
            lid = layer["grow_paint"]
            for lay, r in zip(project.layers, results):
                if lay["id"] == lid and r.crop is not None and "weight" in r.extras:
                    full = np.zeros((res, res), dtype=np.float32)
                    r0, r1, c0, c1 = r.crop
                    full[r0:r1, c0:c1] = r.extras["weight"]
                    t = full[sub].astype(np.float64)
        t = np.clip(t, 0.0, 1.0)
        cv = np.asarray(layer["grow_curve"], dtype=np.float64)
        self.s = np.interp(t, cv[:, 0], cv[:, 1]).astype(np.float32)
        # wind
        mode = layer["wind_from"]
        if mode == "onshore" and have_coast:
            sig = max(layer["wind_smooth_m"] / self.cs, 1.0)
            sm = ndimage.gaussian_filter(self.dist.astype(np.float64), sig)  # kept exact (not core.blur): the dune wind direction comes from this, and a tiny change in it moves slip faces by metres
            gy, gx = np.gradient(sm)
            ex, ny = gx, -gy  # rows run south
            mag = np.hypot(ex, ny)
            good = mag > 1e-6
            land_c = self.dist > 0
            mex = float((ex / np.where(good, mag, 1.0))[good & land_c].mean()) if (good & land_c).any() else 0.0
            mny = float((ny / np.where(good, mag, 1.0))[good & land_c].mean()) if (good & land_c).any() else -1.0
            mm = math.hypot(mex, mny) or 1.0
            self.ex = np.where(good, ex / np.where(good, mag, 1.0), mex / mm).astype(np.float32)
            self.ny = np.where(good, ny / np.where(good, mag, 1.0), mny / mm).astype(np.float32)
        else:
            b = layer["wind_from"] if mode != "onshore" else 270.0
            wx, wy = wind_vector(float(b))
            self.ex = np.full(self.shape, wx, dtype=np.float32)
            self.ny = np.full(self.shape, wy, dtype=np.float32)

    def at(self, arr: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        r = (self.grid.extent - y) / self.cs
        c = x / self.cs
        return ndimage.map_coordinates(arr, [r, c], order=1, mode="nearest")

    def wind_at(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        wx, wy = self.at(self.ex, x, y), self.at(self.ny, x, y)
        m = np.hypot(wx, wy)
        m = np.where(m < 1e-6, 1.0, m)
        return wx / m, wy / m


def piling(Hb: np.ndarray, w: np.ndarray, wind_x: np.ndarray, wind_y: np.ndarray, mpp: float, layer: dict) -> np.ndarray:
    """Sand thickness that ramps up against steep ground DOWNWIND of each cell: a climbing dune. For a cell, over distances d out to pile_distance_m along the wind, the
    ground at d (where it is steep) lets sand stand pile_fraction of its rise above the cell's own ground, minus the windward slope times d. Computed on a coarse grid
    (no finer than ~12 m) and interpolated up."""
    st = max(1, int(round(12.0 / mpp)))
    h = Hb[::st, ::st].astype(np.float64)
    cs = mpp * st
    nr, nc = h.shape
    gy, gx = np.gradient(h, cs)
    steep = np.degrees(np.arctan(np.hypot(gx, gy))) >= layer["pile_min_slope_deg"]
    steep = ndimage.binary_dilation(steep, iterations=1)
    wx = wind_x[::st, ::st]
    wy = wind_y[::st, ::st]
    rows, cols = np.mgrid[0:nr, 0:nc].astype(np.float64)
    tanw = math.tan(math.radians(layer["windward_deg"]))
    frac = layer["pile_fraction"]
    nstep = int(np.clip(layer["pile_distance_m"] / cs, 3, 60))
    out = np.zeros((nr, nc))
    active = (w[::st, ::st] > 0.0) | ndimage.binary_dilation(w[::st, ::st] > 0.0, iterations=nstep)
    for k in range(1, nstep + 1):
        d = k * cs
        r2 = rows - wy * k  # one step downwind: east = +col, north = -row
        c2 = cols + wx * k
        hh = ndimage.map_coordinates(h, [r2, c2], order=1, mode="nearest")
        stp = ndimage.map_coordinates(steep.astype(np.float32), [r2, c2], order=1, mode="nearest") > 0.5
        rise = hh - h
        cand = np.where(stp & (rise > 1.0), frac * rise - tanw * d, 0.0)
        np.maximum(out, cand, out=out)
    out = np.where(active, np.maximum(out, 0.0), 0.0)
    if st > 1:
        out = ndimage.zoom(out, st, order=1)[: Hb.shape[0], : Hb.shape[1]]
        if out.shape != Hb.shape:
            pad = np.zeros(Hb.shape)
            pad[: out.shape[0], : out.shape[1]] = out
            out = pad
    return out


def _block(a: np.ndarray, st: int) -> np.ndarray:
    """Block mean over st x st cells (the ragged edge is edge-padded)."""
    if st <= 1:
        return a.astype(np.float64)
    nr, nc = a.shape
    pr, pc = (-nr) % st, (-nc) % st
    b = np.pad(a.astype(np.float64), ((0, pr), (0, pc)), mode="edge") if (pr or pc) else a.astype(np.float64)
    return b.reshape(b.shape[0] // st, st, b.shape[1] // st, st).mean(axis=(1, 3))


def map_grid(a: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """a sampled bilinearly (edges held) at every (r[i], c[j]) as a (len(r), len(c)) array, row band by row band: each value depends on its own point only, so the result is
    the same as one call with the whole meshgrid, which holds two window-sized float64 coordinate arrays on top of the output (v7.3 A2)."""
    out = np.empty((len(r), len(c)), dtype=a.dtype)
    band = max(1, 1_000_000 // max(len(c), 1))
    for b0 in range(0, len(r), band):
        rr, cc = np.meshgrid(r[b0:b0 + band], c, indexing="ij")
        out[b0:b0 + band] = ndimage.map_coordinates(a, [rr, cc], order=1, mode="nearest")
    return out


def _up(a: np.ndarray, st: int, shape: tuple[int, int]) -> np.ndarray:
    """Bilinear up to `shape` (the cell centres of the block grid sit at (i + 0.5) * st - 0.5 fine cells)."""
    if st <= 1:
        return a
    nr, nc = shape
    r = (np.arange(nr) + 0.5) / st - 0.5
    c = (np.arange(nc) + 0.5) / st - 0.5
    return map_grid(a, r, c)


def sand_depth(G: np.ndarray, w: np.ndarray, s: np.ndarray, wind_from_deg: float, mpp: float, sea: float, layer: dict, noise_fn=None) -> np.ndarray:
    """Sand thickness before draping, over the window (float64, same shape as G). Grows with the size s from depth_start_m to depth_full_m, times supply and a world-seeded
    noise; falls to zero over ground that stands more than thin_over_m above the ground smoothed over about 600 m (rock and hills poke through); keeps shelter_factor of its
    depth in the lee of high ground (the soaring shelter angle); fades with the footprint weight w."""

    st = max(1, int(round(24.0 / mpp)))
    cs = mpp * st
    Gc, wc, sc = _block(G, st), _block(w, st), _block(s, st)
    depth = layer["depth_start_m"] + (layer["depth_full_m"] - layer["depth_start_m"]) * sc
    depth = depth * layer["supply"]
    if noise_fn is not None:
        nr, nc = Gc.shape
        nz = noise_fn((np.arange(nc) * st + (st - 1) / 2.0) * mpp, (np.arange(nr) * st + (st - 1) / 2.0) * mpp)  # (x offsets, y offsets from the window corner)
        depth = depth * np.clip(1.0 + 0.35 * nz, 0.3, 1.7)
    rel = Gc - ndimage.gaussian_filter(Gc, 600.0 / cs, mode="nearest")
    thin = P.smoothstep(np.clip(1.0 - rel / max(layer["thin_over_m"], 1.0), 0.0, 1.0))
    depth = depth * thin
    if layer["shelter_factor"] < 1.0:
        ang = SO.shelter_angle(SO.Grid(Gc, cs, 0.0, sea), wind_from_deg, min(1500.0, 40.0 * cs), cs)
        lee = P.smoothstep(np.clip((ang - 6.0) / 6.0, 0.0, 1.0))
        depth = depth * (1.0 - (1.0 - layer["shelter_factor"]) * lee)
    depth = depth * wc
    return _up(depth, st, G.shape)


def drape(G: np.ndarray, T: np.ndarray, mpp: float, drape_m: float) -> np.ndarray:
    """The sand thickness after draping: the surface smooth(G + T) over `drape_m`, never below the ground, and nothing where there is no sand to drape."""
    sg = drape_m / mpp
    if sg < 0.3:
        return np.maximum(T, 0.0)
    Sm = blur(G + T, sg, mode="nearest")
    a = np.clip(blur(T, sg, mode="nearest") / 0.5, 0.0, 1.0)
    return np.maximum(Sm - G, 0.0) * a


def thin_factor(G: np.ndarray, mpp: float, layer: dict, sea: float | None = None) -> np.ndarray:
    """1 where the ground is ordinary, 0 where it stands thin_over_m or more above the ground smoothed over `thin_radius_m` (rock and hills stay bare), smooth between.
    v7 C6: the radius is larger (1500 m) and the sea floor counts as sea level, so the slope of a coast, which rises from the water, no longer counts as high ground."""
    st = max(1, int(round(24.0 / mpp)))
    cs = mpp * st
    Gc = _block(G, st)
    if sea is not None:
        Gc = np.maximum(Gc, sea)
    rel = Gc - ndimage.gaussian_filter(Gc, float(layer.get("thin_radius_m", 600.0)) / cs, mode="nearest")
    return _up(P.smoothstep(np.clip(1.0 - rel / max(layer["thin_over_m"], 1.0), 0.0, 1.0)), st, G.shape)
