"""v6 phase X3: edge tracing on a guide mesh.

Finds the lines where the mesh's slope changes sharply: cliff tops, plateau rims, knife crests, the foot of a scarp. It says WHERE the slope breaks and by how
much, never WHAT the line is (no classification), and it changes nothing: the caller writes the lines out as proposals.

For each cell, across the direction in which the surface curves most (the larger Hessian eigenvector), the slope angle a short distance (the probe) behind
and ahead of the cell is compared; the break angle is the difference of the two. Cells over the threshold that are a local maximum across the line are the
line's cells; connected ones are ordered into polylines (longest path first, the rest of the component again), simplified, and measured: length, the
slope angle on each side, the mean break, the mean height.
"""

from __future__ import annotations

import heapq
import math

import numpy as np
from scipy import ndimage


def _fill_nan(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(Z)
    if valid.all():
        return Z.astype(np.float64), valid
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return Z[tuple(idx)].astype(np.float64), valid


def break_field(Z: np.ndarray, mpp: float, probe_m: float, smooth_px: float = 1.0):
    """(break angle in degrees, the direction across the break as (row, col) unit vectors, slope angle in degrees, valid) on the whole grid."""
    Zf, valid = _fill_nan(Z)
    Zs = ndimage.gaussian_filter(Zf, smooth_px, mode="nearest") if smooth_px > 0 else Zf
    gr, gc = np.gradient(Zs, mpp)
    arr, arc = np.gradient(gr, mpp)
    acr, acc = np.gradient(gc, mpp)
    a, c, b = arr, acc, 0.5 * (arc + acr)
    mean = 0.5 * (a + c)
    rad = np.sqrt(((a - c) * 0.5) ** 2 + b**2)
    l1, l2 = mean + rad, mean - rad
    phi = 0.5 * np.arctan2(2.0 * b, a - c)  # the direction of l1, measured from the row axis toward the column axis
    use2 = np.abs(l2) > np.abs(l1)
    phi = np.where(use2, phi + 0.5 * np.pi, phi)
    nr, nc = np.cos(phi), np.sin(phi)
    h = max(probe_m / mpp, 1.5)
    rr, cc = np.meshgrid(np.arange(Z.shape[0], dtype=np.float64), np.arange(Z.shape[1], dtype=np.float64), indexing="ij")

    def at(f, dr, dc):
        return ndimage.map_coordinates(f, [rr + dr, cc + dc], order=1, mode="nearest")

    sF = at(gr, h * nr, h * nc) * nr + at(gc, h * nr, h * nc) * nc
    sB = at(gr, -h * nr, -h * nc) * nr + at(gc, -h * nr, -h * nc) * nc
    brk = np.degrees(np.abs(np.arctan(sF) - np.arctan(sB)))
    slope = np.degrees(np.arctan(np.hypot(gr, gc)))
    # no data within a probe: no break
    grow = max(2, int(math.ceil(h)) + 1)
    near_gap = ndimage.binary_dilation(~valid, iterations=grow) if (~valid).any() else np.zeros(valid.shape, bool)
    brk = np.where(near_gap, 0.0, brk)
    return brk, nr, nc, slope, valid, Zs


def thin(brk: np.ndarray, nr: np.ndarray, nc: np.ndarray, threshold: float) -> np.ndarray:
    """Cells over the threshold that are not beaten by a neighbour one cell either side ACROSS the line."""
    rr, cc = np.meshgrid(np.arange(brk.shape[0], dtype=np.float64), np.arange(brk.shape[1], dtype=np.float64), indexing="ij")
    f = ndimage.map_coordinates(brk, [rr + nr, cc + nc], order=1, mode="nearest")
    b = ndimage.map_coordinates(brk, [rr - nr, cc - nc], order=1, mode="nearest")
    return (brk >= threshold) & (brk >= f - 1e-9) & (brk >= b - 1e-9)


_NB = [(dr, dc, math.hypot(dr, dc)) for dr in range(-2, 3) for dc in range(-2, 3) if (dr or dc) and math.hypot(dr, dc) <= 2.3]


def _dijkstra(pixels: set, start: tuple, targets_all: bool = True):
    dist = {start: 0.0}
    prev: dict = {}
    pq = [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for dr, dc, w in _NB:
            v = (u[0] + dr, u[1] + dc)
            if v in pixels:
                nd = d + w
                if nd < dist.get(v, 1e18):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
    return dist, prev


def _longest_path(pixels: set) -> list[tuple]:
    start = next(iter(pixels))
    d0, _ = _dijkstra(pixels, start)
    a = max(d0, key=d0.get)
    d1, prev = _dijkstra(pixels, a)
    b = max(d1, key=d1.get)
    path = [b]
    while path[-1] != a:
        path.append(prev[path[-1]])
    return path[::-1]


def _simplify(pts: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker."""
    n = len(pts)
    if n < 3:
        return pts
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        ab = b - a
        L = float(np.hypot(*ab))
        seg = pts[i + 1:j]
        if L < 1e-9:
            d = np.hypot(*(seg - a).T)
        else:
            d = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / L
        k = int(np.argmax(d))
        if d[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    return pts[keep]


def trace(Z: np.ndarray, mpp: float, extent: float, region_px: tuple[int, int, int, int] | None = None, min_break_deg: float = 25.0, min_length_m: float = 150.0,
          probe_m: float | None = None, max_lines: int = 40) -> dict:
    """Trace the breaks. Z is the mesh's heights on the project grid (NaN = no data, row 0 = north). region_px = (r0, r1, c0, c1) to look inside only.
    Returns {"lines": [{points (world metres), length_m, break_deg, slope_left_deg, slope_right_deg, height_m, vertices}], "cells": n, "total": n lines found}."""
    probe = float(probe_m) if probe_m else max(3.0 * mpp, 30.0)
    brk, nr, nc, slope, valid, Zs = break_field(Z, mpp, probe)
    mask = thin(brk, nr, nc, min_break_deg)
    if region_px is not None:
        r0, r1, c0, c1 = region_px
        m2 = np.zeros_like(mask)
        m2[r0:r1, c0:c1] = mask[r0:r1, c0:c1]
        mask = m2
    pix = set(map(tuple, np.argwhere(mask).tolist()))
    n_cells = len(pix)
    min_px = max(3, int(min_length_m / mpp * 0.6))
    side = probe * 1.5
    lines: list[dict] = []
    # components, longest path out of each, then what is left of the component again
    labels, nlab = ndimage.label(ndimage.binary_dilation(mask, structure=np.ones((3, 3), bool)), structure=np.ones((3, 3), bool))
    by_label: dict[int, set] = {}
    for p in pix:
        by_label.setdefault(int(labels[p]), set()).add(p)
    for comp in by_label.values():
        rest = set(comp)
        guard = 0
        while len(rest) >= min_px and guard < 12:
            guard += 1
            path = _longest_path(rest)
            if len(path) >= min_px:
                lines.append(_measure(path, mpp, extent, brk, slope, Zs, side))
            # drop the path and its neighbourhood, keep going with what is left
            gone = set()
            for (r, c) in path:
                for dr in range(-1, 2):
                    for dc in range(-1, 2):
                        gone.add((r + dr, c + dc))
            rest = {p for p in rest if p not in gone}
    lines = [ln for ln in lines if ln["length_m"] >= min_length_m]
    lines.sort(key=lambda ln: -ln["length_m"])
    return {"lines": lines[:max_lines], "cells": n_cells, "total": len(lines), "probe_m": round(probe, 1)}


def _measure(path: list[tuple], mpp: float, extent: float, brk: np.ndarray, slope: np.ndarray, Zs: np.ndarray, side_m: float) -> dict:
    P = np.array(path, dtype=np.float64)  # (row, col)
    # a little smoothing of the staircase before simplifying
    if len(P) >= 5:
        k = 2
        Pp = np.pad(P, ((k, k), (0, 0)), mode="edge")
        P = np.stack([np.convolve(Pp[:, i], np.ones(2 * k + 1) / (2 * k + 1), mode="valid") for i in (0, 1)], axis=1)
    xy = np.stack([P[:, 1] * mpp, extent - P[:, 0] * mpp], axis=1)
    xy_s = _simplify(xy, max(mpp * 0.75, 1.0))
    seg = np.hypot(*np.diff(xy, axis=0).T)
    length = float(seg.sum())
    t = np.gradient(xy, axis=0)
    tl = np.hypot(t[:, 0], t[:, 1])
    tl[tl == 0] = 1.0
    t = t / tl[:, None]
    left = np.stack([-t[:, 1], t[:, 0]], axis=1)  # world, y up: the left of the direction of travel

    def slope_at(sign: float) -> float:
        q = xy + sign * side_m * left
        col = q[:, 0] / mpp
        row = (extent - q[:, 1]) / mpp
        v = ndimage.map_coordinates(slope, [row, col], order=1, mode="nearest")
        return float(np.median(v))

    rc = np.round(P).astype(int)
    rc[:, 0] = np.clip(rc[:, 0], 0, brk.shape[0] - 1)
    rc[:, 1] = np.clip(rc[:, 1], 0, brk.shape[1] - 1)
    return {"points": [[round(float(x), 1), round(float(y), 1)] for x, y in xy_s], "length_m": round(length, 1), "break_deg": round(float(brk[rc[:, 0], rc[:, 1]].mean()), 1),
            "slope_left_deg": round(slope_at(1.0), 1), "slope_right_deg": round(slope_at(-1.0), 1), "height_m": round(float(Zs[rc[:, 0], rc[:, 1]].mean()), 1), "vertices": int(len(xy_s))}
