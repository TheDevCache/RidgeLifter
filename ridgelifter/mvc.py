""": zone vertex heights by mean value coordinates (Floater 2003): exact at each vertex, linear along each edge, smooth inside."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

MAX_CHUNK_BYTES = 64 * 1024 * 1024


def mean_value_field(poly: np.ndarray, vals: np.ndarray, X: np.ndarray, Y: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """The interpolant of `vals` (one per polygon vertex) over the pixels where `inside` is True; outside pixels take the value of the nearest
    inside pixel (the zone's edge profile reads the top there). A window with no inside pixel returns the mean of `vals`."""
    out = np.full(X.shape, float(np.mean(vals)), dtype=np.float64)
    if not inside.any():
        return out.astype(np.float32)
    poly = np.asarray(poly, dtype=np.float64)
    vals = np.asarray(vals, dtype=np.float64)
    n = len(poly)
    x = X[inside].astype(np.float64)
    y = Y[inside].astype(np.float64)
    area2 = float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]))
    sign = 1.0 if area2 >= 0 else -1.0
    # v7.3 A1: about ten (vertices x cells) float64 arrays are alive at once, 1.2 GiB each for 111 vertices on a 4033 map: work through the cells in chunks of about 64 MB per array set.
    # float64 stays inside the loop (the weights subtract nearly equal numbers near an edge); the result is the same as the unchunked arithmetic, cell by cell.
    step = max(1, MAX_CHUNK_BYTES // (n * 8 * 10))
    val = np.empty(len(x), dtype=np.float64)
    for i0 in range(0, len(x), step):
        xc, yc = x[i0:i0 + step], y[i0:i0 + step]
        sx = poly[:, 0][:, None] - xc[None, :]  # (n, chunk)
        sy = poly[:, 1][:, None] - yc[None, :]
        r = np.hypot(sx, sy)
        r = np.maximum(r, 1e-9)
        nx, ny = np.roll(sx, -1, axis=0), np.roll(sy, -1, axis=0)
        nr = np.roll(r, -1, axis=0)
        cross = (sx * ny - sy * nx) * sign
        dot = sx * nx + sy * ny
        t = cross / np.maximum(r * nr + dot, 1e-12)  # tan(angle_i / 2), the angle seen under edge i
        w = (np.roll(t, 1, axis=0) + t) / r
        wsum = w.sum(axis=0)
        wsum = np.where(np.abs(wsum) < 1e-12, 1e-12, wsum)
        val[i0:i0 + step] = (w * vals[:, None]).sum(axis=0) / wsum
    out[inside] = np.clip(val, vals.min(), vals.max())  # a concave outline can overshoot slightly: never beyond the vertex heights
    if not inside.all():
        _, (ri, ci) = ndimage.distance_transform_edt(~inside, return_indices=True)
        out = out[ri, ci]
    return out.astype(np.float32)
