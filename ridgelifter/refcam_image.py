"""Picture work that needs no solving: rendering a camera view, colour segmentation, mask outlines, edge strength (the design notes: split out of refcam.py)."""

from __future__ import annotations

import math
import numpy as np
from numba import njit
from scipy import ndimage
from ridgelifter.guide import contour_segments
from ridgelifter.refcam_types import Camera, RefError
from ridgelifter import render as R
from core.views import SURFACE_COLOURS, SURFACE_IDS, SURFACE_PALETTE, _height_colours


@njit(cache=True)
def _raster_wh(u, v, zc, ok, col, W, H, zbuf, img):
    n = u.shape[0]
    for i in range(n - 1):
        for j in range(n - 1):
            for t in range(2):
                if t == 0:
                    i0, j0, i1, j1, i2, j2 = i, j, i, j + 1, i + 1, j
                else:
                    i0, j0, i1, j1, i2, j2 = i, j + 1, i + 1, j + 1, i + 1, j
                if not (ok[i0, j0] and ok[i1, j1] and ok[i2, j2]):
                    continue
                x0 = u[i0, j0]
                y0 = v[i0, j0]
                x1 = u[i1, j1]
                y1 = v[i1, j1]
                x2 = u[i2, j2]
                y2 = v[i2, j2]
                xmin = min(x0, x1, x2)
                xmax = max(x0, x1, x2)
                ymin = min(y0, y1, y2)
                ymax = max(y0, y1, y2)
                if xmax < 0 or ymax < 0 or xmin > W - 1 or ymin > H - 1:
                    continue
                den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
                if abs(den) < 1e-12:
                    continue
                px0 = max(0, int(np.floor(xmin)))
                px1 = min(W - 1, int(np.ceil(xmax)))
                py0 = max(0, int(np.floor(ymin)))
                py1 = min(H - 1, int(np.ceil(ymax)))
                z0 = zc[i0, j0]
                z1 = zc[i1, j1]
                z2 = zc[i2, j2]
                for py in range(py0, py1 + 1):
                    for px in range(px0, px1 + 1):
                        fx = px + 0.0
                        fy = py + 0.0
                        w0 = ((y1 - y2) * (fx - x2) + (x2 - x1) * (fy - y2)) / den
                        w1 = ((y2 - y0) * (fx - x2) + (x0 - x2) * (fy - y2)) / den
                        w2 = 1.0 - w0 - w1
                        if w0 < -1e-4 or w1 < -1e-4 or w2 < -1e-4:
                            continue
                        z = w0 * z0 + w1 * z1 + w2 * z2
                        if z < zbuf[py, px]:
                            zbuf[py, px] = z
                            for c in range(3):
                                img[py, px, c] = w0 * col[i0, j0, c] + w1 * col[i1, j1, c] + w2 * col[i2, j2, c]


CAMERA_BASES = ("hillshade", "contours", "outlines")


def _contour_lines(h: np.ndarray, cell: float, interval_m: float) -> np.ndarray:
    """Mask of vertices that lie within about a cell of a contour line (a line of equal height every `interval_m`)."""
    gy, gx = np.gradient(h, cell)
    slope = np.maximum(np.hypot(gx, gy), 1e-3)
    off = np.abs(h - np.round(h / interval_m) * interval_m)
    return (off / slope) < cell * 0.6


def _coast_lines(h: np.ndarray, cell: float, sea: float) -> np.ndarray:
    """Segments (N x 4: x0, y0, x1, y1 metres) where the ground crosses sea level."""
    n = h.shape[0]
    return np.array(contour_segments(np.where(np.isfinite(h), h, sea - 1.0), float(sea) + 1e-3, cell, (n - 1) * cell), dtype=np.float64).reshape(-1, 4)


def _draw_lines(img: np.ndarray, zbuf: np.ndarray, cam: Camera, segs: np.ndarray, z: float, colour: tuple, cell: float, width: int = 2) -> None:
    """Draw 3D segments at height `z` with hidden-surface removal against the terrain's depth buffer."""
    if len(segs) == 0:
        return
    pts = []
    for t in np.linspace(0.0, 1.0, 5, endpoint=False):
        pts.append(np.c_[segs[:, 0] + (segs[:, 2] - segs[:, 0]) * t, segs[:, 1] + (segs[:, 3] - segs[:, 1]) * t])
    xy = np.vstack(pts)
    uv, d = cam.project(np.c_[xy, np.full(len(xy), z)])
    H, W = zbuf.shape
    ix, iy = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    for dx in range(-(width // 2), width - width // 2):
        for dy in range(-(width // 2), width - width // 2):
            px, py = ix + dx, iy + dy
            ok = (d > 0) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
            px, py, dd = px[ok], py[ok], d[ok]
            seen = dd <= zbuf[py, px] + max(2.0 * cell, 0.004 * float(np.median(dd) if len(dd) else 1.0))
            img[py[seen], px[seen]] = colour


def render_from_camera(project, ev, cam: Camera, size: int, colour: str = "surface", fin=None, max_cells: int = 1025, base: str | None = None, with_depth: bool = False, contour_m: float | None = None):
    """The terrain seen from `cam` at true vertical scale, (H x W x 3 uint8, coverage mask). `size` = the long side in pixels; the camera
    intrinsics scale with it, so the picture lines up with the reference at any size. base: None (the surface colours or `colour`), or
    'hillshade' (grey relief, water pale blue), 'contours' (hillshade with a line every contour_m metres of height) or 'outlines'
    (hillshade with the coast drawn as a bold line, hidden where a nearer hill is in front). with_depth also returns the depth
    buffer (H x W, inf where nothing was seen) and the scaled camera."""

    scale = size / max(cam.W, cam.H)
    W, H = max(8, int(round(cam.W * scale))), max(8, int(round(cam.H * scale)))
    c2 = Camera(cam.C, cam.R, cam.f * scale, W, H)
    ctx = R.v2_context(project, ev, fin)
    w = project.world
    mpp, sea = w["metres_per_pixel"], w["sea_level_m"]
    hfull = ctx.height
    res = hfull.shape[0]
    step = max(1, int(math.ceil(res / max_cells)))
    h = hfull[::step, ::step].astype(np.float64)
    n = h.shape[0]
    cell = mpp * step
    if base is not None and base not in CAMERA_BASES:
        raise RefError(f"base must be one of {list(CAMERA_BASES)} (or left out for the surface colours), got {base!r}")
    if base is not None:
        water = h <= sea
        col = np.where(water[..., None], np.array([170.0, 190.0, 215.0]), np.array([205.0, 205.0, 198.0]))
        if base == "contours":
            iv = float(contour_m) if contour_m else max(10.0, round((float(np.nanmax(h)) - sea) / 8.0, -1) or 10.0)
            col[_contour_lines(h, cell, iv) & ~water] = (150.0, 70.0, 20.0)
    elif colour == "height":
        col = _height_colours(h - sea).astype(np.float64)
        water = h <= sea
        col[water] = SURFACE_COLOURS["water"]
    else:
        sm = ctx.masks["surface"][::step, ::step]
        col = SURFACE_PALETTE[sm].astype(np.float64)
        water = sm == SURFACE_IDS["water"]
    ws_full = ctx.layers.get("water_surface") if getattr(ctx, "layers", None) else None
    if ws_full is not None:
        ws = ws_full[::step, ::step].astype(np.float64)
        h = np.where(water, np.where(np.isnan(ws), sea, ws), h)
    else:
        h = np.where(water, sea, h)
    gy, gx = np.gradient(h, cell)
    nx, ny, nz = -gx, gy, np.ones_like(gx)
    norm = np.sqrt(nx**2 + ny**2 + nz**2)
    L = np.array([-0.5, 0.6, 0.62])
    L /= np.linalg.norm(L)
    shade = 0.35 + 0.75 * np.clip((nx * L[0] + ny * L[1] + nz * L[2]) / norm, 0.0, 1.0)
    col = np.clip(col * shade[..., None], 0, 255)
    ext = (n - 1) * cell
    xs = np.arange(n) * cell
    X, Y = np.meshgrid(xs, ext - xs)  # row 0 is the north edge (y = extent)
    P = np.stack([X, Y, h], axis=-1).reshape(-1, 3)
    uv, z = c2.project(P)
    ok = (z > ext * 0.002).reshape(n, n)
    u, v = uv[:, 0].reshape(n, n), uv[:, 1].reshape(n, n)
    yy = np.linspace(0, 1, H)[:, None, None]
    img = ((1 - yy) * np.array([150, 190, 240]) + yy * np.array([225, 235, 245])) * np.ones((H, W, 3))
    zbuf = np.full((H, W), np.inf)
    _raster_wh(np.ascontiguousarray(u), np.ascontiguousarray(v), np.ascontiguousarray(z.reshape(n, n)), np.ascontiguousarray(ok), np.ascontiguousarray(col), W, H, zbuf, img)
    out = np.clip(img, 0, 255).astype(np.uint8)
    if base == "outlines":
        _draw_lines(out, zbuf, c2, _coast_lines(h, cell, sea), sea, (220, 30, 30), cell)
    if with_depth:
        return out, np.isfinite(zbuf), zbuf, c2
    return out, np.isfinite(zbuf)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def edge_strength(image: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    g = image[..., :3].astype(np.float64).mean(axis=-1) if image.ndim == 3 else image.astype(np.float64)
    g = ndimage.gaussian_filter(g, sigma)
    return np.hypot(ndimage.sobel(g, axis=1), ndimage.sobel(g, axis=0))
