"""Layer type `land` (v7 phase E, the design notes items 1 and 7): ground from procedural noise, over the whole map or a polygon, with no Island layer needed.

For a valley, a range, or a tile of a larger world. `noise` picks the character of the fill:

  fbm       smooth rolling ground (fractal value noise)
  ridged    sharp crests and soft hollows
  billowy   rounded humps and sharp creases
  cellular  bumps of about `wavelength_m` across (distance to the nearest of jittered points)
  warped    fbm whose coordinates are pushed around by another fbm (`warp_m`), so it twists

    set   the ground becomes sea level + base_m + amplitude_m x noise (the layers below are replaced inside the area)
    add   amplitude_m x noise is added to the ground

`edge` is what the MAP EDGE does (the polygon's own edge is `feather_m`): open = the terrain runs off the edge unchanged; fade = it eases to `edge_height_m`
above the sea over `edge_m`; sea = it falls to `edge_depth_m` below the sea over `edge_m`, so the map is an island of terrain in water. The noise is anchored to world
coordinates, so a tile cut from a bigger map matches its neighbours.
"""

from __future__ import annotations

import numpy as np

from ridgelifter.fills import _fbm
from ridgelifter.geom import Grid
from ridgelifter.kernel import LayerResult, ModelError
from ridgelifter.layers.paint import footprint_weight
from ridgelifter.model import normalise_shape
from ridgelifter.profiles import smoothstep
from ridgelifter import inert as INERT
from ridgelifter.registry import LayerType, fld, register
from ridgelifter.validate import _num

NOISES = ("fbm", "ridged", "billowy", "cellular", "warped")
EDGES = ("open", "fade", "sea")


def _hash(ix: np.ndarray, iy: np.ndarray, seed: int, salt: int) -> np.ndarray:
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + (seed + salt) * 2246822519) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF) / float(0xFFFFFF)


def _cellular(X: np.ndarray, Y: np.ndarray, wavelength_m: float, seed: int) -> np.ndarray:
    """Distance to the nearest of one jittered point per cell, scaled to about [-1, 1] (a point is the top of a bump)."""
    u, v = X / wavelength_m, Y / wavelength_m
    iu, iv = np.floor(u), np.floor(v)
    best = np.full(X.shape, 4.0)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            cu, cv = iu + di, iv + dj
            pu = cu + _hash(cu, cv, seed, 11)
            pv = cv + _hash(cu, cv, seed, 29)
            best = np.minimum(best, (u - pu) ** 2 + (v - pv) ** 2)
    return np.clip(1.0 - 2.0 * np.sqrt(best) / 0.9, -1.0, 1.0)


def noise_field(kind: str, X: np.ndarray, Y: np.ndarray, wavelength_m: float, octaves: int, seed: int, warp_m: float = 0.0) -> np.ndarray:
    """A field in about [-1, 1], world-anchored."""
    if kind == "cellular":
        return _cellular(X, Y, wavelength_m, seed)
    if kind == "warped":
        wx = _fbm(X + 1731.0, Y - 911.0, wavelength_m * 1.7, seed + 101, 3)
        wy = _fbm(X - 4057.0, Y + 233.0, wavelength_m * 1.7, seed + 202, 3)
        n = _fbm(X + warp_m * wx, Y + warp_m * wy, wavelength_m, seed, octaves)
    else:
        n = _fbm(X, Y, wavelength_m, seed, octaves)
    n = np.clip(n, -1.0, 1.0)
    if kind == "ridged":
        return np.clip(1.0 - 3.2 * np.abs(n), -1.0, 1.0)
    if kind == "billowy":
        return np.clip(3.2 * np.abs(n) - 1.0, -1.0, 1.0)
    return n


def edge_factor(grid: Grid, rows: slice, cols: slice, edge_m: float) -> np.ndarray:
    """0 at the map edge, 1 `edge_m` inside it (smooth)."""
    xs, ys = grid.xs(cols.start, cols.stop), grid.ys(rows.start, rows.stop)
    d = np.minimum(np.minimum(xs, grid.extent - xs)[None, :], np.minimum(ys, grid.extent - ys)[:, None])
    return smoothstep(np.clip(d / max(edge_m, 1e-6), 0.0, 1.0)).astype(np.float32)


def eval_land(project, layer: dict, H_before: np.ndarray, grid: Grid, seed: int, results: list) -> LayerResult:
    res, mpp = grid.resolution, grid.mpp
    sea = float(project.world["sea_level_m"])
    info: dict = {"rule": "land", "noise": layer["noise"], "mode": layer["mode"], "edge": layer["edge"]}
    shim = {"id": layer["id"], "shape": layer["shape"], "strokes": [], "feather_m": layer["feather_m"]}
    w0, crop, finfo = footprint_weight(project, shim, grid)
    info.update(finfo)
    if w0 is None:
        rows, cols, w = slice(0, res), slice(0, res), np.ones((res, res), np.float32)
        crop = (0, res, 0, res)
    else:
        if crop is None or not (w0 > 0).any():
            info["problem"] = "the polygon covers nothing"
            return LayerResult(layer["id"], layer["name"], "land", H_before, None, None, None, None, None, info)
        rows, cols, w = slice(crop[0], crop[1]), slice(crop[2], crop[3]), w0
    X = grid.xs(cols.start, cols.stop)[None, :]
    Y = grid.ys(rows.start, rows.stop)[:, None]
    Xg, Yg = np.broadcast_arrays(X, Y)
    n = noise_field(layer["noise"], Xg, Yg, layer["wavelength_m"], layer["octaves"], int(project.world["seed"]) + layer["seed_offset"], layer["warp_m"])
    Hb = H_before[rows, cols].astype(np.float64)
    land = (sea + layer["base_m"] + layer["amplitude_m"] * n) if layer["mode"] == "set" else (Hb + layer["amplitude_m"] * n)
    if layer["edge"] != "open":
        t = edge_factor(grid, rows, cols, layer["edge_m"])
        target = sea + layer["edge_height_m"] if layer["edge"] == "fade" else sea - layer["edge_depth_m"]
        land = target + (land - target) * t
    H = H_before.copy()
    H[rows, cols] = (Hb + w * (land - Hb)).astype(np.float32)
    info.update({"min_m": round(float(H[rows, cols].min()), 1), "max_m": round(float(H[rows, cols].max()), 1), "area_km2": round(float((w > 0.01).sum()) * mpp * mpp / 1e6, 3)})
    return LayerResult(layer["id"], layer["name"], "land", H, None, crop, w > 0.5, w.astype(np.float32), None, info)


def _defaults() -> dict:
    return {
        "shape": {"kind": "polygon", "points": [], "holes": []},
        "feather_m": 200.0,
        "noise": "fbm",
        "mode": "set",
        "base_m": 120.0,
        "amplitude_m": 80.0,
        "wavelength_m": 1500.0,
        "octaves": 5,
        "warp_m": 600.0,
        "seed_offset": 0,
        "edge": "open",
        "edge_m": 800.0,
        "edge_height_m": 15.0,
        "edge_depth_m": 40.0,
        "noise_scale": 1.0,
        "erosion_scale": 1.0,
        "props": {},
    }


FIELDS = {
    "shape": fld("empty = the whole map"),
    "feather_m": fld("the polygon's edge fades over this", units='m'),
    "noise": fld("the kind of noise the ground is made of", values={"fbm": "smooth rolling noise", "ridged": "sharp crests and soft hollows", "billowy": "rounded humps and sharp creases", "cellular": "bumps about wavelength_m across", "warped": "fbm whose coordinates are pushed around by another fbm (warp_m), so it twists"}),
    "mode": fld("how the noise meets the ground below", values={"set": "the ground is sea level + base_m + the noise (anything below is replaced)", "add": "the noise is added to the ground below"}, related=['base_m', 'amplitude_m']),
    "base_m": fld("mean height above sea level (mode set)", units='m'),
    "amplitude_m": fld("noise of +-1 is this many metres", units='m'),
    "wavelength_m": fld("the largest feature", units='m'),
    "octaves": fld("number of noise layers added together (more = finer detail, slower)", range=(1.0, 10.0)),
    "warp_m": fld("warped: how far coordinates are pushed", units='m'),
    "seed_offset": fld("added to the world seed for this layer's noise, so two Land layers differ", range=(0.0, 1000000.0)),
    "edge": fld("what the MAP edge does", values={"open": "the ground simply continues to the map edge", "fade": "the ground settles to edge_height_m over edge_m at the map edge", "sea": "the ground falls to edge_depth_m below sea over edge_m, so the map ends in water"}, related=['edge_m', 'edge_height_m', 'edge_depth_m']),
    "edge_m": fld("width of the fade or the fall to the sea", units='m'),
    "edge_height_m": fld("fade: height above the sea at the edge", units='m'),
    "edge_depth_m": fld("sea: depth below the sea at the edge", units='m'),
    "noise_scale": fld("multiplies the detail noise on this ground (0 = none, 1 = the world setting)"),
    "erosion_scale": fld("multiplies the droplet erosion on this ground (0 = none, 1 = the world setting)"),
    "props": fld("free-form extras; unused by the engine"),
}


def _normalise(d: dict, layer: dict) -> None:
    d["shape"] = normalise_shape(d["shape"])
    if d["noise"] not in NOISES:
        raise ModelError(f"noise must be one of {list(NOISES)}")
    if d["mode"] not in ("set", "add"):
        raise ModelError("mode must be 'set' or 'add'")
    if d["edge"] not in EDGES:
        raise ModelError(f"edge must be one of {list(EDGES)}")
    for k, lo, hi in (("feather_m", 0.0, 100000.0), ("base_m", -2000.0, 10000.0), ("amplitude_m", 0.0, 5000.0), ("wavelength_m", 20.0, 200000.0), ("warp_m", 0.0, 100000.0),
                      ("edge_m", 1.0, 200000.0), ("edge_height_m", -2000.0, 10000.0), ("edge_depth_m", 0.0, 5000.0), ("noise_scale", 0.0, 20.0), ("erosion_scale", 0.0, 20.0)):
        d[k] = _num(d, k, lo, hi)
    d["octaves"] = int(_num(d, "octaves", 1, 10))
    d["seed_offset"] = int(_num(d, "seed_offset", 0, 1000000))


def _evaluate(ctx, layer):
    return eval_land(ctx.project, layer, ctx.H_before, ctx.grid, ctx.seed, ctx.results)


from ridgelifter.layers.shape_items import VERTICES as _VERTICES  # noqa: E402

register(LayerType("land", _evaluate, defaults=_defaults, local=lambda l: l["shape"]["kind"] not in ("cell", "derived"), fields=FIELDS, inert=INERT.land, normalise=_normalise, items={"vertices": _VERTICES}))
