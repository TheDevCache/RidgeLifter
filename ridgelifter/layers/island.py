"""Layer type `island`: the base land mass with its coast profiles. Moved out of compose.py in v6.2 R2."""

from __future__ import annotations

import numpy as np

from ridgelifter import profiles as P
from ridgelifter.edgeprofile import _edge_groups
from ridgelifter.geom import Grid
from ridgelifter.geom import rasterise
from ridgelifter.geom import resolve_shape
from ridgelifter.kernel import LayerResult
from ridgelifter.model import Project
from ridgelifter.compose import _crop, _noise
from ridgelifter.layers.zone import _fill_offset, _group_weights
from ridgelifter import inert as INERT
from ridgelifter.registry import LayerType, fld, register


def _eval_island(project: Project, layer: dict, grid: Grid, seed: int) -> LayerResult:
    res = grid.resolution
    sea = project.world["sea_level_m"]
    rs = resolve_shape(project, layer)
    coast = layer["coast"]
    groups, gmap = _edge_groups(coast, rs.n_edges)
    deep_probe = P.coast_height(groups[0], np.zeros((1,), np.float32), np.full((1,), 1e7, np.float32), np.zeros((1,), np.float32), sea, None)[0]
    H = np.full((res, res), deep_probe, dtype=np.float32)
    info: dict = {"rule": "base", "n_edge_profiles": len(groups)}
    if rs.empty:
        info["problem"] = rs.problem
        return LayerResult(layer["id"], layer["name"], "island", H, rs, info=info)
    margin = max(P.coast_extent_m(g) for g in groups) + coast["corner_radius_m"] * 3
    win = rasterise(rs, grid, margin)
    if win is None:
        info["problem"] = "the island is outside the map"
        return LayerResult(layer["id"], layer["name"], "island", H, rs, info=info)
    rsl, csl, wsl = _crop(win, res)
    if rsl.stop <= rsl.start or csl.stop <= csl.start:
        info["problem"] = "the island is outside the map"
        return LayerResult(layer["id"], layer["name"], "island", H, rs, info=info)
    d_in, d_out, inside, eid = (a[wsl] for a in (win.d_in, win.d_out, win.inside, win.edge_id))
    X = grid.xs(csl.start, csl.stop)[None, :]
    Y = grid.ys(rsl.start, rsl.stop)[:, None]
    Xg, Yg = np.broadcast_arrays(X, Y)
    fill = layer["fill"]
    top = np.full(d_in.shape, layer["base_height_m"], dtype=np.float32) + _fill_offset(fill, d_in, float(win.d_in.max()), inside, Xg, Yg, rs, grid, seed, info)
    rock_nz = None
    if any(g["type"] == "rocky" for g in groups):
        wl = min(g.get("wavelength_m", 120.0) for g in groups if g["type"] == "rocky")
        rock_nz = _noise(Xg, Yg, wl, seed + 17)
    W = _group_weights(eid, gmap, len(groups), coast["corner_radius_m"] / grid.mpp)
    out = np.zeros(d_in.shape, dtype=np.float32)
    for g, wgt in zip(groups, W):
        if not wgt.any():
            continue
        out += wgt * P.coast_height(g, d_in, d_out, top, sea, rock_nz)
    H[rsl, csl] = out
    info.update({"area_km2": round(rs.geom.area / 1e6, 3), "land_percent": round(float((H > sea).mean()) * 100, 2)})
    alpha = np.ones(out.shape, dtype=np.float32)
    # what the finishing pass needs to keep noise and erosion off sea cliffs (the v2 "protect" layers)
    cw = np.zeros(out.shape, dtype=np.float32)
    prot = np.zeros(out.shape, dtype=np.float32)
    beach = np.zeros(out.shape, dtype=np.float32)
    for g, wgt in zip(groups, W):
        if g["type"] not in ("cliff_plunge", "cliff_beach"):
            continue
        cw += wgt
        band_in = 60.0 if g["type"] == "cliff_plunge" else float(g["beach_width_m"]) + 140.0
        face = ((d_out < 60.0) | ((d_in > 0) & (d_in < band_in))).astype(np.float32)
        prot = np.maximum(prot, wgt * face)
        if g["type"] == "cliff_beach":
            beach = np.maximum(beach, wgt * ((d_in > 0) & (d_in <= float(g["beach_width_m"]))))
    extras = {}
    if cw.any():
        extras = {"cliff_weight": np.clip(cw, 0, 1).astype(np.float16), "protect": prot.astype(np.float16), "cliff_face": prot.astype(np.float16), "beach_strip": beach.astype(np.float16)}
    return LayerResult(layer["id"], layer["name"], "island", H, rs, (rsl.start, rsl.stop, csl.start, csl.stop), inside.copy(), alpha, top.astype(np.float32), info, extras=extras)


def _evaluate(ctx, layer):
    return _eval_island(ctx.project, layer, ctx.grid, ctx.seed)


# --- validation and defaults (moved out of model.py in v6.2 R2) ---

from ridgelifter.validate import _num
from ridgelifter.model import _normalise_edges, normalise_fill, normalise_shape


def _defaults() -> dict:
    return {
                "shape": {"kind": "polygon", "points": [], "holes": []},
                "base_height_m": 40.0,
                "fill": {"type": "flat", "roughness_m": 0.0, "wavelength_m": 400.0},
                "coast": {
                    "default": {"type": "beach"},
                    "overrides": [],
                    "corner_radius_m": 300.0,
                },
            }


FIELDS = {
    "shape": fld("the coastline: {kind: polygon | spline, points: [[x, y], ...] in world metres, holes}"),
    "base_height_m": fld("the island's plain height above sea level, before fills, zones and noise", units='m', range=(-2000.0, 10000.0)),
    "fill": fld("the island's own relief: {type: flat | dome | terraces | mountain | hills, ...} with the fields of that type (see schema fills)"),
    "coast": fld("the coast profile per edge: {default: {type: beach | ...}, overrides: [...], corner_radius_m}; see schema coast_profiles"),
}



def _normalise(d: dict, layer: dict) -> None:
    """Validate and complete `d` in place (`layer` is what the caller passed in, before defaults)."""
    d["shape"] = normalise_shape(d["shape"])
    d["fill"] = normalise_fill(d["fill"])
    d["base_height_m"] = _num(d, "base_height_m", -2000.0, 10000.0)
    d["coast"] = _normalise_edges(d["coast"], True, "coast.")
    if d["coast"]["corner_radius_m"] == 0.0 and "corner_radius_m" not in layer.get("coast", {}):
        d["coast"]["corner_radius_m"] = 300.0


from ridgelifter.layers.shape_items import VERTICES as _VERTICES  # noqa: E402

register(LayerType("island", _evaluate, defaults=_defaults, fields=FIELDS, inert=INERT.island, normalise=_normalise, items={"vertices": _VERTICES}, tools=('partition',), creates=('island',), group='Terrain'))
