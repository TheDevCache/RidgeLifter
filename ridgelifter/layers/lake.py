"""Lakes: a zone flagged `water` is a lake. Its outline is its WATERLINE.

The same three parts as a river, around the shoreline:

    basin     inside the outline: a shelf (`shelf_width_m` wide, sloping from the water to `shelf_depth_m`), then a drop-off at
              `dropoff_deg` down to `max_depth_m`, with a little world-seeded variation so the floor is not flat
    shore     outside the outline: a shelf `shore_height_m` above the water, `shore_width_m` wide, shaped like a river bank (per edge range)
    approach  from the shore up to the surrounding ground, faded into it

The level is `absolute`, `fill` (the lowest ground around the outline) or `outlet` (the water surface of a river node, which is
what lets a lake and the waterfall that drains it agree). The ground only ever gets cut. The water is the part of the outline
whose ground lies below the level (the finishing pass, `finish.lake_cells`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

import ridgelifter.layers.section as SEC
from ridgelifter import profiles as P
from ridgelifter.kernel import ModelError
from ridgelifter.layers.network import build as build_network
from ridgelifter.model import normalise_edge_ids
from ridgelifter.validate import _num

LEVELS = ("fill", "absolute", "outlet")
_RANGE = {"shelf_width_m": (0.0, 100000.0), "shelf_depth_m": (0.0, 1000.0), "dropoff_deg": (5.0, 85.0), "max_depth_m": (0.1, 5000.0), "variation": (0.0, 1.0),
          "shore_width_m": (0.0, 100000.0), "shore_height_m": (0.0, 200.0), "approach_width_m": (0.0, 100000.0), "approach_deg": (5.0, 89.0), "approach_fade_m": (0.0, 100000.0)}
_OVERRIDE_KEYS = ("shore_width_m", "shore_height_m", "shore_shape", "approach_width_m", "approach_deg", "approach_shape", "approach_fade_m")
OUTLET_SPREAD_M = 0.5  # outlets whose water stands more than this above the lowest one are reported
_LAKE_WALL_DEG = 60.0  # a shore that is not a beach stands this steeply out of the water


def lake_defaults() -> dict:
    return {"kind": "lake", "level": "fill", "level_m": None, "shelf_width_m": 20.0, "shelf_depth_m": 2.0, "dropoff_deg": 30.0, "max_depth_m": 12.0, "variation": 0.25,
            "shore_width_m": 12.0, "shore_height_m": 1.0, "shore_shape": "beach", "approach_width_m": 60.0, "approach_deg": None, "approach_shape": "smooth", "approach_fade_m": 60.0,
            "shore_overrides": [], "outlets": []}


def _check(key: str, v: Any, where: str):
    if key in ("shore_shape", "approach_shape"):
        names = SEC.BANK_SHAPES if key == "shore_shape" else SEC.APPROACH_SHAPES
        if v not in names:
            raise ModelError(f"{where}{key} must be one of {list(names)}, got {v!r}")
        return v
    lo, hi = _RANGE[key]
    return _num({key: v}, key, lo, hi, where)


def normalise_water(w: Any) -> dict | None:
    """A zone's lake flag, complete with defaults. None: not a lake."""
    if w is None:
        return None
    allowed = {*lake_defaults(), "outlet"}  # `outlet` is the one-item shorthand of `outlets`
    if not isinstance(w, dict) or set(w) - allowed:
        raise ModelError(f"water must be null or a lake: {sorted(allowed)}; got {sorted(set(w) - allowed) if isinstance(w, dict) else type(w).__name__} that it does not have")
    if w.get("kind", "lake") != "lake":
        raise ModelError("water.kind must be 'lake'")
    level = w.get("level", "fill")
    if level not in LEVELS:
        raise ModelError("water.level must be 'fill' (the water stands at the lowest ground around the outline), 'absolute' (level_m metres above sea level) or 'outlet' (the water surface of a river / canyon node: outlet {layer, node})")
    out = {**lake_defaults(), "level": level}
    for k in _RANGE:
        v = w.get(k, out[k])
        out[k] = None if (k == "approach_deg" and v is None) else _check(k, v, "water.")
    for k in ("shore_shape", "approach_shape"):
        out[k] = _check(k, w.get(k, out[k]), "water.")
    outs = []
    if w.get("outlet") is not None:
        outs.append(w["outlet"])
    if w.get("outlets") is not None:
        if not isinstance(w["outlets"], list):
            raise ModelError("water.outlets must be a list of {\"layer\": name or id, \"node\": node id}")
        outs.extend(w["outlets"])
    out["outlets"] = []
    for i, o in enumerate(outs):
        if not isinstance(o, dict) or set(o) != {"layer", "node"} or not all(isinstance(o[k], str) for k in o):
            raise ModelError(f"water.outlets[{i}] must be {{\"layer\": name or id, \"node\": node id}}, got {o!r}")
        if {"layer": o["layer"], "node": o["node"]} not in out["outlets"]:
            out["outlets"].append({"layer": o["layer"], "node": o["node"]})
    if level == "outlet" and not out["outlets"]:
        raise ModelError("water.level 'outlet' needs outlets [{\"layer\": name or id, \"node\": node id}, ...] (or outlet {layer, node} for one)")
    if level == "absolute":
        if w.get("level_m") is None:
            raise ModelError("water.level 'absolute' needs level_m (metres above sea level)")
        out["level_m"] = _num(w, "level_m", -10000.0, 10000.0, "water.")
    ovs = w.get("shore_overrides", [])
    if not isinstance(ovs, list):
        raise ModelError("water.shore_overrides must be a list of {edges: [...], shore_width_m?, shore_height_m?, shore_shape?, approach_width_m?, approach_deg?, approach_shape?, approach_fade_m?}")
    out["shore_overrides"] = []
    for i, ov in enumerate(ovs):
        if not isinstance(ov, dict) or "edges" not in ov or set(ov) - {"edges", *_OVERRIDE_KEYS}:
            raise ModelError(f"water.shore_overrides[{i}] needs edges and may set {list(_OVERRIDE_KEYS)}")
        item = {"edges": normalise_edge_ids(ov["edges"], f"water.shore_overrides[{i}].edges")}
        item.update({k: _check(k, ov[k], f"water.shore_overrides[{i}].") for k in _OVERRIDE_KEYS if ov.get(k) is not None})
        out["shore_overrides"].append(item)
    return out


def reach(w: dict | None) -> float:
    """How far outside the outline a lake changes the ground (the zone's window margin)."""
    if not w:
        return 0.0
    sets = [w, *w["shore_overrides"]]
    r = 0.0
    for s in sets:
        sw = s.get("shore_width_m", w["shore_width_m"]) * 1.8 + s.get("shore_height_m", w["shore_height_m"]) * 1.4
        app = SEC.APPROACH_DEG_MAX_M if (s.get("approach_deg", w["approach_deg"]) is not None) else s.get("approach_width_m", w["approach_width_m"])
        r = max(r, sw + app + s.get("approach_fade_m", w["approach_fade_m"]))
    return r + 4.0


def basin_depth(s: np.ndarray, w: dict, vary: np.ndarray) -> np.ndarray:
    """How far below the water the floor lies at s metres inside the outline: a gentle shelf, then a drop-off to the deep floor. `vary` (about -1..1) roughens the deep part."""
    sw = max(float(w["shelf_width_m"]), 1e-6)
    sd, md = min(float(w["shelf_depth_m"]), float(w["max_depth_m"])), float(w["max_depth_m"])
    tan = np.tan(np.radians(w["dropoff_deg"]))
    run = max(md - sd, 0.0) / tan
    depth = np.where(s <= sw, sd * s / sw, sd + (s - sw) * tan)
    depth = np.minimum(depth, md)
    deep = P.smoothstep(np.clip((s - sw) / max(run, 1.0), 0.0, 1.0))
    return np.maximum(depth * (1.0 + float(w["variation"]) * vary * deep), 0.0)


def river_data(project, results: list, k: int, ref: str, H_before, grid):
    """(the river's NetData, a problem) for the network layer `ref` (name or id) as seen by the lake at index k. A river below the lake is read from its result; one ABOVE it
    is built here on the ground the lake sees, which is what it would have been had it sat below, so the lake's level does not depend on which of the two is higher."""
    for j, lay in enumerate(project.layers):
        if lay["type"] != "network" or (lay["name"] != ref and lay["id"] != ref):
            continue
        if j < k:
            nd = results[j].data.get("net") if results[j].data else None
            return nd, (None if nd is not None else f"the outlet river {lay['name']!r} has no water surface (is the river drawn?)")
        if not lay["links"] or lay["kind"] == "path":
            return None, f"the outlet {lay['name']!r} is not a drawn river or canyon"
        return build_network(project, lay, k, H_before, results[:k], grid), None
    return None, f"no network layer {ref!r}"


def outlet_levels(project, results: list, k: int, outlets: list, H_before, grid) -> tuple[list[dict], list[str]]:
    """([{layer, node, level_m}] the outlets that have a water surface, [what is wrong with the others])."""
    got, problems = [], []
    for o in outlets:
        nd, problem = river_data(project, results, k, o["layer"], H_before, grid)
        if nd is not None and o["node"] in nd.node_water:
            got.append({"layer": o["layer"], "node": o["node"], "level_m": float(nd.node_water[o["node"]])})
        else:
            problems.append(problem or f"node {o['node']!r} of {o['layer']!r} has no water surface (is the river drawn?)")
    return got, problems


def outlet_mask(project, results: list, k: int, outlets: list, H_before, grid, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """True where the points (X, Y) lie in the channel or on the banks of a declared outlet river: where the lake is supposed to drain, so it is not a spill."""
    from scipy.spatial import cKDTree

    hit = np.zeros(X.shape, dtype=bool)
    for ref in sorted({o["layer"] for o in outlets}):
        nd, _ = river_data(project, results, k, ref, H_before, grid)
        if nd is None or nd.n == 0:
            continue
        reach = nd.hw + nd.bank + 2.0 * grid.mpp  # the channel and the widest bank, with a little over
        d, i = cKDTree(np.column_stack([nd.X, nd.Y])).query(np.column_stack([X, Y]))
        hit |= d <= reach[i]
    return hit


def level_of(w: dict, project, results: list, k: int, Hb: np.ndarray, inside: np.ndarray, d_out: np.ndarray, mpp: float, info: dict, H_before=None, grid=None, Xg=None, Yg=None) -> float:
    sea = project.world["sea_level_m"]
    if w["level"] == "absolute":
        return sea + float(w["level_m"])
    if w["level"] == "outlet":
        got, problems = outlet_levels(project, results, k, w["outlets"], H_before, grid)
        if got:
            lvl = min(g["level_m"] for g in got)
            higher = [{**g, "above_by_m": round(g["level_m"] - lvl, 2)} for g in got if g["level_m"] - lvl > OUTLET_SPREAD_M]
            if higher:
                info["outlets_higher"] = higher
            if problems:
                info["outlet_problem"] = "; ".join(problems)
            return lvl
        info["outlet_problem"] = "; ".join(problems)
    ring = (~inside) & (d_out <= 1.6 * mpp)
    if w["outlets"] and ring.any() and Xg is not None:  # an outlet is not a spill: the river's own channel across the rim does not set where the water stands
        ry, rx = np.nonzero(ring)
        off = outlet_mask(project, results, k, w["outlets"], H_before, grid, Xg[ry, rx], Yg[ry, rx])
        if off.any() and not off.all():
            ring[ry[off], rx[off]] = False
    src = Hb[ring] if ring.any() else Hb[inside]
    return max(float(src.min()), sea) if src.size else sea


def _side_arrays(w: dict, eid: np.ndarray) -> dict:
    """The shore and approach settings at each cell, from the lake and its per-edge overrides."""
    out = {k: np.full(eid.shape, w[k] if w[k] is not None else np.nan, dtype=float) for k in ("shore_width_m", "shore_height_m", "approach_width_m", "approach_deg", "approach_fade_m")}
    out["shore_shape"] = np.full(eid.shape, SEC.BANK_SHAPES.index(w["shore_shape"]), dtype=int)
    out["approach_shape"] = np.full(eid.shape, SEC.APPROACH_SHAPES.index(w["approach_shape"]), dtype=int)
    for ov in w["shore_overrides"]:
        hit = np.isin(eid, ov["edges"])
        for k, v in ov.items():
            if k == "edges":
                continue
            out[k] = np.where(hit, SEC.BANK_SHAPES.index(v) if k == "shore_shape" else SEC.APPROACH_SHAPES.index(v) if k == "approach_shape" else v, out[k])
    return out


def surface(w: dict, level: float, inside: np.ndarray, d_in: np.ndarray, d_out: np.ndarray, eid: np.ndarray, Hb: np.ndarray, Xg: np.ndarray, Yg: np.ndarray, grid, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(the ground after the lake is cut, the lake's own surface S) over the window. Only ever cuts."""
    h0 = Hb.astype(np.float64)
    vary = SEC.smooth_noise(Xg + 137.0 * (seed % 97), Yg - 71.0 * (seed % 89), 8.0)
    S = np.where(inside, level - basin_depth(d_in, w, vary), np.nan)
    res = np.where(inside, np.minimum(h0, S), h0)
    oy, ox = np.nonzero(~inside & (d_out <= reach(w)))
    if len(oy) == 0:
        return res, S
    _, (ir, ic) = ndimage.distance_transform_edt(~inside, return_indices=True)
    dx, dy = Xg[oy, ox] - Xg[ir[oy, ox], ic[oy, ox]], Yg[oy, ox] - Yg[ir[oy, ox], ic[oy, ox]]
    n = np.maximum(np.hypot(dx, dy), 1e-9)
    ux, uy = dx / n, dy / n
    x = d_out[oy, ox]
    sx, sy = Xg[oy, ox] - ux * x, Yg[oy, ox] - uy * x  # the point of the outline this cell looks back to
    gy_, gx_ = np.gradient(h0, grid.mpp)
    slope = np.hypot(gx_, gy_)
    ground_at = lambda dist: SEC.ground_along(h0, Xg, Yg, grid, sx, sy, ux, uy, dist)  # noqa: E731
    steep_at = lambda dist: SEC.ground_along(slope, Xg, Yg, grid, sx, sy, ux, uy, dist)  # noqa: E731
    a = {k: v[oy, ox] for k, v in _side_arrays(w, eid).items()}
    wall = np.full(len(oy), _LAKE_WALL_DEG)
    S_out, ext, end, h1, g_end, base = SEC.outside_profile(x, np.full(len(oy), level), (a["shore_shape"], a["shore_width_m"], a["shore_height_m"], wall), (a["approach_shape"], a["approach_width_m"], a["approach_deg"]),
                                                          ground_at, steep_at, np.zeros(len(oy)), Xg[oy, ox], Yg[oy, ox])
    res[oy, ox] = SEC.fade_cut(h0[oy, ox], S_out, ext, a["approach_fade_m"])
    S[oy, ox] = S_out
    return res, S
