"""Relief stamps (v7 phase E8): a source placed more than once. Each placement moves the source's data area (its anchor is the centre of where the source has data) to
(x, y), turned by rotation_deg and enlarged by scale. With no placement the source stays where its own mesh / heightmap layer put it."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from ridgelifter import graph as G
from ridgelifter.kernel import ModelError
from ridgelifter.registry import ItemCtx, ItemList, pick, take
from ridgelifter.validate import _num

_FIELDS = {"x": "world position of the anchor, in `space` (norm or m)", "y": "likewise", "space": "norm or m (required)", "rotation_deg": "-360..360, turns the source (counter-clockwise seen from above; default 0)",
           "scale": "0.05..20, enlarges the source in plan (default 1); the heights follow the layer's own `scale`"}


def normalise_placement(p: dict, i: int) -> dict:
    where = f"placements[{i}]."
    if not isinstance(p, dict) or "x" not in p or "y" not in p:
        raise ModelError(f"placements[{i}] needs x and y (world metres)")
    extra = set(p) - {"id", "x", "y", "rotation_deg", "scale"}
    if extra:
        raise ModelError(f"placements[{i}] has unknown field(s) {sorted(extra)}; it has id, x, y, rotation_deg, scale")
    return {"id": p.get("id") or f"p{i + 1}", "x": _num(p, "x", where=where), "y": _num(p, "y", where=where), "rotation_deg": _num({"rotation_deg": p.get("rotation_deg", 0.0)}, "rotation_deg", -360.0, 360.0, where),
            "scale": _num({"scale": p.get("scale", 1.0)}, "scale", 0.05, 20.0, where)}


def add_placement(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    a = take(item, "a Relief placement", ("x", "y"), ("space", "rotation_deg", "scale"))
    x, y = ctx.pts([[a["x"], a["y"]]], a.get("space", "norm"))[0]
    pid = G.next_id(lay["placements"], "p")
    lay["placements"].append({"id": pid, "x": x, "y": y, "rotation_deg": a.get("rotation_deg", 0.0), "scale": a.get("scale", 1.0)})
    ctx.renormalise(lay)
    return {"placement": pid, "layer": lay["name"]}


def update_placement(lay: dict, pid: str, changes: dict, ctx: ItemCtx) -> dict:
    a = take(changes, "a Relief placement", (), tuple(_FIELDS))
    p = pick(lay["placements"], pid, "placement")
    if "x" in a or "y" in a:
        x, y = ctx.pts([[a.get("x", p["x"]), a.get("y", p["y"])]], a.get("space", "m" if "space" not in a else a["space"]))[0]
        p["x"], p["y"] = x, y
    for k in ("rotation_deg", "scale"):
        if k in a:
            p[k] = a[k]
    ctx.renormalise(lay)
    return {}


def remove_placement(lay: dict, pid: str, ctx: ItemCtx, bridge: bool = False) -> dict:
    lay["placements"].remove(pick(lay["placements"], pid, "placement"))
    return {}


ITEMS = {"placements": ItemList("p", _FIELDS, add_placement, update_placement, remove_placement)}


def stamp_grid(Z: np.ndarray, placements: list[dict], mpp: float) -> np.ndarray:
    """Z (heights on the project grid, NaN = no data) copied to each placement; later placements win where they overlap. Z is returned as it is with no placement."""
    if not placements:
        return Z
    fin = np.isfinite(Z)
    if not fin.any():
        return Z
    res = Z.shape[0]
    rows, cols = np.where(fin.any(axis=1))[0], np.where(fin.any(axis=0))[0]
    ac, ar = 0.5 * (cols[0] + cols[-1]), 0.5 * (rows[0] + rows[-1])  # the anchor, in cells
    ext = (res - 1) * mpp
    Zf = np.where(fin, Z, 0.0).astype(np.float32)
    Vf = fin.astype(np.float32)
    ys, xs = np.mgrid[0:res, 0:res]
    X, Y = xs * mpp, ext - ys * mpp
    out = np.full(Z.shape, np.nan, np.float32)
    for p in placements:
        th = math.radians(p["rotation_deg"])
        dx, dy = (X - p["x"]) / p["scale"], (Y - p["y"]) / p["scale"]
        u = math.cos(th) * dx + math.sin(th) * dy  # back into the source's own frame (metres from its anchor)
        v = -math.sin(th) * dx + math.cos(th) * dy
        col, row = ac + u / mpp, ar - v / mpp
        z = ndimage.map_coordinates(Zf, [row, col], order=1, mode="constant", cval=0.0)
        ok = ndimage.map_coordinates(Vf, [row, col], order=1, mode="constant", cval=0.0) > 0.999
        out = np.where(ok, z, out).astype(np.float32)
    return out
