"""Compensate: keep a layer centred on the ground. `generate(kind="compensate", layer=<source>, args={base, smooth_m, taper_m, strength})`.

Measures what the source layer adds (its height change), smooths it over `smooth_m` to get its local mean, and stores the OPPOSITE of that mean in a Base layer below it as a `field`
operation, tapering to nothing at the source's edge over `taper_m`. The source layer then rises and falls about the ground instead of only adding. A second call for the same source
replaces the first field. The field is a measurement taken now: if the source layer changes a lot, run it again."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from core.blur import blur

from ridgelifter import graph as G
from ridgelifter.engine import Engine
from ridgelifter.layers.base import MAX_FIELD_CELLS
from ridgelifter.geom import Grid
from ridgelifter.model import ModelError, Project
from ridgelifter.toolkit import _locked, _ok


def _support(rs, D: np.ndarray, res: int) -> np.ndarray:
    """Where the source layer is: its own footprint when it has one, else every cell it changed."""
    sup = np.abs(D) > 0.02
    if rs.crop is not None and rs.alpha is not None:
        r0, r1, c0, c1 = rs.crop
        s = np.zeros((res, res), dtype=bool)
        s[r0:r1, c0:c1] = rs.alpha > 0.02
        sup = s | sup
    return sup


def compensate(eng: Engine, layer: str, base: str | None = None, smooth_m: float = 150.0, taper_m: float = 100.0, strength: float = 1.0, reason: str | None = None) -> dict:
    p = eng.project
    src = p.layer(layer)
    if src["type"] in ("base", "island", "markup", "reference", "partition", "mesh"):
        raise ModelError(f"compensate measures a layer that changes the ground; {src['name']!r} is a {src['type']} layer")
    bases = [x for x in p.layers if x["type"] == "base" and p.index_of(x["id"]) < p.index_of(src["id"])]
    tgt = None
    if base is not None:
        tgt = p.layer(base)
        if tgt["type"] != "base":
            raise ModelError(f"{tgt['name']!r} is not a Base layer")
        if p.index_of(tgt["id"]) >= p.index_of(src["id"]):
            raise ModelError(f"the Base layer {tgt['name']!r} must lie BELOW {src['name']!r} in the stack (move it down)")
    elif bases:
        tgt = bases[-1]  # the nearest Base layer below the source
    else:
        raise ModelError("there is no Base layer below this layer: add_layer(type='base') and put it below it, or name one with args.base")
    _locked(tgt)
    if not (0.0 <= strength <= 1.0) or smooth_m <= 0 or taper_m < 0:
        raise ModelError("strength is 0..1, smooth_m > 0, taper_m >= 0")
    ev = eng.evaluation()
    k = p.index_of(src["id"])
    D = (ev.results[k].H_after - ev.results[k - 1].H_after).astype(np.float64)
    w = p.world
    res, mpp = int(w["resolution"]), float(w["metres_per_pixel"])
    sup = _support(ev.results[k], D, res)
    if not sup.any():
        raise ModelError(f"{src['name']!r} changes nothing, so there is nothing to compensate")
    sg = smooth_m / mpp
    rows, cols = np.nonzero(sup)
    pad = int(math.ceil(3 * sg + taper_m / mpp)) + 2
    r0, r1, c0, c1 = max(rows.min() - pad, 0), min(rows.max() + pad + 1, res), max(cols.min() - pad, 0), min(cols.max() + pad + 1, res)
    Dw, Sw = D[r0:r1, c0:c1], sup[r0:r1, c0:c1].astype(np.float64)
    mean = blur(Dw * Sw, sg, mode="constant") / np.maximum(blur(Sw, sg, mode="constant"), 1e-3)
    inner = ndimage.distance_transform_edt(Sw > 0.5) * mpp
    t = np.clip(inner / max(taper_m, 1e-6), 0.0, 1.0) if taper_m > 0 else (Sw > 0.5).astype(np.float64)
    t = t * t * (3.0 - 2.0 * t)
    F = -mean * t * Sw
    step = max(float(tgt["cell_m"]), smooth_m / 3.0, mpp)
    ny, nx = (r1 - r0) * mpp / step, (c1 - c0) * mpp / step
    while int(ny + 2) * int(nx + 2) > MAX_FIELD_CELLS:
        step *= 1.5
        ny, nx = (r1 - r0) * mpp / step, (c1 - c0) * mpp / step
    nrow, ncol = int(ny) + 2, int(nx) + 2
    ii, jj = np.meshgrid(np.arange(nrow) * step / mpp, np.arange(ncol) * step / mpp, indexing="ij")
    vals = ndimage.map_coordinates(F, [ii, jj], order=1, mode="constant", cval=0.0)
    grid = Grid(res, mpp)
    x0, y0 = float(grid.xs(c0, c0 + 1)[0]), float(grid.ys(r0, r0 + 1)[0])  # the window's top-left cell, in world metres
    summary = {"layer": src["name"], "base": tgt["name"], "step_m": round(step, 1), "cells": int(nrow * ncol), "max_lowered_m": round(float(-vals.min()), 2), "max_raised_m": round(float(vals.max()), 2)}

    def fn(pr: Project) -> dict:
        b = pr.layer(tgt["id"])
        before = len(b["ops"])
        b["ops"] = [o for o in b["ops"] if not (o["op"] == "field" and o.get("source") == src["name"])]
        summary["replaced"] = before - len(b["ops"])
        oid = G.next_id(b["ops"], "o")
        b["ops"].append({"id": oid, "op": "field", "x0": round(x0, 2), "y0": round(y0, 2), "step_m": round(step, 3), "rows": nrow, "cols": ncol, "values": [round(float(v), 2) for v in vals.ravel()],
                         "source": src["name"], "strength": 1.0 if strength is None else float(strength), "note": f"keeps {src['name']} centred"})
        summary["op"] = oid
        return summary

    return _ok(eng.edit("compensate", reason, fn))
