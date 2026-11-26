"""Layer type `base` (v7 phase C, the design notes): a coarse height grid edited by AREA operations. Everything is a polygon with numbers; there are no brushes.

The layer works on a coarse grid (`cell_m`, default 10 m) of the ground beneath it. Its operations replay in order, non-destructively, and the result is the change they make,
interpolated back up and ADDED to the ground: the fine detail of the layers below is kept.

    raise / lower   value_m metres over the polygon
    flatten         toward height_m (metres above sea level), or the mean height under the polygon when height_m is empty
    smooth          toward the ground blurred over radius_m
    field           (written by generate(kind="compensate")) a stored grid of heights to add; it cancels another layer's local mean

Each operation has a feather: the weight falls from 1 to 0 across that width at the polygon's edge. `strength` (0..1) scales an operation.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from ridgelifter.geom import Grid
from ridgelifter.kernel import LayerResult, ModelError
from ridgelifter.layers.paint import footprint_weight
from ridgelifter.model import Project
from ridgelifter.registry import LayerType, fld, register
from ridgelifter.validate import _num
from ridgelifter.layers.ridge import land_mask
from ridgelifter.model import normalise_shape

OPS = ("raise", "lower", "flatten", "smooth", "field")
MAX_FIELD_CELLS = 400_000  # a stored field is at most this many numbers


def _shim(o: dict) -> dict:
    return {"id": o["id"], "shape": o["shape"], "strokes": [], "feather_m": o["feather_m"]}


def _coarse(a: np.ndarray, st: int, shape: tuple[int, int]) -> np.ndarray:
    """Block means of a full-resolution window over a lattice of st x st cells (the window starts on the lattice)."""
    pr, pc = shape[0] * st - a.shape[0], shape[1] * st - a.shape[1]
    if pr or pc:
        a = np.pad(a, ((0, pr), (0, pc)), mode="edge")
    return a.reshape(shape[0], st, shape[1], st).mean(axis=(1, 3))


def _up(b: np.ndarray, st: int, rows: int, cols: int) -> np.ndarray:
    """A coarse grid back up to rows x cols cells, bilinear between the coarse cell centres."""
    rr = (np.arange(rows) + 0.5) / st - 0.5
    cc = (np.arange(cols) + 0.5) / st - 0.5
    return ndimage.map_coordinates(b, np.meshgrid(rr, cc, indexing="ij"), order=1, mode="nearest").astype(np.float32)


def _field_weight(o: dict, grid: Grid, R0: int, R1: int, C0: int, C1: int) -> np.ndarray:
    """A stored field over the window (metres to add), bilinear from its own grid; zero outside it."""
    vals = np.asarray(o["values"], dtype=np.float64).reshape(o["rows"], o["cols"])
    xs, ys = grid.xs(C0, C1), grid.ys(R0, R1)
    cc = (xs - o["x0"]) / o["step_m"]
    rr = (o["y0"] - ys) / o["step_m"]
    out = ndimage.map_coordinates(vals, np.meshgrid(rr, cc, indexing="ij"), order=1, mode="constant", cval=0.0)
    inside = (rr[:, None] >= 0) & (rr[:, None] <= o["rows"] - 1) & (cc[None, :] >= 0) & (cc[None, :] <= o["cols"] - 1)
    return np.where(inside, out, 0.0)


def _windows(project: Project, layer: dict, grid: Grid, st: int) -> tuple[list, tuple[int, int, int, int] | None]:
    """[(op, weight, crop) ...] and the union window (rows, cols), snapped to the coarse lattice and widened for the smoothing radii."""
    items: list = []
    res = grid.resolution
    r_lo, r_hi, c_lo, c_hi = res, 0, res, 0
    for o in layer["ops"]:
        if not o.get("enabled", True):
            continue
        if o["op"] == "field":
            c0 = int(max(np.floor(o["x0"] / grid.mpp), 0))
            c1 = int(min(np.ceil((o["x0"] + (o["cols"] - 1) * o["step_m"]) / grid.mpp) + 1, res))
            r0 = int(max(np.floor((grid.extent - o["y0"]) / grid.mpp), 0))
            r1 = int(min(np.ceil((grid.extent - o["y0"] + (o["rows"] - 1) * o["step_m"]) / grid.mpp) + 1, res))
            if r1 <= r0 or c1 <= c0:
                continue
            items.append((o, None, (r0, r1, c0, c1)))
        else:
            w, crop, _ = footprint_weight(project, _shim(o), grid)
            if w is None or crop is None or not (w > 0).any():
                continue
            items.append((o, w, crop))
            r0, r1, c0, c1 = crop
        pad = int(np.ceil(2.5 * o.get("radius_m", 0.0) / grid.mpp)) if o["op"] == "smooth" else 0
        r_lo, r_hi = min(r_lo, max(r0 - pad, 0)), max(r_hi, min(r1 + pad, res))
        c_lo, c_hi = min(c_lo, max(c0 - pad, 0)), max(c_hi, min(c1 + pad, res))
    if not items:
        return [], None
    return items, ((r_lo // st) * st, min(-(-r_hi // st) * st, res), (c_lo // st) * st, min(-(-c_hi // st) * st, res))


def _apply_op(o: dict, B: np.ndarray, Wc: np.ndarray, cell: float, sea: float) -> None:
    """One operation on the coarse ground B (in place); Wc is its weight on the coarse grid, already times its strength."""
    kind = o["op"]
    if kind == "raise":
        B += o["value_m"] * Wc
    elif kind == "lower":
        B -= o["value_m"] * Wc
    elif kind == "flatten":
        if o.get("height_m") is not None:
            target = sea + float(o["height_m"])
        else:
            target = float((B * Wc).sum() / max(float(Wc.sum()), 1e-9))
        B += (target - B) * Wc
    elif kind == "smooth":
        B += (ndimage.gaussian_filter(B, max(float(o["radius_m"]) / cell, 0.5), mode="nearest") - B) * Wc


def eval_base(project: Project, layer: dict, H_before: np.ndarray, grid: Grid, seed: int, results: list) -> LayerResult:
    info: dict = {"rule": "base", "ops": len(layer["ops"])}
    mpp = grid.mpp
    st = max(1, int(round(layer["cell_m"] / mpp)))
    cell = st * mpp
    items, win = _windows(project, layer, grid, st)
    if win is None:
        info["note"] = "no operation changes anything yet: add one with add_item(list_name='ops')" if not layer["ops"] else "every operation is off or outside the map"
        return LayerResult(layer["id"], layer["name"], "base", H_before, None, None, None, None, None, info)
    R0, R1, C0, C1 = win
    sea = float(project.world["sea_level_m"])
    Hw = H_before[R0:R1, C0:C1].astype(np.float64)
    shape = (-(-(R1 - R0) // st), -(-(C1 - C0) // st))
    B0 = _coarse(Hw, st, shape)
    B = B0.copy()
    for o, w, crop in items:
        if o["op"] == "field":
            wf = _field_weight(o, grid, R0, R1, C0, C1) * float(o["strength"])
            B += _coarse(wf, st, shape)
            continue
        full = np.zeros(Hw.shape)
        r0, r1, c0, c1 = crop
        full[r0 - R0:r1 - R0, c0 - C0:c1 - C0] = w
        _apply_op(o, B, _coarse(full, st, shape) * float(o["strength"]), cell, sea)
    delta = _up(B - B0, st, R1 - R0, C1 - C0)
    if layer["clip_to_island"]:
        delta = delta * land_mask(results, grid)[R0:R1, C0:C1]
    H = H_before.copy()
    H[R0:R1, C0:C1] = (Hw + delta).astype(np.float32)
    info.update({"cell_m": round(cell, 2), "max_raise_m": round(float(delta.max()), 2), "max_lower_m": round(float(-delta.min()), 2), "area_km2": round(float((np.abs(delta) > 0.01).sum()) * mpp * mpp / 1e6, 3)})
    return LayerResult(layer["id"], layer["name"], "base", H, None, win, np.abs(delta) > 0.01, None, None, info)


def _evaluate(ctx, layer):
    return eval_base(ctx.project, layer, ctx.H_before, ctx.grid, ctx.seed, ctx.results)


# --- validation and defaults ---

_COMMON = {"id", "op", "enabled", "strength", "note"}
_SHAPED = {"shape", "feather_m", "value_m", "height_m", "radius_m"}
_FIELD = {"x0", "y0", "step_m", "rows", "cols", "values", "source"}


def normalise_op(o: dict, i: int) -> dict:
    where = f"ops[{i}]."
    if not isinstance(o, dict) or o.get("op") not in OPS:
        raise ModelError(f"ops[{i}].op must be one of {list(OPS)}")
    kind = o["op"]
    allowed = _COMMON | (_FIELD if kind == "field" else _SHAPED)
    extra = set(o) - allowed
    if extra:
        raise ModelError(f"ops[{i}] ({kind}) has unknown field(s) {sorted(extra)}; it takes {sorted(allowed)}")
    out: dict = {"id": o.get("id") or f"o{i + 1}", "op": kind, "enabled": bool(o.get("enabled", True)), "strength": _num({"strength": o.get("strength", 1.0)}, "strength", 0.0, 1.0, where)}
    if o.get("note"):
        out["note"] = str(o["note"])
    if kind == "field":
        for k in ("x0", "y0"):
            out[k] = _num(o, k, -1e7, 1e7, where)
        out["step_m"] = _num(o, "step_m", 0.5, 100000.0, where)
        rows, cols = o.get("rows"), o.get("cols")
        if not (isinstance(rows, int) and isinstance(cols, int) and 2 <= rows and 2 <= cols and rows * cols <= MAX_FIELD_CELLS):
            raise ModelError(f"{where[:-1]}: rows and cols must be whole numbers, at least 2, with at most {MAX_FIELD_CELLS} cells")
        vals = o.get("values")
        if not (isinstance(vals, list) and len(vals) == rows * cols and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v == v for v in vals)):
            raise ModelError(f"{where[:-1]}: values must be a list of rows*cols numbers")
        out.update({"rows": rows, "cols": cols, "values": [float(v) for v in vals], "source": str(o.get("source", ""))})
        return out
    sh = normalise_shape(o.get("shape") or {}, where + "shape.")
    if sh["kind"] not in ("polygon", "spline") or len(sh["points"]) < 3:
        raise ModelError(f"{where[:-1]}: shape needs a polygon of at least 3 points (world metres)")
    out["shape"] = sh
    out["feather_m"] = _num({"feather_m": o.get("feather_m", 20.0)}, "feather_m", 0.0, 100000.0, where)
    if kind in ("raise", "lower"):
        out["value_m"] = _num(o, "value_m", 0.0, 5000.0, where)
    elif kind == "flatten":
        out["height_m"] = None if o.get("height_m") is None else _num(o, "height_m", -10000.0, 20000.0, where)
    else:
        out["radius_m"] = _num({"radius_m": o.get("radius_m", 60.0)}, "radius_m", 1.0, 100000.0, where)
    return out


def _defaults() -> dict:
    return {
        "cell_m": 10.0,
        "ops": [],
        "clip_to_island": False,
    }


FIELDS = {
    "cell_m": fld("the coarse grid the operations work on", units='m', range=(1.0, 1000.0)),
    "ops": fld("[{id, op: raise | lower | flatten | smooth | field, shape (a polygon), feather_m, strength, value_m | height_m | radius_m, enabled}]"),
    "clip_to_island": fld("true: the change applies on land only"),
}


def _normalise(d: dict, layer: dict) -> None:
    d["cell_m"] = _num(d, "cell_m", 1.0, 1000.0)
    if not isinstance(d["clip_to_island"], bool):
        raise ModelError("clip_to_island must be true or false")
    if not isinstance(d["ops"], list):
        raise ModelError("ops must be a list of operations")
    ops, ids = [], set()
    for i, o in enumerate(d["ops"]):
        n = normalise_op(o, i)
        if n["id"] in ids:
            raise ModelError(f"ops[{i}]: ids must be unique (got {n['id']!r})")
        ids.add(n["id"])
        ops.append(n)
    d["ops"] = ops


from ridgelifter.layers.base_items import ITEMS as _ITEMS  # noqa: E402

register(LayerType("base", _evaluate, defaults=_defaults, fields=FIELDS, normalise=_normalise, items=_ITEMS))
