"""The item list `ops` of a Base layer: area operations on the coarse ground."""

from __future__ import annotations

from ridgelifter import graph as G
from ridgelifter.kernel import ModelError
from ridgelifter.registry import ItemCtx, ItemList, pick, take

_FIELDS = {
    "op": "raise | lower | flatten | smooth", "points": "the polygon, [[x, y], ...] in `space` (norm or m); or from_layer", "from_layer": "a layer whose outline is copied as the polygon (a zone, paint or dunes layer with a drawn outline)",
    "space": "norm or m (required)", "value_m": "raise / lower: metres, 0..5000", "height_m": "flatten: metres above sea level; empty = the mean under the polygon", "radius_m": "smooth: the blur radius, 1..100000 (default 60)",
    "feather_m": "the soft edge, 0..100000 (default 20)", "strength": "0..1 (default 1)", "enabled": "true / false", "note": "free text",
}


def _outline(lay: dict, a: dict, ctx: ItemCtx) -> dict:
    if a.get("from_layer"):
        src = ctx.project.layer(a["from_layer"])
        sh = src.get("shape") or {}
        if sh.get("kind") not in ("polygon", "spline") or len(sh.get("points", [])) < 3:
            raise ModelError(f"{src['name']!r} has no drawn outline to copy (give points instead)")
        return {"kind": sh["kind"], "points": [list(p) for p in sh["points"]], "holes": [[list(q) for q in h] for h in sh.get("holes", [])]}
    if not a.get("points"):
        raise ModelError("an operation needs points (a polygon) or from_layer")
    return {"kind": "polygon", "points": ctx.pts(a["points"], a.get("space", "norm")), "holes": []}


def add_op(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    a = take(item, "a Base operation", ("op",), tuple(k for k in _FIELDS if k != "op"))
    oid = G.next_id(lay["ops"], "o")
    o = {"id": oid, "op": a["op"], "shape": _outline(lay, a, ctx)}
    for k in ("value_m", "height_m", "radius_m", "feather_m", "strength", "enabled", "note"):
        if k in a:
            o[k] = a[k]
    lay["ops"].append(o)
    ctx.renormalise(lay)  # validates it (a bad operation is refused and nothing is kept)
    return {"op": oid, "layer": lay["name"]}


def update_op(lay: dict, op: str, changes: dict, ctx: ItemCtx) -> dict:
    a = take(changes, "a Base operation", (), tuple(k for k in _FIELDS if k not in ("op", "from_layer")))
    o = pick(lay["ops"], op, "op")
    if "points" in a:
        o["shape"] = {"kind": "polygon", "points": ctx.pts(a.pop("points"), a.pop("space", "norm")), "holes": []}
    a.pop("space", None)
    o.update(a)
    ctx.renormalise(lay)
    return {}


def remove_op(lay: dict, op: str, ctx: ItemCtx, bridge: bool = False) -> dict:
    lay["ops"].remove(pick(lay["ops"], op, "op"))
    return {}


ITEMS = {"ops": ItemList("o", _FIELDS, add_op, update_op, remove_op)}
