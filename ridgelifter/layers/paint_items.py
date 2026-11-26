"""The item list of a paint layer: brush strokes (5.3d section 13). The body of the old tool paint_stroke's stroke step (the tool itself stays: it also creates the layer)."""

from __future__ import annotations

from ridgelifter.registry import ItemCtx, ItemList, pick, take


def add_stroke(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    """points [[x, y], ...] in `space`, radius_m (default 40) and hardness 0..1 (default 0.5)."""
    a = take(item, "a paint stroke", ("points",), ("radius_m", "hardness", "space"))
    lay["strokes"].append({"points": ctx.pts(a["points"], a.get("space", "norm")), "radius_m": a.get("radius_m", 40.0), "hardness": a.get("hardness", 0.5)})
    ctx.renormalise(lay)
    return {"layer_id": lay["id"], "strokes": len(lay["strokes"])}


def update_stroke(lay: dict, stroke: str, changes: dict, ctx: ItemCtx) -> dict:
    a = take(changes, "a paint stroke", (), ("points", "radius_m", "hardness", "space"))
    s = pick(lay["strokes"], stroke, "strokes")
    if "points" in a:
        s["points"] = ctx.pts(a["points"], a.get("space", "norm"))
    for k in ("radius_m", "hardness"):
        if k in a:
            s[k] = a[k]
    ctx.renormalise(lay)
    return {}


def remove_stroke(lay: dict, stroke: str, ctx: ItemCtx, bridge: bool = False) -> dict:
    lay["strokes"].remove(pick(lay["strokes"], stroke, "strokes"))
    return {}


ITEMS = {
    "strokes": ItemList("", {"points": "[[x, y], ...] in `space`", "space": "norm or m (required)", "radius_m": "1..100000 (default 40)", "hardness": "0..1 (default 0.5)"},
                        add_stroke, update_stroke, remove_stroke),
}
