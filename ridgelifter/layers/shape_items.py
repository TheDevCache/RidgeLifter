"""The item list `vertices` of a layer with a drawn outline (island, zone, paint, relief, dunes), 5.3d section 13. The bodies of the old tools insert_vertex, move_vertex and delete_vertex.

A vertex has a stable id that survives inserts and deletes; an edit propagates to the vertices welded to it (ridgelifter.vertices).
"""

from __future__ import annotations

from ridgelifter import vertices as V
from ridgelifter.kernel import ModelError
from ridgelifter.registry import ItemCtx, ItemList, take


def _need(lay: dict) -> None:
    if not V.has_vertices(lay):
        why = f"bound to a {lay['shape']['kind']} shape" if lay["type"] in V.OUTLINE_TYPES else f"a {lay['type']} layer"
        raise ModelError(f"{lay['name']!r} has no drawn vertices (it is {why}); use update_layer shape_points or derive_shape")


def add_vertex(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    """after: the vertex (id or index) to insert after, default the last; x, y in `space` (default norm), else the midpoint of that edge; top_m: its height (zones with vertex heights)."""
    a = take(item, "a vertex", (), ("after", "x", "y", "space", "top_m"))
    _need(lay)
    pts = lay["shape"]["points"]
    n = len(pts)
    after = V.index_of(lay, a.get("after", n - 1))
    if "x" in a and "y" in a:
        pt = ctx.pts([[a["x"], a["y"]]], a.get("space", "norm"))[0]
    else:
        p0, p1 = pts[after], pts[(after + 1) % n]
        pt = [(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2]
    vid = V.insert_raw(lay, after, pt)
    if "top_m" in a:
        _set(ctx, lay, vid, "top_m", a["top_m"], None)
    return {"id": vid}


def _set(ctx: ItemCtx, lay: dict, vref: str, field: str, value, space: str | None) -> None:
    i = V.index_of(lay, vref)
    sh = lay["shape"]
    before = [list(q) for q in sh["points"]]
    before_tops = list(sh["vtops"]) if sh.get("vtops") is not None else None
    if field in ("x", "y"):
        if space:
            raise ModelError("give a vertex position as 'position' with a [x, y] value so its space can be converted")
        sh["points"][i][0 if field == "x" else 1] = float(value)
    elif field in ("position", "xy"):
        pt = ctx.pts([list(value)], space)[0] if space else value
        sh["points"][i] = [float(pt[0]), float(pt[1])]
    elif field == "top_m":
        if sh.get("vtops") is None:
            sh["vtops"] = [None] * len(sh["points"])
        sh["vtops"][i] = None if value is None else float(value)
        if lay["type"] == "zone" and lay.get("top") != "vertices":
            lay["top"] = "vertices"
    else:
        raise ModelError(f"a vertex has x, y, position and top_m; got {field!r}")
    V.propagate(ctx.project, lay, before, before_tops)


def update_vertex(lay: dict, vref: str, changes: dict, ctx: ItemCtx) -> dict:
    """position [x, y] (in `space`; world metres when no space is given), x or y (world metres), top_m."""
    ch = dict(changes)
    space = ch.pop("space", None)
    _need(lay)
    V.index_of(lay, vref)
    for field, value in ch.items():
        _set(ctx, lay, vref, field, value, space)
    return {}


def remove_vertex(lay: dict, vref: str, ctx: ItemCtx, bridge: bool = False) -> dict:
    """At least 3 must remain; the vertex leaves any weld."""
    _need(lay)
    if len(lay["shape"]["points"]) <= 3:
        raise ModelError("a shape needs at least 3 vertices")
    gone = V.delete_raw(lay, V.index_of(lay, vref))
    V.drop_member(ctx.project, lay["id"], gone)
    return {}


VERTICES = ItemList("v", {"after": "(add) the vertex id or index to insert after; default the last", "x": "(add) position in `space`; absent = the edge's midpoint", "y": "(add) position in `space`",
                          "space": "norm (default for add) or m", "position": "(update) [x, y] in `space` (world metres when no space)", "top_m": "the vertex's height (zones; switches the zone to vertex heights)"},
                    add_vertex, update_vertex, remove_vertex)
