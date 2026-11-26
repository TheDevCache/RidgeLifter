"""The item list and graph operations of a line layer (valley, cliff): nodes, connect / disconnect / split (5.3d section 13).

The bodies of the old tools add_line_node, set_line_node, remove_line_node and split_line_link.
"""

from __future__ import annotations

from ridgelifter import graph as G
from ridgelifter.kernel import ModelError
from ridgelifter.registry import GraphOps, ItemCtx, ItemList, take


def add_node(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    a = take(item, "a line node", ("x", "y"), ("space", "from_node", "height_m", "width_m"))
    (px, py), = ctx.pts([[a["x"], a["y"]]], a.get("space", "norm"))
    nid = G.next_id(lay["nodes"], "n")
    n = {"id": nid, "x": px, "y": py}
    for k in ("height_m", "width_m"):
        if k in a:
            n[k] = float(a[k])
    lay["nodes"].append(n)
    if "from_node" in a:
        G.find_node(lay, a["from_node"])
        lay["links"].append([a["from_node"], nid])
    return {"node": nid}


def update_node(lay: dict, node: str, changes: dict, ctx: ItemCtx) -> dict:
    a = take(changes, "a line node", (), ("x", "y", "space", "height_m", "width_m", "width_l_m", "width_r_m", "profile_l", "profile_r"))
    n = G.find_node(lay, node)
    if ("x" in a) != ("y" in a):
        raise ModelError("give both x and y")
    if "x" in a:
        (n["x"], n["y"]), = ctx.pts([[a["x"], a["y"]]], a.get("space", "norm"))
    if "height_m" in a:
        n["height_m"] = float(a["height_m"])
    if "width_m" in a:
        n["width_m"] = float(a["width_m"])  # a width given replaces any separate left / right widths
        n.pop("width_l_m", None)
        n.pop("width_r_m", None)
    for k in ("width_l_m", "width_r_m"):
        if k in a:
            n[k] = float(a[k])
    for k in ("profile_l", "profile_r"):
        if k in a:
            n[k] = a[k]
    return {}


def remove_node(lay: dict, node: str, ctx: ItemCtx, bridge: bool = False) -> dict:
    G.find_node(lay, node)
    G.remove_node(lay, node, bridge=bridge)
    return {}


def connect(lay: dict, a: str, b: str, ctx: ItemCtx) -> dict:
    G.connect(lay, a, b)
    return {}


def disconnect(lay: dict, a: str, b: str, ctx: ItemCtx) -> dict:
    G.disconnect(lay, a, b)
    return {}


def split(lay: dict, a: str, b: str, point: list | None, ctx: ItemCtx, node_id: str | None = None) -> dict:
    """The new node sits at `point` (else the midpoint); its height and width are the mean of the ends."""
    link = G.find_link(lay, a, b)
    if link is None:
        raise ModelError(f"no link {a!r} - {b!r}")
    na, nb = G.find_node(lay, link[0]), G.find_node(lay, link[1])
    px, py = G.midpoint(na, nb) if point is None else point
    df = lay["defaults"]
    nid = G.next_id(lay["nodes"], "n")
    n = {"id": nid, "x": px, "y": py, "height_m": (na.get("height_m", df["height_m"]) + nb.get("height_m", df["height_m"])) / 2.0}
    sides = ("width_m", "width_l_m", "width_r_m")
    if any(k in na or k in nb for k in sides):
        def width(q: dict) -> float:
            if "width_l_m" not in q and "width_r_m" not in q:
                return q.get("width_m", df["width_m"])
            return (q.get("width_l_m", df["width_m"]) + q.get("width_r_m", df["width_m"])) / 2.0

        n["width_m"] = (width(na) + width(nb)) / 2.0
    G.split_link(lay, link, n)
    return {"node": nid}


ITEMS = {
    "nodes": ItemList("n", {
        "x": "position in `space` (norm or m)", "y": "position in `space`", "space": "norm or m (required)", "from_node": "(add) link the new node to this one",
        "height_m": "a valley's depth below the ground, a cliff's height, metres", "width_m": "reach each side, metres (replaces separate left / right)",
        "width_l_m": "(update) reach to the left of the direction of travel", "width_r_m": "(update) reach to the right", "profile_l": "(update) v | u | box", "profile_r": "(update) v | u | box",
    }, add_node, update_node, remove_node),
}
GRAPH = GraphOps(connect, disconnect, split)
