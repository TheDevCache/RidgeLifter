"""The item list and graph operations of a ridge layer: nodes (a top and a foot each), connect / disconnect / split (5.3d section 13).

The bodies of the old tools add_ridge_node, set_ridge_node, remove_ridge_node and split_ridge_link. They edit the layer dict they are given inside one `eng.edit`.
"""

from __future__ import annotations

from ridgelifter import graph as G
from ridgelifter.kernel import ModelError
from ridgelifter.registry import GraphOps, ItemCtx, ItemList, take

FLANKS = ("knife", "rounded", "convex", "concave")


def add_node(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    a = take(item, "a ridge node", ("x", "y"), ("space", "from_node", "elevation_m", "width_m"))
    (px, py), = ctx.pts([[a["x"], a["y"]]], a.get("space", "norm"))
    nid = G.next_id(lay["nodes"], "n")
    n = {"id": nid, "x": px, "y": py}
    for k in ("elevation_m", "width_m"):
        if k in a:
            n[k] = float(a[k])
    lay["nodes"].append(n)
    if "from_node" in a:
        G.find_node(lay, a["from_node"])
        lay["links"].append([a["from_node"], nid])
    return {"node": nid}


def update_node(lay: dict, node: str, changes: dict, ctx: ItemCtx) -> dict:
    a = take(changes, "a ridge node", (), ("x", "y", "space", "elevation_m", "bx", "by", "width_m", "flank_l", "flank_r", "sharp_l", "sharp_r", "massif_m", "foot_under_top"))
    n = G.find_node(lay, node)
    if ("x" in a) != ("y" in a) or ("bx" in a) != ("by" in a):
        raise ModelError("give both x and y, or both bx and by")
    space = a.get("space", "norm")
    if "x" in a:
        old = (n["x"], n["y"])
        (n["x"], n["y"]), = ctx.pts([[a["x"], a["y"]]], space)
        if "bx" in n:  # the foot keeps its offset from the top
            n["bx"] += n["x"] - old[0]
            n["by"] += n["y"] - old[1]
    if "bx" in a:
        (n["bx"], n["by"]), = ctx.pts([[a["bx"], a["by"]]], space)
    if a.get("foot_under_top"):
        n.pop("bx", None)
        n.pop("by", None)
    for k in ("elevation_m", "width_m", "sharp_l", "sharp_r", "massif_m"):
        if k in a:
            n[k] = float(a[k])
    for k in ("flank_l", "flank_r"):
        if k in a:
            if a[k] not in FLANKS:
                raise ModelError(f"{k} must be one of {list(FLANKS)}")
            n[k] = a[k]
    return {}


def remove_node(lay: dict, node: str, ctx: ItemCtx, bridge: bool = False) -> dict:
    """Delete a ridge node and its links (and the automatic spurs on it); bridge=True joins the neighbours of a node with exactly two links."""
    G.find_node(lay, node)
    G.remove_node(lay, node, bridge=bridge)
    lay["spurs"] = [s for s in lay.get("spurs", []) if node not in s["link"]]
    return {}


def connect(lay: dict, a: str, b: str, ctx: ItemCtx) -> dict:
    G.connect(lay, a, b)
    return {}


def disconnect(lay: dict, a: str, b: str, ctx: ItemCtx) -> dict:
    link = G.disconnect(lay, a, b)
    lay["spurs"] = [s for s in lay.get("spurs", []) if set(s["link"]) != set(link)]
    return {}


def split(lay: dict, a: str, b: str, point: list | None, ctx: ItemCtx, node_id: str | None = None) -> dict:
    """The new node sits at `point` (else the link's midpoint); its elevation and width are the mean of the ends. The split link loses its automatic spurs."""
    link = G.find_link(lay, a, b)
    if link is None:
        raise ModelError(f"no link {a!r} - {b!r}")
    na, nb = G.find_node(lay, link[0]), G.find_node(lay, link[1])
    px, py = G.midpoint(na, nb) if point is None else point
    df = lay["defaults"]
    nid = G.next_id(lay["nodes"], "n")
    n = {"id": nid, "x": px, "y": py, "elevation_m": (na.get("elevation_m", df["elevation_m"]) + nb.get("elevation_m", df["elevation_m"])) / 2.0,
         "width_m": (na.get("width_m", df["width_m"]) + nb.get("width_m", df["width_m"])) / 2.0}
    G.split_link(lay, link, n)
    lay["spurs"] = [s for s in lay.get("spurs", []) if set(s["link"]) != {a, b}]
    return {"node": nid}


ITEMS = {
    "nodes": ItemList("n", {
        "x": "the TOP's position in `space` (norm or m)", "y": "the TOP's position", "space": "norm or m (required)", "from_node": "(add) link the new node to this one; a fork when it already has two links",
        "elevation_m": "crest height above sea level, metres", "width_m": "foot width across the ridge, metres", "bx": "(update) the FOOT centre x; away from the top the ridge leans", "by": "(update) the FOOT centre y",
        "flank_l": "(update) " + " | ".join(FLANKS), "flank_r": "(update) " + " | ".join(FLANKS), "sharp_l": "(update) shape exponent, left", "sharp_r": "(update) shape exponent, right",
        "massif_m": "(update) raises the ground under the whole foot band by this much", "foot_under_top": "(update) true puts the foot back under the top",
    }, add_node, update_node, remove_node),
}
GRAPH = GraphOps(connect, disconnect, split)
