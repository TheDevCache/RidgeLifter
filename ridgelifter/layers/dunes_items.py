"""The item lists and graph operations of a dunes layer: the crest network (nodes, and whole crests), connect / disconnect / split (5.3d section 13).

The bodies of the old tools add_dune_crest, add_dune_node, set_dune_node, remove_dune_node, split_dune_link and connect_dune_nodes. A crest node belongs to a crest (a run of nodes between forks
and ends). Editing a crest hands it to you: its nodes lose `generated`, and Regenerate (keeping your edits) leaves it alone.
"""

from __future__ import annotations

from ridgelifter import graph as G
from ridgelifter.kernel import ModelError
from ridgelifter.registry import GraphOps, ItemCtx, ItemList, take

_CLEARABLE = ("height_m", "absolute_m", "windward_deg", "slip_deg", "brink_m")


def _own(lay: dict, ids: list[str]) -> None:
    """Hand every crest that contains one of `ids` to the user (clear `generated` on all its nodes)."""
    want = set(ids)
    mine: set[str] = set(want)
    for ch in G.chains(lay):
        if want & set(ch):
            mine |= set(ch)
    for n in lay["nodes"]:
        if n["id"] in mine:
            n.pop("generated", None)


def add_crest(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    """points [[x, y], ...] in `space`, linked in order; heights (one per point, null = the size-gradient height); from_node links the first point to an existing node (a fork)."""
    a = take(item, "a dune crest", ("points",), ("space", "heights", "from_node"))
    points, heights, from_node = a["points"], a.get("heights"), a.get("from_node")
    if len(points) < 2 and from_node is None:
        raise ModelError("a crest needs at least two points (or one point and from_node)")
    if heights is not None and len(heights) != len(points):
        raise ModelError("heights must have one entry per point")
    xy = ctx.pts([[q[0], q[1]] for q in points], a.get("space", "norm"))
    if from_node is not None:
        G.find_node(lay, from_node)
        _own(lay, [from_node])
    ids, prev = [], from_node
    for i, q in enumerate(xy):
        nid = G.next_id(lay["nodes"], "c")
        n = {"id": nid, "x": q[0], "y": q[1]}
        if heights is not None and heights[i] is not None:
            n["height_m"] = float(heights[i])
        lay["nodes"].append(n)
        if prev is not None:
            lay["links"].append([prev, nid])
        ids.append(nid)
        prev = nid
    return {"nodes": ids}


def add_node(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    a = take(item, "a crest node", ("x", "y"), ("space", "from_node", "height_m"))
    (px, py), = ctx.pts([[a["x"], a["y"]]], a.get("space", "norm"))
    nid = G.next_id(lay["nodes"], "c")
    n = {"id": nid, "x": px, "y": py}
    if "height_m" in a:
        n["height_m"] = float(a["height_m"])
    if "from_node" in a:
        G.find_node(lay, a["from_node"])
        _own(lay, [a["from_node"]])
    lay["nodes"].append(n)
    if "from_node" in a:
        lay["links"].append([a["from_node"], nid])
    return {"node": nid}


def update_node(lay: dict, node: str, changes: dict, ctx: ItemCtx) -> dict:
    a = take(changes, "a crest node", (), ("x", "y", "space", "height_m", "absolute_m", "windward_deg", "slip_deg", "brink_m", "clear"))
    n = G.find_node(lay, node)
    if ("x" in a) != ("y" in a):
        raise ModelError("give both x and y, or neither")
    if "x" in a:
        (px, py), = ctx.pts([[a["x"], a["y"]]], a.get("space", "norm"))
        n["x"], n["y"] = px, py
    for k in _CLEARABLE:
        if k in a:
            n[k] = float(a[k])
    for k in a.get("clear") or []:
        if k not in _CLEARABLE:
            raise ModelError(f"cannot clear {k!r}; clearable: {', '.join(_CLEARABLE)}")
        n.pop(k, None)
    _own(lay, [node])
    return {}


def remove_node(lay: dict, node: str, ctx: ItemCtx, bridge: bool = False) -> dict:
    G.find_node(lay, node)
    _own(lay, [node, *G.neighbours(lay, node)])
    G.remove_node(lay, node, bridge=bridge)
    return {}


def connect(lay: dict, a: str, b: str, ctx: ItemCtx) -> dict:
    G.connect(lay, a, b)
    _own(lay, [a, b])
    return {}


def disconnect(lay: dict, a: str, b: str, ctx: ItemCtx) -> dict:
    G.disconnect(lay, a, b)
    _own(lay, [a, b])
    return {}


def split(lay: dict, a: str, b: str, point: list | None, ctx: ItemCtx, node_id: str | None = None) -> dict:
    """The new node sits at `point` (else the midpoint); its height is the mean of the ends' when both give one."""
    link = G.find_link(lay, a, b)
    if link is None:
        raise ModelError(f"no link {a!r} - {b!r}")
    na, nb = G.find_node(lay, link[0]), G.find_node(lay, link[1])
    px, py = G.midpoint(na, nb) if point is None else point
    nid = G.next_id(lay["nodes"], "c")
    n = {"id": nid, "x": px, "y": py}
    if na.get("height_m") is not None and nb.get("height_m") is not None:
        n["height_m"] = (na["height_m"] + nb["height_m"]) / 2.0
    _own(lay, [na["id"], nb["id"]])
    G.split_link(lay, link, n)
    return {"node": nid}


_NODE_FIELDS = {
    "x": "position in `space` (norm or m)", "y": "position in `space`", "space": "norm or m (required)", "from_node": "(add) link the new node to this one; a fork when it already has two links",
    "height_m": "crest height above the sand surface, metres (null / absent: the size-gradient height)", "absolute_m": "(update) pin the crest to this elevation above sea level",
    "windward_deg": "(update) angle of the gentle back", "slip_deg": "(update) angle of the slip face", "brink_m": "(update) the rounded brink", "clear": "(update) fields to reset: " + ", ".join(_CLEARABLE),
}
ITEMS = {
    "nodes": ItemList("c", _NODE_FIELDS, add_node, update_node, remove_node),
    "crests": ItemList("c", {"points": "[[x, y], ...] in `space`, at least two (or one with from_node)", "space": "norm or m (required)", "heights": "one per point, null = the size-gradient height",
                             "from_node": "link the first point to this node (a fork)"}, add_crest),
}
GRAPH = GraphOps(connect, disconnect, split)
