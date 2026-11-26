"""The item list and graph operations of a network layer (river, canyon, path): nodes, and connect / disconnect / split (5.3d section 13).

The bodies of the old tools add_node, set_node, remove_node, connect, disconnect and split_link. They edit the layer dict they are given inside one `eng.edit` and know nothing of the engine.
"""

from __future__ import annotations

from ridgelifter import graph as G
from ridgelifter.kernel import ModelError
from ridgelifter.layers.network_norm import _NODE_KEYS, node_keys
from ridgelifter.layers.network_routes import ITEMS as _ROUTE_ITEMS
from ridgelifter.registry import GraphOps, ItemCtx, ItemList, take

_TOP = ("x", "y", "space", "props", "unset", "clear")


def _node_fields(props: dict | None, kind: str = "river") -> dict:
    props = dict(props or {})
    keys = node_keys(kind)
    bad = set(props) - set(keys)
    if bad:
        raise ModelError(f"a {kind} node has {list(keys)} as properties, not {sorted(bad)}; position is x, y")
    return props


def _next_id(lay: dict) -> str:
    return G.next_id(lay, "n", reuse_gaps=True)


def add_node(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    """x, y (in `space`, default norm); flows_from: link FROM that existing node TO the new one; flows_to: link from the new node to that node; node_id; props: per-node overrides."""
    a = take(item, "a network node", ("x", "y"), ("space", "flows_from", "flows_to", "node_id", "props"))
    nid = a.get("node_id") or _next_id(lay)
    if any(n["id"] == nid for n in lay["nodes"]):
        raise ModelError(f"node id {nid!r} already exists")
    (px, py), = ctx.pts([[a["x"], a["y"]]], a.get("space", "norm"))
    lay["nodes"].append({"id": nid, "x": px, "y": py, **_node_fields(a.get("props"), lay["kind"])})
    if a.get("flows_from"):
        G.find_node(lay, a["flows_from"])
        lay["links"].append([a["flows_from"], nid])
    if a.get("flows_to"):
        G.find_node(lay, a["flows_to"])
        lay["links"].append([nid, a["flows_to"]])
    ctx.renormalise(lay)
    return {"node_id": nid}


def update_node(lay: dict, node: str, changes: dict, ctx: ItemCtx) -> dict:
    """x, y, space; props / any node property given flat (channel_width_m...); unset (or clear): drop an override. A null value is refused."""
    n = G.find_node(lay, node)
    ch = {k: v for k, v in changes.items() if v is not None or k not in _TOP}
    props = {**(ch.get("props") or {}), **{k: v for k, v in ch.items() if k not in _TOP}}
    x, y = ch.get("x"), ch.get("y")
    if (x is None) != (y is None):
        raise ModelError("give both x and y, or neither")
    if x is not None:
        n["x"], n["y"] = ctx.pts([[x, y]], ch.get("space", "norm"))[0]
    nulls = [k for k, v in props.items() if v is None]
    if nulls:
        raise ModelError(f"{nulls} given as null: nothing is changed. To remove an override use unset={nulls} (the node then takes the layer default); to set a value give a number")
    n.update(_node_fields(props, lay["kind"]))
    now = {}
    for k in list(ch.get("unset") or []) + list(ch.get("clear") or []):
        if k not in node_keys(lay["kind"]):
            raise ModelError(f"cannot unset {k!r}; node properties: {list(node_keys(lay['kind']))}")
        n.pop(k, None)
        now[k] = (lay.get("defaults") or {}).get(k)
    ctx.renormalise(lay)
    return {"now_applies": now} if now else {}


def remove_node(lay: dict, node: str, ctx: ItemCtx, bridge: bool = False) -> dict:
    """Delete a node and its links; bridge=True joins a node's one incoming and one outgoing link."""
    G.find_node(lay, node)
    G.remove_node(lay, node, directed=True, bridge=bridge)
    _heal_routes(lay, node)
    ctx.renormalise(lay)
    return {}


def _heal_routes(lay: dict, gone: str | None = None) -> None:
    """A removed node leaves every route: a route cut in two keeps its pieces (the second one named '<name> 2'); a piece of one node is dropped."""
    joined = {frozenset(lk) for lk in lay["links"]}
    out, names = [], {r["name"] for r in lay.get("routes") or []}
    for r in lay.get("routes") or []:
        pieces, cur = [], []
        for nid in r["nodes"]:
            if nid == gone:
                continue
            if cur and frozenset((cur[-1], nid)) not in joined:
                pieces.append(cur)
                cur = []
            cur.append(nid)
        pieces.append(cur)
        k = 0
        for pc in (p for p in pieces if len(p) >= 2):
            k += 1
            if k == 1:
                out.append({**r, "nodes": pc})
                continue
            nm, j = f"{r['name']} {k}", k
            while nm in names:
                j += 1
                nm = f"{r['name']} {j}"
            names.add(nm)
            out.append({"id": f"{r['id']}_{k}", "name": nm, "nodes": pc})
    if "routes" in lay:
        lay["routes"] = out


def connect(lay: dict, a: str, b: str, ctx: ItemCtx) -> dict:
    G.find_node(lay, a)
    G.find_node(lay, b)
    lay["links"].append([a, b])
    ctx.renormalise(lay)
    return {}


def disconnect(lay: dict, a: str, b: str, ctx: ItemCtx) -> dict:
    before = len(lay["links"])
    lay["links"] = [lk for lk in lay["links"] if lk != [a, b]]
    if len(lay["links"]) == before:
        raise ModelError(f"there is no link {a} -> {b} in {lay['name']!r}; links: {lay['links']}")
    _heal_routes(lay)
    return {}


def split(lay: dict, a: str, b: str, point: list | None, ctx: ItemCtx, node_id: str | None = None) -> dict:
    if point is None:
        raise ModelError("splitting a network link needs x and y (where the new node goes)")
    if [a, b] not in lay["links"]:
        raise ModelError(f"there is no link {a} -> {b}; links: {lay['links']}")
    nid = node_id or _next_id(lay)
    G.split_link(lay, [a, b], {"id": nid, "x": point[0], "y": point[1]})
    for r in lay.get("routes") or []:  # the new node joins the roads that ran along this link
        ns = r["nodes"]
        for i in range(len(ns) - 1):
            if {ns[i], ns[i + 1]} == {a, b}:
                ns.insert(i + 1, nid)
                break
    ctx.renormalise(lay)
    return {"node_id": nid}


ITEMS = {
    "nodes": ItemList("n", {
        "x": "position in `space` (norm or m)", "y": "position in `space`", "space": "norm or m (required)", "flows_from": "id of the node that links TO this one", "flows_to": "id of the node this one links to",
        "node_id": "the new id (default: the lowest free n<number>)", "props": "per-node overrides: " + ", ".join(_NODE_KEYS) + " (a path node takes width_m, bank_width_m, meander and the pins surface_m, min_m, max_m, under {deck, clearance_m}, meets {deck})", "unset": "(update) node properties to drop back to the layer default",
    }, add_node, update_node, remove_node),
    "routes": _ROUTE_ITEMS,
}
GRAPH = GraphOps(connect, disconnect, split)
