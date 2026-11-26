"""Named routes of a network (v8 B1): a road with a name, as the list of its nodes in order.

A route may run through junctions. A network without routes still names every chain (the run of links between forks and ends) `chain-<first node id>`, and that name stays
while the nodes do. The name and id appear in the network's warnings, in `sample(at="layer_profile")` and in the line exports.
"""

from __future__ import annotations

from ridgelifter import graph as G
from ridgelifter.kernel import ModelError
from ridgelifter.registry import ItemCtx, ItemList, pick, take


def normalise_routes(d: dict) -> None:
    """Validate `d["routes"]` in place: unique ids, a name each, at least two nodes that exist, each neighbouring pair joined by a link (either way)."""
    routes = d.get("routes") or []
    if not isinstance(routes, list):
        raise ModelError("routes must be a list of {id, name, nodes: [node ids in order]}")
    ids = {n["id"] for n in d["nodes"]}
    joined = {frozenset(lk) for lk in d["links"]}
    out, seen, names = [], set(), set()
    for i, r in enumerate(routes):
        if not isinstance(r, dict):
            raise ModelError(f"routes[{i}] must be {{id, name, nodes}}")
        extra = set(r) - {"id", "name", "nodes"}
        if extra:
            raise ModelError(f"routes[{i}] has unknown field(s) {sorted(extra)}; a route has id, name and nodes")
        rid = r.get("id") or _free_id(seen)
        if not isinstance(rid, str) or rid in seen:
            raise ModelError(f"routes[{i}]: route ids must be unique strings (got {rid!r})")
        seen.add(rid)
        nm = r.get("name") or rid
        if not isinstance(nm, str) or not nm.strip():
            raise ModelError(f"routes[{i}]: name must be text")
        if nm in names:
            raise ModelError(f"routes[{i}]: the name {nm!r} is used by another route; names are unique within a network")
        names.add(nm)
        nodes = r.get("nodes")
        if not isinstance(nodes, list) or len(nodes) < 2 or not all(isinstance(x, str) for x in nodes):
            raise ModelError(f"routes[{i}] ({nm!r}): nodes is a list of at least two node ids, in order along the road")
        bad = [x for x in nodes if x not in ids]
        if bad:
            raise ModelError(f"routes[{i}] ({nm!r}) names nodes that do not exist: {bad}; nodes: {sorted(ids)}")
        for a, b in zip(nodes[:-1], nodes[1:]):
            if frozenset((a, b)) not in joined:
                raise ModelError(f"routes[{i}] ({nm!r}): {a} and {b} are not joined by a link; connect them, or list the nodes the road really passes")
        out.append({"id": rid, "name": nm.strip(), "nodes": list(nodes)})
    d["routes"] = out


def _free_id(seen: set) -> str:
    n = 1
    while f"r{n}" in seen:
        n += 1
    return f"r{n}"


def chain_name(run: list[str]) -> str:
    return f"chain-{run[0]}"


def route_of_link(layer: dict, a: str, b: str) -> dict:
    """The route a link belongs to: the explicit one that passes along it, else the chain it lies on. {id, name, explicit}."""
    pair = frozenset((a, b))
    for r in layer.get("routes") or []:
        if any(frozenset(p) == pair for p in zip(r["nodes"][:-1], r["nodes"][1:])):
            return {"id": r["id"], "name": r["name"], "explicit": True}
    for run in G.chains(layer):
        if any(frozenset(p) == pair for p in zip(run[:-1], run[1:])):
            nm = chain_name(run)
            return {"id": nm, "name": nm, "explicit": False}
    nm = f"chain-{a}"
    return {"id": nm, "name": nm, "explicit": False}


def route_label(layer: dict, a: str, b: str) -> str:
    r = route_of_link(layer, a, b)
    return r["name"]


def route_at_point(layer: dict, x: float, y: float) -> str | None:
    """The name of the route whose link passes nearest (x, y), for a warning that only has a place. None when the network has no links."""
    pos = {n["id"]: (n["x"], n["y"]) for n in layer["nodes"]}
    best, who = 1e30, None
    for a, b in layer["links"]:
        (ax, ay), (bx, by) = pos[a], pos[b]
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
        d = (x - (ax + t * dx)) ** 2 + (y - (ay + t * dy)) ** 2
        if d < best:
            best, who = d, (a, b)
    return None if who is None else route_label(layer, *who)


def routes_listing(layer: dict) -> list[dict]:
    """Every route of the layer: the explicit ones, then the automatic chains no explicit route covers."""
    out = [{"id": r["id"], "name": r["name"], "nodes": list(r["nodes"]), "explicit": True} for r in layer.get("routes") or []]
    covered = {frozenset(p) for r in layer.get("routes") or [] for p in zip(r["nodes"][:-1], r["nodes"][1:])}
    for run in G.chains(layer):
        if all(frozenset(p) in covered for p in zip(run[:-1], run[1:])):
            continue
        out.append({"id": chain_name(run), "name": chain_name(run), "nodes": list(run), "explicit": False})
    return out


# --- the item list -----------------------------------------------------------------------------------------------------------------------


def _add(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    """name, nodes (ids in order along the road); route_id optional."""
    a = take(item, "a route", ("name", "nodes"), ("route_id",))
    rid = a.get("route_id") or _free_id({r["id"] for r in lay.get("routes") or []})
    lay.setdefault("routes", []).append({"id": rid, "name": a["name"], "nodes": list(a["nodes"])})
    ctx.renormalise(lay)
    return {"route_id": rid}


def _update(lay: dict, route: str, changes: dict, ctx: ItemCtx) -> dict:
    r = pick(lay.setdefault("routes", []), route, "route")
    ch = take({k: v for k, v in changes.items() if k != "space"}, "a route", (), ("name", "nodes"))
    r.update(ch)
    ctx.renormalise(lay)
    return {}


def _remove(lay: dict, route: str, ctx: ItemCtx, bridge: bool = False) -> dict:
    r = pick(lay.setdefault("routes", []), route, "route")
    lay["routes"].remove(r)
    return {}


ITEMS = ItemList("r", {"name": "the road's name (unique in the network)", "nodes": "node ids in order along the road; neighbours must be joined by a link", "route_id": "the new id (default: the lowest free r<number>)"}, _add, _update, _remove)
