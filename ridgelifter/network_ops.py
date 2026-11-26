"""Edits and reads on a river / canyon / path network and its lake (the design notes: the old tools `snap_endpoint`, `extend_to_sea`,
`reverse_direction`, `set_lake_outlet` and `river_profile` moved here in phase B; the public tools `edit_graph`, `update_layer` and `sample` call them).
"""

from __future__ import annotations

import numpy as np
import shapely

import ridgelifter.layers.lake as LK
import ridgelifter.layers.network as NET
import ridgelifter.layers.section as SEC
from ridgelifter import graph as G
from ridgelifter.compose import ground_floor
from ridgelifter.engine import Engine
from ridgelifter.geom import Grid
from ridgelifter.model import ModelError, Project, normalise_layer
from ridgelifter.toolkit import _locked, _ok


def _net(p: Project, layer: str) -> dict:
    lay = p.layer(layer)
    if lay["type"] != "network":
        raise ModelError(f"{lay['name']!r} is a {lay['type']} layer, not a network; networks are made with add_layer(type='network', ...)")
    _locked(lay)
    return lay


def _renormalise(p: Project, lay: dict) -> None:
    p.layers[p.index_of(lay["id"])] = normalise_layer(lay)


def _below(eng: Engine, lay: dict):
    p = eng.project
    ev = eng.evaluation()
    k = p.index_of(lay["id"])
    grid = Grid(p.world["resolution"], p.world["metres_per_pixel"])
    H = ev.results[k - 1].H_after if k > 0 else np.full((grid.resolution, grid.resolution), ground_floor(p.world), dtype=np.float32)
    return p, ev, k, grid, H


def _flow_direction(lay: dict, node: str):
    """Unit vector the water is travelling at `node` (from its upstream neighbour to it), or None for a node with no upstream link."""
    nodes = {q["id"]: q for q in lay["nodes"]}
    for a, b in lay["links"]:
        if b == node and a in nodes and node in nodes:
            v = np.array([nodes[b]["x"] - nodes[a]["x"], nodes[b]["y"] - nodes[a]["y"]], dtype=float)
            n = float(np.hypot(*v))
            return v / n if n > 0 else None
    return None


# ---------------------------------------------------------------------------
# reverse, snap, extend
# ---------------------------------------------------------------------------


def reverse(eng: Engine, layer: str, item: str | None, reason: str | None) -> dict:
    """Reverse the direction of a network (every link flows the other way) or of one markup line / arrow / pen stroke (`item`)."""

    def fn(p: Project) -> None:
        lay = p.layer(layer)
        _locked(lay)
        if lay["type"] == "network":
            lay["links"] = [[b, a] + list(rest) for a, b, *rest in lay["links"]]
        elif lay["type"] == "markup":
            if item is None:
                raise ModelError("name the markup item to reverse (item=<id>)")
            it = next((x for x in lay["items"] if x.get("id") == item), None)
            if it is None:
                raise ModelError(f"no markup item {item!r} on {lay['name']!r}")
            if it["kind"] not in ("line", "arrow", "pen"):
                raise ModelError("only lines, arrows and pen strokes have a direction")
            it["points"] = list(reversed(it["points"]))
        else:
            raise ModelError("only networks and markup lines have a direction")

    return _ok(eng.edit("edit_graph", reason, fn))


def _sea_candidate(lay: dict, node: str, pt: np.ndarray, p: Project, grid: Grid, H: np.ndarray, tol: float):
    sea = p.world["sea_level_m"]
    R = int(tol / grid.mpp) + 2
    c = int(round(pt[0] / grid.mpp))
    r = int(round((grid.extent - pt[1]) / grid.mpp))
    r0, r1, c0, c1 = max(r - R, 0), min(r + R + 1, grid.resolution), max(c - R, 0), min(c + R + 1, grid.resolution)
    win = H[r0:r1, c0:c1] <= sea
    if not win.any():
        return None
    rr, cc = np.nonzero(win)
    xs, ys = (cc + c0) * grid.mpp, grid.extent - (rr + r0) * grid.mpp
    d = np.hypot(xs - pt[0], ys - pt[1])
    i = int(d.argmin())
    ahead = _flow_direction(lay, node)  # v6: prefer the nearest sea point AHEAD of the river (within 45 degrees of its last link), then the nearest overall
    if ahead is not None:
        cosang = ((xs - pt[0]) * ahead[0] + (ys - pt[1]) * ahead[1]) / np.maximum(d, 1e-9)
        fwd = (cosang >= np.cos(np.radians(45.0))) & (d > 1e-6)
        if fwd.any():
            i = int(np.where(fwd, d, np.inf).argmin())
    return float(d[i]), np.array([xs[i], ys[i]]), "the sea"


def snap(eng: Engine, layer: str, node: str, to: str, tolerance_m: float | None, reason: str | None) -> dict:
    """Move a node onto the nearest sea / zone edge / river within the tolerance; says what it snapped to, or refuses with the distances found."""
    if to not in ("auto", "sea", "zone_edge", "zone", "river"):
        raise ModelError("to must be 'auto', 'sea', 'zone_edge' (or 'zone') or 'river'")
    to = "zone_edge" if to == "zone" else to

    def fn(p0: Project) -> dict:
        lay = _net(p0, layer)
        n = G.find_node(lay, node)
        p, ev, k, grid, H = _below(eng, lay)
        tol = float(tolerance_m if tolerance_m is not None else lay["snap_tolerance_m"])
        pt = np.array([n["x"], n["y"]])
        cands: list[tuple[float, np.ndarray, str]] = []
        if to in ("auto", "sea"):
            c = _sea_candidate(lay, node, pt, p, grid, H, tol)
            if c is not None:
                cands.append(c)
        if to in ("auto", "zone_edge"):
            g = shapely.Point(*pt)
            for j in range(k - 1, -1, -1):
                lj, rj = p.layers[j], ev.results[j]
                if lj["type"] not in ("zone", "island") or not lj["visible"] or rj.shape is None or rj.shape.empty:
                    continue
                q = shapely.ops.nearest_points(g, rj.shape.geom.boundary)[1]
                cands.append((float(g.distance(q)), np.array([q.x, q.y]), f"an edge of {lj['name']!r}"))
        if to in ("auto", "river"):
            for j in range(k - 1, -1, -1):
                lj, rj = p.layers[j], ev.results[j]
                nd = rj.data.get("net") if rj.data else None
                if lj["type"] != "network" or not lj["visible"] or nd is None or nd.kind == "path" or nd.n == 0:
                    continue
                d = np.hypot(nd.X - pt[0], nd.Y - pt[1])
                i = int(d.argmin())
                cands.append((float(d[i]), np.array([nd.X[i], nd.Y[i]]), f"the river {lj['name']!r}"))
        near = sorted([c for c in cands if c[0] <= tol], key=lambda c: c[0])
        if not near:
            seen = ", ".join(f"{c[2]} at {c[0]:.0f} m" for c in sorted(cands, key=lambda c: c[0])[:3]) or "nothing of that kind"
            raise ModelError(f"nothing within {tol:.0f} m of node {node!r} to snap to ({seen}); raise tolerance_m or move the node closer")
        d, q, what = near[0]
        n["x"], n["y"] = float(q[0]), float(q[1])
        _renormalise(p0, lay)
        return {"snapped_to": what, "moved_m": round(d, 1), "node": node, "x_m": round(float(q[0]), 1), "y_m": round(float(q[1]), 1)}

    return _ok(eng.edit("edit_graph", reason, fn))


def extend_to_sea(eng: Engine, layer: str, node: str | None, reason: str | None) -> dict:
    """Extend a river from its mouth down to the sea along the ground below the layer: a route that prefers downhill and crosses a small pit if it must."""

    def fn(p0: Project) -> dict:
        lay = _net(p0, layer)
        if lay["kind"] == "path":
            raise ModelError("extend_to_sea is for rivers and canyons")
        sinks = [n["id"] for n in lay["nodes"] if not any(lk[0] == n["id"] for lk in lay["links"])]
        if node is None:
            if len(sinks) != 1:
                raise ModelError(f"{len(sinks)} nodes have no outgoing link ({sinks}); name the one to extend with node=")
            node_id = sinks[0]
        else:
            node_id = node
        n = G.find_node(lay, node_id)
        if any(lk[0] == node_id for lk in lay["links"]):
            raise ModelError(f"node {node_id!r} already has an outgoing link; extend a mouth (a node with none)")
        p, ev, k, grid, H = _below(eng, lay)
        route = NET.downhill_route(H, grid, (n["x"], n["y"]), p.world["sea_level_m"])
        if route is None:
            raise ModelError(f"the sea cannot be reached from node {node_id!r} at ({n['x']:.0f}, {n['y']:.0f}) m: it is in a closed basin. Move the mouth, or lower a rim with an inset zone")
        pts = NET.simplify_polyline(route, max(grid.mpp * 2.0, 25.0))[1:]
        if not pts:
            return {"added_nodes": 0, "note": "the mouth is already at the sea"}
        prev, new_ids = node_id, []
        for q in pts:
            nid = G.next_id(lay, "n", reuse_gaps=True)
            lay["nodes"].append({"id": nid, "x": float(q[0]), "y": float(q[1])})
            lay["links"].append([prev, nid])
            new_ids.append(nid)
            prev = nid
        _renormalise(p0, lay)
        return {"added_nodes": len(new_ids), "node_ids": new_ids, "ends_at_m": [round(pts[-1][0], 1), round(pts[-1][1], 1)]}

    return _ok(eng.edit("edit_graph", reason, fn))


def set_outlet(eng: Engine, zone: str, outlet_layer: str | None = None, outlet_node: str | None = None, reason: str | None = None) -> dict:
    """A lake zone takes its water level from the water surface of a river / canyon node (so the lake and the river that drains it agree); neither given: back to level 'fill'."""

    def fn(p: Project) -> dict:
        lay = p.layer(zone)
        _locked(lay)
        if lay["type"] != "zone":
            raise ModelError(f"{lay['name']!r} is not a zone")
        keep = {k: v for k, v in (lay.get("water") or {}).items() if k not in ("level", "level_m", "outlet", "outlets", "kind")}
        if outlet_layer is None and outlet_node is None:
            lay["water"] = LK.normalise_water({**keep, "kind": "lake", "level": "fill"})
            return {"level": "fill"}
        if outlet_layer is None or outlet_node is None:
            raise ModelError("give both outlet_layer and outlet_node, or neither")
        net = p.layer(outlet_layer)
        if net["type"] != "network" or net["kind"] == "path" or outlet_node not in {n["id"] for n in net["nodes"]}:
            raise ModelError(f"{outlet_layer!r} has no river / canyon node {outlet_node!r}")
        lay["water"] = LK.normalise_water({**keep, "kind": "lake", "level": "outlet", "outlet": {"layer": net["name"], "node": outlet_node}})
        return {"level": "outlet", "outlet": lay["water"]["outlets"][0]}

    return _ok(eng.edit("update_layer", reason, fn))


# ---------------------------------------------------------------------------
# reads: the long profile and the cross-section
# ---------------------------------------------------------------------------


def _river_result(eng: Engine, layer: str):
    p = eng.project
    lay = p.layer(layer)
    if lay["type"] != "network":
        raise ModelError(f"{lay['name']!r} is not a network")
    ev = eng.evaluation()
    k = p.index_of(lay["id"])
    r = ev.results[k]
    nd = r.data.get("net") if r.data else None
    return lay, k, ev, r, nd


def long_profile(eng: Engine, layer: str, link_index: int | None = None) -> dict:
    """The longitudinal profile of a river / canyon layer: distance along, water surface, bed and terrain at up to 60 points per link, plus the waterfalls and forced cuts."""
    lay, k, ev, r, nd = _river_result(eng, layer)
    if nd is None:
        return {"problem": r.info.get("problem", "not evaluated")}
    out = []
    for li, (a, b, s0, s1) in enumerate(nd.links):
        if link_index is not None and li != link_index:
            continue
        idx = np.nonzero(nd.link == li)[0]
        idx = idx[np.argsort(nd.along[idx], kind="stable")]
        pick = idx[np.linspace(0, len(idx) - 1, min(60, len(idx))).astype(int)]
        water = nd.water if nd.kind != "path" else nd.bed
        out.append({"link": [a, b], "points": [[round(float(nd.along[i]), 1), round(float(water[i]), 2), round(float(nd.bed[i]), 2), round(float(nd.T[i]), 2)] for i in pick],
                    "columns": ["metres_along_link", "water_m", "bed_m", "terrain_m"],
                    "monotone": bool(np.all(np.diff(water[idx[nd.T[idx] > nd.params.get("sea", -1e9)]]) <= 1e-6))})  # the water surface only; below sea level it is the seabed
    return {"kind": nd.kind, "links": out, "waterfalls": [{k_: v for k_, v in w.items() if k_ not in ("foot_sample", "link", "top_sample")} for w in nd.waterfalls], "forced_cuts": nd.forced, "mouths": nd.mouths}


def _start_sample(nd, lay: dict, node: str | None, link: int | None, along_m: float | None) -> int:
    if node is not None:
        for li, (a, b, s0, s1) in enumerate(nd.links):
            if a == node:
                return s0
            if b == node:
                return s1
        raise ModelError(f"node {node!r} is not on a link of {lay['name']!r}")
    li = 0 if link is None else int(link)
    if not 0 <= li < len(nd.links):
        raise ModelError(f"link {li} does not exist; the layer has {len(nd.links)}")
    idx = np.nonzero(nd.link == li)[0]
    idx = idx[np.argsort(nd.along[idx], kind="stable")]
    target = (nd.along[idx[-1]] / 2.0) if along_m is None else float(along_m)
    return int(idx[int(np.argmin(np.abs(nd.along[idx] - target)))])


def cross_section(eng: Engine, layer: str, node: str | None = None, link: int | None = None, along_m: float | None = None, half_width_m: float | None = None) -> dict:
    """The river's cross-section as data, across the centreline at a node (or `along_m` metres along `link`): the ground before this layer and the section it leaves,
    left positive, with the water, the bed and the settings used on each side."""
    lay, k, ev, r, nd = _river_result(eng, layer)
    if nd is None or nd.n == 0 or nd.kind == "path":
        return {"problem": r.info.get("problem", "a path has no river cross-section" if nd is not None and nd.kind == "path" else "not evaluated")}
    i = _start_sample(nd, lay, node, link, along_m)
    p = eng.project
    grid = Grid(p.world["resolution"], p.world["metres_per_pixel"])
    before = ev.results[k - 1].H_after if k > 0 else np.zeros((grid.resolution, grid.resolution), dtype=np.float32)
    after = r.H_after
    reach = float(nd.hw[i] + nd.sec["reach"][i])
    R = float(half_width_m) if half_width_m is not None else min(reach, 600.0)
    step = max(grid.mpp / 2.0, R / 300.0)
    offs = np.arange(-R, R + 1e-9, step)
    nx, ny = -nd.ty[i], nd.tx[i]  # the left normal
    xs, ys = nd.X[i] + nx * offs, nd.Y[i] + ny * offs
    g0, g1 = NET._bilinear(before, grid, xs, ys), NET._bilinear(after, grid, xs, ys)
    sec = nd.sec
    side = {s: {k_: (None if isinstance(sec[k_ + s][i], float) and np.isnan(sec[k_ + s][i]) else float(sec[k_ + s][i])) for k_ in ("wall_deg", "bank_width_m", "bank_height_m", "approach_width_m", "approach_deg", "approach_fade_m")} for s in ("_l", "_r")}
    for s in ("_l", "_r"):
        side[s]["bank_shape"] = SEC.BANK_SHAPES[int(sec["bank_shape" + s][i])]
        side[s]["approach_shape"] = SEC.APPROACH_SHAPES[int(sec["approach_shape" + s][i])]
        side[s]["levee"] = bool(sec["levee" + s][i])
    return {"at": {"x": round(float(nd.X[i]), 1), "y": round(float(nd.Y[i]), 1), "link": int(nd.link[i]), "along_m": round(float(nd.along[i]), 1)}, "direction": [round(float(nd.tx[i]), 4), round(float(nd.ty[i]), 4)],
            "water_m": round(float(nd.water[i]), 2), "bed_m": round(float(nd.bed[i]), 2), "channel_width_m": round(float(2 * nd.hw[i]), 2), "depth_m": round(float(nd.dch[i]), 2), "shape": SEC.CHANNEL_SHAPES[int(nd.prof[i])],
            "bend": round(float(nd.bend[i]), 3), "left": side["_l"], "right": side["_r"], "columns": ["offset_m_left_positive", "ground_before_m", "section_m"],
            "points": [[round(float(o), 2), round(float(a), 2), round(float(b), 2)] for o, a, b in zip(offs, g0, g1)]}


def line_data(eng: Engine, layer: str, node: str | None = None, link: int | None = None, along_m: float | None = None, half_width_m: float | None = None) -> dict:
    """What `sample(at='line', args={layer})` returns for a river: its cross-section and its long profile."""
    return {"cross_section": cross_section(eng, layer, node, link, along_m, half_width_m), "long_profile": long_profile(eng, layer, link)}
