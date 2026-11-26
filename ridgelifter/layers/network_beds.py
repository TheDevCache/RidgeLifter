"""River beds, steps and waterfalls for the network layer (the design notes: split out of network.py)."""

from __future__ import annotations

import numpy as np
import shapely
from ridgelifter.edgeprofile import _edge_groups
from ridgelifter.kernel import LayerResult
from ridgelifter.geom import Grid
from ridgelifter.model import Project
from ridgelifter.layers import deck as DK
from ridgelifter.layers.network_data import NetData
from ridgelifter.layers.network_routes import route_label


def _topo_order(layer: dict) -> list[str]:
    ids = [n["id"] for n in layer["nodes"]]
    indeg = {i: 0 for i in ids}
    out: dict[str, list[str]] = {i: [] for i in ids}
    for a, b in layer["links"]:
        indeg[b] += 1
        out[a].append(b)
    q = [i for i in ids if indeg[i] == 0]
    order = []
    while q:
        n = q.pop(0)
        order.append(n)
        for m in out[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                q.append(m)
    return order if len(order) == len(ids) else ids  # a path graph may loop: no order needed


def _cliff_edge_near(project: Project, results: list[LayerResult], k: int, pt: tuple[float, float], tol: float):
    """The nearest zone / island edge with a cliff profile within tol of pt: (distance, point, outward unit normal, width, layer name)."""
    best = None
    p = shapely.Point(*pt)
    for j in range(k - 1, -1, -1):
        lj = project.layers[j]
        r = results[j]
        if lj["type"] not in ("zone", "island") or not lj["visible"] or r.shape is None or r.shape.empty:
            continue
        cfg = lj["coast"] if lj["type"] == "island" else lj["edges"]
        groups, gmap = _edge_groups(cfg, r.shape.n_edges)
        for ring, ids in r.shape.rings:
            a, b = ring[:-1], ring[1:]
            ab = b - a
            denom = np.maximum((ab * ab).sum(axis=1), 1e-12)
            t = np.clip(((np.array(pt) - a) * ab).sum(axis=1) / denom, 0.0, 1.0)
            proj = a + ab * t[:, None]
            d = np.hypot(*(np.array(pt) - proj).T)
            i = int(d.argmin())
            if d[i] > tol or (best is not None and d[i] >= best[0]):
                continue
            g = groups[int(gmap[int(ids[i]) % len(gmap)])]
            if not g["type"].startswith("cliff"):
                continue
            seg = ab[i] / max(float(np.hypot(*ab[i])), 1e-9)
            nrm = np.array([seg[1], -seg[0]])  # a normal; point it outward (away from the footprint's inside)
            probe = shapely.Point(*(proj[i] + nrm * 2.0))
            if r.shape.geom.contains(probe):
                nrm = -nrm
            width = float(g.get("width_m") or (cfg["default"].get("width_m") or 200.0)) if lj["type"] == "zone" else float(g.get("shelf_width_m", 300.0))
            best = (float(d[i]), proj[i].copy(), nrm, min(width, 400.0), lj["name"])
    return best


def _river_beds(project: Project, layer: dict, k: int, results: list[LayerResult], nd: NetData, grid: Grid, nodes: dict) -> None:
    fall = layer["min_fall"]
    canyon = nd.kind == "canyon"
    # raw wl: the terrain less the channel (and the valley, for a canyon)
    raw = nd.T - nd.dch - nd.valley_depth
    wl = raw.copy()
    order = _topo_order(layer)
    out_links: dict[str, list[int]] = {i: [] for i in nodes}
    in_links: dict[str, list[int]] = {i: [] for i in nodes}
    for li, (a, b, s0, s1) in enumerate(nd.links):
        out_links[a].append(li)
        in_links[b].append(li)
    node_water: dict[str, float] = {}
    mouths = []
    # extensions over a cliff for sinks that stand on a cliff edge (the river leaves the map's solid ground over it)
    ext_samples: list[dict] = []
    tol = layer["snap_tolerance_m"]
    sea = nd.params["sea"]
    for nid in order:
        if in_links[nid]:
            node_water[nid] = min(float(wl[nd.links[li][3]]) for li in in_links[nid])
        else:
            li0 = out_links[nid][0] if out_links[nid] else None
            node_water[nid] = float(raw[nd.links[li0][2]]) if li0 is not None else 0.0
        for li in out_links[nid]:
            a, b, s0, s1 = nd.links[li]
            seg = slice(s0, s1 + 1)
            ds = np.diff(nd.along[seg], prepend=nd.along[seg][0])
            c = np.minimum(raw[seg] + fall * nd.along[seg], node_water[nid] + fall * nd.along[seg][0])
            run = np.minimum.accumulate(c) - fall * nd.along[seg]
            wl[seg] = run
    # confluences: a branch whose end hangs above the node wl is brought down to it (gently, at the least fall)
    for nid, ins in in_links.items():
        if len(ins) < 2:
            continue
        target = min(float(wl[nd.links[li][3]]) for li in ins)
        for li in ins:
            a, b, s0, s1 = nd.links[li]
            seg = slice(s0, s1 + 1)
            remaining = nd.along[s1] - nd.along[seg]
            wl[seg] = np.minimum(wl[seg], target + fall * remaining)
    # sinks: do they reach water?
    for nid in order:
        if out_links[nid] or not in_links[nid]:
            continue
        li = in_links[nid][0]
        s1 = nd.links[li][3]
        x, y = float(nd.X[s1]), float(nd.Y[s1])
        ground = float(nd.T[s1])
        info = {"node": nid, "x": x, "y": y, "ground_m": round(ground, 2)}
        if ground <= sea + 0.5 or float(wl[s1]) <= sea + 0.05:
            info["ends_in"] = "sea"
        else:
            edge = _cliff_edge_near(project, results, k, (x, y), tol)
            if edge is not None:
                info["ends_in"] = "waterfall"
                info["edge_layer"] = edge[4]
                ext_samples.append({"li": li, "from": (x, y), "normal": edge[2], "length": edge[3], "water0": float(wl[s1])})
            else:
                other = _other_river_water(project, results, k, (x, y), max(tol, 2 * grid.mpp))
                if other is not None:
                    info["ends_in"] = "river"
                    info["joins"] = other[1]
                    t = other[0]
                    remaining = nd.along[s1] - nd.along[nd.links[li][2]:s1 + 1]
                    seg = slice(nd.links[li][2], s1 + 1)
                    wl[seg] = np.minimum(wl[seg], t + fall * remaining)
                else:
                    info["ends_in"] = None
        mouths.append(info)
    _set_beds(layer, nd, nodes, in_links, out_links, wl, mouths, sea)
    _apply_steps(layer, nd, nodes, in_links, out_links, order, wl, sea)
    #.1 (B6): below sea level the river ends. It follows the seabed there and carves nothing (channel depth 0).
    submerged = nd.T <= sea
    wl[submerged] = nd.T[submerged]
    nd.dch = np.where(submerged, 0.0, nd.dch)
    nd.water = wl
    nd.bed = wl - nd.dch
    # v6 B17, 5.3.1f 3.4: a node's water surface is read from the FINISHED surface (after pins, even grades, steps and the sea clamp), so a lake levelled on an outlet node follows a pinned outlet
    for nid in nodes:
        if in_links[nid]:
            node_water[nid] = min(float(wl[nd.links[li][3]]) for li in in_links[nid])
        elif out_links[nid]:
            node_water[nid] = float(wl[nd.links[out_links[nid][0]][2]])
    nd.node_water = node_water
    nd.mouths = mouths
    if ext_samples:
        nd.params["_ext_pending"] = ext_samples  # terrain under the extension is read in eval_network (it needs H_before)
    # forced cuts and waterfalls
    nominal = nd.sec["rise"] + nd.valley_depth
    cut = (nd.T - nd.water) - nominal
    max_cut = layer["max_cut_m"]
    bad = cut > max_cut
    forced = []
    if bad.any():
        idx = np.nonzero(bad)[0]
        # group contiguous samples of one link
        start = idx[0]
        prev = idx[0]
        for i in list(idx[1:]) + [None]:
            if i is None or i != prev + 1 or nd.link[i] != nd.link[prev]:
                seg = np.arange(start, prev + 1)
                w = int(seg[np.argmax(cut[seg])])
                forced.append({"x": float(nd.X[w]), "y": float(nd.Y[w]), "extra_cut_m": round(float(cut[w]), 1), "length_m": round(float(nd.along[prev] - nd.along[start]), 1)})
                if i is not None:
                    start = i
            if i is not None:
                prev = i
    nd.forced = forced
    _find_waterfalls(nd, grid)


def _set_beds(layer: dict, nd: NetData, nodes: dict, in_links: dict, out_links: dict, wl: np.ndarray, mouths: list, sea: float) -> None:
    """: beds you can set. A node with bed_mode 'absolute' pins the wl at sea level + bed_m. With grade 'natural' the pin is applied as an offset
    that fades to nothing along the adjacent links; with grade 'even' the wl falls evenly with distance between the pinned nodes (absolute nodes,
    sources at their natural wl, and the mouth at sea level - mouth_depth_m): one switch replaces the hand calculation. In place on `wl`."""
    if nd.kind == "path" or not nd.links:
        return
    node_s: dict[str, int] = {}
    for (a, b, s0, s1) in nd.links:
        node_s.setdefault(a, s0)
        node_s.setdefault(b, s1)
    absolute = {n["id"]: sea + float(n["water_m"]) for n in layer["nodes"] if n.get("water_m") is not None and n["id"] in node_s}
    capped = []
    for nid in list(absolute):  # v7.2 A10: a water height set partway is held to the ground at the node (the bank top): water never stands above its banks
        top = float(nd.T[node_s[nid]])
        if absolute[nid] > top:
            capped.append({"node": nid, "asked_m": round(absolute[nid] - sea, 2), "cap_m": round(top - sea, 2), "x": float(nd.X[node_s[nid]]), "y": float(nd.Y[node_s[nid]])})
            absolute[nid] = top
    nd.params["water_capped"] = capped
    even = layer.get("grade") == "even" and nd.kind == "river"
    if not absolute and not even:
        return

    def link_len(li: int) -> float:
        a, b, s0, s1 = nd.links[li]
        return float(nd.along[s1] - nd.along[s0])

    if even:
        pinned: dict[str, float] = {}
        for nid in nodes:
            if nid not in node_s:
                continue
            if not in_links[nid]:
                pinned[nid] = float(wl[node_s[nid]])  # a source keeps its natural wl
        for m in mouths:
            if m.get("node") in node_s:
                pinned[m["node"]] = float(wl[node_s[m["node"]]]) if m.get("ends_in") != "sea" else sea
        pinned.update(absolute)

        def walk(nid: str, links: dict, forward: bool):
            d = 0.0
            seen = set()
            while nid not in pinned and links[nid] and nid not in seen:
                seen.add(nid)
                li = links[nid][0]
                d += link_len(li)
                nid = nd.links[li][1] if forward else nd.links[li][0]
            return (nid, d) if nid in pinned else (None, 0.0)

        nbed: dict[str, float] = {}
        for nid in node_s:
            if nid in pinned:
                nbed[nid] = pinned[nid]
                continue
            q, dq = walk(nid, out_links, True)
            u, du = walk(nid, in_links, False)
            if q is None or u is None:
                nbed[nid] = float(wl[node_s[nid]])
            else:
                nbed[nid] = pinned[u] + (pinned[q] - pinned[u]) * du / max(du + dq, 1e-9)
        for li, (a, b, s0, s1) in enumerate(nd.links):
            seg = slice(s0, s1 + 1)
            L = max(float(nd.along[s1] - nd.along[s0]), 1e-9)
            f = (nd.along[seg] - nd.along[s0]) / L
            wl[seg] = np.minimum.accumulate(nbed[a] + (nbed[b] - nbed[a]) * f)
        return
    for nid, target in absolute.items():
        delta = target - float(wl[node_s[nid]])
        for li in out_links[nid]:
            a, b, s0, s1 = nd.links[li]
            seg = slice(s0, s1 + 1)
            L = max(float(nd.along[s1] - nd.along[s0]), 1e-9)
            wl[seg] += delta * (1.0 - (nd.along[seg] - nd.along[s0]) / L)
        for li in in_links[nid]:
            a, b, s0, s1 = nd.links[li]
            seg = slice(s0, s1 + 1)
            L = max(float(nd.along[s1] - nd.along[s0]), 1e-9)
            wl[seg] += delta * ((nd.along[seg] - nd.along[s0]) / L)
    for (a, b, s0, s1) in nd.links:
        seg = slice(s0, s1 + 1)
        wl[seg] = np.minimum.accumulate(wl[seg])


def _apply_steps(layer: dict, nd: NetData, nodes: dict, in_links: dict, out_links: dict, order: list, wl: np.ndarray, sea: float) -> None:
    """: a node with drop_m makes a designed waterfall: from the node, the wl falls drop_m over run_m (default: a quarter of drop_m, so it reads as a fall)
    and stays at or below that downstream, following the ground where it falls further. Pools at the lip (lip_pool_*) and the foot (pool_*) are recorded for the pool pass. In place on `wl`."""
    nd.steps = []
    if nd.kind == "path":
        return
    any_step = False
    for n in layer["nodes"]:
        drop = float(n.get("drop_m") or 0.0)
        if drop <= 0 or not out_links.get(n["id"]):
            continue
        any_step = True
        li = out_links[n["id"]][0]
        a, b, s0, s1 = nd.links[li]
        seg = slice(s0, s1 + 1)
        run = float(n.get("run_m") or max(drop * 0.25, 5.0))
        lip = float(wl[s0])
        t = np.clip((nd.along[seg] - nd.along[s0]) / run, 0.0, 1.0)
        ss = t * t * (3.0 - 2.0 * t)
        wl[seg] = np.minimum(wl[seg], lip - drop * ss)  # v7.2 A10: below the fall the water goes on following the ground (never held at the foot level, which left it floating)
        nd.steps.append({"node": n["id"], "link": li, "a0": float(nd.along[s0]), "a1": float(nd.along[s0]) + run, "drop_m": drop,
                         "pool_r": n.get("pool_radius_m"), "pool_depth": n.get("pool_depth_m"), "lip_r": n.get("lip_pool_radius_m"), "lip_depth": n.get("lip_pool_depth_m")})
    if not any_step:
        return
    # nothing downstream may sit above the foot of the step: carry the lowest level on through the later links, never raising a wl
    level: dict[str, float] = {}
    for nid in order:
        if in_links[nid]:
            level[nid] = min(float(wl[nd.links[li][3]]) for li in in_links[nid])
        for li in out_links[nid]:
            a, b, s0, s1 = nd.links[li]
            seg = slice(s0, s1 + 1)
            if nid in level:
                wl[seg] = np.minimum(wl[seg], level[nid])
            wl[seg] = np.minimum.accumulate(wl[seg])


def _other_river_water(project: Project, results: list[LayerResult], k: int, pt: tuple[float, float], tol: float):
    """(water surface height, layer name) of another river below this layer passing within tol of pt."""
    best = None
    for j in range(k - 1, -1, -1):
        lj, r = project.layers[j], results[j]
        nd: NetData | None = r.data.get("net") if r.data else None
        if lj["type"] != "network" or not lj["visible"] or nd is None or nd.kind == "path" or nd.n == 0:
            continue
        d = np.hypot(nd.X - pt[0], nd.Y - pt[1])
        i = int(d.argmin())
        if d[i] <= tol and (best is None or d[i] < best[2]):
            best = (float(nd.water[i]), lj["name"], float(d[i]))
    return best


def _node_bounds(project: Project, layer: dict, node: dict) -> tuple[float, float, list[dict]]:
    """The surface heights a path node allows: (lowest, highest, problems). surface_m pins it; min_m / max_m cap it; meets takes the deck's top there; under keeps `clearance_m` below the deck's underside."""
    lo, hi, probs = -1e9, 1e9, []
    x, y = float(node["x"]), float(node["y"])

    def prob(pin: str, why: str) -> None:
        probs.append({"node": node["id"], "pin": pin, "message": why, "x": x, "y": y})

    if node.get("min_m") is not None:
        lo = max(lo, float(node["min_m"]))
    if node.get("max_m") is not None:
        hi = min(hi, float(node["max_m"]))
    if node.get("surface_m") is not None:
        lo = max(lo, float(node["surface_m"]))
        hi = min(hi, float(node["surface_m"]))
    for key in ("meets", "under"):
        ref = node.get(key)
        if not ref:
            continue
        top, under, why = DK.heights_at_point(project, ref["deck"], x, y)
        if why:
            prob(f"{key} {ref['deck']}", why)
        elif key == "meets":
            lo, hi = max(lo, top), min(hi, top)
        else:
            hi = min(hi, under - float(ref.get("clearance_m", 4.5)))
    if lo > hi + 1e-9:
        prob("pins", f"the pins at this node conflict (the surface must be at least {lo:g} m and at most {hi:g} m); using the upper limit")
        lo = hi
    return lo, hi, probs


def _node_heights(nd: NetData, nodes: dict, bounds: dict, g: float) -> dict:
    """Surface height of every node of a path with pins: the ground at the node, clipped to its pins, then relaxed over the links so that no link needs more than the grade; the pins win."""
    pos_T: dict[str, float] = {}
    for a, b, s0, s1 in nd.links:
        pos_T.setdefault(a, float(nd.T[s0]))
        pos_T.setdefault(b, float(nd.T[s1]))
    z = {nid: pos_T.get(nid, 0.0) for nid in nodes}
    L = [(a, b, float(nd.along[s1])) for a, b, s0, s1 in nd.links]

    def clip() -> None:
        for nid, (lo, hi) in bounds.items():
            z[nid] = min(max(z[nid], lo), hi)

    clip()
    for _ in range(max(8, 4 * len(nodes))):
        moved = 0.0
        for a, b, d in L:
            lim = g * d
            for u, v in ((a, b), (b, a)):
                new = min(max(z[v], z[u] - lim), z[u] + lim)
                if v in bounds:
                    new = min(max(new, bounds[v][0]), bounds[v][1])  # a pinned node stays inside its pins while the others adjust to it
                moved = max(moved, abs(new - z[v]))
                z[v] = new
        clip()
        if moved < 1e-6:
            break
    return z


def _grade_path(nd: NetData, layer: dict, grid: Grid, project: Project | None = None) -> None:
    g = layer["defaults"]["max_grade"]
    P_ = nd.T.copy()
    worst, problems = [], []
    nodes = {n["id"]: n for n in layer["nodes"]}
    bounds: dict[str, tuple[float, float]] = {}
    for nid, n in nodes.items():
        if project is not None and any(n.get(k) is not None for k in ("surface_m", "min_m", "max_m", "meets", "under")):
            lo, hi, pr = _node_bounds(project, layer, n)
            bounds[nid] = (lo, hi)
            problems.extend(pr)
    if bounds:  # v8 B2: with pins, the nodes get their surface heights first (pinned ones where they must be, the rest following the ground as far as the grade allows), so neighbouring links meet
        node_z = _node_heights(nd, nodes, bounds, g)
        bounds = {nid: (z, z) for nid, z in node_z.items()}
        pinned_ids = {nid for nid in nodes if any(nodes[nid].get(k) is not None for k in ("surface_m", "min_m", "max_m", "meets", "under"))}
    else:
        pinned_ids = set()
    for li, (a, b, s0, s1) in enumerate(nd.links):
        seg = slice(s0, s1 + 1)
        z = nd.T[seg].copy()
        ds = np.maximum(np.diff(nd.along[seg], prepend=nd.along[seg][0]), 1e-6)
        ba, bb = bounds.get(a), bounds.get(b)
        if ba is not None and bb is not None:  # pinned ends: the road stays inside the cone of grades from both ends
            s = nd.along[seg] - nd.along[seg][0]
            Ltot = max(float(s[-1]), 1e-9)
            lower = np.maximum(ba[0] - g * s, bb[0] - g * (Ltot - s))
            upper = np.minimum(ba[0] + g * s, bb[0] + g * (Ltot - s))
            need = abs(bb[0] - ba[0]) / Ltot
            if need > g + 1e-3 and (a in pinned_ids or b in pinned_ids):  # the pins cannot be joined within the grade: keep them and climb evenly
                nid = a if a in pinned_ids else b
                problems.append({"node": nid, "pin": "height", "message": f"the road on its pinned heights needs a grade of {need:.3f} between {a} and {b}, over the limit max_grade = {g:g}", "x": float(nd.X[s0 if nid == a else s1]), "y": float(nd.Y[s0 if nid == a else s1]), "grade_needed": round(need, 3)})
                z = ba[0] + (bb[0] - ba[0]) * s / Ltot
            else:
                z = np.clip(z, lower, upper)
                for _ in range(4):
                    for i in range(1, len(z)):
                        z[i] = min(max(z[i], z[i - 1] - g * ds[i]), z[i - 1] + g * ds[i])
                    for i in range(len(z) - 2, -1, -1):
                        z[i] = min(max(z[i], z[i + 1] - g * ds[i + 1]), z[i + 1] + g * ds[i + 1])
                    z = np.clip(z, lower, upper)
        else:
            for _ in range(4):
                for i in range(1, len(z)):
                    z[i] = min(max(z[i], z[i - 1] - g * ds[i]), z[i - 1] + g * ds[i])
                for i in range(len(z) - 2, -1, -1):
                    z[i] = min(max(z[i], z[i + 1] - g * ds[i + 1]), z[i + 1] + g * ds[i + 1])
        P_[seg] = z
        natural = np.abs(np.diff(nd.T[seg])) / ds[1:]
        if len(natural) and natural.max() > g:
            i = int(natural.argmax()) + s0
            worst.append({"x": float(nd.X[i]), "y": float(nd.Y[i]), "natural_grade": round(float(natural.max()), 3), "held_to": g, "route": route_label(layer, a, b), "from": a, "to": b})
    nd.bed = P_
    nd.params["steep_spots"] = worst
    nd.params["pin_problems"] = problems
    nd.forced = []


def _find_waterfalls(nd: NetData, grid: Grid) -> None:
    """Re-detect waterfalls treating each link's samples plus its extension as one chain (the extension is appended after the real samples)."""
    wf = []
    for li, (a, b, s0, s1) in enumerate(nd.links):
        idx = np.nonzero(nd.link == li)[0]
        idx = idx[np.argsort(nd.along[idx], kind="stable")]
        if len(idx) < 3:
            continue
        ds = np.maximum(np.diff(nd.along[idx]), 1e-6)
        grad = -np.diff(nd.water[idx]) / ds
        steep = grad >= 0.55
        # a waterfall is reported only where the drop STARTS above sea level: below it the surface is the seabed
        steep &= nd.water[idx[:-1]] > nd.params.get("sea", -1e9)
        i = 0
        while i < len(steep):
            if not steep[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(steep) and steep[j + 1]:
                j += 1
            top, foot = idx[i], idx[j + 1]
            drop = float(nd.water[top] - nd.water[foot])
            if drop >= 5.0:
                wf.append({"x": float(nd.X[top]), "y": float(nd.Y[top]), "drop_m": round(drop, 1), "foot_x": float(nd.X[foot]), "foot_y": float(nd.Y[foot]), "link": li, "foot_sample": int(foot), "top_sample": int(top)})
            i = j + 1
    # designed steps are waterfalls whatever their gradient; they replace an auto-detected fall at the same place
    stepped: dict[int, dict] = {}
    for st in nd.steps:
        li = st["link"]
        idx = np.nonzero(nd.link == li)[0]
        idx = idx[np.argsort(nd.along[idx], kind="stable")]
        if len(idx) < 2:
            continue
        al = nd.along[idx]
        top = idx[int(np.searchsorted(al, st["a0"] - 1e-6))] if st["a0"] <= al[-1] else idx[-1]
        foot = idx[min(int(np.searchsorted(al, st["a1"])), len(idx) - 1)]
        span = max(st["a1"] - st["a0"], 2.0 * grid.mpp) + 1.0
        wf = [w for w in wf if w.get("designed") or not (w["link"] == li and abs(float(nd.along[w["top_sample"]]) - float(nd.along[top])) < span)]
        drop = float(nd.water[top] - nd.water[foot])
        w = {"x": float(nd.X[top]), "y": float(nd.Y[top]), "drop_m": round(drop, 1), "foot_x": float(nd.X[foot]), "foot_y": float(nd.Y[foot]), "link": li, "foot_sample": int(foot), "node": st["node"], "designed": True}
        wf.append(w)
        stepped[len(wf) - 1] = {"st": st, "top": int(top)}
    nd.waterfalls = wf
    pools = []
    for wi, w in enumerate(wf):
        f = w["foot_sample"]
        st = stepped.get(wi, {}).get("st")
        r = float(min(max(1.8 * nd.hw[f], 2.0 * grid.mpp), 90.0))
        depth = float(min(max(0.12 * w["drop_m"], 1.5), 9.0))
        if st:
            r = float(st["pool_r"]) if st.get("pool_r") else r
            depth = float(st["pool_depth"]) if st.get("pool_depth") is not None else depth
        if r > 0 and depth > 0:
            pools.append({"x": w["foot_x"], "y": w["foot_y"], "r": r, "depth": depth, "bed": float(nd.water[f] - nd.dch[f]), "level": float(nd.water[f])})
        if st and st.get("lip_r") and (st.get("lip_depth") or 0) > 0:
            tp = stepped[wi]["top"]
            pools.append({"x": float(nd.X[tp]), "y": float(nd.Y[tp]), "r": float(st["lip_r"]), "depth": float(st["lip_depth"]), "bed": float(nd.water[tp] - nd.dch[tp]), "level": float(nd.water[tp]), "lip": True})
    nd.pools = pools
