"""Partitions: border lines that cut the island into cells.

The lines (and any network flagged partition_boundary) are clipped to the island, their loose ends snapped onto the nearest other line or
the coast, noded together with the coast, and polygonised. A cell keeps its identity through edits by a stored label point (layer["cells"]):
after a line moves, each label finds the polygon it now lies in. A polygon with no label gets one (materialise_cells); a label that finds no
polygon is an orphan (W_PARTITION_ORPHAN)."""

from __future__ import annotations

import json

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon
from shapely.ops import nearest_points, polygonize, polylabel, unary_union

from ridgelifter.cache import BoundedCache
from ridgelifter.geom import ResolvedShape, register_cell_resolver, resolve_shape

_CACHE = BoundedCache(max_items=24)


class PartitionResult:
    def __init__(self) -> None:
        self.cells: list[dict] = []  # {"label": str | None, "poly": Polygon, "arcs": [...]}  (label None = no stored label point yet)
        self.orphans: list[str] = []  # labels whose point lies in no polygon, or in a polygon another label already owns
        self.problem: str | None = None
        self.lines_used: list[dict] = []  # {"id", "geom"} after clipping, for the editor / diagnostics

    def by_label(self, label: str) -> dict | None:
        return next((c for c in self.cells if c["label"] == label), None)


def island_geom(project):
    isl = project.island()
    if isl is None:
        return None
    rs = resolve_shape(project, isl)
    return None if rs.empty else rs.geom


def boundary_networks(project) -> list[dict]:
    return [x for x in project.layers if x["type"] == "network" and x.get("partition_boundary") and x["visible"]]


def source_lines(project, layer: dict) -> list[tuple[str, list[list[float]]]]:
    """(source id, polyline) for the partition's own lines, then for each boundary network link."""
    out = [(ln["id"], ln["points"]) for ln in layer["lines"]]
    for net in boundary_networks(project):
        nodes = {n["id"]: (n["x"], n["y"]) for n in net["nodes"]}
        for a, b in net["links"]:
            if a in nodes and b in nodes:
                out.append((f"net:{net['id']}:{a}-{b}", [list(nodes[a]), list(nodes[b])]))
    return out


def inputs_signature(project, layer: dict) -> object:
    """Everything a partition's cells depend on, for the layer cache."""
    isl = project.island()
    return {
        "lines": layer["lines"], "snap": layer["snap_m"], "cells": layer["cells"],
        "island": isl["shape"] if isl is not None else None,
        "nets": [[n["id"], n["nodes"], n["links"]] for n in boundary_networks(project)],
    }


def _snap_ends(lines: list[tuple[str, np.ndarray]], coast: LineString, snap_m: float) -> list[tuple[str, np.ndarray]]:
    """Move each loose end onto the nearest other line or the coast when it is within snap_m (the line is extended or shortened to meet it)."""
    out = []
    for i, (lid, pts) in enumerate(lines):
        pts = np.array(pts, dtype=float)
        others = [coast] + [LineString(q) for j, (_, q) in enumerate(lines) if j != i and len(q) >= 2]
        target = unary_union(others)
        for end in (0, -1):
            p = Point(pts[end])
            if target.distance(p) <= snap_m:
                q = nearest_points(target, p)[0]
                pts[end] = (q.x, q.y)
        out.append((lid, pts))
    return out


def _arcs(poly: Polygon, line_geoms: list[tuple[str, object]], coast: LineString, others: list[tuple[str, Polygon | None]]) -> list[dict]:
    """The boundary of a cell in arcs: consecutive segments from the same source (a line, a network link or the coast). Each arc:
    {"src": id | "coast", "neighbour": label-index | None, "start": i, "end": j (segment indices in the exterior ring)}."""
    ring = np.asarray(poly.exterior.coords)
    n = len(ring) - 1
    srcs = []
    for k in range(n):
        mid = Point(0.5 * (ring[k] + ring[k + 1]))
        best, bd = "coast", coast.distance(mid)
        for lid, g in line_geoms:
            d = g.distance(mid)
            if d < bd - 1e-9:
                best, bd = lid, d
        srcs.append(best)
    # rotate so the sequence starts at a change of source
    start = 0
    for k in range(n):
        if srcs[k] != srcs[k - 1]:
            start = k
            break
    arcs: list[dict] = []
    for step in range(n):
        k = (start + step) % n
        if arcs and arcs[-1]["src"] == srcs[k]:
            arcs[-1]["segs"].append(k)
        else:
            arcs.append({"src": srcs[k], "segs": [k]})
    for a in arcs:
        k = a["segs"][len(a["segs"]) // 2]
        mid = Point(0.5 * (ring[k] + ring[k + 1]))
        a["neighbour"] = None
        if a["src"] != "coast":
            for idx, op in others:
                if op is not None and op.distance(mid) < 1e-6:
                    a["neighbour"] = idx
                    break
    return arcs


def compute(project, layer: dict) -> PartitionResult:
    key = json.dumps(inputs_signature(project, layer), sort_keys=True, default=str)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    res = PartitionResult()
    isl = island_geom(project)
    if isl is None:
        res.problem = "there is no island: a partition cuts the island into cells"
    else:
        try:
            _compute(project, layer, isl, res)
        except Exception as ex:  # noqa: BLE001  (a bad line set must not break the whole evaluation)
            res.cells, res.problem = [], f"could not cut the island: {ex}"
    _CACHE.put(key, res)
    return res


def _compute(project, layer: dict, isl, res: PartitionResult) -> None:
    coast = isl.boundary if isl.geom_type == "Polygon" else unary_union([g.boundary for g in isl.geoms])
    src = [(lid, np.asarray(pts, dtype=float)) for lid, pts in source_lines(project, layer)]
    src = _snap_ends(src, coast, layer["snap_m"])
    clipped: list[tuple[str, object]] = []
    for lid, pts in src:
        g = LineString(pts).intersection(isl.buffer(0.01))
        if g.is_empty:
            continue
        clipped.append((lid, g))
    res.lines_used = [{"id": lid, "geom": g} for lid, g in clipped]
    noded = shapely.union_all([coast] + [g for _, g in clipped], grid_size=0.01)  # v5 B10: a 1 cm noding grid makes a snapped end an exact node
    polys = [p for p in polygonize(noded) if p.area > 1.0 and isl.buffer(0.5).contains(p.representative_point())]
    # stable order: north to south, west to east, so numbering is deterministic
    polys.sort(key=lambda p: (-round(p.representative_point().y, 0), round(p.representative_point().x, 0)))
    labels = list(layer["cells"])
    claimed: dict[int, str] = {}
    stray: list[dict] = []
    for c in labels:
        pt = Point(c["x"], c["y"])
        for i, p in enumerate(polys):
            if i not in claimed and p.contains(pt):
                claimed[i] = c["label"]
                break
        else:
            stray.append(c)
    # a label whose point fell outside every free polygon (a border moved past it): give it the nearest free polygon, and say where its
    # point should go (materialise_cells moves it), so a border drag does not orphan a cell. What cannot be paired is an orphan.
    moved: dict[int, tuple[float, float]] = {}
    for c in sorted(stray, key=lambda q: q["label"]):
        free = [i for i in range(len(polys)) if i not in claimed]
        if free and len(stray) <= len(free):
            pt = Point(c["x"], c["y"])
            i = min(free, key=lambda j: polys[j].distance(pt))
            bx0, by0, bx1, by1 = polys[i].bounds
            if polys[i].distance(pt) <= 0.35 * max(bx1 - bx0, by1 - by0):
                claimed[i] = c["label"]
                moved[i] = None
                continue
        res.orphans.append(c["label"])
    line_geoms = [(lid, g) for lid, g in clipped]
    for i, p in enumerate(polys):
        others = [(j, q) for j, q in enumerate(polys) if j != i]
        arcs = _arcs(p, line_geoms, coast, others)
        res.cells.append({"label": claimed.get(i), "poly": p, "index": i, "arcs": arcs, "relocate": i in moved})


def cell_polygon(res: PartitionResult, label: str):
    c = res.by_label(label)
    return None if c is None else c


def materialise_cells(project) -> list[str]:
    """Give every unlabelled cell a stored label point (its pole of inaccessibility), and drop nothing. Returns the partition names changed."""
    changed: list[str] = []
    for lay in project.layers:
        if lay["type"] != "partition":
            continue
        res = compute(project, lay)
        for c in res.cells:  # a label that was paired with a polygon its point is not in: move the point inside
            if c.get("relocate") and c["label"]:
                pt = polylabel(c["poly"], tolerance=1.0)
                for q in lay["cells"]:
                    if q["label"] == c["label"]:
                        q["x"], q["y"] = round(float(pt.x), 2), round(float(pt.y), 2)
                changed.append(lay["name"])
        todo = [c for c in res.cells if c["label"] is None]
        if not todo:
            continue
        used = {c["label"] for c in lay["cells"]}
        n = 0
        for c in todo:
            while f"c{n + 1}" in used:
                n += 1
            n += 1
            lab = f"c{n}"
            used.add(lab)
            pt = polylabel(c["poly"], tolerance=1.0)
            lay["cells"].append({"label": lab, "x": round(float(pt.x), 2), "y": round(float(pt.y), 2)})
        changed.append(lay["name"])
    return changed


def resolve_cell(project, sh: dict) -> ResolvedShape:
    """A cell of a partition layer: the polygon the stored label point lies in; its edges are the arcs of the boundary, one id per arc."""
    try:
        pl = project.layer(sh["partition"])
    except ValueError:
        return ResolvedShape(None, problem=f"orphaned: partition layer {sh['partition']!r} no longer exists")
    if pl["type"] != "partition":
        return ResolvedShape(None, problem=f"{pl['name']!r} is not a partition layer")
    res = compute(project, pl)
    if res.problem:
        return ResolvedShape(None, problem=res.problem)
    cell = res.by_label(sh["label"])
    if cell is None:
        return ResolvedShape(None, problem=f"orphaned: cell {sh['label']!r} of {pl['name']!r} has no region any more (its lines merged it away or it left the island)")
    poly = cell["poly"]
    ring = np.asarray(poly.exterior.coords, dtype=np.float64)
    ids = np.zeros(len(ring) - 1, dtype=np.int64)
    info: list[dict] = []
    for a_i, a in enumerate(cell["arcs"]):
        for k in a["segs"]:
            ids[k] = a_i
        nb = a["neighbour"]
        label = res.cells[nb]["label"] if nb is not None else None
        info.append({"kind": "coast" if a["src"] == "coast" else "line", "src": a["src"], "neighbour": label})
    rings = [(ring, ids)]
    n = len(info)
    for hole in poly.interiors:
        hr = np.asarray(hole.coords, dtype=np.float64)
        rings.append((hr, np.full(len(hr) - 1, n, dtype=np.int64)))
        info.append({"kind": "line", "src": "hole", "neighbour": None})
        n += 1
    lower = [c["poly"] for c in res.cells if c["index"] < cell["index"]]
    return ResolvedShape(poly, rings, n, edge_info=info, lower_cells=lower)


register_cell_resolver(resolve_cell)
