"""Export extras (v7.1 B2, B3): the height datum, and the roads, paths and rivers as lines (lines.json, lines.csv)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from ridgelifter import geo
from ridgelifter import graph as G
from ridgelifter.graph import chains
from ridgelifter.layers.network_routes import chain_name
from ridgelifter.model import ModelError, Project

NET_KINDS = ("river", "canyon", "path")
LINE_KINDS = ("valley", "cliff", "ridge")


def datum_offset(datum, sea_level_m: float, height: np.ndarray) -> tuple[str, float]:
    """(mode, offset in metres) for export(datum=): 'sea' (the default: measured from the sea level), 'lowest' (the map's lowest point is 0) or a number (measured from that world height).
    Every exported height is the world height minus the offset."""
    if datum is None or datum == "sea":
        return "sea", float(sea_level_m)
    if datum == "lowest":
        return "lowest", float(np.min(height))
    if isinstance(datum, (int, float)) and not isinstance(datum, bool):
        return "metres", float(datum)
    raise ModelError(f"export datum must be 'sea', 'lowest' or a height in metres (the world height that becomes 0), got {datum!r}")


def shifted(ctx, offset: float):
    """The finished context with every height measured from `offset` (the 16-bit PNG and r16 values do not change: they already map the height range)."""
    if offset == 0.0:
        return ctx
    out = ctx.copy()
    out.height = (ctx.height - np.float32(offset)).astype(np.float32)
    ws = out.layers.get("water_surface")
    if ws is not None:
        out.layers["water_surface"] = (ws - np.float32(offset)).astype(np.float32)
    out.cfg = _with_sea(ctx.cfg, ctx.cfg.world.sea_level - offset)
    return out


def _with_sea(cfg, sea_level: float):
    import copy

    c = copy.copy(cfg)
    c.world = copy.copy(cfg.world)
    c.world.sea_level = sea_level
    return c


def check_line_kinds(lines) -> list[str] | None:
    """export(lines=true | [kinds]): None = off; every kind otherwise, or the ones named."""
    if lines in (None, False):
        return None
    allowed = [*NET_KINDS, *LINE_KINDS]
    if lines is True:
        return allowed
    if not isinstance(lines, list) or not all(isinstance(k, str) for k in lines):
        raise ModelError(f"lines is true or a list of kinds, from {allowed}")
    bad = [k for k in lines if k not in allowed]
    if bad:
        raise ModelError(f"unknown line kind(s) {bad}; kinds: {allowed}")
    return list(lines)


def _resample(xy: np.ndarray, arrays: dict, max_step: float) -> tuple[np.ndarray, dict]:
    """Insert points so that no two neighbours are more than max_step apart (linear along the polyline); the arrays follow."""
    if len(xy) < 2:
        return xy, arrays
    seg = np.hypot(*np.diff(xy, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 0:
        return xy, arrays
    n = int(np.ceil(cum[-1] / max_step)) + 1
    s = np.unique(np.concatenate([np.linspace(0.0, cum[-1], max(n, 2)), cum]))
    out = np.stack([np.interp(s, cum, xy[:, 0]), np.interp(s, cum, xy[:, 1])], axis=1)
    return out, {k: np.interp(s, cum, v) for k, v in arrays.items()}


def _runs(layer: dict) -> list[dict]:
    """The runs of nodes to export, each with its route: the explicit routes first, then the chains (forks to ends) of the links no explicit route covers."""
    out, covered = [], set()
    for r in layer.get("routes") or []:
        out.append({"nodes": list(r["nodes"]), "route": r["name"], "route_id": r["id"], "explicit": True})
        covered |= {frozenset(p) for p in zip(r["nodes"][:-1], r["nodes"][1:])}
    for run in G.chains(layer):
        name = chain_name(run)
        cur: list[str] = [run[0]]
        for a_, b_ in zip(run[:-1], run[1:]):
            if frozenset((a_, b_)) in covered:
                if len(cur) >= 2:
                    out.append({"nodes": cur, "route": name, "route_id": name, "explicit": False})
                cur = [b_]
            else:
                cur.append(b_)
        if len(cur) >= 2:
            out.append({"nodes": cur, "route": name, "route_id": name, "explicit": False})
    return out


def _net_chains(layer: dict, nd) -> list[dict]:
    """A network's lines from its evaluated samples: one per named route, then one per chain of the links no route covers, in the direction the links point."""
    if nd is None or nd.n == 0:
        return []
    by_link = {(a, b): (s0, s1) for a, b, s0, s1 in nd.links}
    out = []
    for rr in _runs(layer):
        run = rr["nodes"]
        if len(run) >= 2 and (run[0], run[1]) not in by_link and (run[1], run[0]) in by_link and not rr["explicit"]:
            run = run[::-1]
        parts = []
        for a, b in zip(run[:-1], run[1:]):
            if (a, b) in by_link:
                s0, s1 = by_link[(a, b)]
                idx = np.arange(s0, s1 + 1)
            elif (b, a) in by_link:
                s0, s1 = by_link[(b, a)]
                idx = np.arange(s1, s0 - 1, -1)
            else:
                continue
            parts.append(idx if not parts else idx[1:])
        if not parts:
            continue
        idx = np.concatenate(parts)
        xy = np.stack([nd.X[idx], nd.Y[idx]], axis=1)
        arr = {"width_m": nd.width_set[idx] if len(nd.width_set) == len(nd.hw) else 2.0 * nd.hw[idx]}  # v7.2 A12: the width as set (the road's own), not the drawing width, which is held to 1.5 pixels at least
        if nd.kind == "path":
            arr["surface_m"] = nd.bed[idx]
        else:
            arr["water_m"] = nd.water[idx]
            arr["bed_m"] = nd.bed[idx]
        out.append({"xy": xy, "arr": arr, "route": rr["route"], "route_id": rr["route_id"]})
    return out


def _line_chains(layer: dict) -> list[dict]:
    """A line layer's chains: the nodes in order, the width across both sides at each node."""
    nodes = {n["id"]: n for n in layer["nodes"]}
    df = layer["defaults"]
    out = []
    for run in chains(layer):
        if len(run) < 2:
            continue
        xy = np.array([[nodes[i]["x"], nodes[i]["y"]] for i in run], dtype=float)
        w = [float(nodes[i].get("width_l_m", nodes[i].get("width_m", df["width_m"]))) + float(nodes[i].get("width_r_m", nodes[i].get("width_m", df["width_m"]))) for i in run]
        out.append({"xy": xy, "arr": {"width_m": np.array(w)}, "route": None, "route_id": None})
    return out


def _on_surface(height: np.ndarray, mpp: float, extent: float, xy: np.ndarray) -> np.ndarray:
    """The exported surface at x, y (bilinear between samples; sample k sits at k * mpp: the heightmap's own convention)."""
    return ndimage.map_coordinates(height, [(extent - xy[:, 1]) / mpp, xy[:, 0] / mpp], order=1, mode="nearest").astype(np.float64)


def lines_document(project: Project, ev, height: np.ndarray, offset: float, datum_mode: str, kinds: list[str]) -> dict:
    """Roads, paths and rivers as polylines: one per chain of every network and line layer of the chosen kinds, with the finished surface under each point.
    `height` is the exported (datum-shifted) surface; any other height in a line (path surface, water level, bed) is shifted the same way."""
    w = project.world
    mpp, ext = w["metres_per_pixel"], project.extent_m
    lines = []
    for layer, r in zip(project.layers, ev.results):
        if layer["type"] not in ("network", "line") or not layer["visible"] or layer["kind"] not in kinds:
            continue
        found = _net_chains(layer, (r.data or {}).get("net")) if layer["type"] == "network" else _line_chains(layer)
        for i, ch in enumerate(found):
            xy, arr = _resample(ch["xy"], ch["arr"], mpp)
            z = _on_surface(height, mpp, ext, xy)
            item = {"name": layer["name"], "kind": layer["kind"], "layer": layer["id"], "layer_type": layer["type"], "chain": i,
                    "points": [[round(float(x), 3), round(float(y), 3), round(float(c), 3)] for (x, y), c in zip(xy, z)],
                    "width_m": [round(float(v), 3) for v in arr["width_m"]]}
            if ch.get("route"):
                item["route"], item["route_id"] = ch["route"], ch["route_id"]
            for k in ("surface_m", "water_m", "bed_m"):
                if k in arr:
                    item[k] = [round(float(v) - offset, 3) for v in arr[k]]
            lines.append(item)
    return {
        "format": "ridgelifter lines 1",
        "frame": "the same as metadata.json and the heightmap: x east, y north, metres from the south-west corner of the map; sample k of the heightmap sits at k * metres_per_pixel (vertex convention); z is the finished surface in the export datum",
        "metres_per_pixel": mpp, "resolution": w["resolution"], "extent_m": ext,
        "datum": {"mode": datum_mode, "offset_m": round(offset, 6), "meaning": "z = world height - offset_m"},
        "kinds": kinds, "lines": lines,
        "notes": {"path": "surface_m is the height of the cut or graded road surface under each point", "river": "water_m and bed_m are the water surface and the deepest line of the channel", "width_m": "the full width across the road, river or line at each point, as set on the nodes (a path's width_m, a river's channel_width_m)"},
    }


def geojson_document(doc: dict, geo_origin: list | None, crs: str) -> dict:
    """The lines as a GeoJSON FeatureCollection: one LineString per line with [x, y, z] (z = the finished surface in the export datum), in the map's metres (crs 'm') or in
    longitude and latitude (crs 'lonlat', from world.geo_origin). The properties are the line's own (name, kind, layer, chain, route, route_id, width_m per point, surface_m / water_m / bed_m)."""
    feats = []
    for ln in doc["lines"]:
        pts = np.asarray(ln["points"], dtype=float)
        if crs == "lonlat":
            lon, lat = geo.to_lonlat(geo_origin, pts[:, 0], pts[:, 1])
            coords = [[round(float(a), 8), round(float(b), 8), round(float(c), 3)] for a, b, c in zip(lon, lat, pts[:, 2])]
        else:
            coords = [[round(float(a), 3), round(float(b), 3), round(float(c), 3)] for a, b, c in zip(pts[:, 0], pts[:, 1], pts[:, 2])]
        props = {k: ln[k] for k in ("name", "kind", "layer", "layer_type", "chain", "route", "route_id", "width_m", "surface_m", "water_m", "bed_m") if k in ln}
        feats.append({"type": "Feature", "properties": props, "geometry": {"type": "LineString", "coordinates": coords}})
    out = {"type": "FeatureCollection", "features": feats, "properties": {"format": "ridgelifter lines 1", "crs": crs, "datum": doc["datum"], "frame": doc["frame"] if crs == "m" else "longitude, latitude in degrees (WGS84, from world.geo_origin); z is the finished surface in the export datum"}}
    if crs == "lonlat":
        out["properties"]["geo_origin"] = geo_origin
    return out


def write_lines(out: Path, doc: dict, geo_origin: list | None = None, crs: str = "m") -> dict:
    if crs not in ("m", "lonlat"):
        raise ModelError(f"crs is 'm' (the map's metres, the default) or 'lonlat' (longitude and latitude from world.geo_origin), got {crs!r}")
    if crs == "lonlat" and geo_origin is None:
        raise ModelError("crs 'lonlat' needs world.geo_origin = [longitude, latitude] of the map's south-west corner (set it with project(action='update', changes={'world': {'geo_origin': [lon, lat]}}), or import a GeoJSON with frame 'lonlat' and an origin)")
    (out / "lines.json").write_text(json.dumps(doc), encoding="utf-8")
    (out / "lines.geojson").write_text(json.dumps(geojson_document(doc, geo_origin, crs)), encoding="utf-8")
    with open(out / "lines.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["layer", "name", "kind", "chain", "index", "x_m", "y_m", "z_m", "width_m", "surface_m", "water_m", "bed_m", "route"])
        for ln in doc["lines"]:
            for i, (p, wd) in enumerate(zip(ln["points"], ln["width_m"])):
                wr.writerow([ln["layer"], ln["name"], ln["kind"], ln["chain"], i, p[0], p[1], p[2], wd] + [ln[k][i] if k in ln else "" for k in ("surface_m", "water_m", "bed_m")] + [ln.get("route", "")])
    return {"lines": len(doc["lines"]), "points": sum(len(x["points"]) for x in doc["lines"]), "files": ["lines.json", "lines.csv", "lines.geojson"], "crs": crs}
