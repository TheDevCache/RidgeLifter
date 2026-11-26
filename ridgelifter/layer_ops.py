"""Layer operations: listing, reading, adding, changing, ordering, copying and removing layers, their outlines and edge profiles, and the per-type statistics."""

from __future__ import annotations

import copy
import json
from typing import Any
from shapely.geometry import Polygon
from ridgelifter.toolkit import _deep_merge, _edges_cfg, _locked, _ok, _pts
from ridgelifter.edgeprofile import _edge_groups
from ridgelifter.engine import Engine
from ridgelifter.geom import resolve_shape
from ridgelifter.model import (
    COAST_PROFILES,
    DERIVE_OPS,
    ModelError,
    Project,
    default_layer,
    new_id,
    normalise_edge_ids,
    normalise_layer,
)
from ridgelifter.layers.network import network_defaults
from ridgelifter.engine import current_who
from ridgelifter.compose import fit_spine
from ridgelifter import registry
from ridgelifter import vertices as _V


def _explicit(layer: dict) -> None:
    if layer["type"] not in _V.OUTLINE_TYPES or layer["shape"]["kind"] in ("derived", "cell"):
        raise ModelError(f"{layer['name']!r} has no editable vertex list (it is {'bound to a ' + layer['shape']['kind'] if layer.get('shape') else layer['type']}); use update_layer shape_points or derive_shape (networks: add_item / update_item on nodes, hills: update_layer center)")


def _brief(i: int, lay: dict) -> dict:
    d = {"index": i, "id": lay["id"], "name": lay["name"], "type": lay["type"], "visible": lay["visible"], "locked": lay["locked"], "group": lay["group"]}
    if lay["type"] in ("island", "zone"):
        sh = lay["shape"]
        d["shape"] = sh["kind"] if sh["kind"] in ("derived", "cell") else f"{sh['kind']}, {len(sh['points'])} points"
        d["fill"] = lay["fill"]["type"]
    if lay["type"] == "island":
        d["base_height_m"] = lay["base_height_m"]
        d["coast"] = lay["coast"]["default"]["type"]
    if lay["type"] == "zone":
        d.update({"op": lay["op"], "height": f"{lay['height_m']:g} m {lay['height_mode']}", "edges": lay["edges"]["default"]["type"]})
        if lay["edges"]["overrides"]:
            d["edge_overrides"] = len(lay["edges"]["overrides"])
    if lay["type"] == "hill":
        d.update({"centre_m": [round(lay["center"][0]), round(lay["center"][1])], "radius_m": lay["radius_m"], "height": f"{lay['height_m']:g} m {lay['height_mode']}", "profile": lay["profile"]["type"]})
    if lay["type"] == "network":
        d.update({"kind": lay["kind"], "nodes": len(lay["nodes"]), "links": len(lay["links"])})
    if lay["type"] == "ridge":
        d.update({"nodes": len(lay["nodes"]), "links": len(lay["links"]), "jaggedness": lay.get("jaggedness")})
    if lay["type"] == "spots":
        d.update({"points": len(lay.get("points", lay.get("spots", [])))})
    if lay["type"] == "dunes":
        d.update({"nodes": len(lay["nodes"]), "links": len(lay["links"]), "wind_from": lay["wind_from"], "height_m": lay["height_m"], "grow": f"{lay['grow_from']} over {lay['grow_distance_m']:g} m", "polygon": len(lay["shape"].get("points", [])) >= 3 or lay["shape"]["kind"] in ("derived", "cell")})
    if lay["type"] == "land":
        d.update({"noise": lay["noise"], "mode": lay["mode"], "edge": lay["edge"], "whole_map": len(lay["shape"].get("points", [])) < 3})
    if lay["type"] == "base":
        d.update({"ops": len(lay["ops"]), "cell_m": lay["cell_m"]})
    if lay["type"] == "line":
        d.update({"line_kind": lay["kind"], "nodes": len(lay["nodes"]), "links": len(lay["links"]), "follow": lay["follow"], "face": lay["face"] if lay["kind"] == "cliff" else None})
    if lay["type"] == "relief":
        d.update({"mesh": lay["mesh"], "band": lay["band"], "band_m": lay["band_m"], "mode": lay["mode"], "scale": lay["scale"], "polygon": len(lay["shape"].get("points", [])) >= 3 or lay["shape"]["kind"] in ("derived", "cell") or bool(lay["mask_layer"])})
    if lay["type"] == "shore":
        d.update({"segments": [f"{s['kind']} {s['from_t']:g}-{s['to_t']:g}" for s in lay["segments"]], "reach_m": lay["reach_m"]})
    if lay["type"] == "mesh":
        d.update({"source": lay["source"]["path"] if lay["source"] else None, "opacity": lay["opacity"], "contour_m": lay["contour_m"], "scale": lay["place"]["scale"]})
    if lay["type"] == "paint":
        d.update({"surface": lay["surface"], "polygon": len(lay["shape"].get("points", [])) >= 3 or lay["shape"]["kind"] == "derived", "strokes": len(lay["strokes"]), "rule": lay["rule"] is not None})
    if lay["type"] == "reference":
        sol = lay["solve"]
        d.update({"image": lay["image"]["path"] if lay["image"] else None, "pairs": len(lay["pairs"]), "solved": sol is not None, "model": sol["model"] if sol else None, "mean_error_px": sol["mean_error_px"] if sol else None, "opacity": lay["opacity"]})
    if lay["type"] == "partition":
        d.update({"lines": len(lay["lines"]), "cells": len(lay["cells"]), "snap_m": lay["snap_m"]})
    if lay["type"] == "markup":
        d.update({"purpose": lay["purpose"], "author": lay["author"], "items": len(lay["items"]), "open": sum(1 for it in lay["items"] if it["status"] == "open")})
    return d


def layer_listing(eng: Engine) -> list[dict]:
    """The layer stack, BOTTOM to TOP (composition order: later layers act on the result of earlier ones). One compact line per layer."""
    return [_brief(i, lay) for i, lay in enumerate(eng.project.layers)]


def _layer_summary(eng: Engine, lay: dict) -> dict:
    """: a compact view: type, op, heights, counts, bounding box, warnings. get_layer(full) has the whole definition."""
    p = eng.project
    out = _brief(p.index_of(lay["id"]), lay)
    for k in ("op", "height_mode", "height_m", "top", "combine", "locked", "lock_by", "water"):
        if k in lay and lay[k] is not None:
            out[k] = lay[k]
    if lay["type"] in _V.OUTLINE_TYPES:
        rs = resolve_shape(p, lay)
        if not rs.empty:
            x0, y0, x1, y1 = rs.geom.bounds
            out["bbox_m"] = [round(x0), round(y0), round(x1), round(y1)]
            out["area_km2"] = round(rs.geom.area / 1e6, 3)
        if lay["shape"]["kind"] in ("polygon", "spline"):
            out["vertices"] = len(lay["shape"]["points"])
            out["vertex_ids"] = lay["shape"].get("vids")
    if lay["type"] == "network":
        out["node_ids"] = [n["id"] for n in lay["nodes"]]
    out["warnings"] = [w["code"] + ": " + w["message"] for w in eng.warnings() if w.get("layer") == lay["name"]]
    return out


def layer_detail(eng: Engine, layer: str, summary: bool | None = None) -> dict:
    """Everything about one layer (by name or id; a very large layer (over about 60 kB as JSON: thousands of vertices, nodes or strokes) comes back as the compact summary by itself, with compacted=true: ask again with summary=false to get it all. summary=true gives only a compact view: type, op, heights, counts, bounding box, vertex / node ids, warnings): its full definition, a table of what each edge currently uses, and how it evaluated (parent, combine rule, area, time)."""
    p = eng.project
    lay = copy.deepcopy(p.layer(layer))
    auto = summary is None and len(json.dumps(lay, default=str)) > 60000
    if summary or auto:
        out = _layer_summary(eng, lay)
        if auto:
            out["compacted"] = True
            out["note"] = "this layer is large, so only the summary is returned; call get_layer(layer, summary=false) for all of it"
        idx = p.index_of(lay["id"])
        if lay["type"] in ("island", "zone") and "evaluated" not in out:
            ev = eng.evaluation()
            out["evaluated"] = {**ev.results[idx].info, "seconds": ev.results[idx].seconds}
        return out
    out: dict = {"layer": lay}
    if lay["type"] in ("island", "zone"):
        rs = resolve_shape(p, lay)
        out["n_edges"] = rs.n_edges
        if rs.n_edges:
            groups, gmap = _edge_groups(_edges_cfg(lay), rs.n_edges)
            out["edge_profiles"] = {f"e{i}": groups[int(gmap[i])]["type"] for i in range(rs.n_edges)}
        if rs.problem:
            out["shape_problem"] = rs.problem
        ev = eng.evaluation()
        idx = p.index_of(lay["id"])
        out["evaluated"] = {**ev.results[idx].info, "seconds": ev.results[idx].seconds}
    return out


def _split_vertex_tops(points: list, vertex_tops: Any, type: str) -> tuple[list, list | None]:
    """v7.3 B3: a zone's points may be [x, y, top_m] (a height per vertex) or come with props.vertex_tops (one per point, null = the zone's height_m); returns (the [x, y] points, the heights or None)."""
    three = [isinstance(q, (list, tuple)) and len(q) == 3 for q in points]
    if any(three) and not all(three):
        raise ModelError("give every point as [x, y] or every point as [x, y, top_m], not a mix")
    if (any(three) or vertex_tops is not None) and type not in ("zone", "deck"):
        raise ModelError(f"per-vertex heights belong to a zone or a deck (top 'vertices'); a {type} layer's points are [x, y]")
    if any(three) and vertex_tops is not None:
        raise ModelError("give the heights as the third number of each point or as props.vertex_tops, not both")
    if any(three):
        return [list(q[:2]) for q in points], [None if q[2] is None else float(q[2]) for q in points]
    if vertex_tops is not None:
        if not (isinstance(vertex_tops, list) and len(vertex_tops) == len(points)):
            raise ModelError(f"props.vertex_tops needs one height per point ({len(points)}), got {vertex_tops!r}")
        return list(points), [None if v is None else float(v) for v in vertex_tops]
    return list(points), None


def layer_create(
    eng: Engine,
    type: str,
    name: str,
    points: list[list[float]] | None = None,
    space: str = "norm",
    shape_kind: str = "polygon",
    props: dict | None = None,
    index: int | None = None,
    reason: str | None = None,
) -> dict:
    """Add a layer. type: 'island' (exactly one, always the bottom: the coastline, which also owns the seabed), 'zone' (the workhorse: a shape plus an op, a height, a fill and edge profiles), 'hill' (a point landform: points=[[x, y]] is its centre), 'network' (a river / canyon / path: points = its nodes in order, linked head to tail in flow order; more branches later with connect) or 'paint' (a surface type over a polygon / strokes / an altitude-slope rule) or 'markup' (notes drawn on the map: no terrain effect; use add_markup to put things on it) or 'partition' (border lines that cut the island into cells; zone_from_cell makes zones that share the borders) or 'dunes' (a dune field over the polygon given as points: ONE sand body whose depth grows with the size gradient, plus crest lines you trace (add_item list_name 'crests') or generate (generate_dune_crests); props: wind_from 'onshore' or a bearing, supply, grow_from / grow_distance_m / grow_curve, height_m [at_start, at_full], windward_deg, slip_deg, depth_start_m, depth_full_m, thin_over_m, drape_m, shelter_factor, brink_m, smooth_m, generator {...}, pile_*; dune_info reports what it built) or 'land' (ground from procedural noise over the whole map, or over the polygon given as points; needs no Island: props noise 'fbm' | 'ridged' | 'billowy' | 'cellular' | 'warped', mode 'set' | 'add', base_m, amplitude_m, wavelength_m, octaves, edge 'open' | 'fade' | 'sea' with edge_m: what the map edge does) or 'relief' (heights taken from a guide mesh / heightmap layer under a mask: points = the mask polygon; props: mesh (the mesh layer's name), band 'broad' | 'detail' | 'full' with band_m, scale, offset_m, mode 'add' | 'set', feather_m, coast_fade_m, mask_layer (a paint layer's weight as the mask); relief_info reports what it did). points: the outline or node positions in `space` ('norm' default, or 'm'); shape_kind 'polygon' (straight edges) or 'spline' (smooth closed curve through the points; zones, island, paint). props: any other layer fields, e.g. {"op":"extrude","height_m":120,"height_mode":"relative","edges":{"default":{"type":"cliff","width_m":300}}} or {"kind":"river","defaults":{"width_m":30,"depth_m":6}}. A new layer goes on TOP of the stack unless `index` is given. Edit tools then show the result through render()."""

    def fn(p: Project) -> dict:
        if type not in ("island", "zone", "hill", "network", "paint", "markup", "partition", "ridge", "spots", "mesh", "shore", "dunes", "relief", "line", "base", "land", "deck"):
            raise ModelError(f"add_layer builds island, zone, hill, network, paint, markup, partition, ridge, spots, mesh, shore, dunes, relief, line, base, land and deck layers (type {type!r}: a reference layer takes a picture, so use set_reference(path))")
        d = default_layer(type)
        d["name"] = name
        props_ = dict(props or {})
        if type == "network":
            d["defaults"] = network_defaults(props_.get("kind", "river"))
            if points is not None:
                pts = _pts(p, points, space)
                if "nodes" in props_ or "links" in props_:
                    raise ModelError("give either points (a chain of nodes) or props.nodes / props.links, not both")
                props_["nodes"] = [{"id": f"n{i + 1}", "x": q[0], "y": q[1]} for i, q in enumerate(pts)]
                props_["links"] = [[f"n{i + 1}", f"n{i + 2}"] for i in range(len(pts) - 1)]
        elif type == "hill":
            if points is not None:
                if len(points) != 1:
                    raise ModelError("a hill takes ONE point (its centre): points=[[x, y]]")
                d["center"] = _pts(p, points, space)[0]
        elif type == "partition":
            if points is not None:
                raise ModelError("a partition layer holds border lines, not a shape: create it, then add_item(layer, 'lines', {points})")
        elif type == "markup":
            if points is not None:
                raise ModelError("a markup layer holds items, not a shape: create it, then add_markup(kind, points, layer=...)")
        elif type in ("ridge", "spots", "mesh", "shore", "line", "base"):
            if points is not None:
                raise ModelError({"line": "use add_layer(type='line', points=[[x, y, height_m, width_m], ...], props={'kind': 'valley' | 'cliff' | 'ridge'}) to draw a line feature", "ridge": "use add_layer(type='ridge', points=[[x, y, elevation_m, width_m], ...]) to draw a ridge", "spots": "create the layer without points, then add_item(layer, 'spots', {x, y, height_m}) to add spot heights", "mesh": "use add_layer(type='mesh', props={path}) to import a guide mesh", "shore": "a shore layer has no points: add_layer(type='shore', name=...) then add_item(layer, 'segments', {from_t, to_t, kind...})", "base": "a Base layer has no outline of its own: add_layer(type='base', name=...) then add_item(layer, 'ops', {op, points | from_layer, value_m...})"}[type])
        elif points is not None:
            xy, tops = _split_vertex_tops(points, props_.pop("vertex_tops", None), type)
            d["shape"] = {"kind": shape_kind, "points": _pts(p, xy, space), "holes": []}
            if tops is not None:
                if props_.get("top", "vertices") != "vertices":
                    raise ModelError(f"vertex heights were given (points as [x, y, top_m] or props.vertex_tops) but top is {props_['top']!r}; they apply to top 'vertices' (leave top out, or set it to 'vertices')")
                props_["top"] = "vertices"
                d["shape"]["vtops"] = tops
        elif "vertex_tops" in props_:
            raise ModelError("props.vertex_tops goes with points (one height per point)")
        for k in registry.get(type).positions:
            if k in props_:
                props_[k] = _pts(p, [props_[k]], space)[0]
        d = _deep_merge(d, props_)
        lay = normalise_layer(d)
        if any(x["name"] == lay["name"] for x in p.layers):
            raise ModelError(f"a layer named {name!r} already exists")
        if type == "island":
            if p.island() is not None:
                raise ModelError("the project already has an Island layer (exactly one is allowed); update_layer it instead")
            p.layers.insert(0, lay)
        elif index is None:
            p.layers.append(lay)
        else:
            if index < 1 and p.island() is not None:
                raise ModelError("index 0 is the Island's; use index >= 1")
            p.layers.insert(index, lay)
        return {"layer_id": lay["id"], "index": p.index_of(lay["id"])}

    return _ok(eng.edit("add_layer", reason, fn))


def positions_to_metres(p: Project, layer: str, changes: dict, space: str) -> dict:
    """update_layer(changes={..., "space": "norm"}): the position fields among `changes` (the type's `positions`, and shape_points) are given in `space`; return changes with them in metres."""

    lay = p.layer(layer)
    out = dict(changes)
    named = [k for k in registry.get(lay["type"]).positions if k in out]
    for k in named:
        out[k] = _pts(p, [out[k]], space)[0]
    if "shape_points" in out and "shape_space" not in out:
        out["shape_space"] = space
        named.append("shape_points")
    if not named:
        have = list(registry.get(lay["type"]).positions) + ["shape_points"]
        raise ModelError(f"`space` in changes says what units the positions in this call are in, but nothing here is a position; the position fields of a {lay['type']} layer are {have}. Items inside a list (nodes, vertices, spots) are changed with update_item(..., space=...)")
    return out


def layer_update(eng: Engine, layer: str, changes: dict, reason: str | None = None) -> dict:
    """Change fields of a layer (by name or id). `changes` is merged into the layer: nested objects (fill, edges, coast, ...) are merged key by key, lists and the shape are replaced whole. Examples: {"height_m": 220}, {"op": "inset"}, {"visible": false}, {"fill": {"type": "dome", "rise_m": 60}}, {"name": "north_mesa"}. Use set_shape / update_item vertices[...] for geometry in other spaces and set_edge_profile for edges. The id and type cannot change."""

    def fn(p: Project) -> None:
        lay = p.layer(layer)
        _locked(lay, changes)
        for k in ("id", "type"):
            if k in changes and changes[k] != lay[k]:
                raise ModelError(f"{k} cannot be changed")

        if changes.get("locked") is False and lay["locked"] and lay.get("lock_by") == "user" and current_who() != "user":
            raise ModelError(f"layer {lay['name']!r} was locked by the person; only they can unlock it (from the editor)")
        merged = _deep_merge(lay, changes)
        if changes.get("locked") is True and not lay["locked"]:
            merged["lock_by"] = current_who()
        i = p.index_of(lay["id"])
        p.layers[i] = normalise_layer(merged)

    return _ok(eng.edit("update_layer", reason, fn))


def refit_spine(eng: Engine, layer: str, reason: str | None = None) -> dict:
    """Recompute a mountain fill's spine from the zone's CURRENT shape (its long axis) and store it. The spine is otherwise computed once, when the fill is first set, and only moves when edited, so reshaping the zone does not slide the peaks; use this when you do want it re-fitted."""

    def fn(p: Project) -> dict:
        lay = p.layer(layer)
        _locked(lay)
        if (lay.get("fill") or {}).get("type") != "mountain":
            raise ModelError(f"{lay['name']!r} has no mountain fill")
        sp = fit_spine(p, lay)
        if not sp:
            raise ModelError(f"{lay['name']!r} has no usable shape to fit a spine to")
        lay["fill"]["spine"] = sp
        return {"spine": sp}

    return _ok(eng.edit("refit_spine", reason, fn))


def layer_remove(eng: Engine, layer: str, reason: str | None = None) -> dict:
    """Delete a layer. Zones that named it as their parent fall back to automatic parents; shapes derived from it become orphans (reported as W_ORPHAN_DERIVED)."""

    def fn(p: Project) -> None:
        lay = p.layer(layer)
        _locked(lay)
        if lay["type"] == "island" and any(x["type"] == "zone" for x in p.layers):
            raise ModelError("remove the zones first, or keep the Island: zones need a coast and a seabed")
        p.layers = [x for x in p.layers if x["id"] != lay["id"]]
        for x in p.layers:
            if x["type"] == "zone" and x["parent"] == lay["id"]:
                x["parent"] = None

    return _ok(eng.edit("remove_layer", reason, fn))


def reorder_layer(eng: Engine, layer: str, to_index: int | None = None, above: str | None = None, below: str | None = None, reason: str | None = None) -> dict:
    """Move a layer in the stack (composition order changes the result: later layers act on earlier ones). Give exactly one of: to_index (0 = bottom, which only the Island may hold), above (a layer name: sit directly above it) or below."""

    def fn(p: Project) -> None:
        lay = p.layer(layer)
        _locked(lay)
        given = [x for x in (to_index, above, below) if x is not None]
        if len(given) != 1:
            raise ModelError("give exactly one of to_index, above, below")
        rest = [x for x in p.layers if x["id"] != lay["id"]]
        if to_index is not None:
            at = max(0, min(to_index, len(rest)))
        elif above is not None:
            at = next((i for i, x in enumerate(rest) if x["id"] == p.layer(above)["id"]), None)
            at = len(rest) if at is None else at + 1
        else:
            at = next((i for i, x in enumerate(rest) if x["id"] == p.layer(below)["id"]), 0)
        rest.insert(at, lay)
        p.layers = rest

    return _ok(eng.edit("reorder_layer", reason, fn))


def duplicate_layer(eng: Engine, layer: str, new_name: str | None = None, reason: str | None = None) -> dict:
    """Copy a zone (not the Island) directly above the original, under a new name (default '<name> copy')."""

    def fn(p: Project) -> dict:
        lay = p.layer(layer)
        if lay["type"] == "island":
            raise ModelError("there is exactly one Island layer")
        c = copy.deepcopy(lay)
        c["id"], c["name"] = new_id(), new_name or f"{lay['name']} copy"
        if any(x["name"] == c["name"] for x in p.layers):
            raise ModelError(f"a layer named {c['name']!r} already exists; give new_name")
        p.layers.insert(p.index_of(lay["id"]) + 1, c)
        return {"layer_id": c["id"]}

    return _ok(eng.edit("duplicate_layer", reason, fn))


def set_group(eng: Engine, layers: list[str], group: str | None, reason: str | None = None) -> dict:
    """Put layers in a named group (a folder in the layers panel; created on first use). group=None takes them out of any group. Groups are organisation only: they never change composition."""

    def fn(p: Project) -> None:
        for ref in layers:
            lay = p.layer(ref)
            _locked(lay, {"group": group})
            lay["group"] = group

    return _ok(eng.edit("set_group", reason, fn))


def set_shape(eng: Engine, layer: str, points: list[list[float]], space: str = "norm", kind: str | None = None, holes: list[list[list[float]]] | None = None, reason: str | None = None) -> dict:
    """Replace a layer's outline. points: [[x,y],...] in `space` ('norm' or 'm'); kind: 'polygon' or 'spline' (default: keep the layer's). holes: optional inner rings. If the number of points (and holes) is unchanged the edge numbers still mean the same edges and the edge profile overrides are kept (moving or dragging a shape); if it changed they are cleared, so re-apply them with set_edge_profile."""

    def fn(p: Project) -> None:
        lay = p.layer(layer)
        _locked(lay)
        if lay["type"] not in _V.OUTLINE_TYPES:
            raise ModelError(f"only {', '.join(_V.OUTLINE_TYPES)} layers have a shape")
        k = kind or (lay["shape"]["kind"] if lay["shape"]["kind"] in ("polygon", "spline") else "polygon")
        new_pts = _pts(p, points, space)
        same_edges = lay["shape"]["kind"] in ("polygon", "spline") and len(lay["shape"]["points"]) == len(new_pts) and len(lay["shape"].get("holes", [])) == len(holes or [])
        old_sh = lay["shape"]
        lay["shape"] = {"kind": k, "points": new_pts, "holes": [_pts(p, h, space) for h in (holes or [])]}
        if same_edges:  # the same vertices, moved: keep their ids and heights, and drag merged partners along
            if old_sh.get("vids"):
                lay["shape"]["vids"] = list(old_sh["vids"])
            if old_sh.get("vtops") is not None:
                lay["shape"]["vtops"] = list(old_sh["vtops"])

            _V.propagate(p, lay, old_sh["points"], old_sh.get("vtops"))
        if not same_edges and lay["type"] in ("island", "zone"):  # the edge numbers mean something else now
            _edges_cfg(lay)["overrides"] = []
            if lay["type"] == "zone":
                lay["ramp"] = None

    return _ok(eng.edit("set_shape", reason, fn))


def shape_derive(eng: Engine, layer: str, op: str, parents: list[str], distance_m: float | None = None, factor: float | None = None, reason: str | None = None) -> dict:
    """Make a layer's shape DERIVED from other layers, staying linked (move the parent and it follows). op: 'inset' (shrink one parent by distance_m), 'offset' (grow it), 'scale' (factor about its centre), 'union' / 'subtract' / 'intersect' (several parents; subtract removes the later parents from the first). A derived shape keeps its parent's edge numbers (single-parent ops) so edge profiles still apply."""

    def fn(p: Project) -> None:
        lay = p.layer(layer)
        _locked(lay)
        if lay["type"] not in _V.OUTLINE_TYPES:
            raise ModelError(f"only {', '.join(_V.OUTLINE_TYPES)} layers have a shape")
        if op not in DERIVE_OPS:
            raise ModelError(f"op must be one of {list(DERIVE_OPS)}")
        ids = [p.layer(x)["id"] for x in parents]
        if lay["id"] in ids:
            raise ModelError("a shape cannot be derived from itself")
        sh: dict[str, Any] = {"kind": "derived", "op": op, "parents": ids}
        if op in ("inset", "offset"):
            if distance_m is None:
                raise ModelError(f"{op} needs distance_m")
            sh["distance_m"] = distance_m
        if op == "scale":
            if factor is None:
                raise ModelError("scale needs factor")
            sh["factor"] = factor
        lay["shape"] = sh

    return _ok(eng.edit("derive_shape", reason, fn))


def simplify(eng: Engine, layer: str, tolerance_m: float, reason: str | None = None) -> dict:
    """Remove vertices that deviate less than tolerance_m from a straight line (polygon outlines only, and only while the layer has no per-edge overrides, since edge numbers would shift)."""

    def fn(p: Project) -> dict:
        lay = p.layer(layer)
        _locked(lay)
        _explicit(lay)
        if lay["shape"]["kind"] != "polygon":
            raise ModelError("simplify works on polygon outlines (a spline is already smooth)")
        if _edges_cfg(lay)["overrides"] or (lay["type"] == "zone" and lay["ramp"]):
            raise ModelError("this layer has per-edge profiles or a ramp; simplifying would renumber its edges. Clear them (set_edge_profile edges='all') first")
        pts = lay["shape"]["points"]
        s = Polygon(pts).simplify(tolerance_m, preserve_topology=True)
        new = [list(c) for c in list(s.exterior.coords)[:-1]]
        if len(new) < 3:
            raise ModelError("that tolerance would leave fewer than 3 vertices")
        lay["shape"]["points"] = new
        return {"vertices": f"{len(pts)} -> {len(new)}"}

    return _ok(eng.edit("simplify", reason, fn))


def set_edge_profile(
    eng: Engine,
    layer: str,
    edges: list[int] | str,
    profile: dict | str,
    corner_radius_m: float | None = None,
    reason: str | None = None,
) -> dict:
    """Set how the shape's edges meet the surroundings. edges: 'all', a list [3,4,5] or a range '3-5' (edge e<i> runs from vertex i to i+1; render() draws the numbers). profile: a name or {type, ...params}, or 'default' to drop the overrides on those edges. Zone profiles: smooth, linear, concave (steep top, flared foot), convex (round shoulder), terraced {steps}, custom {curve:[[t,drop],...]}, cliff {face_fraction 0.7, face_slope_deg 80, apron_slope_deg 35}; every one takes width_m (the horizontal run). Island (coast) profiles: beach {shore_ramp_m, shelf_width_m, shelf_depth_m}, cliff_plunge {foot_depth_m}, cliff_beach {beach_width_m, beach_height_m}, rocky {roughness_m}. Zone profiles run OUTWARD from the outline: the outline is the top of the slope, the profile is the way down. corner_radius_m blends neighbouring profiles so there is no seam (W_EDGE_SEAM warns when it is 0)."""

    def fn(p: Project) -> None:
        lay = p.layer(layer)
        _locked(lay)
        cfg = _edges_cfg(lay)
        ids = normalise_edge_ids(edges, "edges")
        if profile == "default":  # drop the overrides on these edges: they fall back to the layer's default profile
            for ov in cfg["overrides"]:
                ov["edges"] = [e for e in ov["edges"] if e not in ids] if ids else []
            cfg["overrides"] = [ov for ov in cfg["overrides"] if ov["edges"]]
            if corner_radius_m is not None:
                cfg["corner_radius_m"] = corner_radius_m
            return
        prof = {"type": profile} if isinstance(profile, str) else dict(profile)
        if not ids:  # 'all'
            old = cfg["default"]
            if "width_m" not in prof and old.get("width_m") is not None and prof["type"] not in COAST_PROFILES:
                prof["width_m"] = old["width_m"]  # keep the run when only the profile type changes
            cfg["default"] = prof
            cfg["overrides"] = []
        else:
            for ov in cfg["overrides"]:
                ov["edges"] = [e for e in ov["edges"] if e not in ids]
            cfg["overrides"] = [ov for ov in cfg["overrides"] if ov["edges"]]
            cfg["overrides"].append({"edges": ids, "profile": prof})
        if corner_radius_m is not None:
            cfg["corner_radius_m"] = corner_radius_m

    return _ok(eng.edit("set_edge_profile", reason, fn))


def dune_info(eng: Engine, layer: str) -> dict:
    """What a Dunes layer built (v6.1): the crest network (how many crests, junction nodes, total crest length, the SHARE of crest length that sits in linked networks (a component with at least one junction), the median spacing between crests), crest heights above the sand (overall, near the start of the size gradient and at full size), the sand body (thinnest and thickest sand inside the footprint), the steepest and 99th-percentile slope inside the field (limited to the angle of repose, so within a degree or so of slip_deg), the wind (the compass bearing it blows TOWARD at the footprint's middle), cells where sand piled against steep ground, the area, `warnings` (a crest taller than max_height_ratio of its spacing) and a `problem` / `note` when nothing was built (no footprint, footprint off the island, no crests yet) or `migrated` when a pre-6.1 layer's crests were generated at evaluation from form / supply."""
    p = eng.project
    lay = p.layer(layer)
    if lay["type"] != "dunes":
        raise ModelError(f"{lay['name']!r} is not a Dunes layer (type {lay['type']!r})")
    ev = eng.evaluation()
    r = ev.results[p.index_of(lay["id"])]
    keys = ("crests", "junctions", "crest_length_m", "linked_share", "median_spacing_m", "height_min_m", "height_max_m", "height_near_start_m", "height_at_full_size_m", "sand_depth_min_m", "sand_depth_max_m",
            "steepest_slope_deg", "p99_slope_deg", "wind", "wind_toward_deg", "piled_cells", "area_km2", "warnings", "note", "problem")
    gen = sum(1 for n in lay["nodes"] if n.get("generated"))
    return {"layer": lay["name"], **{k: r.info.get(k) for k in keys if k in r.info}, "slip_deg": lay["slip_deg"], "height_m": lay["height_m"], "nodes": len(lay["nodes"]), "generated_nodes": gen, "edited_nodes": len(lay["nodes"]) - gen}


def relief_info(eng: Engine, layer: str) -> dict:
    """v6 X3: what a Relief layer did: the mesh, band and mode in force, the area it covers (km2), the largest change it made to the ground (m), the fraction of the masked area where the mesh has no data. A `problem` says why it did nothing (no mesh, mesh missing or not placed, no mask, no data under the mask)."""
    p = eng.project
    lay = p.layer(layer)
    if lay["type"] != "relief":
        raise ModelError(f"{lay['name']!r} is not a Relief layer (type {lay['type']!r})")
    r = eng.evaluation().results[p.index_of(lay["id"])]
    keys = ("mesh", "band", "mode", "covered_km2", "max_change_m", "mesh_nodata_fraction", "area_km2", "problem")
    return {"layer": lay["name"], **{k: r.info.get(k) for k in keys if k in r.info}, "band_m": lay["band_m"], "scale": lay["scale"], "offset_m": lay["offset_m"]}
