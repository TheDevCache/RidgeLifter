"""Tools for partitions, zone anchors (3.2) and foot outlines (3.4). They register into ridgelifter.tools.TOOLS."""

from __future__ import annotations

from ridgelifter import partition as PT
from ridgelifter.engine import Engine
from ridgelifter.model import ANCHORS, ModelError, Project, default_layer, normalise_edge_ids, normalise_layer
from ridgelifter.toolkit import _locked, _ok, _pts
from ridgelifter.toolkit import _deep_merge
from ridgelifter import seams
from ridgelifter.geom import Grid


def _renorm(p: Project, lay: dict) -> None:
    p.layers[p.index_of(lay["id"])] = normalise_layer(lay)


def partition_cells(eng: Engine, layer: str) -> dict:
    """The cells of a partition: label, label point, area, the cell's neighbours across each border, and the zone (if any) bound to it."""
    p = eng.project
    lay = p.layer(layer)
    if lay["type"] != "partition":
        raise ModelError(f"{lay['name']!r} is not a partition layer")
    res = PT.compute(p, lay)
    out = []
    for c in res.cells:
        lab = c["label"]
        zone = next((z["name"] for z in p.layers if z["type"] == "zone" and z["shape"]["kind"] == "cell" and z["shape"]["partition"] == lay["id"] and z["shape"]["label"] == lab), None)
        pt = next(((q["x"], q["y"]) for q in lay["cells"] if q["label"] == lab), None)
        nbs = sorted({res.cells[a["neighbour"]]["label"] for a in c["arcs"] if a["neighbour"] is not None and res.cells[a["neighbour"]]["label"]})
        out.append({"label": lab, "point_m": [round(pt[0], 1), round(pt[1], 1)] if pt else None, "area_km2": round(c["poly"].area / 1e6, 4), "neighbours": nbs, "borders_coast": any(a["src"] == "coast" for a in c["arcs"]), "zone": zone, "outline": [[round(float(x), 1), round(float(y), 1)] for x, y in c["poly"].exterior.coords]})
    return {"partition": lay["name"], "problem": res.problem, "cells": out, "orphans": res.orphans, "area_sum_km2": round(sum(c["poly"].area for c in res.cells) / 1e6, 4)}


def zone_from_cell(eng: Engine, partition: str, cell: str, name: str, props: dict | None = None, reason: str | None = None) -> dict:
    """Make a zone whose footprint IS a partition cell: it shares its borders with the neighbouring cells exactly, so moving a border line moves both sides and there are no gaps or overlaps. The zone's edge anchor starts as 'auto' (the engine puts each slope inside the higher of two neighbouring cells; with no slope on the lower side) and it is clipped to the island. props: any zone fields (op, height_m, fill, edges, ...). It goes on top of the stack."""

    def fn(p: Project) -> dict:
        part = p.layer(partition)
        if part["type"] != "partition":
            raise ModelError(f"{part['name']!r} is not a partition layer")
        if not any(c["label"] == cell for c in part["cells"]):
            raise ModelError(f"no cell {cell!r} in {part['name']!r}; cells: {[c['label'] for c in part['cells']]}")
        d = default_layer("zone")
        d["name"] = name
        d["shape"] = {"kind": "cell", "partition": part["id"], "label": cell}

        d["edges"]["anchor"] = "auto"
        d = _deep_merge(d, dict(props or {}))
        lay = normalise_layer(d)
        if any(x["name"] == lay["name"] for x in p.layers):
            raise ModelError(f"a layer named {name!r} already exists")
        p.layers.append(lay)
        return {"layer_id": lay["id"]}

    return _ok(eng.edit("zone_from_cell", reason, fn))


def set_zone_anchor(eng: Engine, layer: str, anchor: str, edges: list[int] | str = "all", reason: str | None = None) -> dict:
    """Where the slope sits, per edge. anchor: 'top' (the outline is the top of the slope, the slope runs outward: the v3 behaviour), 'bottom' (the outline is the foot; the slope runs inward), 'middle' (half each way) or 'auto' (for zones bound to a cell: bottom where the neighbour across the edge is lower, no slope where it is higher or level; the coast takes bottom). edges: 'all' sets the zone's default, a list or range like '3-5' overrides those edges."""

    def fn(p: Project) -> None:
        lay = p.layer(layer)
        _locked(lay)
        if lay["type"] != "zone":
            raise ModelError("only zones have an edge anchor")
        if anchor not in ANCHORS:
            raise ModelError(f"anchor must be one of {list(ANCHORS)}")
        ids = normalise_edge_ids(edges, "edges")
        e = lay["edges"]
        if not ids:
            e["anchor"] = anchor
            e["anchor_overrides"] = []
        else:
            for ov in e["anchor_overrides"]:
                ov["edges"] = [i for i in ov["edges"] if i not in ids]
            e["anchor_overrides"] = [ov for ov in e["anchor_overrides"] if ov["edges"]]
            e["anchor_overrides"].append({"edges": ids, "anchor": anchor})
        _renorm(p, lay)

    return _ok(eng.edit("set_zone_anchor", reason, fn))


def set_foot(eng: Engine, layer: str, points: list | None = None, space: str = "norm", cell: str | None = None, partition: str | None = None, derive_distance_m: float | None = None, clear: bool = False, reason: str | None = None) -> dict:
    """Give a zone a FOOT outline: a second polygon enclosing its top outline; the slope is the band between the two (t = d_top / (d_top + d_foot) across it, the edge profile's curve applied), so the slope width varies smoothly with no vertex matching. edge widths are ignored where a foot exists. Give ONE of: points (a drawn polygon), cell + partition (the foot is a partition cell), derive_distance_m (an offset of the top outline you can edit afterwards by giving points), or clear=true to remove it. W_FOOT_INSIDE_TOP warns when the foot does not enclose the top."""

    def fn(p: Project) -> None:
        lay = p.layer(layer)
        _locked(lay)
        if lay["type"] != "zone":
            raise ModelError("only zones have a foot outline")
        n = sum(x is not None and x is not False for x in (points, cell, derive_distance_m, clear or None))
        if n != 1:
            raise ModelError("give exactly one of points, cell (+ partition), derive_distance_m or clear=true")
        if clear:
            lay["foot"] = None
        elif points is not None:
            lay["foot"] = {"kind": "polygon", "points": _pts(p, points, space), "holes": []}
        elif cell is not None:
            if partition is None:
                raise ModelError("a cell foot needs partition (the partition layer)")
            lay["foot"] = {"kind": "cell", "partition": p.layer(partition)["id"], "label": cell}
        else:
            lay["foot"] = {"kind": "derived", "op": "offset", "parents": [lay["id"]], "distance_m": abs(float(derive_distance_m))}
        _renorm(p, lay)

    return _ok(eng.edit("set_foot", reason, fn))


def set_border_blend(eng: Engine, layer: str | list[str], blend_m: float, reason: str | None = None) -> dict:
    """v5: make a cell zone (or several) JOIN its neighbours instead of sloping. blend_m > 0: over that width, centred on every border it shares with another blending cell zone, the ground becomes a symmetric mix of the two zones' own surfaces (so no wall, whatever the stack order); 0 turns it off (the v4 anchors). A border whose profile is 'cliff' is never blended: set the cliff on the higher zone's edge for a deliberate step. Both zones must blend for their shared border to blend."""
    names = [layer] if isinstance(layer, str) else list(layer)

    def fn(p: Project) -> None:
        if blend_m < 0:
            raise ModelError("blend_m must be >= 0")
        for nm in names:
            lay = p.layer(nm)
            _locked(lay)
            if lay["type"] != "zone" or lay["shape"]["kind"] != "cell":
                raise ModelError(f"{lay['name']!r} is not a zone bound to a partition cell")
            lay["edges"]["blend_m"] = float(blend_m)
            _renorm(p, lay)

    return _ok(eng.edit("set_border_blend", reason, fn))


def check_seams(eng: Engine, max_slope_deg: float = 35.0, slot_depth_m: float = 15.0) -> dict:
    """v5: walk every border shared by two cell zones and report W_WALL (steeper than max_slope_deg across the border although it is not a cliff) and W_SLOT (a narrow pit along the border, lower than both sides by slot_depth_m), each with coordinates (x_m, y_m), size and length. Uses the evaluated ground, so it sees what is really there."""

    w = eng.project.world
    return seams.check(eng.project, eng.evaluation(), Grid(w["resolution"], w["metres_per_pixel"]), max_slope_deg, slot_depth_m)
