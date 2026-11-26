"""Layers: `list_layers`, `get_layer`, `add_layer`, `update_layer`, `remove_layer`."""

from __future__ import annotations

from ridgelifter.toolkit import _need, _one_of, _stamp, _type_of, invoke

from typing import Any
from ridgelifter import network_ops as NO
from ridgelifter.engine import Engine
from ridgelifter.kernel import ModelError
from ridgelifter.toolkit import tool
import ridgelifter.guard_ops as GO
import ridgelifter.layer_ops as LO
import ridgelifter.line_ops as LN
import ridgelifter.markup_ops as MK
import ridgelifter.mesh_ops as ME
import ridgelifter.paint_ops as PA
import ridgelifter.partition_ops as PT
import ridgelifter.reference_ops as RF
import ridgelifter.ridge_ops as RG
import ridgelifter.schema_ops as SCH


@tool("read")
def list_layers(eng: Engine, type: str | None = None, group: str | None = None, name: str | None = None, status: str | None = None, author: str | None = None, proposals: bool = False):
    """The layer stack, bottom to top, one line each. Filters: type, group, name (contains). status / author list markup items (e.g. status 'open'); proposals=true lists the agent's pending proposals."""
    if proposals:
        return GO.list_proposals(eng)
    if status or author:
        return invoke(MK.list_markup, eng, status=status, author=author)
    rows = LO.layer_listing(eng)
    if type:
        rows = [r for r in rows if r.get("type") == type]
    if group:
        rows = [r for r in rows if r.get("group") == group]
    if name:
        rows = [r for r in rows if name.lower() in str(r.get("name", "")).lower()]
    return rows


_INFO = {"line": LN.line_info, "mesh": ME.mesh_info, "reference": RF.reference_info, "dunes": LO.dune_info, "relief": LO.relief_info}


@tool("read")
def get_layer(eng: Engine, layer: str, summary: bool | None = None, detail: str | None = None):
    """One layer. Default: a summary. detail: full (the whole definition), geometry (resolved outline), cells (partition cells), stats (what the per-type info tools gave: line, mesh, reference, dunes, relief)."""
    if detail is None:
        return invoke(LO.layer_detail, eng, layer=layer, summary=summary)
    _one_of(detail, ("summary", "full", "geometry", "cells", "stats"), "detail")
    if detail in ("summary", "full"):
        return invoke(LO.layer_detail, eng, layer=layer, summary=detail == "summary")
    if detail == "geometry":
        return invoke(SCH.layer_geometry, eng, layer=layer)
    if detail == "cells":
        return invoke(PT.partition_cells, eng, layer=layer)
    t = _type_of(eng, layer)
    if t not in _INFO:
        raise ModelError(f"stats exist for {sorted(_INFO)}; a {t} layer has none (use detail=full)")
    return invoke(_INFO[t], eng, layer=layer)


@tool("edit")
def add_layer(eng: Engine, type: str, name: str | None = None, points: list[list[float]] | None = None, space: str = "norm", shape_kind: str = "polygon", props: dict | None = None,
              index: int | None = None, copy_of: str | None = None, reason: str | None = None):
    """Add a layer of any type (schema(type) lists the fields). points: its outline, nodes or centre in `space`; props: any other fields of the type. copy_of: duplicate that layer instead (name = the copy's name). Special forms: type 'reference' with props {path} (a picture), type 'mesh' with props {path, kind, up, units_m, island_length_m, contour_m, z_min_m, z_max_m} (a guide mesh file, or a heightmap: z_min_m / z_max_m = what a PNG's black and white are in metres), type 'zone' with props {partition, cell} (a zone on a partition cell), type 'zone' with points [[x, y, top_m], ...] (or props.vertex_tops: one height per point; null = height_m) puts a height on each vertex (top becomes 'vertices'; W_ZONE_NO_VERTEX_TOPS when top is 'vertices' and none has one), type 'ridge' with points [[x, y, elevation_m?, width_m?], ...] (props: defaults, flank_relief...), type 'line' with points [[x, y, height_m?, width_m?], ...] and props {kind: valley|cliff|ridge, face?, follow?, defaults?}, type 'paint' with props {surface} and points (a polygon; feather_m, noise_scale, erosion_scale, roughness_m, rule) or props {surface, rule: {above_m, below_m, slope_min_deg, slope_max_deg, aspect_from_deg, aspect_to_deg, soft_m, soft_deg, restrict_to}} (paint by rule)."""
    p = dict(props or {})
    if copy_of:
        return invoke(LO.duplicate_layer, eng, layer=copy_of, new_name=name, reason=reason)
    if type == "zone" and "cell" in p and "partition" in p:
        return invoke(PT.zone_from_cell, eng, partition=p.pop("partition"), cell=p.pop("cell"), name=name, props=p or None, reason=reason)
    if type == "reference":
        return invoke(RF.set_reference, eng, path=_need(p, "path")["path"], name=name, layer=p.get("layer"), reason=reason)
    if type == "mesh" and "path" in p:
        return invoke(ME.add_mesh, eng, name=name, reason=reason, **{k: v for k, v in p.items() if k in ("path", "kind", "up", "units_m", "island_length_m", "contour_m", "z_min_m", "z_max_m")})
    if type == "ridge" and points is not None:
        return invoke(RG.add_ridge, eng, name=name, points=points, space=space, defaults=p.pop("defaults", None), props=p or None, reason=reason)
    if type == "line" and points is not None:
        if "kind" not in p:
            raise ModelError("a line needs props.kind: valley, cliff or ridge")
        return invoke(LN.add_line, eng, name=name, kind=p.pop("kind"), points=points, space=space, defaults=p.pop("defaults", None), face=p.pop("face", None), follow=p.pop("follow", None),
                   props=p or None, reason=reason)
    if type == "paint" and "surface" in p and (points is not None or "rule" in p):
        surface = p.pop("surface")
        if points is not None:
            keep = {k: p.pop(k) for k in ("feather_m", "noise_scale", "erosion_scale", "roughness_m", "rule") if k in p}
            if p:
                raise ModelError(f"a painted polygon takes surface, feather_m, noise_scale, erosion_scale, roughness_m and rule in props, not {sorted(p)}")
            return invoke(PA.paint_polygon, eng, name=name, points=points, surface=surface, space=space, shape_kind=shape_kind, reason=reason, **keep)
        rule = dict(p.pop("rule"))
        if p:
            raise ModelError(f"a paint-by-rule layer takes surface and rule in props, not {sorted(p)}")
        return invoke(PA.paint_rule, eng, name=name, surface=surface, reason=reason, **rule)
    return invoke(LO.layer_create, eng, type=type, name=name, points=points, space=space, shape_kind=shape_kind, props=p or None, index=index, reason=reason)


# keys that are operations, not stored fields (a stored field such as group, foot, rule, spurs or overlay_basis is set with its own name, as before)
_SHAPE_MODIFIERS = ("shape_space", "shape_kind", "shape_holes")  # arguments of shape_points, not fields


_UPDATE_SPECIAL = ("above", "below", "to_index", "edge_profile", "anchor", "set_foot", "blend_m", "outlet", "set_spurs", "set_overlay_basis", "set_rule", "clear_pairs", "shape_points")


@tool("edit")
def update_layer(eng: Engine, layer: str, changes: dict, reason: str | None = None):
    """Change a layer. changes: any stored field (height_m, fill, edges, visible, group, name...), plus operations: above / below / to_index (move in the stack), shape_points (+ shape_space, shape_kind, shape_holes), space (the units of every position in this call: {"center": [0.5, 0.5], "space": "norm"}; stored positions are metres), edge_profile {edges, profile, corner_radius_m}, anchor {anchor, edges}, set_foot {points|cell+partition|derive_distance_m|clear}, blend_m, outlet {outlet_layer, outlet_node}, set_spurs {link, count, ...}, set_overlay_basis (a mode), set_rule {surface, above_m...}, clear_pairs."""
    if "space" in changes:
        changes = dict(changes)
        changes = LO.positions_to_metres(eng.project, layer, {k: v for k, v in changes.items() if k != "space"}, changes["space"])
    special = [k for k in _UPDATE_SPECIAL if k in changes]
    if not special and not any(k in changes for k in _SHAPE_MODIFIERS):
        return LO.layer_update(eng, layer=layer, changes=changes, reason=reason)
    if "shape_points" not in changes and (stray := [k for k in _SHAPE_MODIFIERS if k in changes]):
        raise ModelError(f"{stray} go with shape_points (the new outline); give shape_points too")
    rest = {k: v for k, v in changes.items() if k not in _UPDATE_SPECIAL and k not in _SHAPE_MODIFIERS}
    out: dict[str, Any] = {}
    n0 = len(eng.history)
    with eng.batch("update_layer", reason):
        if rest:
            out["fields"] = LO.layer_update(eng, layer=layer, changes=rest, reason=reason)
        if "shape_points" in changes:
            out["shape"] = invoke(LO.set_shape, eng, layer=layer, points=changes["shape_points"], space=changes.get("shape_space", "norm"), kind=changes.get("shape_kind"), holes=changes.get("shape_holes"), reason=reason)
        if {"above", "below", "to_index"} & set(changes):
            out["order"] = invoke(LO.reorder_layer, eng, layer=layer, to_index=changes.get("to_index"), above=changes.get("above"), below=changes.get("below"), reason=reason)
        if "edge_profile" in changes:
            out["edge_profile"] = invoke(LO.set_edge_profile, eng, layer=layer, reason=reason, **changes["edge_profile"])
        if "anchor" in changes:
            out["anchor"] = invoke(PT.set_zone_anchor, eng, layer=layer, reason=reason, **changes["anchor"])
        if "set_foot" in changes:
            out["foot"] = invoke(PT.set_foot, eng, layer=layer, reason=reason, **changes["set_foot"])
        if "blend_m" in changes:
            out["blend"] = invoke(PT.set_border_blend, eng, layer=layer, blend_m=changes["blend_m"], reason=reason)
        if "outlet" in changes:
            out["outlet"] = NO.set_outlet(eng, layer, reason=reason, **changes["outlet"])
        if "set_spurs" in changes:
            out["spurs"] = invoke(RG.set_ridge_spurs, eng, layer=layer, reason=reason, **changes["set_spurs"])
        if "set_overlay_basis" in changes:
            out["overlay_basis"] = invoke(RF.set_overlay_basis, eng, mode=changes["set_overlay_basis"], layer=layer, reason=reason)
        if "set_rule" in changes:
            lay = eng.project.layer(layer)
            out["rule"] = invoke(PA.paint_rule, eng, name=lay["name"], reason=reason, **changes["set_rule"])
        if changes.get("clear_pairs"):
            out["pairs"] = invoke(RF.clear_pairs, eng, layer=layer, reason=reason)
    return {"ok": True, **out, **_stamp(eng, n0)}


@tool("edit")
def remove_layer(eng: Engine, layer: str, reason: str | None = None):
    """Remove a layer and everything stored on it (undoable with history action undo)."""
    return LO.layer_remove(eng, layer=layer, reason=reason)
