"""Making and moving things: `derive_shape`, `adjust_heights`, `generate`, `align`."""

from __future__ import annotations

from ridgelifter.toolkit import _one_of, invoke

from ridgelifter import base_ops as BO
from ridgelifter import dunes_ops as DO
from ridgelifter.engine import Engine
from ridgelifter.toolkit import tool
import ridgelifter.height_ops as HO
import ridgelifter.layer_ops as LO
import ridgelifter.mesh_ops as ME
import ridgelifter.partition_ops as PT
import ridgelifter.picture_ops as PO
import ridgelifter.reference_assist_ops as RA
import ridgelifter.reference_ops as RF
import ridgelifter.ridge_ops as RG


@tool("edit")
def derive_shape(eng: Engine, layer: str | None = None, op: str = "inset", parents: list[str] | None = None, distance_m: float | None = None, factor: float | None = None,
                 tolerance_m: float | None = None, partition: str | None = None, cell: str | None = None, name: str | None = None, reason: str | None = None, args: dict | None = None):
    """Make a layer's shape from others. op: inset, offset, scale, union, subtract, intersect (layer, parents, distance_m | factor), simplify (layer, tolerance_m: fewer vertices), from_cell (partition, cell, name: a new zone on a partition cell), from_picture (args {reference, samples [[x, y], ...], space norm|m|img, preset land|sand|water, tolerance 18, min_area_m2, smooth_m}: the outlines, in metres, of the area of the rectified picture (generate kind=rectify) that matches the colour at the samples or the preset; proposed as polygons, never put into the terrain; the reply gives each piece's area and the number of pieces). The land preset traces a coast."""
    if op == "from_picture":
        return invoke(PO.shape_from_picture, eng, reason=reason, **dict(args or {}))
    if op == "simplify":
        return invoke(LO.simplify, eng, layer=layer, tolerance_m=tolerance_m, reason=reason)
    if op == "from_cell":
        return invoke(PT.zone_from_cell, eng, partition=partition, cell=cell, name=name, reason=reason)
    return LO.shape_derive(eng, layer=layer, op=op, parents=parents or [], distance_m=distance_m, factor=factor, reason=reason)


@tool("edit")
def adjust_heights(eng: Engine, op: str = "scale", value: float = 1.0, layers: list[str] | None = None, group: str | None = None, all_except: list[str] | None = None,
                   about: str = "sea", reason: str | None = None):
    """Scale (value = factor) or offset (value = metres) the heights of a set of layers: layers, a group, or all_except. about: 'sea' (scale about sea level) or 'base'."""
    _one_of(op, ("scale", "offset"), "op")
    if op == "scale":
        return invoke(HO.scale_heights, eng, factor=value, layers=layers, group=group, all_except=all_except, about=about, reason=reason)
    return invoke(HO.offset_heights, eng, delta_m=value, layers=layers, group=group, all_except=all_except, about=about, reason=reason)


_GEN = ("dune_crests", "compensate", "traced_edges", "rectify", "reference_edge_snap", "ridge_spurs", "mountain_spine")


@tool("edit")
def generate(eng: Engine, kind: str, layer: str | None = None, args: dict | None = None, reason: str | None = None):
    """Generate editable items or proposals. kind: compensate (layer = the layer to keep centred on the ground; args {base, smooth_m 150, taper_m 100, strength 1}: stores the opposite of its local mean in a Base layer below it), dune_crests (layer, args {settings, keep_edited, mode: replace | gaps; gaps adds crests only where there are none}), ridge_spurs (layer, args {link: [from, to], count, length_m, ...}), traced_edges (args {mesh, region, min_break_deg, ...}), rectify (layer = the reference, args {size, matches [[px, py, x, y], ...], space, mesh}: warp the picture into map metres and store it on the reference layer; the reply gives the error at the matches and warns when the terrain moved features by over 5 m since; the coast and other outlines then come from derive_shape op=from_picture), reference_edge_snap (args {target, vertices, layer, max_m}), mountain_spine (layer: re-fit a mountain fill's spine to the zone's current shape)."""
    _one_of(kind, _GEN, "kind")
    a = dict(args or {})
    if kind == "dune_crests":
        return invoke(DO.generate_crests, eng, layer=layer, reason=reason, **a)
    if kind == "compensate":
        return invoke(BO.compensate, eng, layer=layer, reason=reason, **a)
    if kind == "ridge_spurs":
        return invoke(RG.set_ridge_spurs, eng, layer=layer, reason=reason, **a)
    if kind == "mountain_spine":
        return invoke(LO.refit_spine, eng, layer=layer, reason=reason)
    if kind == "traced_edges":
        return invoke(ME.trace_edges, eng, mesh=a.pop("mesh", layer), reason=reason, **a)
    if kind == "rectify":
        return invoke(PO.rectify, eng, layer=layer, reason=reason, **a)
    return invoke(RA.snap_to_reference_edge, eng, layer=a.pop("layer", layer), reason=reason, **a)


_ALIGN = {"mesh": ME.align_mesh, "level_coast": ME.level_mesh_to_coast, "level_to_coast": ME.level_mesh_to_coast, "level_base": ME.level_mesh_base, "solve_camera": RF.solve_camera, "refresh_overlay": RF.refresh_overlay}


@tool("edit")
def align(eng: Engine, layer: str | None = None, op: str = "mesh", args: dict | None = None, reason: str | None = None):
    """Place a guide mesh or a reference picture. op: mesh (layer + args: scale, island_length_m, known_height_m, rotation_deg, offset, z_scale, opacity...), level_base (mesh: fit a plane to its downward-facing underside and write place.tilt to cancel it; reports e.g. 'levelled 23.1 deg, residual 0.4 deg' and the coast height spread before and after), level_coast (mesh: band_px, to_sea; the same for the shoreline; level_to_coast is the old name), solve_camera (reference: model), refresh_overlay (reference: confirm)."""
    _one_of(op, tuple(_ALIGN), "op")
    return invoke(_ALIGN[op], eng, layer=layer, reason=reason, **dict(args or {}))
