"""Tools for paint (; the network tools moved to network_ops.py in v7 phase B). They register into ridgelifter.tools.TOOLS."""

from __future__ import annotations

from ridgelifter.engine import Engine
from ridgelifter.model import PAINT_SURFACES, ModelError, Project, default_layer, normalise_layer, normalise_surface
from ridgelifter import registry
from ridgelifter.toolkit import _locked, _ok, _pts, item_ctx


def _renormalise(p: Project, lay: dict) -> None:
    i = p.index_of(lay["id"])
    p.layers[i] = normalise_layer(lay)


# ---------------------------------------------------------------------------
# Paint
# ---------------------------------------------------------------------------


def _paint_layer(p: Project, name: str, surface: str | int | None, create: bool) -> dict:
    try:
        lay = p.layer(name)
    except ModelError:
        lay = None
    if lay is not None:
        if lay["type"] != "paint":
            raise ModelError(f"{lay['name']!r} is a {lay['type']} layer, not a paint layer")
        _locked(lay)
        return lay
    if not create:
        raise ModelError(f"no paint layer {name!r}")
    if surface is None:
        raise ModelError(f"paint layer {name!r} does not exist yet: give `surface` ({list(PAINT_SURFACES)}) to create it")
    d = default_layer("paint")
    d["name"] = name
    d["surface"] = normalise_surface(surface)
    lay = normalise_layer(d)
    if any(x["name"] == lay["name"] for x in p.layers):
        raise ModelError(f"a layer named {name!r} already exists")
    p.layers.append(lay)
    return p.layers[-1]


def paint_polygon(
    eng: Engine,
    name: str,
    points: list[list[float]],
    surface: str | int | None = None,
    space: str = "norm",
    shape_kind: str = "polygon",
    feather_m: float | None = None,
    noise_scale: float | None = None,
    erosion_scale: float | None = None,
    roughness_m: float | None = None,
    rule: dict | None = None,
    reason: str | None = None,
) -> dict:
    """Paint a surface over a polygon: creates the paint layer `name` (surface required: sand, grass, forest, rock, desert, snow, or a custom id 7..250) or replaces the polygon of an existing one. feather_m: how far the edge blends (the surface id is decided at 50%, the colour map blends). noise_scale / erosion_scale: multiply the detail noise / erosion inside it (0.2 = a calm meadow, 2 = rough scree); roughness_m: extra fine roughness. rule: also require an altitude / slope / aspect rule, e.g. {"above_m": 1400, "slope_max_deg": 45}. A paint layer's place in the stack matters only among paint layers: later paint wins."""

    def fn(p: Project) -> dict:
        lay = _paint_layer(p, name, surface, True)
        if surface is not None:
            lay["surface"] = normalise_surface(surface)
        lay["shape"] = {"kind": shape_kind, "points": _pts(p, points, space), "holes": []}
        for k, v in (("feather_m", feather_m), ("noise_scale", noise_scale), ("erosion_scale", erosion_scale), ("roughness_m", roughness_m), ("rule", rule)):
            if v is not None:
                lay[k] = v
        _renormalise(p, lay)
        return {"layer_id": lay["id"]}

    return _ok(eng.edit("paint_polygon", reason, fn))


def paint_rule(
    eng: Engine,
    name: str,
    surface: str | int | None = None,
    above_m: float | None = None,
    below_m: float | None = None,
    slope_min_deg: float | None = None,
    slope_max_deg: float | None = None,
    aspect_from_deg: float | None = None,
    aspect_to_deg: float | None = None,
    soft_m: float | None = None,
    soft_deg: float | None = None,
    restrict_to: str | None = None,
    feather_m: float | None = None,
    reason: str | None = None,
) -> dict:
    """Paint by rule, on the FINISHED ground: snow 'above 1400 m, slope under 45 degrees' instead of a hand-traced polygon. Creates (surface required) or updates the paint layer `name`. above_m / below_m: altitude above sea level; slope_*: degrees; aspect_from_deg..aspect_to_deg: the compass window the slope faces (may run through north, e.g. 300 -> 60); soft_m / soft_deg: how softly the rule's edges fade. restrict_to: the name of a Zone / Paint layer whose footprint limits the rule (its outline becomes this layer's polygon). Rules need the finished ground, so look at them with render(final=True)."""

    def fn(p: Project) -> dict:
        lay = _paint_layer(p, name, surface, True)
        if surface is not None:
            lay["surface"] = normalise_surface(surface)
        rule = dict(lay["rule"] or {})
        for k, v in (("above_m", above_m), ("below_m", below_m), ("slope_min_deg", slope_min_deg), ("slope_max_deg", slope_max_deg), ("aspect_from_deg", aspect_from_deg), ("aspect_to_deg", aspect_to_deg), ("soft_m", soft_m), ("soft_deg", soft_deg)):
            if v is not None:
                rule[k] = v
        lay["rule"] = rule
        if restrict_to:
            src = p.layer(restrict_to)
            if src.get("shape") is None:
                raise ModelError(f"{src['name']!r} has no footprint to restrict to")
            lay["shape"] = {"kind": "derived", "op": "offset", "parents": [src["id"]], "distance_m": 0.0}
        if feather_m is not None:
            lay["feather_m"] = feather_m
        _renormalise(p, lay)
        return {"layer_id": lay["id"]}

    return _ok(eng.edit("paint_rule", reason, fn))


def paint_stroke(eng: Engine, layer: str, points: list[list[float]], radius_m: float = 40.0, hardness: float = 0.5, surface: str | int | None = None, space: str = "norm", reason: str | None = None) -> dict:
    """Add a brush stroke (a polyline of `points`, a soft brush of radius_m and hardness 0..1) to the paint layer `layer`; creates it (surface required) if it does not exist. Strokes and the polygon of one layer are unioned."""

    def fn(p: Project) -> dict:
        lay = _paint_layer(p, layer, surface, True)  # the layer is created here; the stroke itself is the paint layer's `strokes` item list (add_item)
        return registry.get("paint").items["strokes"].add(lay, {"points": points, "radius_m": radius_m, "hardness": hardness, "space": space}, item_ctx(p))

    return _ok(eng.edit("paint_stroke", reason, fn))
