"""The vocabulary of the document (layer types, fills, profiles, settings, the toolbar's tool map) and the whole-project geometry the editor draws from."""

from __future__ import annotations

import numpy as np
from ridgelifter import graph as G
from ridgelifter.toolkit import tool
from ridgelifter.engine import Engine
from ridgelifter.geom import resolve_shape
from ridgelifter.model import ModelError, COAST_PROFILES, DERIVE_OPS, EDGE_PROFILES
from ridgelifter.border import BORDER_DEFAULTS
from ridgelifter import field_docs as FD, registry, gullies as GU, fills as F, partition as PT, vertices as _V
from ridgelifter.model import ANCHORS, MARKUP_PALETTE, COMBINES, DEFAULT_COMBINE, FILL_TYPES_NOW, HEIGHT_MODES, HILL_PROFILES, LAYER_TYPES, NET_KINDS, OPS, PAINT_SURFACES, PATH_MODES, PROFILE_DEFAULTS, REMOVED_WATER_SETTINGS, SHAPE_KINDS, SURFACE_ID, WORLD_DEFAULTS, detail_sections, normalise_fill, normalise_hill_profile
from ridgelifter.layers.paint import _RULE_KEYS
from ridgelifter.layers.network_norm import network_defaults, node_keys
import ridgelifter.layers.section as SEC
import ridgelifter.layers.network as NET
from ridgelifter.layers import deck as DK
from ridgelifter.layers.lake import lake_defaults


def layer_tools() -> dict:
    """The toolbar's one mapping (v7 E15), from the layer-type registry: per type the tools that act on a selected layer of it, the tools that create one, and the Add menu group."""

    registry.load()
    return {n: {"tools": list(t.tools), "creates": list(t.creates), "group": t.group} for n, t in registry.TYPES.items()}


def schema_document(eng: Engine) -> dict:
    """The vocabulary of the document: layer types, zone ops, height modes, combine rules (with each op's default), fill types and their fields (flat, dome, terraces, mountain, hills, dunes), edge profiles (zone and coast) with every parameter and its default, hill profiles, network kinds and their defaults, paint surfaces and rule fields, the finishing settings (world.detail) with ranges, world defaults. The editor builds its property forms from this, so a new profile or fill appears there without UI work."""
    import dataclasses

    fills = {t: normalise_fill({"type": t}) for t in FILL_TYPES_NOW}

    def sect(cls):
        out = {}
        for f in dataclasses.fields(cls):
            if dataclasses.is_dataclass(f.default_factory() if f.default_factory is not dataclasses.MISSING else None):
                continue
            if f.name in REMOVED_WATER_SETTINGS and cls.__name__ == "WaterConfig":
                continue  # no automatic lakes any more: a lake is a zone flag, so these settings are gone from the World panel
            out[f.name] = {"default": f.default, **{k: v for k, v in f.metadata.items() if k in ("min", "max", "step")}}
        return out

    secs = detail_sections()
    return {
        "layer_types": list(LAYER_TYPES),
        "anchors": list(ANCHORS),
        "anchors_help": (
            "Where a zone's edge slope sits relative to the zone's own border line (edges.anchor, per-edge edges.anchor_overrides):\n"
            "  top     the border is the TOP of the slope: the zone keeps its full height up to the line, the slope falls away OUTSIDE it\n"
            "             ___________\n"
            "            |           |\\\n"
            "            | zone top  | \\___ outside ground\n"
            "  middle  the border is the MIDDLE: the slope straddles the line, half inside, half out\n"
            "             ________\n"
            "            |        \\\n"
            "            | zone    \\___\n"
            "  bottom  the border is the FOOT: the zone is already full height one slope-width INSIDE the line, the slope ends on the line\n"
            "             _______\n"
            "            |       \\\n"
            "            |  zone  \\_______ ground (at the line)\n"
            "  auto    decided per edge from the neighbour: bottom against a lower neighbour (foot on its height), top against a higher one, bottom on a coast (when clipped to the island)\n"
            "A coast edge of a clipped zone defaults to bottom so the slope stays on land. 'none' (internal) is set by border blending (blend_m)."),
        "markup_palette": MARKUP_PALETTE,
        "shape_kinds": list(SHAPE_KINDS),
        "derive_ops": list(DERIVE_OPS),
        "ops": list(OPS),
        "height_modes": list(HEIGHT_MODES),
        "combines": list(COMBINES),
        "default_combine": DEFAULT_COMBINE,
        "fills": fills,
        "dome_profiles": ["smooth", "linear", "concave", "convex"],
        "edge_profiles": {k: PROFILE_DEFAULTS[k] for k in EDGE_PROFILES},
        "coast_profiles": {k: PROFILE_DEFAULTS[k] for k in COAST_PROFILES},
        "hill_profiles": {k: normalise_hill_profile({"type": k}, "p.") for k in HILL_PROFILES},
        "network": {"kinds": list(NET_KINDS), "defaults": {k: network_defaults(k) for k in NET_KINDS}, "channel_shapes": list(SEC.CHANNEL_SHAPES), "bank_shapes": list(SEC.BANK_SHAPES), "approach_shapes": list(SEC.APPROACH_SHAPES), "path_modes": list(PATH_MODES),
                    "node_fields": {k: list(node_keys(k)) for k in NET_KINDS}},
        "paint": {"surfaces": list(PAINT_SURFACES), "surface_ids": SURFACE_ID, "rule_fields": {k: v for k, v in _RULE_KEYS.items()}},
        "detail": {"noise": sect(secs["noise"]), "erosion": sect(secs["erosion"]), "water": sect(secs["water"]), "masks": {**sect(secs["masks"]), "surface": sect(secs["masks.surface"])},
                   "gullies": {k: {"default": v, "min": GU.GULLY_LIMITS[k][0], "max": GU.GULLY_LIMITS[k][1], "step": 1 if k == "rounds" else 0.05 if k == "density" else 1.0} for k, v in GU.GULLY_DEFAULTS.items()}},
        "world_defaults": WORLD_DEFAULTS,
        "layer_tools": layer_tools(),
    }


@tool("read")
def layer_geometry(eng: Engine, layer: str | None = None) -> list[dict]:
    """Drawable geometry of every layer that has a place on the map, in WORLD METRES (x east, y north), as the editor draws it. Island / Zone / Paint: `control` (the points you edit; null for a derived shape), `holes`, `outline` (the resolved boundary), `outline_edge_ids` (the control-edge number of each outline segment, so a click names its edge), `problem`. Hill: `center`, `outline` (its footprint ellipse). Network: `nodes`, `links` and `polylines` (each link's drawn curve). Paint also lists its brush `strokes`. layer: one layer (id or name) or all."""

    p = eng.project
    ev = eng.evaluation()
    out = []
    for i, lay in enumerate(p.layers):
        if layer is not None and lay is not p.layer(layer):
            continue
        t = lay["type"]
        base = {"id": lay["id"], "name": lay["name"], "type": t, "visible": lay["visible"], "locked": lay["locked"], "lock_by": lay.get("lock_by"), "group": lay["group"]}
        if t == "hill":
            el, _ = F.hill_effective(lay)
            th = np.linspace(0.0, 2 * np.pi, 73)
            a, b = lay["radius_m"] * np.sqrt(el), lay["radius_m"] / np.sqrt(el)
            rot = np.radians(lay["rotation_deg"])
            eu, ev_ = np.array([np.sin(rot), np.cos(rot)]), np.array([np.cos(rot), -np.sin(rot)])
            pts = lay["center"] + np.outer(a * np.cos(th), eu) + np.outer(b * np.sin(th), ev_)
            out.append({**base, "kind": "hill", "center": lay["center"], "outline": np.round(pts, 2).tolist(), "radius_m": lay["radius_m"], "semi_major_m": float(a), "axis": [float(eu[0]), float(eu[1])], "elongation_eff": float(el), "problem": ev.results[i].info.get("problem")})
            continue
        if t == "network":
            tang = NET._tangents(lay)
            step = max(p.extent_m / 300.0, 20.0)
            polys = [{"link": [a_, b_], "points": np.round(NET.link_polyline(lay, a_, b_, step, tang), 2).tolist()} for a_, b_ in lay["links"]]
            out.append({**base, "kind": lay["kind"], "nodes": lay["nodes"], "links": lay["links"], "polylines": polys, "problem": ev.results[i].info.get("problem")})
            continue
        if t == "partition":
            res = PT.compute(p, lay)
            cells = []
            for c in res.cells:
                lp = next(((q["x"], q["y"]) for q in lay["cells"] if q["label"] == c["label"]), None)
                zn = next((z["name"] for z in p.layers if z["type"] == "zone" and z["shape"]["kind"] == "cell" and z["shape"]["partition"] == lay["id"] and z["shape"]["label"] == c["label"]), None)
                cells.append({"label": c["label"], "point": list(lp) if lp else None, "zone": zn, "area_km2": round(c["poly"].area / 1e6, 4), "outline": np.round(np.asarray(c["poly"].exterior.coords), 2).tolist()})
            out.append({**base, "kind": "partition", "lines": lay["lines"], "cells": cells, "orphans": res.orphans, "snap_m": lay["snap_m"], "problem": res.problem})
            continue
        if t == "markup":
            out.append({**base, "kind": "markup", "purpose": lay["purpose"], "colour": lay["colour"], "items": lay["items"]})
            continue
        if t == "line":
            byid = {n["id"]: n for n in lay["nodes"]}
            lines = [[[round(float(byid[i]["x"]), 2), round(float(byid[i]["y"]), 2)] for i in ch] for ch in G.chains(lay)]
            out.append({**base, "kind": "line", "line_kind": lay["kind"], "nodes": lay["nodes"], "links": lay["links"], "defaults": lay["defaults"], "face": lay["face"], "line_chains": lines, "problem": ev.results[i].info.get("problem")})
            continue
        if t == "ridge":
            byid = {n["id"]: n for n in lay["nodes"]}
            crest = []
            foot = []
            for ch in G.chains(lay):
                crest.append([[round(float(byid[i]["x"]), 2), round(float(byid[i]["y"]), 2)] for i in ch])
                foot.append([[round(float(byid[i].get("bx", byid[i]["x"])), 2), round(float(byid[i].get("by", byid[i]["y"])), 2)] for i in ch])
            out.append({**base, "kind": "ridge", "nodes": lay["nodes"], "links": lay["links"], "defaults": lay["defaults"], "crest_lines": crest, "foot_lines": foot, "problem": ev.results[i].info.get("problem")})
            continue
        if t == "spots":
            out.append({**base, "kind": "spots", "points": lay.get("points", lay.get("spots", []))})
            continue
        if t == "shore":
            out.append({**base, "kind": "shore", "segments": lay["segments"], "reach_m": lay["reach_m"]})
            continue
        if t == "mesh":
            out.append({**base, "kind": "mesh", "mesh": {k: v for k, v in lay.items() if k not in ("id", "name", "type", "visible", "locked", "group", "lock_by")}})
            continue
        if t not in ("island", "zone", "paint", "dunes", "relief", "deck"):
            continue
        sh = lay["shape"]
        rs = ev.results[i].shape if ev.results[i].shape is not None else resolve_shape(p, lay)
        d = {**base, "kind": sh["kind"], "problem": ev.results[i].info.get("problem") or (rs.problem if t not in ("paint", "dunes", "relief", "deck") or sh["kind"] in ("derived", "cell") or len(sh["points"]) >= 3 else None)}
        d["control"] = [list(map(float, q)) for q in sh["points"]] if sh["kind"] in ("polygon", "spline") else None
        d["holes"] = [[list(map(float, q)) for q in h] for h in sh.get("holes", [])] if sh["kind"] in ("polygon", "spline") else []
        if sh["kind"] in ("polygon", "spline"):
            d["vids"] = list(sh.get("vids") or [])
            d["vtops"] = list(sh["vtops"]) if sh.get("vtops") is not None else None
            d["welds"] = [_V.weld_of(p, lay["id"], v) for v in d["vids"]]
            d["top_mode"] = lay.get("top", "flat")
        d["outline"], d["outline_edge_ids"], d["outline_holes"] = [], [], []
        for k, (ring, ids) in enumerate(rs.rings):
            if k == 0:
                d["outline"] = np.round(ring, 2).tolist()
                d["outline_edge_ids"] = [int(v) for v in ids]
            else:
                d["outline_holes"].append(np.round(ring, 2).tolist())
        d["n_edges"] = int(rs.n_edges)
        if t == "deck":
            d.update(DK.display(p, lay, d))
        if t == "paint":
            d["strokes"] = lay["strokes"]
        if t == "dunes":
            dd = ev.results[i].data
            d["wind"] = dd.get("wind")
            d["grow"] = dd.get("grow")
            d["grow_line"] = lay["grow_line"]
            d["crests"] = dd.get("crests", [])
            d["nodes"] = lay["nodes"]
            d["links"] = lay["links"]
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# v7.1 A1: the documented vocabulary, `schema(type)` and `schema(type, field)`
# ---------------------------------------------------------------------------

DOC_TOPICS = ("world", "world.detail", "world.border", "fills", "profiles")


def _jtype(v) -> str:
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "list"
    if isinstance(v, dict):
        return "object"
    return "null" if v is None else type(v).__name__


def _fmt(v) -> str:
    import json

    s = json.dumps(v)
    return s if len(s) <= 40 else s[:37] + "..."


def _entry(name: str, default, meta: dict | None) -> dict:
    meta = meta or {}
    out = {"field": name, "value_type": _jtype(default), "default": default}
    for k in ("units", "range", "values", "related"):
        if meta.get(k) is not None:
            out[k] = list(meta[k]) if k == "range" else meta[k]
    out["desc"] = meta.get("desc", "(not documented)")
    return out


def _row(e: dict) -> str:
    bits = [e["value_type"], f"default {_fmt(e['default'])}"]
    if "units" in e:
        bits.append(e["units"])
    if "range" in e:
        bits.append(f"{e['range'][0]}..{e['range'][1]}")
    if "values" in e:
        bits.append("one of " + " | ".join(e["values"]))
    first = e["desc"].split("; ")[0]
    return f"{', '.join(bits)}. {first}"


def _topic_fields(topic: str) -> dict:
    """{field name: (default, meta)} for a documented topic outside the layer types."""
    import dataclasses

    if topic == "world":
        return {k: (v, FD.WORLD.get(k)) for k, v in WORLD_DEFAULTS.items()}
    if topic == "world.border":
        return {k: (v, FD.BORDER.get(k)) for k, v in BORDER_DEFAULTS.items()}
    if topic == "world.detail":
        out = {}
        for sec, cls in detail_sections().items():
            for f in dataclasses.fields(cls):
                if f.name == "surface" or (sec == "water" and f.name in REMOVED_WATER_SETTINGS):
                    continue
                meta = dict(FD.DETAIL.get(f"{sec}.{f.name}") or {})
                lo, hi = f.metadata.get("min"), f.metadata.get("max")
                if lo is not None and hi is not None:
                    meta.setdefault("range", (lo, hi))
                out[f"{sec}.{f.name}"] = (f.default, meta)
        for k, v in GU.GULLY_DEFAULTS.items():
            out[f"gullies.{k}"] = (v, {**FD.DETAIL.get(f"gullies.{k}", {}), "range": GU.GULLY_LIMITS[k]})
        return out
    if topic == "fills":
        out = {}
        for t in FILL_TYPES_NOW:
            for k, v in normalise_fill({"type": t}).items():
                out.setdefault(f"{t}.{k}", (v, FD.FILLS.get(k)))
        return out
    out = {}
    for t, d in {**PROFILE_DEFAULTS}.items():
        for k, v in d.items():
            out[f"{t}.{k}"] = (v, FD.PROFILES.get(k))
    for t in HILL_PROFILES:
        for k, v in normalise_hill_profile({"type": t}, "p.").items():
            if k != "type":
                out[f"hill:{t}.{k}"] = (v, FD.PROFILES.get(k))
    return out


def layer_field_docs(type_name: str, defaults: dict) -> dict:
    """{field: entry} for a layer type: its own FIELDS plus the fields every layer has."""
    t = registry.get(type_name)
    docs = {**FD.COMMON, **t.fields}
    out = {k: _entry(k, v, docs.get(k)) for k, v in defaults.items()}
    out["id"]["default"] = None
    out["name"]["default"] = None
    out["type"]["default"] = type_name
    return out


_SHAPE_DOC = {
    "kind": {"desc": "how the outline is given", "values": {"polygon": "points you place", "derived": "computed from other layers (derive_shape)", "cell": "one cell of a partition"}},
    "points": {"desc": "the outline's corners [x, y] in metres, in order", "units": "m"},
    "holes": {"desc": "a list of outlines cut out of this one"},
    "vids": {"desc": "the id of each corner, in order; vertices[<id>] in update_item reaches a corner"},
}


def _nested_meta(type_name: str, path: str):
    """The documentation of one dotted path inside a layer's object-valued field, or None."""
    head, _, key = path.rpartition(".")
    if head == "shape":
        return _SHAPE_DOC.get(key)
    if head == "fill":
        return FD.FILLS.get(key)
    docs = FD.NESTED.get(f"{type_name}.{head}")
    if docs and key in docs:
        return docs[key]
    last = head.rsplit(".", 1)[-1]
    if last in ("default", "profile") or head.endswith("overrides"):
        return FD.PROFILES.get(key) or (FD.NESTED.get(f"{type_name}.{head}") or {}).get(key)
    return None


def nested_fields(type_name: str, defaults: dict) -> dict:
    """{dotted path: (default, meta)} for every setting inside a layer's object-valued fields (zone.water.shelf_width_m, network.defaults.depth_m ...): the layer's own defaults, plus the lake settings a zone takes when its water is switched on."""
    src = dict(defaults)
    if type_name == "zone" and not isinstance(src.get("water"), dict):
        src["water"] = lake_defaults()
    out: dict = {}

    def walk(v, path):
        for k, x in v.items():
            sub = f"{path}.{k}"
            if isinstance(x, dict) and x:
                out[sub] = (x, {"desc": FD.NESTED_GROUP.get(f"{type_name}.{sub}", f"the settings of {sub}; see schema('{type_name}', '{sub}.<key>')")})
                walk(x, sub)
            else:
                out[sub] = (x, _nested_meta(type_name, sub))

    for k, v in src.items():
        if isinstance(v, dict) and v and k not in ("id",):
            walk(v, k)
    return out


def topic_table(topic: str) -> dict:
    ents = {k: _entry(k, d, m) for k, (d, m) in _topic_fields(topic).items()}
    return {"topic": topic, "fields": {k: _row(e) for k, e in ents.items()}, "more": f"schema('{topic}', '<field>') gives one field in full"}


def topic_field(topic: str, field: str) -> dict:
    fields = _topic_fields(topic)
    if field not in fields:
        raise ModelError(f"{topic} has no field {field!r}; fields: {sorted(fields)}")
    d, m = fields[field]
    return {"topic": topic, **_entry(field, d, m)}
