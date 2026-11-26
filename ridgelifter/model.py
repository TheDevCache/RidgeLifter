"""The project document: world + an ordered layer stack, plain JSON.

Layers are plain dicts (JSON-native, trivially patchable and diffable). `normalise_layer`
fills defaults and validates; `Project` wraps the document and the lookups every other
module needs. Nothing here touches numpy.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from ridgelifter import SCHEMA_VERSION, __version__
from ridgelifter.upgrade import upgrade
from ridgelifter import registry
from ridgelifter.field_docs import FILLS
from ridgelifter.border import normalise_border
from ridgelifter.geo import check_origin
from ridgelifter.validate import HILL_PROFILES, _num, normalise_hill_profile  # noqa: F401  (moved to validate.py; still importable from here)
from ridgelifter.kernel import ModelError, new_id  # noqa: F401  (defined in kernel, re-exported: the rest of the code imports them from here)
from ridgelifter.model_consts import ANCHORS, COAST_PROFILES, COMBINES, DEFAULT_COMBINE, DERIVE_OPS, EDGE_PROFILES, EVALUATED_TYPES, FILL_TYPES_NOW, HEIGHT_MODES, LAYER_TYPES, MARKUP_KINDS, MARKUP_PURPOSES, MARKUP_STATUS, NET_KINDS, OPS, PAINT_SURFACES, PATH_MODES, SHAPE_KINDS, SURFACE_ID, VIEW_IMAGES, VIEW_KINDS, normalise_points  # noqa: F401  (moved there to keep this file short; re-exported)
from ridgelifter.model_views import MARKUP_PALETTE, REMOVED_WATER_SETTINGS, _CAMERA_DEFAULTS, _MARKUP_ITEM_KEYS, _OVERLAY_DEFAULTS, _VIEW_KEYS, _hex_rgb, detail_sections, normalise_detail, normalise_markup_item, normalise_view, resolve_colour  # noqa: F401  (moved there to keep this file short; re-exported)
from ridgelifter.model_fill import _fill_defaults, _fnum, _smoke_test_profiles, normalise_fill  # noqa: F401  (moved there to keep this file short; re-exported)

FILL_TYPES_LATER: tuple = ()

WORLD_DEFAULTS = {
    "resolution": 1009,
    "metres_per_pixel": 12.0,
    "sea_level_m": 0.0,
    "sea": True,  # false: no sea at all (an inland map): land everywhere, no sea clamp, no coast (v7.1 B1)
    "max_elevation_m": 1500.0,
    "seed": 1,
    "border": {"width_m": 0.0, "mode": "flatten", "height_m": None, "feather_m": 0.0},  # a level or faded strip along the map edge (v7.1 B4); width 0 = off
    "geo_origin": None,  # v8 B3: [longitude, latitude] of the map's south-west corner, for GeoJSON in lon/lat (ridgelifter.geo)
    "detail": {},  # overrides of the finishing pipeline (noise / erosion / water / masks), see normalise_detail
}

PROFILE_DEFAULTS: dict[str, dict] = {
    "smooth": {"width_m": None},
    "linear": {"width_m": None},
    "concave": {"width_m": None, "exponent": 2.5},
    "convex": {"width_m": None, "exponent": 2.0},
    "cliff": {"width_m": None, "face_fraction": 0.7, "face_slope_deg": 80.0, "apron_slope_deg": 35.0},
    "terraced": {"width_m": None, "steps": 4},
    "custom": {"width_m": None, "curve": [[0.0, 0.0], [1.0, 1.0]]},
    # coast-only (Island edges)
    "beach": {"shore_ramp_m": 1200.0, "beach_height_m": 0.6, "shelf_width_m": 800.0, "shelf_depth_m": 25.0},
    "cliff_plunge": {"foot_depth_m": 20.0, "face_slope_deg": 80.0, "shelf_width_m": 800.0, "shelf_depth_m": 25.0},
    "cliff_beach": {"beach_width_m": 40.0, "beach_height_m": 2.0, "face_slope_deg": 80.0, "shelf_width_m": 800.0, "shelf_depth_m": 25.0},
    "rocky": {"shore_ramp_m": 400.0, "roughness_m": 6.0, "wavelength_m": 120.0, "shelf_width_m": 500.0, "shelf_depth_m": 30.0},
}


# ---------------------------------------------------------------------------
# Defaults per layer type
# ---------------------------------------------------------------------------


def _common(layer_type: str) -> dict:
    return {"id": None, "name": None, "type": layer_type, "visible": True, "locked": False, "lock_by": None, "group": None, "notes": ""}


def default_layer(layer_type: str) -> dict:
    if layer_type not in LAYER_TYPES:
        raise ModelError(f"unknown layer type {layer_type!r}; one of {list(LAYER_TYPES)}")
    d = _common(layer_type)
    d.update(registry.get(layer_type).defaults())
    return d


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _fix_ids(ids: Any, n: int) -> list[str]:
    """: stable vertex ids, one per point. Valid, unique ids are kept; missing or clashing ones get the next free 'v<N>' (deterministic)."""
    ids = list(ids) if isinstance(ids, list) and len(ids) == n else [None] * n
    seen: set[str] = set()
    top = 0
    for i in ids:
        if isinstance(i, str) and i.startswith("v") and i[1:].isdigit():
            top = max(top, int(i[1:]))
    out = []
    for i in ids:
        if isinstance(i, str) and i and i not in seen:
            seen.add(i)
            out.append(i)
        else:
            top += 1
            seen.add(f"v{top}")
            out.append(f"v{top}")
    return out


_SHAPE_KEYS = {
    "polygon": ("kind", "points", "holes", "vids", "vtops"),
    "spline": ("kind", "points", "holes", "vids", "vtops", "samples_per_segment"),
    "cell": ("kind", "partition", "label"),
    "derived": ("kind", "op", "parents", "distance_m", "factor"),
}


def _unknown_keys(given: dict, accepted, where: str, hint: str = "") -> str | None:
    """v7.3 B1: the message for keys inside `where` that nothing reads, naming the path and what is accepted (None when all are known)."""
    bad = sorted(k for k in given if k not in accepted)
    if not bad:
        return None
    return f"{where[:-1]} has unknown field(s) {bad}; it accepts {list(accepted)}{hint}"


def shape_problems(shape: Any, where: str = "shape.") -> list[str]:
    if not isinstance(shape, dict) or shape.get("kind", "polygon") not in _SHAPE_KEYS:
        return []  # normalise_shape words these
    kind = shape.get("kind", "polygon")
    hint = " (per-vertex heights of a zone with top 'vertices' are `vtops`, one per point)" if kind in ("polygon", "spline") else ""
    msg = _unknown_keys(shape, _SHAPE_KEYS[kind], where, f" for a {kind} shape" + hint)
    return [msg] if msg else []


def normalise_shape(shape: Any, where: str = "shape.") -> dict:
    if not isinstance(shape, dict):
        raise ModelError(f"{where[:-1]} must be an object")
    kind = shape.get("kind", "polygon")
    if kind not in SHAPE_KINDS:
        raise ModelError(f"{where}kind must be one of {list(SHAPE_KINDS)}, got {kind!r}")
    if shape_problems(shape, where):
        raise ModelError(shape_problems(shape, where)[0])
    if kind in ("polygon", "spline"):
        pts = normalise_points(shape.get("points", []), where + "points")
        holes = [normalise_points(h, f"{where}holes[{k}]") for k, h in enumerate(shape.get("holes", []) or [])]
        out = {"kind": kind, "points": pts, "holes": holes, "vids": _fix_ids(shape.get("vids"), len(pts))}
        vt = shape.get("vtops")
        if isinstance(vt, list) and len(vt) == len(pts) and any(v is not None for v in vt):
            out["vtops"] = [None if v is None else float(v) for v in vt]
        if kind == "spline":
            out["samples_per_segment"] = int(shape.get("samples_per_segment", 12))
        return out
    if kind == "cell":
        part, label = shape.get("partition"), shape.get("label")
        if not (isinstance(part, str) and part and isinstance(label, str) and label):
            raise ModelError(f"{where}a cell shape needs 'partition' (a partition layer id) and 'label' (the cell's label)")
        return {"kind": "cell", "partition": part, "label": label}
    op = shape.get("op")
    if op not in DERIVE_OPS:
        raise ModelError(f"{where}op must be one of {list(DERIVE_OPS)}, got {op!r}")
    parents = shape.get("parents")
    if not (isinstance(parents, list) and parents and all(isinstance(p, str) for p in parents)):
        raise ModelError(f"{where}parents must be a list of layer ids")
    out = {"kind": "derived", "op": op, "parents": list(parents)}
    if op in ("inset", "offset"):
        out["distance_m"] = _num(shape, "distance_m", where=where)
    elif op == "scale":
        out["factor"] = _num(shape, "factor", 0.01, 100.0, where)
    return out


def normalise_profile(p: Any, where: str, coast: bool = False, allow_none_width: bool = True) -> dict:
    if isinstance(p, str):
        p = {"type": p}
    if not isinstance(p, dict) or "type" not in p:
        raise ModelError(f"{where} must be an object with a 'type'")
    t = p["type"]
    allowed = COAST_PROFILES if coast else EDGE_PROFILES
    if t not in allowed:
        hint = " (coast profiles belong on the Island's edges)" if t in COAST_PROFILES and not coast else ""
        hint = " (zone profiles belong on zones; an Island edge takes a coast profile)" if t in EDGE_PROFILES and coast else hint
        raise ModelError(f"{where}type must be one of {list(allowed)}, got {t!r}{hint}")
    out = copy.deepcopy(PROFILE_DEFAULTS[t])
    for k, v in p.items():
        if k == "type":
            continue
        if k not in out:
            raise ModelError(f"{where}{k!r} is not a parameter of profile {t!r}; it has {sorted(out)}")
        out[k] = v
    out["type"] = t
    for k, v in out.items():
        if k in ("type", "curve"):
            continue
        if k == "width_m" and v is None:
            continue
        _num(out, k, 0.0 if k not in ("beach_height_m",) else None, where=where)
    if t == "cliff":
        out["face_fraction"] = float(min(max(out["face_fraction"], 0.05), 1.0))
        if not 20.0 <= out["face_slope_deg"] <= 89.9:
            raise ModelError(f"{where}face_slope_deg must be 20..89.9")
        if not 3.0 <= out["apron_slope_deg"] <= 70.0:
            raise ModelError(f"{where}apron_slope_deg must be 3..70")
    if t == "terraced":
        out["steps"] = int(out["steps"])
        if not 1 <= out["steps"] <= 40:
            raise ModelError(f"{where}steps must be 1..40")
    if t == "custom":
        c = out["curve"]
        if not (isinstance(c, list) and len(c) >= 2):
            raise ModelError(f"{where}curve must be a list of at least two [t, drop] points (t, drop in 0..1)")
        pts = sorted([[float(a), float(b)] for a, b in c])
        if pts[0][0] > 1e-9 or pts[-1][0] < 1.0 - 1e-9:
            raise ModelError(f"{where}curve must run from t = 0 to t = 1")
        out["curve"] = pts
    return out


def normalise_edge_ids(ids: Any, where: str) -> list[int]:
    if isinstance(ids, str):
        s = ids.strip().lower()
        if s == "all":
            return []  # empty list = all edges, resolved against the shape later
        out: list[int] = []
        for part in s.split(","):
            if "-" in part:
                a, b = part.split("-", 1)
                out.extend(range(int(a), int(b) + 1))
            else:
                out.append(int(part))
        return sorted(set(out))
    if not isinstance(ids, list) or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in ids):
        raise ModelError(f"{where} must be a list of edge numbers (or 'all', or '3-5')")
    return sorted(set(ids))


def edges_problems(e: Any, coast: bool, where: str) -> list[str]:
    if not isinstance(e, dict):
        return []
    accepted = ("default", "overrides", "corner_radius_m") + (() if coast else ("anchor", "blend_m", "anchor_overrides"))
    msg = _unknown_keys(e, accepted, where)
    return [msg] if msg else []


def _normalise_edges(e: Any, coast: bool, where: str) -> dict:
    if not isinstance(e, dict):
        raise ModelError(f"{where[:-1]} must be an object")
    if edges_problems(e, coast, where):
        raise ModelError(edges_problems(e, coast, where)[0])
    out = {"default": None, "overrides": [], "corner_radius_m": float(e.get("corner_radius_m", 0.0))}
    if not coast:
        a = e.get("anchor", "top")
        if a not in ANCHORS:
            raise ModelError(f"{where}anchor must be one of {list(ANCHORS)}, got {a!r}")
        out["anchor"] = a
        out["blend_m"] = float(e.get("blend_m", 0.0) or 0.0)  # v5 4.1: > 0 blends shared cell borders over this width (0 = the v4 anchors)
        if out["blend_m"] < 0:
            raise ModelError(f"{where}blend_m must be >= 0")
        out["anchor_overrides"] = []
        for k, ov in enumerate(e.get("anchor_overrides", []) or []):
            if not isinstance(ov, dict) or "edges" not in ov or ov.get("anchor") not in ANCHORS:
                raise ModelError(f"{where}anchor_overrides[{k}] needs 'edges' and an 'anchor' of {list(ANCHORS)}")
            out["anchor_overrides"].append({"edges": normalise_edge_ids(ov["edges"], f"{where}anchor_overrides[{k}].edges"), "anchor": ov["anchor"]})
    if out["corner_radius_m"] < 0:
        raise ModelError(f"{where}corner_radius_m must be >= 0")
    out["default"] = normalise_profile(e.get("default", {"type": "beach" if coast else "smooth"}), where + "default.", coast)
    for k, ov in enumerate(e.get("overrides", []) or []):
        if not isinstance(ov, dict) or "edges" not in ov or "profile" not in ov:
            raise ModelError(f"{where}overrides[{k}] needs 'edges' and 'profile'")
        out["overrides"].append(
            {"edges": normalise_edge_ids(ov["edges"], f"{where}overrides[{k}].edges"), "profile": normalise_profile(ov["profile"], f"{where}overrides[{k}].profile.", coast)}
        )
    return out


def _enum_problems(t: str, given: dict) -> list[str]:
    """v7.1 A5: a field that has a list of allowed values (FIELDS values) and is given another string is refused with every allowed value and what it means, and a pointer to schema(type, field)."""
    out = []
    for k, meta in registry.get(t).fields.items():
        vals = meta.get("values")
        v = given.get(k)
        if not vals or not isinstance(v, str) or v in vals:
            continue
        menu = "; ".join(f"{a}: {b}" for a, b in vals.items())
        out.append(f"{t}.{k} = {v!r} is not one of the allowed values. {menu}. (schema(type={t!r}, field={k!r}) describes the field in full)")
    fill = given.get("fill")
    if isinstance(fill, dict) and isinstance(fill.get("type"), str):
        vals = FILLS["type"]["values"]
        if fill["type"] not in vals:
            out.append(f"{t}.fill.type = {fill['type']!r} is not one of the allowed values. " + "; ".join(f"{a}: {b}" for a, b in vals.items()) + ". (schema('fills') lists the fields of each type)")
    return out


def _check_enums(t: str, given: dict) -> None:
    probs = _enum_problems(t, given)
    if probs:
        raise ModelError(probs[0])


def layer_problems(t: str, layer: dict, known: set) -> list[str]:
    """v7.3 B4: every bad field of a layer in one go (unknown fields, values outside a list, keys nothing reads inside shape / foot / edges / coast), each with its path and what is accepted."""
    out = []
    unknown = set(layer) - known
    if unknown:
        out.append(f"unknown {t} layer field(s) {sorted(unknown)}; a {t} layer has {sorted(known)}")
    out += _enum_problems(t, layer)
    for k in ("shape", "foot"):
        out += shape_problems(layer.get(k), k + ".")
    if "edges" in layer:
        out += edges_problems(layer["edges"], False, "edges.")
    if "coast" in layer:
        out += edges_problems(layer["coast"], True, "coast.")
    return out


def normalise_layer(layer: Any) -> dict:
    """Fill defaults, validate, and return a NEW canonical dict. Raises ModelError."""
    if not isinstance(layer, dict):
        raise ModelError("a layer must be an object")
    t = layer.get("type")
    d = default_layer(t) if t in LAYER_TYPES else None
    if d is None:
        raise ModelError(f"layer type must be one of {list(LAYER_TYPES)}, got {t!r}")
    probs = layer_problems(t, layer, set(d))
    if probs:
        raise ModelError(probs[0] if len(probs) == 1 else f"{len(probs)} problems: " + " | ".join(probs))
    d.update(copy.deepcopy(layer))
    name = d.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ModelError("a layer needs a non-empty name")
    d["name"] = name.strip()
    for k in ("visible", "locked"):
        if not isinstance(d[k], bool):
            raise ModelError(f"{k} must be true or false")
    if d.get("lock_by") not in (None, "user", "agent"):
        raise ModelError("lock_by must be null, 'user' or 'agent'")
    if not d["locked"]:
        d["lock_by"] = None
    elif d.get("lock_by") is None:
        d["lock_by"] = "user"  # a lock nobody signed (an older project) is treated as the person's: only the editor can lift it
    if d["group"] is not None and not isinstance(d["group"], str):
        raise ModelError("group must be a string or null")
    if not isinstance(d["notes"], str):
        raise ModelError("notes must be text")
    if not d.get("id"):
        d["id"] = new_id()
    registry.get(t).normalise(d, layer)
    return d


# ---------------------------------------------------------------------------
# Hill, network and paint validation
# ---------------------------------------------------------------------------


def _check_acyclic(ids: set, links: list) -> None:
    out: dict[str, list[str]] = {i: [] for i in ids}
    for a, b in links:
        out[a].append(b)
    state: dict[str, int] = {}

    def visit(n: str, trail: list[str]) -> None:
        state[n] = 1
        for m in out[n]:
            if state.get(m) == 1:
                cyc = trail[trail.index(m):] + [m] if m in trail else [n, m]
                raise ModelError(f"the river graph has a loop ({' -> '.join(cyc)}): water cannot flow in a circle")
            if m not in state:
                visit(m, trail + [m])
        state[n] = 2

    for n in sorted(ids):
        if n not in state:
            visit(n, [n])


def normalise_surface(v: Any, where: str = "surface"):
    if isinstance(v, bool):
        raise ModelError(f"{where} must be one of {list(PAINT_SURFACES)} or a custom id 7..250")
    if isinstance(v, int):
        if not 7 <= v <= 250:
            raise ModelError(f"{where}: custom surface ids run 7..250 (0..6 are the named ones: {list(SURFACE_ID)})")
        return v
    if v == "water":
        raise ModelError(f"{where}: water is derived from the terrain (sea, lakes, rivers), never painted; carve a basin or a river instead")
    if v not in PAINT_SURFACES:
        raise ModelError(f"{where} must be one of {list(PAINT_SURFACES)} or a custom id 7..250, got {v!r}")
    return v


# ---------------------------------------------------------------------------
# Markup and saved views
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# The finishing pipeline's settings (world.detail)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Project
# ---------------------------------------------------------------------------


class Project:
    """world + layers (bottom to top) + views + meta. Mutate only through engine ops."""

    def __init__(self, world: dict | None = None, layers: list[dict] | None = None, views: list[dict] | None = None, meta: dict | None = None):
        self.world = self.normalise_world(world or {})
        self.layers: list[dict] = layers or []
        self.views: list[dict] = views or []
        self.meta: dict = meta or {}

    # -- world ---------------------------------------------------------------
    @staticmethod
    def normalise_world(w: dict) -> dict:
        unknown = set(w) - set(WORLD_DEFAULTS)
        if unknown:
            raise ModelError(f"unknown world field(s) {sorted(unknown)}; world has {sorted(WORLD_DEFAULTS)}")
        out = {**WORLD_DEFAULTS, **w}
        out["detail"] = normalise_detail(copy.deepcopy(out.get("detail")))
        out["border"] = normalise_border(out.get("border"))
        res = out["resolution"]
        if not isinstance(res, int) or isinstance(res, bool) or not 65 <= res <= 8193:
            raise ModelError("world.resolution must be an integer between 65 and 8193 (usually 2^n + 1)")
        out["metres_per_pixel"] = _num(out, "metres_per_pixel", 0.1, 1000.0, "world.")
        out["sea_level_m"] = _num(out, "sea_level_m", -1000.0, 1000.0, "world.")
        out["max_elevation_m"] = _num(out, "max_elevation_m", 1.0, 20000.0, "world.")
        out["geo_origin"] = check_origin(out.get("geo_origin"))
        if not isinstance(out["sea"], bool):
            raise ModelError("world.sea must be true or false")
        if not isinstance(out["seed"], int) or isinstance(out["seed"], bool):
            raise ModelError("world.seed must be an integer")
        return out

    @property
    def extent_m(self) -> float:
        return (self.world["resolution"] - 1) * self.world["metres_per_pixel"]

    # -- layers --------------------------------------------------------------
    def layer(self, ref: str) -> dict:
        """Look a layer up by id or name."""
        for lay in self.layers:
            if lay["id"] == ref:
                return lay
        for lay in self.layers:
            if lay["name"] == ref:
                return lay
        names = [lay["name"] for lay in self.layers]
        raise ModelError(f"no layer {ref!r}; layers: {names}")

    def index_of(self, ref: str) -> int:
        lay = self.layer(ref)
        return next(i for i, x in enumerate(self.layers) if x["id"] == lay["id"])

    def island(self) -> dict | None:
        for lay in self.layers:
            if lay["type"] == "island":
                return lay
        return None

    # -- (de)serialisation -----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA_VERSION,
            "written_by": __version__,
            "world": copy.deepcopy(self.world),
            "layers": copy.deepcopy(self.layers),
            "views": copy.deepcopy(self.views),
            "meta": copy.deepcopy(self.meta),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Project":
        if not isinstance(d, dict):
            raise ModelError("a project must be a JSON object")
        d, _ = upgrade(d)  # numbered steps from the file's own format (E4); a newer or un-upgradable format is refused with the reason
        layers = [normalise_layer(x) for x in d.get("layers", [])]
        p = cls(d.get("world"), layers, copy.deepcopy(d.get("views", [])), copy.deepcopy(d.get("meta", {})))
        p.validate()
        return p

    def validate(self) -> None:
        ids, names = set(), set()
        islands = 0
        for lay in self.layers:
            if lay["id"] in ids:
                raise ModelError(f"duplicate layer id {lay['id']!r}")
            if lay["name"] in names:
                raise ModelError(f"duplicate layer name {lay['name']!r} (names must be unique)")
            ids.add(lay["id"])
            names.add(lay["name"])
            islands += lay["type"] == "island"
        if islands > 1:
            raise ModelError("a project has exactly one Island layer")
        if islands == 1 and self.layers[0]["type"] != "island":
            raise ModelError("the Island layer must be the bottom layer")
        vnames: set = set()
        for k, v in enumerate(self.views):
            nv = normalise_view(v, f"views[{k}]")
            if nv["name"] in vnames:
                raise ModelError(f"duplicate view name {nv['name']!r}")
            vnames.add(nv["name"])
        for lay in self.layers:
            if lay["type"] == "zone" and lay["parent"] is not None and lay["parent"] not in ids:
                raise ModelError(f"zone {lay['name']!r}: parent {lay['parent']!r} is not a layer")
            sh = lay.get("shape")
            if sh and sh["kind"] == "derived":
                for pid in sh["parents"]:
                    if pid not in ids and False:  # orphans are allowed (diagnosed as W_ORPHAN_DERIVED), not fatal
                        pass

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        tmp.replace(p)

    @classmethod
    def load(cls, path: str | Path) -> "Project":
        try:
            return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        except json.JSONDecodeError as e:
            raise ModelError(f"{path} is not valid JSON: {e}") from e


# ---------------------------------------------------------------------------
# Coordinates: every geometry argument carries a space
# ---------------------------------------------------------------------------


SPACE_ALIASES = {"world": "m", "metres": "m", "meters": "m", "metre": "m", "meter": "m", "normalised": "norm", "normalized": "norm", "normal": "norm", "image": "img", "picture": "img", "pixel": "img", "pixels": "img"}


def canon_space(space):
    """: one naming scheme across the tools: 'm' (= world, metres), 'norm', 'img' (also 'img:<reference>'). Aliases are accepted; replies use the canonical name."""
    if isinstance(space, str):
        head, sep, tail = space.partition(":")
        return SPACE_ALIASES.get(head.strip().lower(), head.strip().lower() if head.strip().lower() in ("m", "norm", "img") else head) + sep + tail
    return space


def to_world_points(points: list, space: str, extent_m: float) -> list[list[float]]:
    space = canon_space(space)
    """Convert [x, y] pairs from `space` to world metres (x east, y NORTH, origin SW).

    "m"    world metres, as stored.
    "norm" 0..1 over the map, x east, y NORTH, origin at the south-west corner (the same directions as "m"; v7.1 A4: the old v2 norm had y pointing south).
    "img"  picture pixels (x right, y down); needs a solved reference.
    """
    if space == "m":
        return [[float(x), float(y)] for x, y in points]
    if space == "norm":
        return [[float(x) * extent_m, float(y) * extent_m] for x, y in points]
    if space == "img":
        raise ModelError("space 'img' needs a solved reference camera (phase P5); use 'norm' or 'm' for now")
    raise ModelError(f"space must be 'm', 'norm' or 'img', got {space!r}")


def from_world_points(points: list, space: str, extent_m: float) -> list[list[float]]:
    space = canon_space(space)
    if space == "m":
        return [[float(x), float(y)] for x, y in points]
    if space == "norm":
        return [[float(x) / extent_m, float(y) / extent_m] for x, y in points]
    raise ModelError(f"cannot express points in space {space!r}")


def new_project(resolution: int = 1009, metres_per_pixel: float = 12.0, name: str = "untitled") -> Project:
    p = Project({"resolution": resolution, "metres_per_pixel": metres_per_pixel}, [], [], {"name": name})
    return p
