"""GeoJSON in (v8 B3): `project(action="import", args={path, as, ...})`, an action of an existing tool.

A GeoJSON file under the data folder becomes layers in ONE undoable edit: a network (each LineString a named route; nodes within `snap_tolerance_m` join into junctions), a zone per Polygon,
a paint layer per Polygon, or one markup layer of notes. The reply lists the layers made, the features used, the features skipped and why, and the attributes nothing used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ridgelifter import geo
from ridgelifter import geojson_lines as GL
from ridgelifter.engine import Engine
from ridgelifter.kernel import ModelError
from ridgelifter.layers.network_norm import network_defaults
from ridgelifter.model import Project, default_layer, normalise_layer, normalise_markup_item
from ridgelifter.toolkit import _deep_merge, _ok

AS = ("network", "zones", "paint", "markup")
FRAMES = ("m", "norm", "lonlat")
_LINES = ("LineString", "MultiLineString")
_AREAS = ("Polygon", "MultiPolygon")


def _unique(p: Project, name: str) -> str:
    names = {x["name"] for x in p.layers}
    if name not in names:
        return name
    n = 2
    while f"{name} {n}" in names:
        n += 1
    return f"{name} {n}"


def _features(doc) -> list[dict]:
    if not isinstance(doc, dict) or "type" not in doc:
        raise ModelError("that file is not GeoJSON: a FeatureCollection, a Feature or a geometry object is expected")
    t = doc["type"]
    if t == "FeatureCollection":
        return [f for f in doc.get("features") or [] if isinstance(f, dict)]
    if t == "Feature":
        return [doc]
    return [{"type": "Feature", "properties": {}, "geometry": doc}]


def _parts(geom: dict, accept: tuple) -> tuple[list, str | None]:
    """The coordinate parts of a geometry: for lines a list of [[x, y], ...]; for areas a list of (exterior, holes). Or why it cannot be used."""
    if not isinstance(geom, dict) or "type" not in geom:
        return [], "no geometry"
    gt, c = geom["type"], geom.get("coordinates")
    if gt not in accept:
        return [], f"a {gt}, and this import takes {' or '.join(accept)}"
    if c is None:
        return [], "no coordinates"
    if gt == "LineString":
        return [c], None
    if gt == "MultiLineString":
        return list(c), None
    if gt == "Polygon":
        return [(c[0], c[1:])], None
    return [(poly[0], poly[1:]) for poly in c], None


def _convert(p: Project, frame: str, origin: list | None):
    ext = p.extent_m
    if frame == "m":
        return lambda pts: [[float(q[0]), float(q[1])] for q in pts]
    if frame == "norm":
        return lambda pts: [[float(q[0]) * ext, float(q[1]) * ext] for q in pts]
    a = np.asarray

    def lonlat(pts):
        arr = a([[q[0], q[1]] for q in pts], dtype=float)
        x, y = geo.from_lonlat(origin, arr[:, 0], arr[:, 1])
        return [[float(u), float(v)] for u, v in zip(x, y)]

    return lonlat


def _inside_map(pts: list, ext: float) -> bool:
    arr = np.asarray(pts, dtype=float)
    return bool(arr[:, 0].max() >= 0 and arr[:, 0].min() <= ext and arr[:, 1].max() >= 0 and arr[:, 1].min() <= ext)


class _Ctx:
    """What one import works with: the project, the options and what it has found so far."""

    def __init__(self, p: Project, path: str, as_: str, kind: str, name: str | None, name_from: str | None, map_: dict, base_props: dict, snap: float, frame: str, simplify_m: float = 0.0):
        self.simplify_m = simplify_m
        self.p, self.path, self.as_, self.kind, self.name, self.name_from = p, path, as_, kind, name, name_from
        self.map, self.base_props, self.snap, self.frame = map_, base_props, snap, frame
        self.stem = Path(path).stem
        self.skipped: list[dict] = []
        self.used_attrs: set[str] = set()
        self.made: list[dict] = []

    def attr_fields(self, attrs: dict) -> dict:
        out = {}
        for a_, field in self.map.items():
            if attrs.get(a_) is not None:
                out[field] = attrs[a_]
                self.used_attrs.add(a_)
        if self.name_from:
            self.used_attrs.add(self.name_from)
        return out


def _origin_for(p: Project, frame: str, origin: list | None):
    """The origin the coordinates are measured from (stored as world.geo_origin), or None for a frame that needs none."""
    if frame != "lonlat":
        return None
    w_origin = p.world.get("geo_origin")
    o = geo.check_origin(origin) if origin is not None else w_origin
    if o is None:
        raise ModelError("frame 'lonlat' needs origin = [longitude, latitude] of the map's south-west corner (or world.geo_origin already set)")
    if w_origin is not None and origin is not None and (abs(w_origin[0] - o[0]) > 1e-9 or abs(w_origin[1] - o[1]) > 1e-9):
        raise ModelError(f"world.geo_origin is already {w_origin}; this import gives {o}. Importing with another origin would put the features somewhere else on the map: drop origin, or change world.geo_origin first")
    p.world["geo_origin"] = o
    return o


def _sort_features(c: _Ctx, feats: list[dict], conv) -> list[tuple]:
    """(feature index, label, attributes, parts) for every feature that can be used; the others go to c.skipped with their reason."""
    ext = c.p.extent_m
    accept = _LINES if c.as_ == "network" else _AREAS if c.as_ in ("zones", "paint") else _LINES + _AREAS + ("Point", "MultiPoint")
    items = []
    for i, ft in enumerate(feats):
        attrs = ft.get("properties") or {}
        label = str(attrs.get(c.name_from)) if c.name_from and attrs.get(c.name_from) is not None else None
        geom = ft.get("geometry") or {}
        if c.as_ == "markup" and geom.get("type") in ("Point", "MultiPoint"):
            pts = [geom["coordinates"]] if geom["type"] == "Point" else list(geom["coordinates"])
            items.append((i, label, attrs, [("pin", conv([q])) for q in pts]))
            continue
        parts, why = _parts(geom, accept)
        if why:
            c.skipped.append({"feature": i, "name": label, "why": why})
            continue
        if c.as_ == "markup":
            kind_ = "line" if geom.get("type") in _LINES else "polygon"
            items.append((i, label, attrs, [(kind_, conv(pt if kind_ == "line" else pt[0])) for pt in parts]))
            continue
        parts = [conv(pt) if c.as_ == "network" else (conv(pt[0]), [conv(h) for h in pt[1]]) for pt in parts]
        keep = [pt for pt in parts if len(pt) >= 2 and _inside_map(pt, ext)] if c.as_ == "network" else [pt for pt in parts if len(pt[0]) >= 3 and _inside_map(pt[0], ext)]
        if not keep:
            c.skipped.append({"feature": i, "name": label, "why": "outside the map (or too few points)"})
            continue
        items.append((i, label, attrs, keep))
    return items


def _build_network(c: _Ctx, items: list[tuple]) -> None:
    p = c.p
    lname = _unique(p, c.name or c.stem)
    d = default_layer("network")
    d["name"], d["kind"], d["defaults"] = lname, c.kind, network_defaults(c.kind)
    flat = [pt for _i, _lab, _at, parts in items for pt in parts]
    nodes, seqs = GL.join(flat, float(c.snap), float(c.simplify_m))
    node_by = {n["id"]: n for n in nodes}
    links, seen, routes, names, pos = [], set(), [], set(), 0
    for i, lab, at, parts in items:
        fields = c.attr_fields(at)
        for _pt in parts:
            seq = seqs[pos]
            pos += 1
            if len(seq) < 2:
                c.skipped.append({"feature": i, "name": lab, "why": "the line is shorter than snap_tolerance_m (its ends fall into one junction)"})
                continue
            for a_, b_ in zip(seq[:-1], seq[1:]):
                if (a_, b_) not in seen and (b_, a_) not in seen:
                    seen.add((a_, b_))
                    links.append([a_, b_])
            for nid in seq:
                for kk, vv in fields.items():
                    node_by[nid].setdefault(kk, vv)  # a junction keeps the first road's value
            base = lab or f"{lname} {len(routes) + 1}"
            nm, j = base, 2
            while nm in names:
                nm, j = f"{base} {j}", j + 1
            names.add(nm)
            routes.append({"id": f"r{len(routes) + 1}", "name": nm, "nodes": seq})
    if not routes:
        raise ModelError(f"nothing to import from {c.path!r}: every line collapsed into a point at snap_tolerance_m = {c.snap:g}")
    used_nodes = {n for r in routes for n in r["nodes"]}
    d["nodes"], d["links"], d["routes"] = [n for n in nodes if n["id"] in used_nodes], links, routes
    lay = normalise_layer(_deep_merge(d, c.base_props))
    p.layers.append(lay)
    c.made.append({"layer": lay["name"], "type": "network", "kind": c.kind, "routes": [r["name"] for r in routes], "nodes": len(lay["nodes"]), "links": len(lay["links"])})


def _build_areas(c: _Ctx, items: list[tuple]) -> None:
    lt = "zone" if c.as_ == "zones" else "paint"
    for _i, lab, at, parts in items:
        fields = c.attr_fields(at)
        for pj, (ring, holes) in enumerate(parts):
            base = lab or f"{c.name or c.stem} {len(c.made) + 1}"
            d = default_layer(lt)
            d["name"] = _unique(c.p, base if pj == 0 or not lab else f"{base} {pj + 1}")
            d["shape"] = {"kind": "polygon", "points": ring[:-1] if ring[0] == ring[-1] else ring, "holes": [h[:-1] if h and h[0] == h[-1] else h for h in holes]}
            lay = normalise_layer(_deep_merge(_deep_merge(d, c.base_props), fields))
            c.p.layers.append(lay)
            c.made.append({"layer": lay["name"], "type": lt, "points": len(lay["shape"]["points"])})


def _build_markup(c: _Ctx, items: list[tuple]) -> None:
    d = default_layer("markup")
    d["name"], d["author"], d["purpose"] = _unique(c.p, c.name or c.stem), "user", "notes"
    its = []
    for _i, lab, at, parts in items:
        c.attr_fields(at)
        for k_, pts in parts:
            its.append(normalise_markup_item({"kind": k_, "points": pts, "text": lab or "", "status": "open", "author": "user", "props": {}}))
    d["items"] = its
    lay = normalise_layer(d)
    c.p.layers.append(lay)
    c.made.append({"layer": lay["name"], "type": "markup", "items": len(its)})


def import_geojson(eng: Engine, path: str, as_: str | None = None, kind: str = "path", name: str | None = None, name_from: str | None = None, map: dict | None = None,  # noqa: A002
                   props: dict | None = None, frame: str = "m", origin: list | None = None, snap_tolerance_m: float = 5.0, simplify_m: float = 0.0, reason: str | None = None, **extra) -> dict:
    """Bring a GeoJSON file under the data folder in as layers, as one undoable edit. Takes `as` (network | zones | paint | markup), kind (a network's: path | river | canyon), name (the layer's name; default the file's), name_from (the attribute that names each feature),
    map ({attribute: field}: a feature's attribute becomes that field of its layer, or, on a network, of every node of that feature's route), props (settings for every feature),
    frame (m | norm | lonlat, with origin [lon, lat] of the map's south-west corner, stored as world.geo_origin), snap_tolerance_m (how near the END of a line, or a crossing, must be to join: neighbouring vertices of one line are never merged) and simplify_m (thin each line with Douglas-Peucker, keeping its ends and every junction; default 0 = keep every vertex)."""
    if "as" in extra:
        as_ = extra.pop("as")
    if extra:
        raise ModelError(f"import takes path, as, kind, name, name_from, map, props, frame, origin, snap_tolerance_m, simplify_m; not {sorted(extra)}")
    if as_ not in AS:
        raise ModelError(f"import needs `as`: one of {list(AS)}")
    if frame not in FRAMES:
        raise ModelError(f"frame is one of {list(FRAMES)} (m: metres from the south-west corner, y north; norm: 0..1 of the map; lonlat: longitude and latitude with origin), got {frame!r}")
    f = (eng.root / path).resolve()
    if not eng.access.ok(f):
        raise ModelError(f"{path!r} is outside the data folder (only a file picked in the editor's file dialog is allowed there)")
    if not f.is_file():
        raise ModelError(f"no file {path!r} under the data folder")
    try:
        doc = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ModelError(f"{path!r} is not readable GeoJSON: {e}") from e
    feats = _features(doc)

    def fn(p: Project) -> dict:
        c = _Ctx(p, path, as_, kind, name, name_from, dict(map or {}), dict(props or {}), snap_tolerance_m, frame, simplify_m)
        conv = _convert(p, frame, _origin_for(p, frame, origin))
        items = _sort_features(c, feats, conv)
        if not items:
            raise ModelError(f"nothing to import from {path!r}: {len(c.skipped)} feature(s) skipped" + (f" (first: {c.skipped[0]['why']})" if c.skipped else ""))
        {"network": _build_network, "zones": _build_areas, "paint": _build_areas, "markup": _build_markup}[as_](c, items)
        every: set = set()
        for ft in feats:
            every |= set((ft.get("properties") or {}).keys())
        return {"made": c.made, "features": len(feats), "used": len(items), "skipped": c.skipped, "unmapped_attributes": sorted(every - c.used_attrs), "frame": frame, "geo_origin": p.world.get("geo_origin")}

    return _ok(eng.edit("import", reason, fn))
