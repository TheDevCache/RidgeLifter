"""Layer type `deck` (v8 C1): a virtual object that stands for something added in the game engine later (a bridge, a platform, a building).

A deck is never part of the terrain and never exported: it changes no ground (`evaluate` is None). It is drawn in 2D and 3D, and `fit_report` compares the ground with it
(the fit check, C3): the ground poking through its underside, the clearance under it, and the parts that must sit on the ground (contact).

Two forms: a `slab` (an outline with a flat, tilted or per-vertex top and a thickness) and a `mesh` (a model file placed with a position, base height, rotation and scale).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ridgelifter import guide as G
from ridgelifter.geom import resolve_shape
from ridgelifter.kernel import ModelError
from ridgelifter.model import normalise_shape
from ridgelifter.registry import LayerType, fld, register
from ridgelifter.validate import _num

FORMS = ("slab", "mesh")
CONTACTS = ("none", "ends", "base")
MODEL_KINDS = ("obj", "glb", "fbx")
MAX_TRIANGLES = 400_000


def _defaults() -> dict:
    return {
        "form": "slab",
        "kind": "platform",
        "shape": {"kind": "polygon", "points": [], "holes": []},
        "top": "flat",
        "top_m": 50.0,
        "tilt_deg": 0.0,
        "tilt_azimuth_deg": 0.0,
        "thickness_m": 1.0,
        "model": None,
        "position": None,
        "base_m": 0.0,
        "rotation_deg": 0.0,
        "scale": 1.0,
        "clearance_min_m": 4.5,
        "contact": "none",
        "contact_tolerance_m": 0.3,
        "opaque": False,
    }


FIELDS = {
    "form": fld("what the deck is", values={"slab": "an outline with a top surface (flat, tilted or a height per vertex) and a thickness", "mesh": "a model file (OBJ, GLB, FBX) placed on the map"}),
    "kind": fld("a label: bridge, platform, building..."),
    "shape": fld("slab: the outline, a polygon with the same vertices, holes and welds as a zone"),
    "top": fld("slab: how the top is set", values={"flat": "one height top_m (tilted by tilt_deg if set)", "vertices": "each vertex carries its own height (give points as [x, y, top_m] on add_layer)"}, related=["top_m", "tilt_deg"]),
    "top_m": fld("slab: the height of the top above sea level (the height at the outline's centre when it is tilted; the height of a vertex with no height of its own)", units="m", range=(-10000.0, 10000.0)),
    "tilt_deg": fld("slab: tilts a flat top into a plane that descends toward tilt_azimuth_deg", units="degrees", range=(-60.0, 60.0)),
    "tilt_azimuth_deg": fld("slab: the compass direction the tilted top descends toward (0 = N, clockwise)", units="degrees"),
    "thickness_m": fld("slab: the underside is the top minus this", units="m", range=(0.0, 1000.0)),
    "model": fld("mesh: {path (a file under the data folder), kind (obj | glb | fbx, from the extension by default), up ('x' | 'y' | 'z': the model's up axis, default y for glb and fbx, else z), units_m (metres per model unit, default 1)}"),
    "position": fld("mesh: where the model's centre goes, [x, y] in the call's `space`", units="m"),
    "base_m": fld("mesh: the height above sea level of the model's lowest point", units="m", range=(-10000.0, 10000.0)),
    "rotation_deg": fld("mesh: turns the model about its centre, degrees clockwise seen from above", units="degrees"),
    "scale": fld("mesh: multiplies the model's size", range=(1e-6, 1e6)),
    "clearance_min_m": fld("the least gap allowed between the ground and the underside outside the contact parts", units="m", range=(0.0, 1000.0)),
    "contact": fld("which parts must sit on the ground", values={"none": "nothing: the ground stays clear below the whole deck", "ends": "a bridge: the two short ends", "base": "a building: the whole edge of the footprint"}),
    "contact_tolerance_m": fld("how far a contact part may be from the ground before W_DECK_CONTACT", units="m", range=(0.0, 100.0)),
    "opaque": fld("draw the deck solid in the editor's 3D view (it is semi-transparent otherwise)"),
}


def _normalise(d: dict, layer: dict) -> None:
    if d["form"] not in FORMS:
        raise ModelError(f"form must be one of {list(FORMS)}, got {d['form']!r}")
    if not isinstance(d["kind"], str) or not d["kind"]:
        raise ModelError("kind is a label such as 'bridge'")
    d["shape"] = normalise_shape(d["shape"])
    if d["shape"]["kind"] not in ("polygon", "spline"):
        raise ModelError("a deck's outline is a drawn polygon or spline")
    if d["top"] not in ("flat", "vertices"):
        raise ModelError("top must be 'flat' or 'vertices'")
    for k, lo, hi in (("top_m", -10000.0, 10000.0), ("tilt_deg", -60.0, 60.0), ("thickness_m", 0.0, 1000.0), ("base_m", -10000.0, 10000.0), ("clearance_min_m", 0.0, 1000.0), ("contact_tolerance_m", 0.0, 100.0), ("scale", 1e-6, 1e6)):
        d[k] = _num(d, k, lo, hi)
    d["tilt_azimuth_deg"] = _num(d, "tilt_azimuth_deg") % 360.0
    d["rotation_deg"] = _num(d, "rotation_deg") % 360.0
    if d["contact"] not in CONTACTS:
        raise ModelError(f"contact must be one of {list(CONTACTS)}, got {d['contact']!r}")
    d["opaque"] = bool(d["opaque"])
    m = d["model"]
    if m is not None:
        if not isinstance(m, dict) or not isinstance(m.get("path"), str):
            raise ModelError("model must be null or {path, kind, up, units_m}")
        extra = set(m) - {"path", "kind", "up", "units_m"}
        if extra:
            raise ModelError(f"model has unknown field(s) {sorted(extra)}; it takes path, kind, up, units_m")
        kind = m.get("kind") or {".obj": "obj", ".glb": "glb", ".gltf": "glb", ".fbx": "fbx"}.get(Path(m["path"]).suffix.lower())
        if kind not in MODEL_KINDS:
            raise ModelError(f"cannot tell the kind of {m['path']!r}: give model.kind = obj | glb | fbx")
        up = m.get("up") or ("y" if kind in ("glb", "fbx") else "z")
        if up not in ("x", "y", "z"):
            raise ModelError("model.up must be 'x', 'y' or 'z'")
        d["model"] = {"path": Path(m["path"]).as_posix(), "kind": kind, "up": up, "units_m": _num({"units_m": m.get("units_m", 1.0)}, "units_m", 1e-6, 1e9, "model.")}
    if d["position"] is not None:
        p = d["position"]
        if not (isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p)):
            raise ModelError("position must be [x, y]")
        d["position"] = [float(p[0]), float(p[1])]
    if d["form"] == "mesh" and (d["model"] is None or d["position"] is None):
        # allowed while it is being built; the check says what is missing
        pass


# --- geometry ----------------------------------------------------------------------------------------------------------------------------


def footprint(project, layer: dict):
    """The deck's footprint as a shapely geometry (None when it has none yet)."""
    if layer["form"] == "slab":
        rs = resolve_shape(project, layer)
        return None if rs.empty else rs.geom
    fld_ = mesh_field(project, layer)
    if fld_ is None:
        return None
    import shapely
    from shapely.geometry import box

    X0, Y0, cell, top, under, hit = fld_
    ys, xs = np.nonzero(hit)
    if len(xs) == 0:
        return None
    rects = [box(X0 + x * cell, Y0 + y * cell, X0 + (x + 1) * cell, Y0 + (y + 1) * cell) for x, y in zip(xs[:20000], ys[:20000])]
    return shapely.union_all(rects).simplify(cell * 0.3)


def _slab_top(project, layer: dict, x: np.ndarray, y: np.ndarray, geom) -> np.ndarray:
    top_m = float(layer["top_m"])
    if layer["top"] == "vertices":
        pts = np.asarray(layer["shape"]["points"], dtype=float)
        vt = layer["shape"].get("vtops") or [None] * len(pts)
        z = np.array([top_m if v is None else float(v) for v in vt], dtype=float)
        if len(pts) >= 3 and np.ptp(z) == 0:
            return np.full(x.shape, float(z[0]))
        if len(pts) >= 3:
            from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

            out = LinearNDInterpolator(pts, z)(x, y)
            bad = np.isnan(out)
            if bad.any():
                out[bad] = NearestNDInterpolator(pts, z)(x[bad], y[bad])
            return out
        return np.full(x.shape, top_m)
    if layer["tilt_deg"]:
        c = geom.centroid if geom is not None else None
        cx, cy = (c.x, c.y) if c is not None else (0.0, 0.0)
        az = np.radians(layer["tilt_azimuth_deg"])
        dx, dy = np.sin(az), np.cos(az)
        return top_m - np.tan(np.radians(layer["tilt_deg"])) * ((x - cx) * dx + (y - cy) * dy)
    return np.full(x.shape, top_m)


def slab_at(project, layer: dict, x: np.ndarray, y: np.ndarray):
    """(top, underside) of a slab at the points; NaN outside its footprint."""
    import shapely
    rs = resolve_shape(project, layer)
    nan = np.full(np.shape(x), np.nan)
    if rs.empty:
        return nan, nan
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    inside = shapely.contains_xy(rs.geom, x, y) | shapely.intersects_xy(rs.geom, x, y)
    top = _slab_top(project, layer, x, y, rs.geom)
    return np.where(inside, top, np.nan), np.where(inside, top - layer["thickness_m"], np.nan)


def _mesh_world(project, layer: dict):
    """The placed model's vertices in world metres (x, y, height above sea level) and its triangles, or an ModelError saying what is missing."""
    m = layer["model"]
    if m is None:
        raise ModelError(f"deck {layer['name']!r} has no model yet (model.path)")
    if layer["position"] is None:
        raise ModelError(f"deck {layer['name']!r} has no position yet")
    root = G.current_root()
    f = (Path(root) / m["path"]).resolve() if root is not None else Path(m["path"])
    if not f.is_file():
        raise ModelError(f"deck {layer['name']!r}: no model file {m['path']!r} under the data folder")
    acc = G.current_access()
    if acc is not None and not acc.ok(f):
        raise ModelError(f"deck {layer['name']!r}: {m['path']!r} is outside the data folder")
    V, F = G.load_mesh(m["kind"], f)
    if len(F) > MAX_TRIANGLES:
        raise ModelError(f"deck {layer['name']!r}: the model has {len(F)} triangles; a deck takes at most {MAX_TRIANGLES} (simplify it)")
    enu = G._axes({"axis": {"up": m["up"], "flip_x": False, "flip_y": False, "flip_up": False, "swap_xy": False}}, V) * m["units_m"] * layer["scale"]
    enu = enu - np.array([(enu[:, 0].min() + enu[:, 0].max()) / 2.0, (enu[:, 1].min() + enu[:, 1].max()) / 2.0, enu[:, 2].min()])
    th = np.radians(layer["rotation_deg"])  # clockwise seen from above
    c, s = np.cos(th), np.sin(th)
    x = enu[:, 0] * c + enu[:, 1] * s
    y = -enu[:, 0] * s + enu[:, 1] * c
    P = np.stack([x + layer["position"][0], y + layer["position"][1], enu[:, 2] + layer["base_m"]], axis=1)
    return P, np.asarray(F, dtype=int)


def mesh_field(project, layer: dict):
    """The placed model on a grid of the ground's cell size: (x0, y0, cell, top, underside, hit) where x0, y0 is the south-west corner of cell (0, 0) (row 0 = the southernmost), top and underside are the highest and lowest model point over each cell (NaN where there is none), hit is the mask of covered cells."""
    P, F = _mesh_world(project, layer)
    cell = float(project.world["metres_per_pixel"])
    x0, y0 = float(P[:, 0].min()) - cell, float(P[:, 1].min()) - cell
    nx = int(np.ceil((P[:, 0].max() - x0) / cell)) + 2
    ny = int(np.ceil((P[:, 1].max() - y0) / cell)) + 2
    top = np.full((ny, nx), -np.inf)
    low = np.full((ny, nx), np.inf)
    A, B, C_ = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    for a, b, c_ in zip(A, B, C_):
        xs = np.array([a[0], b[0], c_[0]])
        ys = np.array([a[1], b[1], c_[1]])
        i0, i1 = int(np.floor((xs.min() - x0) / cell)), int(np.floor((xs.max() - x0) / cell))
        j0, j1 = int(np.floor((ys.min() - y0) / cell)), int(np.floor((ys.max() - y0) / cell))
        gx, gy = np.meshgrid(x0 + (np.arange(i0, i1 + 1) + 0.5) * cell, y0 + (np.arange(j0, j1 + 1) + 0.5) * cell)
        den = (b[1] - c_[1]) * (a[0] - c_[0]) + (c_[0] - b[0]) * (a[1] - c_[1])
        if abs(den) < 1e-12:  # a triangle seen edge-on: it still bounds the heights along its line
            for p in (a, b, c_):
                ii, jj = int((p[0] - x0) // cell), int((p[1] - y0) // cell)
                top[jj, ii] = max(top[jj, ii], p[2])
                low[jj, ii] = min(low[jj, ii], p[2])
            continue
        w1 = ((b[1] - c_[1]) * (gx - c_[0]) + (c_[0] - b[0]) * (gy - c_[1])) / den
        w2 = ((c_[1] - a[1]) * (gx - c_[0]) + (a[0] - c_[0]) * (gy - c_[1])) / den
        w3 = 1.0 - w1 - w2
        inside = (w1 >= -1e-9) & (w2 >= -1e-9) & (w3 >= -1e-9)
        if not inside.any():
            continue
        z = w1 * a[2] + w2 * b[2] + w3 * c_[2]
        sl = (slice(j0, j1 + 1), slice(i0, i1 + 1))
        top[sl] = np.where(inside, np.maximum(top[sl], z), top[sl])
        low[sl] = np.where(inside, np.minimum(low[sl], z), low[sl])
    hit = np.isfinite(top)
    return x0, y0, cell, np.where(hit, top, np.nan), np.where(hit, low, np.nan), hit


def deck_at(project, layer: dict, x, y):
    """(top, underside) of any deck at the points (NaN outside it)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if layer["form"] == "slab":
        return slab_at(project, layer, x, y)
    X0, Y0, cell, top, under, hit = mesh_field(project, layer)
    ii = np.floor((x - X0) / cell).astype(int)
    jj = np.floor((y - Y0) / cell).astype(int)
    ok = (ii >= 0) & (jj >= 0) & (ii < top.shape[1]) & (jj < top.shape[0])
    t = np.full(x.shape, np.nan)
    u = np.full(x.shape, np.nan)
    t[ok] = top[jj[ok], ii[ok]]
    u[ok] = under[jj[ok], ii[ok]]
    return t, u


DISPLAY_TRIANGLES = 20000


def display(project, layer: dict, geometry: dict) -> dict:
    """What the editor draws of a deck beyond its outline (it is added to the layer's geometry): the form, the label, the top height at each outline point, the thickness, and for a mesh the placed model's footprint and triangles (thinned to ~20,000)."""
    out: dict = {"form": layer["form"], "deck_kind": layer["kind"], "thickness_m": layer["thickness_m"], "contact": layer["contact"], "clearance_min_m": layer["clearance_min_m"], "opaque": layer["opaque"]}
    if layer["form"] == "slab":
        ring = np.asarray(geometry.get("outline") or [], dtype=float)
        if len(ring):
            top, _under = slab_at(project, layer, ring[:, 0], ring[:, 1])
            out["top_heights"] = [None if not np.isfinite(v) else round(float(v), 3) for v in top]
        if layer["top"] == "vertices":
            out["control_tops"] = [round(float(v), 3) if v is not None else None for v in layer["shape"].get("vtops") or []]
        return out
    try:
        P, F = _mesh_world(project, layer)
        fp = footprint(project, layer)
    except ModelError as e:
        out["problem"] = str(e)
        return out
    step = max(1, int(np.ceil(len(F) / DISPLAY_TRIANGLES)))
    F = F[::step]
    used, inv = np.unique(F.ravel(), return_inverse=True)
    out["mesh"] = {"positions": np.round(P[used], 2).tolist(), "index": inv.reshape(-1, 3).tolist(), "thinned": step > 1, "triangles": int(len(F))}
    if fp is not None and not fp.is_empty:
        poly = fp.convex_hull if fp.geom_type != "Polygon" else fp
        out["outline"] = np.round(np.asarray(poly.exterior.coords), 2).tolist()
        out["problem"] = None
    return out


def find_deck(project, name: str) -> dict | None:
    for lay in project.layers:
        if lay["type"] == "deck" and (lay["name"] == name or lay["id"] == name):
            return lay
    return None


def heights_at_point(project, name: str, x: float, y: float):
    """(top, underside, why): the deck's height at a point, or why it has none (no such deck, the point is off it, the model is missing)."""
    lay = find_deck(project, name)
    if lay is None:
        return None, None, f"there is no deck named {name!r}"
    try:
        t, u = deck_at(project, lay, np.array([x]), np.array([y]))
    except ModelError as e:
        return None, None, str(e)
    if np.isnan(t[0]):
        return None, None, f"the node is not over deck {lay['name']!r} (move it onto the deck, or into its footprint)"
    return float(t[0]), float(u[0]), None


# --- the fit check -----------------------------------------------------------------------------------------------------------------------


def _contact_zone(project, layer: dict, geom, cell: float, X: np.ndarray, Y: np.ndarray, pad: float = 0.0) -> np.ndarray:
    """The cells (X, Y are their centres) where the deck must meet the ground; `pad` widens the zone (the cells just past a contact end)."""
    import shapely
    from shapely.geometry import LineString

    c = layer["contact"]
    if c == "none" or geom is None or geom.is_empty:
        return np.zeros(X.shape, dtype=bool)
    band = max(cell * 1.2, float(layer["contact_tolerance_m"])) + pad
    if c == "base":
        edge = geom.boundary
        return shapely.dwithin(shapely.points(X.ravel(), Y.ravel()), edge, band).reshape(X.shape)
    rect = geom.minimum_rotated_rectangle
    pts = list(rect.exterior.coords)[:4]
    sides = [LineString([pts[i], pts[(i + 1) % 4]]) for i in range(4)]
    sides.sort(key=lambda s: s.length)
    ends = shapely.union_all(sides[:2])
    return shapely.dwithin(shapely.points(X.ravel(), Y.ravel()), ends, band).reshape(X.shape)


def _meets_nodes(project, layer: dict) -> list[tuple[dict, dict]]:
    """(network layer, node) for every path node whose `meets` names this deck."""
    out = []
    for lay in project.layers:
        if lay["type"] != "network" or not lay.get("visible", True):
            continue
        for n in lay.get("nodes", []):
            m = n.get("meets")
            if isinstance(m, dict) and m.get("deck") in (layer["name"], layer["id"]):
                out.append((lay, n))
    return out


def _meets_corridor(project, layer: dict, reach: float, cell: float):
    """Where roads that meet this deck shape the ground at a contact end, as two areas (or None, None when no road meets it):
    - the road: half its width (at least half a cell) either side of the centreline, along its last link and on past the node by `reach` onto the deck.
      The road is graded to the deck TOP there;
    - its banks: the same strip widened by the road's `bank_width_m`. The road's cut or fill slopes from the top down to natural ground there
      (a bridge's abutment covers it), so only ground above the deck top is a fault.
    The rest of a contact end (the deck corners beyond the banks) is natural ground and is measured at the underside."""
    from shapely.geometry import LineString, Point
    import shapely

    road, bank = [], []
    for lay, n in _meets_nodes(project, layer):
        x, y = float(n["x"]), float(n["y"])
        d = lay.get("defaults") or {}
        half = max(0.5 * float(n.get("width_m") or d.get("width_m") or 6.0), 0.5 * cell)  # at least the cell under the centreline
        side = float(n.get("bank_width_m") or d.get("bank_width_m") or 0.0)
        nodes = {m["id"]: m for m in lay.get("nodes", [])}
        nbrs = [b if a == n["id"] else a for a, b in (lay.get("links") or []) if n["id"] in (a, b)]
        shapes = []
        for nid in nbrs:
            m = nodes.get(nid)
            if m is None:
                continue
            dx, dy = x - float(m["x"]), y - float(m["y"])
            L = float(np.hypot(dx, dy))
            if L < 1e-6:
                continue
            ux, uy = dx / L, dy / L
            back = min(L, reach)  # the road side of the node: graded to the top as it arrives
            shapes.append(LineString([(x - ux * back, y - uy * back), (x + ux * reach, y + uy * reach)]))
        if not shapes:  # a lone node
            shapes.append(Point(x, y))
        for g in shapes:
            cap = "flat" if g.geom_type == "LineString" else "round"
            road.append(g.buffer(half, cap_style=cap))
            bank.append(g.buffer(half + side, cap_style=cap))
    if not road:
        return None, None
    return shapely.union_all(road), shapely.union_all(bank)


def fit_report(project, ground: np.ndarray, which: list[str] | None = None) -> list[dict]:
    """The fit of every visible deck (or the ones named) with the ground `ground` (the composition or the finished ground, the project's grid). One dict per deck:
    {layer, kind, problem?, through: {area_m2, worst_m, x, y}, low: {...}, contact: {...}, clearance_min/mean/max_m, contact_error_min/mean/max_m}."""
    out = []
    mpp = float(project.world["metres_per_pixel"])
    ext = project.extent_m
    res = project.world["resolution"]
    for lay in project.layers:
        if lay["type"] != "deck" or not lay["visible"] or (which and lay["name"] not in which and lay["id"] not in which):
            continue
        rec: dict = {"layer": lay["name"], "kind": lay["kind"]}
        try:
            geom = footprint(project, lay)
            if geom is None or geom.is_empty:
                raise ModelError("it has no footprint yet")
            minx, miny, maxx, maxy = geom.bounds
            c0, c1 = max(int(np.floor(minx / mpp)), 0), min(int(np.ceil(maxx / mpp)) + 1, res)
            r0, r1 = max(int(np.floor((ext - maxy) / mpp)), 0), min(int(np.ceil((ext - miny) / mpp)) + 1, res)
            if c1 <= c0 or r1 <= r0:
                raise ModelError("it lies outside the map")
            X = (np.arange(c0, c1) * mpp)[None, :] + np.zeros((r1 - r0, 1))
            Y = (ext - np.arange(r0, r1) * mpp)[:, None] + np.zeros((1, c1 - c0))
            top, under = deck_at(project, lay, X, Y)
        except ModelError as e:
            rec["problem"] = str(e)
            out.append(rec)
            continue
        G = ground[r0:r1, c0:c1].astype(np.float64)
        has = np.isfinite(under)
        contact = _contact_zone(project, lay, geom, mpp, X, Y) & has
        gap = np.where(has, under - G, np.nan)  # + the underside is above the ground (clearance); - the ground is above it
        road, banks = _meets_corridor(project, lay, max(3.0 * mpp, 12.0), mpp)
        if road is not None:  # a road that meets the deck is graded to its TOP: under the road the contact is measured at the top, on its banks only ground above the top is a fault
            import shapely

            on_road = shapely.contains_xy(road, X, Y) & contact
            on_bank = shapely.contains_xy(banks, X, Y) & contact & ~on_road
            bank_gap = np.minimum(top - G, 0.0)  # the road's side slope falls from the top to natural ground: only ground above the top (buried) is a fault there
            gap = np.where(on_road, top - G, np.where(on_bank, bank_gap, gap))
        past_end = _contact_zone(project, lay, geom, mpp, X, Y, pad=2.0 * mpp) & has  # the cells just past a contact end: the ground has to climb to meet the deck there
        tol = float(lay["contact_tolerance_m"])
        free = has & ~contact

        def worst(mask: np.ndarray, val: np.ndarray, most: str) -> dict:
            if not mask.any():
                return {"cells": 0}
            v = np.where(mask, val, np.nan)
            k = int(np.nanargmin(v)) if most == "min" else int(np.nanargmax(v))
            yy, xx = np.unravel_index(k, v.shape)
            return {"cells": int(mask.sum()), "area_m2": round(float(mask.sum()) * mpp * mpp, 1), "worst_m": round(float(v[yy, xx]), 3), "x": round(float(X[yy, xx]), 1), "y": round(float(Y[yy, xx]), 1)}

        through = free & (gap < 0.0)
        low = free & ~past_end & (gap >= 0.0) & (gap < float(lay["clearance_min_m"]))  # not just past a contact end (an abutment)
        rec["through"] = worst(through, gap, "min")
        rec["low"] = worst(low, gap, "min")
        err = np.where(contact, gap, np.nan)  # + floating, - buried
        bad = contact & (np.abs(gap) > tol)
        cw = worst(bad, np.abs(gap), "max")
        if cw.get("cells"):
            yy, xx = np.unravel_index(int(np.nanargmax(np.where(bad, np.abs(gap), np.nan))), gap.shape)
            cw["error_m"] = round(float(gap[yy, xx]), 3)
            cw["state"] = "floating" if gap[yy, xx] > 0 else "buried"
        rec["contact"] = cw
        if free.any():
            rec["clearance_min_m"], rec["clearance_mean_m"], rec["clearance_max_m"] = (round(float(f(gap[free])), 2) for f in (np.min, np.mean, np.max))
        if contact.any():
            rec["contact_error_min_m"], rec["contact_error_mean_m"], rec["contact_error_max_m"] = (round(float(f(err[contact])), 3) for f in (np.nanmin, np.nanmean, np.nanmax))
        rec["_cells"] = {"window": (r0, r1, c0, c1), "through": through, "low": low, "float": contact & (gap > tol), "buried": contact & (gap < -tol)}
        out.append(rec)
    return out


def warnings_for_decks(project, ground: np.ndarray, which: list[str] | None = None, ground_name: str = "") -> list[dict]:
    """The three fit warnings as (code, layer, message, x, y) tuples for the warnings list. `ground_name` is added to each message so the reader knows which ground was measured."""
    out = []
    for r in fit_report(project, ground, which):
        nm = r["layer"]
        if r.get("problem"):
            out.append(("W_DECK_INCOMPLETE", nm, f"{nm}: {r['problem']}; the fit check skips it", None, None, "info"))
            continue
        t, lo, ct = r["through"], r["low"], r["contact"]
        if t.get("cells"):
            out.append(("W_DECK_GROUND_THROUGH", nm, f"{nm}: the ground rises through the deck's underside over {t['area_m2']:.0f} m2, by up to {-t['worst_m']:.2f} m (worst here). Lower the ground there or raise the deck", t["x"], t["y"], "warning"))
        if lo.get("cells"):
            out.append(("W_DECK_LOW_CLEARANCE", nm, f"{nm}: the gap under the deck is less than its clearance_min_m over {lo['area_m2']:.0f} m2; the least is {lo['worst_m']:.2f} m (worst here)", lo["x"], lo["y"], "warning"))
        if ct.get("cells"):
            out.append(("W_DECK_CONTACT", nm, f"{nm}: a part that must sit on the ground is {ct['state']} by {abs(ct['error_m']):.2f} m (more than contact_tolerance_m) over {ct['area_m2']:.0f} m2 (worst here)", ct["x"], ct["y"], "warning"))
    if ground_name:
        out = [(c, n, f"{m} [measured on {ground_name}]", x, y, sev) for c, n, m, x, y, sev in out]
    return out


from ridgelifter.layers.shape_items import VERTICES as _VERTICES  # noqa: E402


def _reads(project, layer):  # a mesh deck reads its model file: the file's size and time go into its key (nothing evaluates it, but the warnings do)
    return None


register(LayerType("deck", None, _reads, defaults=_defaults, fields=FIELDS, normalise=_normalise, items={"vertices": _VERTICES}, tools=(), creates=("deck",), group="Structure"))
