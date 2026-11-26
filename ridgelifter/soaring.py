"""The flying check: the island has no prevailing wind, so for each of 8 wind directions the layout needs
  1. a soarable face (slope facing the wind within a tolerance, a slope band, rising enough, long enough),
  2. a launch facing into it,
  3. a landing field that is not in that wind's lee (upwind shelter).
It works on the composed ground at a coarse analysis grid (it catches layout mistakes while drawing; it does not replace the wind bake).
Every threshold is a config value (project.meta["soaring"]) the person can tune.

Conventions: a wind direction is the compass bearing the wind blows FROM (270 = a westerly). A slope's aspect is the compass bearing it
faces DOWNHILL; it faces the wind when aspect is within the tolerance of the wind-from bearing. World metres: x east, y NORTH.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from scipy import ndimage

from ridgelifter.geom import resolve_shape
from ridgelifter.model import ModelError, Project

DIRECTIONS = [("N", 0.0), ("NE", 45.0), ("E", 90.0), ("SE", 135.0), ("S", 180.0), ("SW", 225.0), ("W", 270.0), ("NW", 315.0)]

DEFAULTS: dict[str, float | bool] = {
    "enabled": False,  # add W_SOARING to the warnings after every evaluation (the soaring_check tool always works)
    "face_aspect_tol_deg": 30.0,  # a face counts when its aspect is within this of the wind-from bearing
    "slope_min_deg": 15.0,
    "slope_max_deg": 45.0,
    "min_rise_m": 80.0,  # height range of a face
    "min_length_m": 400.0,  # its extent across the wind
    "launch_tol_deg": 45.0,  # a tagged launch must face the wind within this
    "landing_slope_max_deg": 6.0,
    "landing_min_length_m": 150.0,
    "landing_min_width_m": 60.0,
    "lee_angle_deg": 10.0,  # a cell is in the lee when upwind terrain rises more than this above it, seen from the cell
    "lee_range_m": 4000.0,  # how far upwind to look
    "lee_min_dist_m": 100.0,
    "analysis_cell_m": 24.0,  # the analysis grid (coarsened from the document's grid, never finer)
}
CONFIG_DOC = {
    "enabled": "true: W_SOARING joins the warnings after every evaluation",
    "face_aspect_tol_deg": "a slope faces the wind when its downhill bearing is within this of the wind-from bearing",
    "slope_min_deg": "gentlest slope of a soarable face",
    "slope_max_deg": "steepest slope of a soarable face",
    "min_rise_m": "a face must rise at least this (height range)",
    "min_length_m": "a face must be at least this long across the wind",
    "launch_tol_deg": "a launch must face the wind within this",
    "landing_slope_max_deg": "flat enough to land on",
    "landing_min_length_m": "a landing field is at least this long",
    "landing_min_width_m": "and this wide (an inscribed circle of this diameter)",
    "lee_angle_deg": "in the lee when upwind terrain subtends more than this elevation angle",
    "lee_range_m": "how far upwind the shelter looks",
    "lee_min_dist_m": "ignore terrain closer than this when judging shelter",
    "analysis_cell_m": "the analysis grid spacing (the check never uses a finer grid than the document's)",
}


def get_config(project: Project, overrides: dict | None = None) -> dict:
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in (project.meta.get("soaring") or {}).items() if k in DEFAULTS})
    if overrides:
        cfg.update(validate_config(overrides))
    return cfg


def validate_config(ch: dict) -> dict:
    out = {}
    for k, v in ch.items():
        if k not in DEFAULTS:
            raise ModelError(f"unknown soaring setting {k!r}; settings: {sorted(DEFAULTS)}")
        if k == "enabled":
            if not isinstance(v, bool):
                raise ModelError("enabled must be true or false")
            out[k] = v
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v < 0:
            raise ModelError(f"soaring setting {k} must be a non-negative number, got {v!r}")
        out[k] = float(v)
    return out


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------


@dataclass
class Grid:
    h: np.ndarray  # coarse ground heights, row 0 = north
    cell: float
    extent: float
    sea: float

    @property
    def n(self) -> int:
        return self.h.shape[0]

    def xy(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.n
        xs = np.arange(n) * self.cell
        X, Y = np.meshgrid(xs, self.extent - xs)
        return X, Y


def coarse_grid(height: np.ndarray, mpp: float, sea: float, cell_m: float) -> Grid:
    res = height.shape[0]
    step = max(1, int(round(cell_m / mpp)))
    h = ndimage.uniform_filter(height.astype(np.float64), size=step, mode="nearest")[::step, ::step] if step > 1 else height.astype(np.float64)
    return Grid(np.ascontiguousarray(h), mpp * step, (res - 1) * mpp, sea)


def slope_aspect(g: Grid) -> tuple[np.ndarray, np.ndarray]:
    """(slope in degrees, aspect = compass bearing the ground faces downhill) on the analysis grid, lightly smoothed."""
    hs = ndimage.gaussian_filter(g.h, 1.0, mode="nearest")
    dy_rows, dx = np.gradient(hs, g.cell)  # rows go south, so d/dnorth = -d/drow
    dn = -dy_rows
    slope = np.degrees(np.arctan(np.hypot(dx, dn)))
    asp = np.degrees(np.arctan2(-dx, -dn)) % 360.0  # downhill vector = (-dx east, -dn north); bearing from north, clockwise
    return slope, asp


def angdiff(a: np.ndarray | float, b: float) -> np.ndarray:
    return np.abs((np.asarray(a) - b + 180.0) % 360.0 - 180.0)


# ---------------------------------------------------------------------------
# shelter (lee)
# ---------------------------------------------------------------------------


def _shift(a: np.ndarray, dr: int, dc: int, fill: float) -> np.ndarray:
    """out[r, c] = a[r + dr, c + dc], `fill` where that falls off the map."""
    n, m = a.shape
    out = np.full_like(a, fill)
    r0, r1 = max(0, -dr), min(n, n - dr)
    c0, c1 = max(0, -dc), min(m, m - dc)
    if r0 < r1 and c0 < c1:
        out[r0:r1, c0:c1] = a[r0 + dr: r1 + dr, c0 + dc: c1 + dc]
    return out


def shelter_angle(g: Grid, wind_from_deg: float, range_m: float, min_dist_m: float) -> np.ndarray:
    """For each cell, the largest elevation angle (degrees) of the terrain UPWIND of it (towards the wind-from bearing), looking between
    min_dist_m and range_m. The eight compass bearings step exactly along grid rows / columns / diagonals; other bearings are rounded to the
    nearest of them (the check only uses these eight)."""
    b = int(round(wind_from_deg / 45.0)) % 8
    dir_ne = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)][b]  # (north, east) unit steps toward the wind
    dn, de = dir_ne
    step_m = g.cell * (math.sqrt(2.0) if (dn != 0 and de != 0) else 1.0)
    kmin = max(1, int(math.ceil(min_dist_m / step_m)))
    kmax = max(kmin, int(range_m / step_m))
    ks = sorted(set(int(round(k)) for k in np.geomspace(kmin, kmax, 28)))
    best = np.full(g.h.shape, -90.0)
    fillh = g.sea
    for k in ks:
        # rows go south: north step +1 = row -1
        up = _shift(g.h, -dn * k, de * k, fillh)
        up = np.maximum(up, g.sea)
        ang = np.degrees(np.arctan2(up - g.h, k * step_m))
        np.maximum(best, ang, out=best)
    return best


# ---------------------------------------------------------------------------
# faces, landing fields
# ---------------------------------------------------------------------------


def faces_for(g: Grid, slope: np.ndarray, asp: np.ndarray, land: np.ndarray, wind_from: float, cfg: dict) -> tuple[list[dict], np.ndarray]:
    ok = land & (slope >= cfg["slope_min_deg"]) & (slope <= cfg["slope_max_deg"]) & (angdiff(asp, wind_from) <= cfg["face_aspect_tol_deg"])
    ok = ndimage.binary_opening(ok, structure=np.ones((3, 3)))
    lbl, nl = ndimage.label(ok, structure=np.ones((3, 3)))
    faces: list[dict] = []
    kept = np.zeros(ok.shape, dtype=bool)
    if nl == 0:
        return faces, kept
    X, Y = g.xy()
    p = np.array([math.cos(math.radians(wind_from)), -math.sin(math.radians(wind_from))])  # across the wind (east, north)
    objs = ndimage.find_objects(lbl)
    for k, sl in enumerate(objs, start=1):
        m = lbl[sl] == k
        if m.sum() < 4:
            continue
        hh = g.h[sl][m]
        rise = float(hh.max() - hh.min())
        across = X[sl][m] * p[0] + Y[sl][m] * p[1]
        length = float(across.max() - across.min() + g.cell)
        if rise < cfg["min_rise_m"] or length < cfg["min_length_m"]:
            continue
        x, y = float(X[sl][m].mean()), float(Y[sl][m].mean())
        kept[sl] |= m
        faces.append({"length_m": round(length), "rise_m": round(rise), "centre": [round(x), round(y)], "aspect_deg": round(float(np.degrees(np.arctan2(np.mean(np.sin(np.radians(asp[sl][m]))), np.mean(np.cos(np.radians(asp[sl][m]))))) % 360.0), 1), "slope_deg": round(float(slope[sl][m].mean()), 1), "cells": int(m.sum())})
    faces.sort(key=lambda f: -f["length_m"])
    return faces, kept


def flat_fields(g: Grid, slope: np.ndarray, land: np.ndarray, cfg: dict) -> tuple[list[dict], np.ndarray]:
    ok = land & (slope < cfg["landing_slope_max_deg"])
    ok = ndimage.binary_opening(ok, structure=np.ones((3, 3)))
    lbl, nl = ndimage.label(ok)
    fields: list[dict] = []
    keep = np.zeros(ok.shape, dtype=bool)
    if nl == 0:
        return fields, keep
    X, Y = g.xy()
    edt = ndimage.distance_transform_edt(ok) * g.cell
    for k, sl in enumerate(ndimage.find_objects(lbl), start=1):
        m = lbl[sl] == k
        n = int(m.sum())
        if n * g.cell * g.cell < cfg["landing_min_length_m"] * cfg["landing_min_width_m"]:
            continue
        xs, ys = X[sl][m], Y[sl][m]
        pts = np.c_[xs, ys]
        c = pts - pts.mean(axis=0)
        ev, evec = np.linalg.eigh(np.cov(c.T)) if n > 2 else (np.array([1.0, 1.0]), np.eye(2))
        along = c @ evec[:, 1]
        length = float(along.max() - along.min() + g.cell)
        width = float(2.0 * edt[sl][m].max())
        if length < cfg["landing_min_length_m"] or width < cfg["landing_min_width_m"]:
            continue
        keep[sl] |= m
        gi = np.nonzero(m)
        fields.append({"centre": [round(float(xs.mean())), round(float(ys.mean()))], "length_m": round(length), "width_m": round(width), "area_ha": round(n * g.cell * g.cell / 1e4, 2), "_rows": gi[0] + sl[0].start, "_cols": gi[1] + sl[1].start})
    return fields, keep


# ---------------------------------------------------------------------------
# tagged launches / landings
# ---------------------------------------------------------------------------

TAGS = ("launch", "landing")


def _tag_of(layer: dict) -> str | None:
    g = (layer.get("group") or "").strip().lower()
    if g in TAGS:
        return g
    nm = layer["name"].strip().lower()
    for t in TAGS:
        if nm.startswith(t):
            return t
    return None


def tagged(project: Project) -> list[dict]:
    """Launch / landing places: zone layers and markup items tagged by their layer's group or name (or an item's props.tag)."""
    out: list[dict] = []
    for lay in project.layers:
        if not lay["visible"] or lay["type"] not in ("zone", "markup", "hill"):
            continue
        lt = _tag_of(lay)
        if lay["type"] == "zone":
            if lt is None:
                continue
            rs = resolve_shape(project, lay)
            if rs.geom is None or rs.geom.is_empty:
                continue
            out.append({"tag": lt, "name": lay["name"], "layer": lay["name"], "item": None, "geom": rs.geom, "facing": None})
        elif lay["type"] == "hill":
            if lt is None:
                continue
            c = lay["center"]
            out.append({"tag": lt, "name": lay["name"], "layer": lay["name"], "item": None, "geom": shapely.Point(c[0], c[1]).buffer(max(lay["radius_m"] * 0.25, 30.0)), "facing": None})
        else:
            for it in lay["items"]:
                tg = str((it.get("props") or {}).get("tag", "")).strip().lower() or lt
                if tg not in TAGS:
                    continue
                pts = it["points"]
                if it["kind"] == "polygon" and len(pts) >= 3:
                    geom = shapely.Polygon(pts)
                elif it["kind"] in ("line", "arrow", "pen") and len(pts) >= 2:
                    geom = shapely.LineString(pts).buffer(30.0)
                else:
                    geom = shapely.Point(pts[0]).buffer(30.0)
                fd = (it.get("props") or {}).get("facing_deg")
                out.append({"tag": tg, "name": (it.get("text") or it.get("label") or lay["name"]), "layer": lay["name"], "item": it["id"], "geom": geom, "facing": float(fd) % 360.0 if isinstance(fd, (int, float)) and not isinstance(fd, bool) else None})
    return out


def _cells_in(g: Grid, geom) -> np.ndarray:
    X, Y = g.xy()
    m = shapely.contains_xy(geom, X, Y)
    if not m.any():  # smaller than a cell: the cell under its centre
        c = geom.centroid
        col = int(round(c.x / g.cell))
        row = int(round((g.extent - c.y) / g.cell))
        m = np.zeros(g.h.shape, dtype=bool)
        if 0 <= row < g.n and 0 <= col < g.n:
            m[row, col] = True
    return m


def _facing(g: Grid, slope: np.ndarray, asp: np.ndarray, geom) -> float | None:
    """The bearing a place faces: the slope-weighted circular mean aspect over its footprint widened by ~100 m (a launch ramp is flat,
    the slope it faces is just beyond it). None when everything there is flat."""
    wide = _cells_in(g, geom.buffer(100.0))
    w = np.where(wide, np.clip(slope - 2.0, 0.0, None), 0.0)
    if w.sum() < 1e-6:
        return None
    s = float((w * np.sin(np.radians(asp))).sum())
    c = float((w * np.cos(np.radians(asp))).sum())
    if math.hypot(s, c) < 1e-6:
        return None
    return math.degrees(math.atan2(s, c)) % 360.0


# ---------------------------------------------------------------------------
# the check
# ---------------------------------------------------------------------------


@dataclass
class Analysis:
    result: dict
    grid: Grid
    slope: np.ndarray
    land: np.ndarray
    per_dir: dict  # name -> {"faces": mask, "lee": mask, "fields": [...], "field_mask": mask}
    places: list[dict]


def analyse(project: Project, height: np.ndarray, overrides: dict | None = None, directions: list[str] | None = None) -> Analysis:
    cfg = get_config(project, overrides)
    if cfg["slope_min_deg"] >= cfg["slope_max_deg"]:
        raise ModelError("slope_min_deg must be below slope_max_deg")
    w = project.world
    g = coarse_grid(height, w["metres_per_pixel"], w["sea_level_m"], cfg["analysis_cell_m"])
    slope, asp = slope_aspect(g)
    land = g.h > g.sea + 1.0
    flat, flat_mask = flat_fields(g, slope, land, cfg)
    places = tagged(project)
    for p in places:
        p["cells"] = _cells_in(g, p["geom"])
        p["facing_deg"] = p["facing"] if p["facing"] is not None else _facing(g, slope, asp, p["geom"])
    res_dirs = []
    per_dir: dict = {}
    want = {d.upper() for d in directions} if directions else None
    for name, wind in DIRECTIONS:
        if want is not None and name not in want:
            continue
        faces, fmask = faces_for(g, slope, asp, land, wind, cfg)
        shelter = shelter_angle(g, wind, cfg["lee_range_m"], cfg["lee_min_dist_m"])
        lee = shelter >= cfg["lee_angle_deg"]
        launches = []
        for p in places:
            if p["tag"] != "launch":
                continue
            f = p["facing_deg"]
            if f is None:
                continue
            if float(angdiff(f, wind)) <= cfg["launch_tol_deg"]:
                launches.append({"name": p["name"], "layer": p["layer"], "facing_deg": round(f, 1)})
        landings = []
        for p in places:
            if p["tag"] != "landing":
                continue
            frac = float(lee[p["cells"]].mean()) if p["cells"].any() else 1.0
            if frac < 0.5:
                landings.append({"name": p["name"], "layer": p["layer"], "kind": "tagged", "lee_fraction": round(frac, 2)})
        flat_ok = []
        for fld in flat:
            frac = float(lee[fld["_rows"], fld["_cols"]].mean())
            if frac < 0.5:
                flat_ok.append({"centre": fld["centre"], "length_m": fld["length_m"], "width_m": fld["width_m"], "area_ha": fld["area_ha"], "lee_fraction": round(frac, 2), "kind": "flat area"})
        flat_ok.sort(key=lambda f: -f["area_ha"])
        missing = []
        if not faces:
            missing.append("soarable face")
        if not launches:
            missing.append("launch")
        if not landings and not flat_ok:
            missing.append("landing field")
        res_dirs.append({
            "direction": name,
            "wind_from_deg": wind,
            "ok": not missing,
            "missing": missing,
            "faces": {"count": len(faces), "total_length_m": int(sum(f["length_m"] for f in faces)), "best": faces[0] if faces else None},
            "launches": {"count": len(launches), "items": launches[:6]},
            "landings": {"count": len(landings) + len(flat_ok), "tagged": landings[:6], "flat_areas": len(flat_ok), "best_flat_area": flat_ok[0] if flat_ok else None},
            "lee_percent_of_land": round(float(lee[land].mean()) * 100, 1) if land.any() else 0.0,
        })
        per_dir[name] = {"faces": fmask, "lee": lee, "field_mask": flat_mask, "faces_list": faces, "ok_fields": flat_ok}
    failed = [d["direction"] for d in res_dirs if not d["ok"]]
    result = {
        "ok": not failed,
        "failed_directions": failed,
        "directions": res_dirs,
        "launch_places": [{"name": p["name"], "layer": p["layer"], "facing_deg": None if p["facing_deg"] is None else round(p["facing_deg"], 1)} for p in places if p["tag"] == "launch"],
        "landing_places": [{"name": p["name"], "layer": p["layer"]} for p in places if p["tag"] == "landing"],
        "flat_fields_total": len(flat),
        "grid": {"cell_m": round(g.cell, 1), "n": g.n},
        "config": cfg,
        "how_to_tag": "tag a place by putting its layer in a group named 'launch' or 'landing' (or starting the layer name with it); for a markup item set props.tag and, for a launch, props.facing_deg (the bearing it looks out toward)",
    }
    return Analysis(result, g, slope, land, per_dir, places)


# ---------------------------------------------------------------------------
# the warnings (diagnostics)
# ---------------------------------------------------------------------------


def warnings_for(project: Project, ev, mk_warning) -> list[dict]:
    cfg = get_config(project)
    if not cfg["enabled"]:
        return []
    try:
        a = analyse(project, ev.height)
    except ModelError:
        return []
    out = []
    for d in a.result["directions"]:
        if d["ok"]:
            continue
        best = d["faces"]["best"]
        pt = tuple(best["centre"]) if best else None
        out.append(mk_warning(project, "W_SOARING", f"no {' / no '.join(d['missing'])} for a wind from the {d['direction']} ({d['wind_from_deg']:.0f} deg): the flying check (soaring_check) says what is missing", None, pt, "warning"))
    return out


def overlay_rgba(a: Analysis, direction: str, size: int, region: tuple[float, float, float, float] | None = None) -> tuple[np.ndarray, list[float]]:
    """RGBA overlay for the editor / render tools: green = soarable face, blue = lee, yellow = landing field that works, orange outline
    = launch / landing places. size = the long side in pixels. region (x0, y0, x1, y1) metres."""
    g = a.grid
    d = a.per_dir[direction]
    ext = g.extent
    x0, y0, x1, y1 = region or (0.0, 0.0, ext, ext)
    s = size / max(x1 - x0, y1 - y0)
    ow, oh = max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s)))
    xs = x0 + (np.arange(ow) + 0.5) / s
    ys = y1 - (np.arange(oh) + 0.5) / s
    col = np.clip(np.round(xs / g.cell).astype(int), 0, g.n - 1)
    row = np.clip(np.round((ext - ys) / g.cell).astype(int), 0, g.n - 1)
    R, C = np.meshgrid(row, col, indexing="ij")
    out = np.zeros((oh, ow, 4), dtype=np.uint8)
    lee = d["lee"][R, C] & a.land[R, C]
    out[lee] = (40, 90, 255, 95)
    fm = d["field_mask"] & ~d["lee"]
    out[fm[R, C]] = (255, 225, 40, 150)
    face = d["faces"][R, C]
    out[face] = (50, 230, 90, 170)
    for p in a.places:
        m = p["cells"][R, C]
        edge = m & ~ndimage.binary_erosion(m, iterations=1)
        out[edge] = (255, 140, 20, 255) if p["tag"] == "launch" else (255, 255, 255, 255)
    return out, [x0, y0, x1, y1]
