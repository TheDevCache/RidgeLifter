"""Saved views: save, list, delete, and rendering one."""

from __future__ import annotations

from ridgelifter import render as R
from ridgelifter.compose import evaluate
from ridgelifter.engine import Engine, current_who
from ridgelifter.model import (
    ModelError,
    Project,
    normalise_view,
)
from ridgelifter.toolkit import ImageResult, _ok, _region
from ridgelifter.diagnostics import diagnose
from ridgelifter.finish import finish


def _find_view(p: Project, ref: str) -> dict:
    for v in p.views:
        if v["id"] == ref or v["name"] == ref:
            return v
    raise ModelError(f"no saved view {ref!r}; views: {[v['name'] for v in p.views]}")


def _layer_ids(p: Project, layers: list[str] | None) -> list[str] | None:
    if layers is None:
        return None
    out = []
    for ref in layers:
        out.append(p.layer(ref)["id"])
    return out


def save_view(
    eng: Engine,
    name: str,
    kind: str = "2d",
    view: str = "hillshade",
    region: list[float] | None = None,
    space: str = "norm",
    azimuth_deg: float | None = None,
    elevation_deg: float | None = None,
    distance: float | None = None,
    vert_exag: float | None = None,
    final: bool = False,
    layers: list[str] | None = None,
    overlays: dict | None = None,
    colour: str = "surface",
    notes: str = "",
    reason: str | None = None,
) -> dict:
    """Save (or replace, when the name exists) a named view the person and the agent can both return to. kind '2d': an extent (region [x0,y0,x1,y1] in `space`, null = the whole map) and the picture `view` (hillshade, height, surface, overlap, winner). kind '3d': a camera (azimuth_deg: compass direction the camera looks FROM, elevation_deg, distance (1.0 frames the whole map), vert_exag), exactly the parameters render_3d takes, so a saved 3D view looks the same in the editor and in the agent's render. layers: the layers visible in this view (names or ids; null = as the document has them), overlays {outlines, edge_numbers, grid, warnings, markup, highlight, contours_m}, final: the finished result, colour 'surface' | 'height' (3D). A view is part of the document: it is saved with it and undoable."""

    def fn(p: Project) -> dict:
        cam = {k: v for k, v in (("azimuth_deg", azimuth_deg), ("elevation_deg", elevation_deg), ("distance", distance), ("vert_exag", vert_exag)) if v is not None}
        reg = None
        if region is not None:
            reg = list(_region(p, region, space))
            reg = [min(reg[0], reg[2]), min(reg[1], reg[3]), max(reg[0], reg[2]), max(reg[1], reg[3])]
        d = {"name": name, "kind": kind, "view": view, "region_m": reg, "camera": cam, "final": final, "layers": _layer_ids(p, layers), "overlays": overlays or {}, "colour": colour, "notes": notes, "author": current_who()}
        for i, old in enumerate(p.views):
            if old["name"] == name.strip():
                d["id"], d["created"] = old["id"], old["created"]
                p.views[i] = normalise_view(d)
                return {"view_id": old["id"], "replaced": True}
        nv = normalise_view(d)
        p.views.append(nv)
        return {"view_id": nv["id"], "replaced": False}

    return _ok(eng.edit("save_view", reason, fn))


def list_views(eng: Engine) -> list[dict]:
    """The saved views: id, name, kind (2d / 3d), picture, extent or camera, visible layers (null = as the document), overlays, notes, author."""
    return [dict(v) for v in eng.project.views]


def delete_view(eng: Engine, view: str, reason: str | None = None) -> dict:
    """Delete a saved view (name or id)."""

    def fn(p: Project) -> dict:
        v = _find_view(p, view)
        p.views = [x for x in p.views if x is not v]
        return {"deleted": v["name"]}

    return _ok(eng.edit("delete_view", reason, fn))


def _project_for_view(eng: Engine, v: dict) -> tuple[Project, bool]:
    """The project as the view shows it: only the view's layers visible (markup layers follow the view's markup overlay)."""
    p = eng.project
    if v["layers"] is None:
        return p, False
    keep = set(v["layers"])
    d = p.to_dict()
    for lay in d["layers"]:
        if lay["type"] != "markup":
            lay["visible"] = lay["id"] in keep or lay["type"] == "island" and lay["id"] in keep
    return Project.from_dict(d), True


def render_state(eng: Engine, p: Project, kind: str, view: str, region_m, size: int, camera: dict, overlays: dict, colour: str, final: bool, subset: bool):
    """Render a project (the live one or a scratch copy) through the shared layer cache."""

    with eng.lock:
        ev = evaluate(p, eng.cache)
        warns = diagnose(p, ev) if overlays.get("warnings") else None
        if final:
            fin = finish(p, ev) if (subset or p is not eng.project) else eng.finished()
        else:
            fin = None
        if kind == "3d":
            return R.render_3d(p, ev, camera["azimuth_deg"], camera["elevation_deg"], camera["distance"], camera["vert_exag"], size, colour, fin)
        return R.render_view(p, ev, view, tuple(region_m) if region_m else None, size, overlays["outlines"], overlays["edge_numbers"], overlays["grid"], warns, 2.0, overlays.get("contours_m"), overlays.get("highlight"), fin, overlays.get("markup", True))


def render_view(eng: Engine, view: str, size: int = 1024):
    """Render a saved view (name or id) exactly as saved: its extent or camera, picture, visible layers and overlays. The way to look at what the person looked at."""
    v = _find_view(eng.project, view)
    p, subset = _project_for_view(eng, v)
    png, info = render_state(eng, p, v["kind"], v["view"], v["region_m"], size, v["camera"], v["overlays"], v["colour"], v["final"], subset)
    return ImageResult({**info, "view": {k: v[k] for k in ("id", "name", "kind", "notes")}}, png, "view")
