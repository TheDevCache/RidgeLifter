"""v6 X4 tools: the Line layer: valley and cliff lines, and turning a proposed (traced) line into one. Registered into TOOLS when imported."""
from __future__ import annotations

import time

from ridgelifter.engine import Engine, current_who
from ridgelifter.model import ModelError, Project, default_layer, normalise_layer
from ridgelifter.toolkit import _deep_merge, _ok, _pts
from ridgelifter.ridge_ops import add_ridge
from ridgelifter.ridge_ops import _unique_name
from ridgelifter.markup_ops import _find_item


def _line(p: Project, layer: str) -> dict:
    lay = p.layer(layer)
    if lay["type"] != "line":
        raise ModelError(f"{lay['name']!r} is not a line layer (type {lay['type']!r})")
    return lay


def _build(p: Project, name: str, kind: str, xy: list, raw: list, defaults: dict | None, props: dict | None, face: str | None, follow: str | None) -> dict:
    d = default_layer("line")
    d["name"] = _unique_name(p, name)
    d["kind"] = kind
    if face is not None:
        d["face"] = face
    if follow is not None:
        d["follow"] = follow
    if defaults:
        d["defaults"].update(defaults)
    nodes = []
    for i, (q, r) in enumerate(zip(xy, raw)):
        n = {"id": f"n{i + 1}", "x": q[0], "y": q[1]}
        if len(r) > 2 and r[2] is not None:
            n["height_m"] = float(r[2])
        if len(r) > 3 and r[3] is not None:
            n["width_m"] = float(r[3])
        nodes.append(n)
    d["nodes"] = nodes
    d["links"] = [[f"n{i + 1}", f"n{i + 2}"] for i in range(len(nodes) - 1)]
    d = _deep_merge(d, props or {})
    return normalise_layer(d)


def add_line(eng: Engine, name: str, kind: str, points: list[list[float]], space: str = "norm", defaults: dict | None = None, face: str | None = None, follow: str | None = None, props: dict | None = None, reason: str | None = None) -> dict:
    """v6 X4: draw a LINE feature: a cross-section swept along a line. kind: 'ridge' (the Ridge layer, unchanged: points are [[x, y, elevation_m, width_m], ...]), 'valley' (lowers the ground to a floor height_m below it, rising to the local ground width_m either side; points [[x, y, height_m, width_m], ...]; defaults {height_m, width_m, profile: v | u | box}; follow='<river layer>' makes the floor track that river's bed instead, the river layer lying BELOW the valley in the stack) or 'cliff' (one-sided: the line is the cliff TOP; face 'left' | 'right' (looking from the first point to the last) is the side it drops toward at props.face_deg (default 70) down to height_m, with a scree apron (scree_m) and the lowered ground merging back over reach_m; points [[x, y, height_m, width_m], ...] where width_m is the reach on the face side). Every kind ends on the local ground with a fade, never in a wall. Fork or edit it with add_item / update_item on its 'nodes' and edit_graph split; line_info reports what it built."""
    if kind == "ridge":
        pts = [list(q) for q in points]
        return add_ridge(eng, name=name, points=pts, space=space, defaults=defaults, props=props, reason=reason)
    if kind not in ("valley", "cliff"):
        raise ModelError("kind must be 'ridge', 'valley' or 'cliff'")

    def fn(p: Project) -> dict:
        if len(points) < 2 and not (follow and kind == "valley"):
            raise ModelError("a line needs at least two points")
        xy = _pts(p, [[q[0], q[1]] for q in points], space) if points else []
        lay = _build(p, name, kind, xy, [list(q) for q in points], defaults, props, face, follow)
        p.layers.append(lay)
        return {"layer_id": lay["id"], "layer": lay["name"], "nodes": [n["id"] for n in lay["nodes"]]}

    return _ok(eng.edit("add_line", reason, fn))


def line_info(eng: Engine, layer: str) -> dict:
    """What a line layer did: its kind, the number of chains, the deepest cut it made (metres) and the nominal depth / height its nodes ask for; a `problem` says why it did nothing (no nodes, a river to follow that does not exist). A valley that follows a river reports a `note` when the river lies above it in the stack."""
    p = eng.project
    lay = _line(p, layer)
    r = eng.evaluation().results[p.index_of(lay["id"])]
    keys = ("chains", "max_cut_m", "nominal_depth_m", "problem", "note")
    return {"layer": lay["name"], "kind": lay["kind"], **{k: r.info.get(k) for k in keys if k in r.info}}


def line_from_markup(eng: Engine, item: str, kind: str, name: str | None = None, face: str | None = None, height_m: float | None = None, width_m: float | None = None, reason: str | None = None) -> dict:
    """Accept a proposed line (from trace_edges, or any line markup the person drew) as a real feature and mark the item done. kind: 'cliff' (the line becomes the cliff TOP; `face` 'left' | 'right' is the side it drops toward; when omitted, the steeper side the trace measured is used; height_m default 40), 'valley' (height_m is the depth, default 20) or 'ridge' (height_m = the crest elevation above sea level, default the mesh height the trace measured above sea level; width_m the foot width, default 600). The line is simplified a little. Nothing else is guessed: this is the person's say-so that the break is what they call it."""

    who = current_who()

    def fn(p: Project) -> dict:
        lay, it = _find_item(p, item)
        if it["kind"] not in ("line", "pen", "arrow"):
            raise ModelError(f"item {item!r} is a {it['kind']}: a line is needed")
        pts = [list(q) for q in it["points"]]
        if len(pts) < 2:
            raise ModelError("the line has fewer than two points")
        if len(pts) > 60 or it["kind"] == "pen":
            from shapely.geometry import LineString

            pts = [list(q) for q in LineString(pts).simplify(max(p.extent_m / 400.0, 5.0)).coords]
        pr = it.get("props", {})
        nm = name or (it["text"] or f"{kind} {it['id'][:4]}")[:40]
        if kind == "ridge":
            elev = height_m if height_m is not None else max(float(pr.get("height_m", 100.0)) - p.world["sea_level_m"], 10.0)
            w = width_m if width_m is not None else 600.0
            d = default_layer("ridge")
            d["name"] = _unique_name(p, nm)
            d["nodes"] = [{"id": f"n{i + 1}", "x": float(q[0]), "y": float(q[1]), "elevation_m": float(elev), "width_m": float(w)} for i, q in enumerate(pts)]
            d["links"] = [[f"n{i + 1}", f"n{i + 2}"] for i in range(len(pts) - 1)]
            newl = normalise_layer(d)
        elif kind in ("cliff", "valley"):
            fc = face
            if kind == "cliff" and fc is None:
                fc = "left" if float(pr.get("slope_left_deg", 0.0)) > float(pr.get("slope_right_deg", 0.0)) else "right"
            h = height_m if height_m is not None else (40.0 if kind == "cliff" else 20.0)
            raw = [[q[0], q[1], h, width_m] for q in pts]
            newl = _build(p, nm, kind, [[float(q[0]), float(q[1])] for q in pts], raw, None, None, fc, None)
        else:
            raise ModelError("kind must be 'ridge', 'valley' or 'cliff'")
        p.layers.append(newl)
        it["status"] = "done"
        msg = f"built as {kind} layer {newl['name']!r}"
        it["reply"] = msg
        it["thread"] = [*it["thread"], {"who": who, "text": msg, "time": time.time()}]
        return {"layer_id": newl["id"], "layer": newl["name"], "item_id": item}

    return _ok(eng.edit("line_from_markup", reason, fn))
