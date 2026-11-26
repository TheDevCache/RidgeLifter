"""Diagnostics, phase P1: the shape codes. Run after every evaluation; never change terrain.

Each warning is {code, severity, message, layer, x_m, y_m, x, y}: (x_m, y_m) in world metres and
(x, y) in the normalised space (0..1, x east, y NORTH, origin south-west, v7.1).
"""

from __future__ import annotations

import numpy as np
import shapely

from ridgelifter.log import swallowed
from ridgelifter.compose import Evaluation
from ridgelifter.edgeprofile import _edge_groups
from ridgelifter.geom import centroid, resolve_shape
from ridgelifter.model import Project
from ridgelifter import inert_check as INERT
from ridgelifter import partition as PT
from ridgelifter.soaring import warnings_for
from ridgelifter.layers import deck as DK
from ridgelifter.layers.network_routes import route_at_point
import ridgelifter.layers.network as _N
import ridgelifter.layers.network as _NET


def _w(project: Project, code: str, message: str, layer: dict | None, pt: tuple[float, float] | None, severity: str = "warning") -> dict:
    ext = project.extent_m
    if pt is None:
        pt = (ext / 2, ext / 2)
    return {
        "code": code,
        "severity": severity,
        "message": message,
        "layer": layer["name"] if layer else None,
        "x_m": round(pt[0], 1),
        "y_m": round(pt[1], 1),
        "x": round(pt[0] / ext, 4),
        "y": round(pt[1] / ext, 4),
    }


def _seams(layer: dict, edges_cfg: dict, n_edges: int, corner_radius: float) -> list[tuple[int, int]]:
    """Adjacent control edges (i, i+1, wrapping per ring is approximated on the exterior) with different profiles."""
    if corner_radius > 0 or n_edges < 2:
        return []
    _, gmap = _edge_groups(edges_cfg, n_edges)
    out = []
    n = len(layer["shape"].get("points", [])) or n_edges
    for i in range(min(n, n_edges)):
        j = (i + 1) % n
        if gmap[i] != gmap[j]:
            out.append((i, j))
    return out


def _lake_shapes(project: Project, ev: Evaluation) -> list:
    """(layer, polygon grown by a pixel) for every visible zone that is a lake: v6 G17, a lake is water for a river's mouth."""
    out = []
    pad = project.world["metres_per_pixel"]
    for layer, r in zip(project.layers, ev.results):
        if layer["type"] == "zone" and layer["visible"] and layer.get("water") and r.shape is not None and not r.shape.empty:
            out.append((layer, r.shape.geom.buffer(pad)))
    return out


def _floating_water(project: Project, layer: dict, nd, ev) -> dict | None:
    """The worst place along a river where its water stands more than the channel depth plus 3 m above the FINISHED composed ground (something above the river cut the ground away, or raised the water), outside its designed and natural falls; None when there is none."""
    if nd.kind == "path" or len(nd.water) == 0 or ev is None:
        return None
    mpp = project.world["metres_per_pixel"]
    res = project.world["resolution"]
    col = np.clip(np.round(nd.X / mpp).astype(int), 0, res - 1)
    row = np.clip(np.round((project.extent_m - nd.Y) / mpp).astype(int), 0, res - 1)
    gap = nd.water - ev.height[row, col] - nd.dch
    skip = np.zeros(len(nd.water), dtype=bool)
    for wf in nd.waterfalls:
        d = np.hypot(nd.X - wf["x"], nd.Y - wf["y"]) + 0 * nd.X
        dfoot = np.hypot(nd.X - wf["foot_x"], nd.Y - wf["foot_y"])
        skip |= (d < 150.0) | (dfoot < 150.0)
    skip |= nd.dch <= 0.0
    gap = np.where(skip, -1e9, gap)
    k = int(np.argmax(gap))
    if gap[k] <= 3.0:
        return None
    return {"x": float(nd.X[k]), "y": float(nd.Y[k]), "gap_m": float(gap[k]), "n": int((gap > 3.0).sum())}


def _network_warnings(project: Project, layer: dict, r, lakes: list | None = None, ev=None) -> list[dict]:
    out: list[dict] = []
    nd = r.data.get("net") if r.data else None
    if r.info.get("problem") and layer["links"]:
        out.append(_w(project, "W_NETWORK_OFFMAP", f"{layer['name']}: {r.info['problem']}", layer, None))
    if nd is None:
        return out
    name = layer["name"]
    fl = _floating_water(project, layer, nd, ev)
    if fl is not None:
        out.append(_w(project, "W_RIVER_WATER_FLOATING", f"{name}: the water stands {fl['gap_m']:.0f} m above the ground at {fl['n']} places (worst here): a layer above the river cut or raised the ground after the river was laid. Move that layer below the river, or keep it off the channel", layer, (fl["x"], fl["y"])))
    if nd.kind != "path":
        for m in nd.mouths:
            if m.get("ends_in") is None and not any(g.contains(shapely.Point(m["x"], m["y"])) for _, g in (lakes or [])):
                out.append(_w(project, "W_RIVER_NO_WATER", f"{name}: the river's mouth (node {m['node']}, ground {m['ground_m']:.0f} m) is not on water: it does not reach the sea, another river or a cliff edge. Extend it (extend_to_sea), snap it (snap_endpoint) or end it in a basin" + ("" if project.world["sea"] else " (this map has no sea: a river may end in a lake, a basin or the map edge, so this is only a note)"), layer, (m["x"], m["y"]), "error" if project.world["sea"] else "info"))
        for f in nd.forced:
            out.append(_w(project, "W_RIVER_UPHILL_FORCED", f"{name}: to keep flowing downhill the bed is cut {f['extra_cut_m']:.0f} m below the terrain over {f['length_m']:.0f} m (limit max_cut_m = {layer['max_cut_m']:g}): a canyon nobody asked for. Reroute the river, lower its mouth, or raise max_cut_m if you want the canyon", layer, (f["x"], f["y"])))
        for cp in nd.params.get("water_capped", []):
            out.append(_w(project, "W_RIVER_WATER_CAPPED", f"{name}: node {cp['node']} asks for water at {cp['asked_m']:g} m but the ground (the bank top) there is {cp['cap_m']:g} m; the water is held to {cp['cap_m']:g} m. Lower water_m, or raise the banks", layer, (cp["x"], cp["y"])))
        for wf in nd.waterfalls:
            out.append(_w(project, "W_WATERFALL", f"{name}: waterfall, the bed drops {wf['drop_m']:.0f} m (top at this marker, plunge pool at the foot)", layer, (wf["x"], wf["y"]), "info"))
    else:
        for sp in nd.params.get("steep_spots", []):
            out.append(_w(project, "W_PATH_STEEP", f"{name}, route {sp.get('route', '?')} ({sp.get('from', '?')} to {sp.get('to', '?')}): the natural grade reaches {sp['natural_grade']:.2f}; the path is held to {sp['held_to']:.2f} by cut and fill (big cuts here). Route it round the slope or raise max_grade", layer, (sp["x"], sp["y"]), "info"))
        for pp in nd.params.get("pin_problems", []):
            rt = route_at_point(layer, pp["x"], pp["y"])
            out.append(_w(project, "W_PATH_PIN_UNREACHABLE", f"{name}, route {rt}, node {pp['node']}: {pp['message']} (pin: {pp['pin']})", layer, (pp["x"], pp["y"])))
    return out


def _river_corridors(project: Project):
    """River and canyon channels (line grown by half the width plus the bank) as one polygon, or None."""

    parts = []
    for lay in project.layers:
        if lay["type"] != "network" or not lay["visible"] or lay["kind"] == "path" or not lay["links"]:
            continue
        try:
            tg = _N._tangents(lay)
            st = max(project.extent_m / 300.0, 20.0)
            ls = [shapely.LineString(_N.link_polyline(lay, a, b, st, tg)) for a, b in lay["links"]]
            ls = [g for g in ls if g.length > 0]
        except Exception:  # noqa: BLE001 - a network the evaluator cannot draw is reported by its own warning; skipped here, and logged
            swallowed("diagnostics.river_corridors", f"could not draw {lay['name']!r}")
            continue
        if not ls:
            continue
        d = lay["defaults"]
        wkey = "width_m" if lay["kind"] == "path" else "channel_width_m"
        bank_keys = ("bank_width_m",) if lay["kind"] == "path" else ("bank_width_m", "bank_width_m_l", "bank_width_m_r")  # the corridor is the channel plus the widest bank; the approach is ground the river only grades
        halves = []
        for src in [d, *lay["nodes"]]:
            w = src.get(wkey) if src.get(wkey) is not None else d.get(wkey)
            halves.append(float(w or 0.0) / 2.0 + max([float(src.get(k) or 0.0) for k in bank_keys]))
        parts.append(shapely.union_all(ls).buffer(max(halves) + 2.0 * project.world["metres_per_pixel"]))
    return shapely.union_all(parts) if parts else None


def diagnose(project: Project, ev: Evaluation) -> list[dict]:
    out: list[dict] = []
    has_island = project.island() is not None
    zones = [lay for lay in project.layers if lay["type"] == "zone"]
    if zones and not has_island and project.world["sea"]:
        out.append(_w(project, "W_NO_ISLAND", "there are zones but no Island layer: nothing defines the coast or the seabed", None, None))
    for layer in project.layers:  # v7.3 B2: a setting that nothing reads, given a value that is not the default
        if layer["visible"]:
            for ig in INERT.ignored(layer):
                w = _w(project, "W_FIELD_IGNORED", f"{layer['name']}: {ig['field']} is set to {ig['value']!r} but has no effect: {ig['reason']}", layer, None)
                w["field"] = ig["field"]
                out.append(w)
    lakes = _lake_shapes(project, ev)
    channels = _river_corridors(project)
    for layer, r in zip(project.layers, ev.results):
        if layer["type"] == "network" and layer["visible"]:
            out.extend(_network_warnings(project, layer, r, lakes, ev))
            continue
        if layer["type"] == "hill" and layer["visible"]:
            if layer["height_m"] < 0 and layer["combine"] == "max":
                out.append(_w(project, "W_RELATIVE_INVERSION", f"{layer['name']}: a hill with a negative height and combine 'max' does nothing; use combine 'min' (or leave combine unset) for a pit", layer, tuple(layer["center"])))
            continue
        if layer["type"] == "paint" and layer["visible"]:
            if str(r.info.get("footprint", "")).startswith("none"):
                out.append(_w(project, "W_PAINT_EMPTY", f"{layer['name']}: paints nothing (no polygon, no strokes, no rule)", layer, None, "info"))
            continue
        if layer["type"] == "partition" and layer["visible"]:
            pr = PT.compute(project, layer)
            if pr.problem and layer["lines"]:
                out.append(_w(project, "W_PARTITION_FAILED", f"{layer['name']}: {pr.problem}", layer, None))
            for lab in pr.orphans:
                c = next(c for c in layer["cells"] if c["label"] == lab)
                out.append(_w(project, "W_PARTITION_ORPHAN", f"{layer['name']}: cell {lab!r} has no region any more (a line merged it into a neighbour, or it left the island); zones bound to it are orphaned. Move its label point into a cell or delete the label", layer, (c["x"], c["y"])))
            continue
        if layer["type"] == "dunes" and layer["visible"]:
            for wv in r.info.get("warnings", []):
                if wv["code"] == "W_DUNE_ERASED":
                    out.append(_w(project, wv["code"], f"{layer['name']}: the crest through {wv['crest'][0]} runs {wv['share']:.0%} of its length over ground that stands well above its surroundings, so no sand lies under it ({wv['note']})", layer, tuple(wv["at"])))
                    continue
                out.append(_w(project, wv["code"], f"{layer['name']}: the crest through {wv['crest'][0]} is {wv['height_m']} m tall but only {wv['spacing_m']} m from its neighbour (limit {wv['limit_m']} m at max_height_ratio {layer['max_height_ratio']:g}): lower it or space the crests wider", layer, tuple(wv["at"]) if wv.get("at") else None, "info"))
            continue
        kw = r.info.get("kept_off_water") if layer["type"] == "line" and layer["visible"] else None
        if kw:
            out.append(_w(project, "W_LINE_ACROSS_RIVER", f"{layer['name']}: would cut {kw['would_cut_m']:g} m under the water of {', '.join(kw['rivers'])} here ({kw['cells']} cells), which would leave the water floating; the ground under the water is left as the river made it, so the {layer['kind']} is broken at the river. To cut along the river instead, set follow to the river and put the line above it in the stack", layer, (kw["x"], kw["y"])))
        if layer["type"] not in ("island", "zone") or not layer["visible"]:
            continue
        rs = r.shape if r.shape is not None else resolve_shape(project, layer)
        pt = centroid(rs)
        problem = r.info.get("problem") or rs.problem
        if rs.empty:
            code = "W_ORPHAN_DERIVED" if problem and "orphaned" in problem else "W_ZONE_NO_SHAPE"
            out.append(_w(project, code, f"{layer['name']}: {problem or 'no shape'}", layer, pt))
            continue
        if rs.self_intersects:
            out.append(_w(project, "W_ZONE_SELF_INTERSECT", f"{layer['name']}: the outline crosses itself; it was repaired for rendering, move the crossing points", layer, pt))
        edges_cfg = layer["coast"] if layer["type"] == "island" else layer["edges"]
        if layer["type"] == "island":
            ramp = max([float(layer["coast"]["default"].get("shore_ramp_m", 0.0))] + [float(o["profile"].get("shore_ramp_m", 0.0)) for o in layer["coast"].get("overrides", []) if isinstance(o.get("profile"), dict)])
            if ramp > 0 and rs.geom.buffer(-ramp).is_empty:
                out.append(_w(project, "W_ISLAND_ON_RAMP", f"{layer['name']}: the island is narrower than twice its shore ramp ({ramp:g} m), so the ground never rises above the ramp to base_height_m + the fill's rise. Lower coast shore_ramp_m (about a third of the island's half width), or make the island larger", layer, pt))
        if layer["type"] == "zone" and layer.get("top") == "vertices" and layer["shape"]["kind"] in ("polygon", "spline") and not any(v is not None for v in (layer["shape"].get("vtops") or [])):
            out.append(_w(project, "W_ZONE_NO_VERTEX_TOPS", f"{layer['name']}: top is 'vertices' but no vertex has a height, so every vertex takes height_m ({layer['height_m']:g} m) and the top is flat. Give the heights with add_layer points [x, y, top_m] (or props.vertex_tops), or set a vertex with update_item on the 'vertices' list", layer, pt))
        seams = [] if layer["shape"]["kind"] in ("derived", "cell") else _seams(layer, edges_cfg, rs.n_edges, edges_cfg["corner_radius_m"])
        for i, j in seams:
            pts = layer["shape"]["points"]
            out.append(_w(project, "W_EDGE_SEAM", f"{layer['name']}: edges {i} and {j} have different profiles and corner_radius_m is 0, so there will be a seam at the corner; set corner_radius_m", layer, (pts[j][0], pts[j][1])))
        if layer["type"] == "zone" and layer.get("water") and layer["water"]["level"] in ("absolute", "outlet") and r.crop is not None and r.inside is not None and r.inside.any() and r.info.get("lake_level_m") is not None:
            #: a lake at a set level whose surroundings are lower than the water spills; say where (on the composition, no erosion needed)
            from scipy import ndimage as _ndi

            r0, r1, c0, c1 = r.crop
            level = r.info["lake_level_m"]
            rim = _ndi.binary_dilation(r.inside, iterations=2) & ~r.inside
            h = ev.height[r0:r1, c0:c1]
            low = rim & (h < level - 0.3)
            if low.any() and channels is not None:
                # v6 G17: a river that leaves the lake is supposed to be lower than the water; the rim cells inside its channel are not a spill
                ly, lx = np.nonzero(low)
                mpp_ = project.world["metres_per_pixel"]
                inside_ch = shapely.contains_xy(channels, (c0 + lx) * mpp_, project.extent_m - (r0 + ly) * mpp_)
                low[ly[inside_ch], lx[inside_ch]] = False
            if low.any():
                yy, xx = np.unravel_index(int(np.argmax(low)), low.shape)
                mpp = project.world["metres_per_pixel"]
                out.append(_w(project, "W_LAKE_SPILLS", f"{layer['name']}: the lake level {level:g} m is above the ground just outside its outline here ({float(h[yy, xx]):.0f} m): the water would spill. Lower the level, raise the ground there, or use level 'fill'", layer, ((c0 + xx) * mpp, project.extent_m - (r0 + yy) * mpp)))
        for hi in (r.info.get("outlets_higher") or []) if layer["type"] == "zone" else []:
            out.append(_w(project, "W_LAKE_OUTLETS_DIFFER", f"{layer['name']}: the lake stands at its lowest outlet; the water of node {hi['node']} of {hi['layer']} stands {hi['above_by_m']:g} m higher ({hi['level_m']:.1f} m), so that river does not drain it. Lower that river's water (water_m), or drop it from water.outlets", layer, None, "info"))
        if layer["type"] == "zone" and r.info.get("outlet_problem"):
            out.append(_w(project, "W_LAKE_NO_OUTLET", f"{layer['name']}: {r.info['outlet_problem']}; the lake uses the lowest ground around it as its level instead", layer, None))
        if layer["type"] == "zone":
            if r.info.get("past_coast_m2"):
                out.append(_w(project, "W_ZONE_PAST_COAST", f"{layer['name']}: {r.info['past_coast_m2'] / 1e6:.3f} km2 of the footprint lies outside the coastline and is clipped (clip_to_island); set clip_to_island false for something meant to reach past the coast", layer, pt, "info"))
            if r.info.get("foot_inside_top"):
                out.append(_w(project, "W_FOOT_INSIDE_TOP", f"{layer['name']}: the foot outline does not enclose the top outline (it crosses it or lies inside it): the slope band is undefined there. Draw the foot outside the top", layer, pt))
            if r.info.get("foot_problem"):
                out.append(_w(project, "W_FOOT_INSIDE_TOP", f"{layer['name']}: the foot outline is unusable ({r.info['foot_problem']}); the zone uses its edge profiles instead", layer, pt))
            if r.info.get("rule") == "max" and r.target is not None and r.inside is not None and r.crop is not None and r.inside.any():
                r0, r1, c0, c1 = r.crop
                over = (r.H_after[r0:r1, c0:c1] - r.target) * r.inside
                if float(over.max()) > 1.0 and float((over > 1.0).sum()) > 0.01 * float(r.inside.sum()):
                    i, j = np.unravel_index(int(np.argmax(over)), over.shape)
                    mpp_ = project.world["metres_per_pixel"]
                    out.append(_w(project, "W_ZONE_BELOW_GROUND", f"{layer['name']}: combine 'max' keeps the higher of the zone and the ground below, and the ground stands up to {float(over.max()):.0f} m above the zone's top over {100.0 * float((over > 1.0).sum()) / float(r.inside.sum()):.0f}% of its footprint, so the zone does not reach its stated height there. Use combine 'over' to set the height, or accept that the ground wins", layer, ((c0 + j) * mpp_, project.extent_m - (r0 + i) * mpp_), "info"))
            m = r.info.get("min_above_parent_m")
            if m is not None and m < 0:
                out.append(_w(project, "W_RELATIVE_INVERSION", f"{layer['name']}: an extrude zone whose top ends up {-m:.0f} m BELOW its parent '{r.info.get('parent')}' (a negative height or too much tilt); it will not raise anything there", layer, pt))
            if layer["op"] == "extrude" and layer["height_mode"] != "absolute" and layer["height_m"] < 0:
                out.append(_w(project, "W_RELATIVE_INVERSION", f"{layer['name']}: extrude with a negative height {layer['height_m']} m; use op 'inset' to lower terrain", layer, pt))
            isl = project.island()
            if isl is not None and r.inside is not None and r.inside.any():
                isl_rs = ev.results[0].shape if project.layers[0]["type"] == "island" else None
                if isl_rs is not None and not isl_rs.empty and not rs.geom.intersects(isl_rs.geom):
                    out.append(_w(project, "W_ZONE_OFFLAND", f"{layer['name']}: the footprint lies entirely outside the island outline (in the sea)", layer, pt, "info"))
    # v5 W3: ridge nodes inside a keep-out corridor (the flanks are lowered there, so the crest will not reach its elevation); a spur layer with a bad outlet

    corridors = []
    for lay in project.layers:
        if lay["type"] == "network" and lay["visible"] and (lay.get("keep_out_m") or 0.0) > 0 and lay["links"]:
            try:
                tg = _NET._tangents(lay)
                st = max(project.extent_m / 300.0, 20.0)
                ls = [shapely.LineString(_NET.link_polyline(lay, a, b, st, tg)) for a, b in lay["links"]]
                ls = [g for g in ls if g.length > 0]
                if ls:
                    corridors.append((lay, shapely.union_all(ls)))
            except Exception:  # noqa: BLE001 - a network the evaluator cannot draw is reported by its own warning; skipped here, and logged
                swallowed("diagnostics.ridge_corridors", f"could not draw {lay['name']!r}")
    for lay in project.layers:
        if lay["type"] != "ridge" or not lay["visible"] or not corridors:
            continue
        for n in lay["nodes"]:
            for cl, line in corridors:
                dist = float(line.distance(shapely.Point(n["x"], n["y"])))
                if dist < 0.5 * cl["keep_out_m"]:
                    out.append(_w(project, "W_RIDGE_KEEPOUT", f"{lay['name']}: node {n['id']} lies {dist:.0f} m from '{cl['name']}', inside its keep-out corridor ({cl['keep_out_m']:g} m): the flanks are lowered there, so the crest will not reach {n.get('elevation_m', lay['defaults']['elevation_m']):g} m. Move the node or reduce keep_out_m", lay, (n["x"], n["y"])))
    if any(lay["type"] == "deck" and lay["visible"] for lay in project.layers):  # v8 C3: the fit of every deck with the composed ground (check(kinds=["decks"]) uses the finished ground)
        for code, nm, msg, x, y, sev in DK.warnings_for_decks(project, ev.height, ground_name="the composition; check(kinds=['decks']) measures the finished ground"):
            out.append(_w(project, code, msg, project.layer(nm), None if x is None else (x, y), sev))
    hmax = float(ev.height.max())
    if hmax > project.world["max_elevation_m"]:
        yy, xx = np.unravel_index(int(ev.height.argmax()), ev.height.shape)
        mpp = project.world["metres_per_pixel"]
        out.append(_w(project, "W_ELEVATION", f"the highest point is {hmax:.0f} m, above world.max_elevation_m ({project.world['max_elevation_m']:.0f} m)", None, (xx * mpp, project.extent_m - yy * mpp)))
    return out


def soaring_warnings(project: Project, ev) -> list[dict]:
    """The flying check as W_SOARING warnings, only when the person turned it on (meta.soaring.enabled). Kept out of diagnose():
    it costs about a second at 1009, so the engine runs it lazily (Engine.warnings), never inside an edit's evaluation."""

    return warnings_for(project, ev, _w)
