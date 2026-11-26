"""Layer type `zone` (extrude, inset, set, flatten, mask_only): its footprint, edges, fills and anchors. Moved out of compose.py in v6.2 R2."""

from __future__ import annotations

import numpy as np
import shapely

from PIL import Image
from PIL import ImageDraw
from ridgelifter import fills as F
from ridgelifter import profiles as P
from ridgelifter.edgeprofile import _edge_groups
from ridgelifter.edgeprofile import _is_cliff_edge
from ridgelifter.geom import Grid
from ridgelifter.geom import ResolvedShape
from ridgelifter.geom import Window
from ridgelifter.geom import centroid
from ridgelifter.geom import rasterise
from ridgelifter.geom import resolve_shape
from ridgelifter.kernel import LayerResult
from ridgelifter.model import DEFAULT_COMBINE
from ridgelifter.model import Project
from scipy import ndimage
from core.blur import blur
from ridgelifter.compose import _crop, _noise, _sample, layer_signature
import ridgelifter.layers.lake as LK
from ridgelifter import inert as INERT
from ridgelifter.registry import LayerType, fld, register
from ridgelifter.geom import _edt_to_false
from ridgelifter.mvc import mean_value_field
from ridgelifter import seams


def _group_weights(edge_id: np.ndarray, gmap: np.ndarray, n_groups: int, corner_radius_px: float) -> list[np.ndarray]:
    """Per-group weights over the window: hard by nearest edge, or blended across corners.
    The hard weights sum to 1 in every cell and a blur keeps that, so the last group's weight is 1 minus the others (one blur fewer, no normalising)."""
    eid = np.where(edge_id < 0, 0, np.clip(edge_id, 0, len(gmap) - 1))
    g = gmap[eid]
    if n_groups == 1:
        return [np.ones(edge_id.shape, dtype=np.float32)]
    w = []
    for k in range(n_groups - 1):
        ind = (g == k).astype(np.float32)
        if corner_radius_px > 0.3 and ind.any():
            ind = blur(ind, corner_radius_px, mode="nearest")
        w.append(ind)
    rest = 1.0 - sum(w)
    w.append(np.maximum(rest, 0.0).astype(np.float32))
    return w


def _edge_distance_m(shape: ResolvedShape, grid: Grid, win: Window, edge_ids: list[int]) -> np.ndarray:
    """Distance (metres) from each window cell to the nearest of the given control edges."""
    h, w = win.shape
    img = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(img)
    want = set(edge_ids)
    for ring, ids in shape.rings:
        px = ring[:, 0] / grid.mpp - win.c0
        py = (grid.extent - ring[:, 1]) / grid.mpp - win.r0
        for k in range(len(ring) - 1):
            if int(ids[k]) in want:
                dr.line([(float(px[k]), float(py[k])), (float(px[k + 1]), float(py[k + 1]))], fill=255, width=1)
    drawn = np.asarray(img) > 0
    if not drawn.any():
        return np.full((h, w), 1e9, dtype=np.float32)
    return (ndimage.distance_transform_edt(~drawn) * grid.mpp).astype(np.float32)


def _fill_offset(fill: dict, d_in: np.ndarray, d_max: float, inside: np.ndarray, Xg: np.ndarray, Yg: np.ndarray, rs: ResolvedShape, grid: Grid, seed: int, info: dict) -> np.ndarray:
    """Height the fill adds to a layer's top plane (zero outside the footprint)."""
    t = fill["type"]
    if t == "mountain":
        off, inf = F.mountain(fill, Xg, Yg, d_in, d_max, inside, rs.geom, grid.mpp, seed)
        info["mountain"] = inf
        return off
    if t == "hills":
        off, placed = F.scatter_hills(fill, Xg, Yg, d_in, inside, grid.mpp, float(rs.geom.area), seed)
        info["hills_placed"] = len(placed)
        return off
    nz = _noise(Xg, Yg, fill["wavelength_m"], seed) if t in ("flat", "dome") and fill.get("roughness_m", 0.0) > 0 else None
    return P.fill_offset(fill, d_in, d_max, nz)


def _auto_parent(project: Project, layer: dict, k: int, results: list[LayerResult], pt: tuple[float, float] | None) -> int | None:
    if pt is None:
        return None
    p = shapely.Point(*pt)
    for j in range(k - 1, -1, -1):
        r = results[j]
        lj = project.layers[j]
        if not lj["visible"] or lj["type"] not in ("zone", "island") or r.shape is None or r.shape.empty:
            continue
        if lj["type"] == "zone" and lj["op"] == "mask_only":
            continue
        if r.shape.geom.contains(p):
            return j
    return next((j for j in range(k) if project.layers[j]["type"] == "island"), None)


def _zone_margin(layer: dict) -> float:
    e = layer["edges"]
    dw = e["default"].get("width_m") or 200.0
    wmax = max([P.profile_width(e["default"], dw)] + [P.profile_width(o["profile"], dw) for o in e["overrides"]])
    ramp = layer["ramp"]["length_m"] if layer["ramp"] else 0.0
    # a cliff's face + apron never exceeds its width; blur reaches ~3 sigma
    return wmax + 3.0 * e["corner_radius_m"] + ramp + 2.0 * layer["smooth_radius_m"] * (layer["op"] == "flatten") + 3.0 * layer["keep_detail_m"] * (layer["op"] == "pull") + LK.reach(layer.get("water"))


def _island_geom_from(project: Project, results: list[LayerResult]):
    if results and project.layers and project.layers[0]["type"] == "island" and results[0].shape is not None and not results[0].shape.empty:
        return results[0].shape.geom
    return None


def _cell_point(project: Project, partition_id: str, label: str):
    try:
        pl = project.layer(partition_id)
    except ValueError:
        return None
    return next(((c["x"], c["y"]) for c in pl["cells"] if c["label"] == label), None)


def _nominal_top(project: Project, zl: dict | None, partition_id: str, label: str, results: list[LayerResult], grid: Grid) -> float:
    """What a cell's ground is meant to be, without fills or tilt, in terms the neighbour can compare: the island's ground at the cell's label
    point plus the bound zone's height (or the plain island ground when no zone is bound). Independent of stack order."""
    sea = project.world["sea_level_m"]
    pt = _cell_point(project, partition_id, label)
    base = sea
    if pt is not None and results and project.layers and project.layers[0]["type"] == "island":
        base = _sample(results[0].H_after, grid, pt[0], pt[1])
    if zl is None or zl["op"] in ("mask_only", "flatten", "pull"):
        return base
    h = zl["height_m"]
    if zl["height_mode"] == "absolute":
        return sea + h
    if zl["op"] == "inset":
        h = -abs(h)
    return base + h


def _zone_for_cell(project: Project, partition_id: str, label: str, before_idx: int | None = None) -> dict | None:
    found = None
    for lay in project.layers:
        if lay["type"] == "zone" and lay["visible"] and lay["shape"]["kind"] == "cell" and lay["shape"]["partition"] == partition_id and lay["shape"]["label"] == label:
            found = lay
    return found


def _faces_cliff(nz: dict, layer: dict, label: str, results: list) -> bool:
    """True when the neighbour's edges that face this zone are cliffs (then the pair is not blended, see seams.py)."""
    k = next((j for j, r in enumerate(results) if r.layer_id == nz["id"]), None)
    if k is None or results[k].shape is None or not results[k].shape.edge_info:
        return False
    mine = layer["shape"].get("label")
    rs = results[k].shape
    n = max(rs.n_edges, 1)
    ids = [i for i, inf in enumerate(rs.edge_info) if inf.get("neighbour") == mine]
    return bool(ids) and all(_is_cliff_edge(nz["edges"], i, n) for i in ids)


def _edge_anchors(project: Project, layer: dict, rs: ResolvedShape, results: list[LayerResult], grid: Grid, isl_geom, info: dict) -> tuple[list[str], list[float]]:
    """Per control edge: where the slope sits (top / middle / bottom / none) and, for a bottom edge with a neighbouring zone, the foot height."""
    e = layer["edges"]
    n = max(rs.n_edges, 1)
    anc = [e.get("anchor", "top")] * n
    explicit = set()
    for ov in e.get("anchor_overrides", []):
        for i in (ov["edges"] or range(n)):
            if 0 <= i < n:
                anc[i] = ov["anchor"]
                explicit.add(i)
    clip = bool(layer.get("clip_to_island")) and isl_geom is not None
    coast = set()
    if rs.edge_info:
        coast = {i for i, inf in enumerate(rs.edge_info) if inf["kind"] == "coast"}
    elif clip:
        tol = 1.5 * grid.mpp + 1.0
        bnd = isl_geom.boundary
        for ring, ids in rs.rings:
            mids = 0.5 * (ring[:-1] + ring[1:])
            near = shapely.distance(bnd, shapely.points(mids)) <= tol
            for eid in np.unique(ids):
                sel = ids == eid
                if sel.any() and near[sel].mean() >= 0.5:
                    coast.add(int(eid))
    if clip:
        for i in coast:
            if i < n and i not in explicit and anc[i] != "auto":
                anc[i] = "bottom"
    if (e.get("blend_m") or 0.0) > 0 and rs.edge_info:
        # v5 4.1: a blended border has no slope of its own on either side; the blend pass joins the two surfaces
        for i, inf in enumerate(rs.edge_info):
            if i < n and i not in explicit and inf["kind"] != "coast" and inf["neighbour"] is not None and not _is_cliff_edge(e, i, n):
                sh0 = layer["shape"]
                nz = _zone_for_cell(project, sh0["partition"], inf["neighbour"]) if sh0["kind"] == "cell" else None
                if nz is not None and (nz["edges"].get("blend_m") or 0.0) > 0 and not _faces_cliff(nz, layer, inf["neighbour"], results):
                    anc[i] = "none"
    fref = [float("nan")] * n
    if any(a == "auto" for a in anc):
        sh = layer["shape"]
        mine = None
        if sh["kind"] == "cell":
            mine = _nominal_top(project, layer, sh["partition"], sh["label"], results, grid)
        notes = []
        for i in range(n):
            if anc[i] != "auto":
                continue
            inf = rs.edge_info[i] if rs.edge_info and i < len(rs.edge_info) else None
            if inf is None or mine is None:
                anc[i] = "top"
            elif inf["kind"] == "coast":
                anc[i] = "bottom" if clip else "top"
            elif inf["neighbour"] is None:
                anc[i] = "top"
            else:
                nz = _zone_for_cell(project, sh["partition"], inf["neighbour"])
                theirs = _nominal_top(project, nz, sh["partition"], inf["neighbour"], results, grid)
                d = mine - theirs
                if d > 0.5:
                    anc[i] = "bottom"
                    fref[i] = theirs
                else:
                    anc[i] = "none"  # level with, or lower than, the neighbour: the slope belongs to the higher cell
                notes.append({"edge": i, "neighbour": inf["neighbour"], "delta_m": round(d, 1), "anchor": anc[i]})
        info["auto_anchors"] = notes
    return anc, fref


def _parent_base(pr: "LayerResult", ref: np.ndarray, rsl: slice, csl: slice, info: dict) -> np.ndarray:
    """relative_to 'base': the parent zone's ground with its fill relief taken back out, over the child's window; where the parent has no relief
    (or is not a zone) the parent's ground is used unchanged."""
    fo = pr.extras.get("fill_off") if pr.extras else None
    if fo is None or pr.crop is None or pr.alpha is None:
        return ref
    r0, r1, c0, c1 = pr.crop
    a0, a1 = max(rsl.start, r0), min(rsl.stop, r1)
    b0, b1 = max(csl.start, c0), min(csl.stop, c1)
    if a1 <= a0 or b1 <= b0:
        return ref
    out = ref.copy()
    sub = (slice(a0 - r0, a1 - r0), slice(b0 - c0, b1 - c0))
    out[a0 - rsl.start : a1 - rsl.start, b0 - csl.start : b1 - csl.start] -= (pr.alpha[sub] * fo[sub]).astype(np.float32)
    info["relative_to"] = "base"
    return out


def _zone_reference(project: Project, layer: dict, k: int, results: list[LayerResult], rsl: slice, csl: slice, Hb: np.ndarray, pt, sea: float, info: dict):
    """What the zone's height is measured from: (reference array, index of the parent layer or None)."""
    parent_idx = None
    if layer["height_mode"] == "relative":
        if layer["parent"] is not None:
            pj = next((j for j, lj in enumerate(project.layers) if lj["id"] == layer["parent"]), None)
            parent_idx = pj if pj is not None and pj < k else None
            if parent_idx is None:
                info["parent_note"] = "the chosen parent is above this layer (or gone): chose automatically"
        if parent_idx is None:
            parent_idx = _auto_parent(project, layer, k, results, pt)
        info["parent"] = project.layers[parent_idx]["name"] if parent_idx is not None else None
        ref = results[parent_idx].H_after[rsl, csl] if parent_idx is not None else Hb
        if parent_idx is not None and layer.get("relative_to", "surface") == "base":
            ref = _parent_base(results[parent_idx], ref, rsl, csl, info)
    elif layer["height_mode"] == "under":
        ref = Hb
    else:
        ref = np.full(Hb.shape, sea, dtype=np.float32)
    return ref, parent_idx


def _zone_alpha(project: Project, layer: dict, results: list[LayerResult], rs, grid: Grid, win, wsl, frs, info: dict, inside: np.ndarray, d_in: np.ndarray, d_out: np.ndarray, eid: np.ndarray, Xg: np.ndarray, Yg: np.ndarray, Hb: np.ndarray, top: np.ndarray):
    """How much of the top shows at each cell: 1 inside, the edge profile outside, a ramp where asked. Returns (alpha, foot_base, inside, edge groups)."""
    e = layer["edges"]
    default_w = e["default"].get("width_m") or 200.0
    isl_geom = _island_geom_from(project, results) if layer.get("clip_to_island") else None
    anc, fref = _edge_anchors(project, layer, rs, results, grid, _island_geom_from(project, results), info)
    extra = []
    ramp_edges: list[int] = []
    if layer["ramp"]:
        ramp_edges = layer["ramp"]["edges"] or list(range(rs.n_edges))
        extra.append((ramp_edges, {"type": "__ramp__"}))
    groups, gmap = _edge_groups(e, rs.n_edges, extra)
    D_abs = np.abs(top - Hb)
    foot_base = Hb
    if frs is not None:
        #: top outline and foot outline: t = d_top / (d_top + d_foot) across the band between them
        foot_in = shapely.contains_xy(frs.geom, Xg, Yg)

        d_foot = np.where(foot_in, np.maximum(_edt_to_false(foot_in) - 0.5, 0.0), 0.0) * grid.mpp
        t = np.where(foot_in & ~inside, d_out / np.maximum(d_out + d_foot, 1e-6), 1.0)
        g0 = e["default"]
        wd = P.profile_width(g0, default_w)
        a_band = P.zone_alpha(g0, (t * wd).astype(np.float32), D_abs, default_w)
        alpha = np.where(inside, np.float32(1.0), np.where(foot_in, a_band, np.float32(0.0))).astype(np.float32)
    elif any(a != "top" for a in anc):
        nE = max(rs.n_edges, 1)
        keys: list[tuple] = []
        gm2 = np.zeros(nE, dtype=np.int64)
        for i in range(nE):
            fr = fref[i]
            key = (int(gmap[min(i, len(gmap) - 1)]), anc[i], None if fr != fr else round(fr, 1))
            if key not in keys:
                keys.append(key)
            gm2[i] = keys.index(key)
        W2 = _group_weights(eid, gm2, len(keys), e["corner_radius_m"] / grid.mpp)
        s_dist = np.where(inside, -d_in, d_out)
        alpha = np.zeros(Hb.shape, dtype=np.float32)
        foot_base = Hb.copy()
        for (gi, a, fr), wgt in zip(keys, W2):
            if not wgt.any():
                continue
            g = groups[gi]
            if g["type"] == "__ramp__":
                part = inside.astype(np.float32)
            elif a == "none":
                part = (s_dist <= 0).astype(np.float32)
            else:
                wd = P.profile_width(g, default_w)
                shift = {"top": 0.0, "middle": wd / 2.0, "bottom": wd}[a]
                part = P.zone_alpha(g, np.maximum(s_dist + shift, 0.0), D_abs, default_w)
            alpha += wgt * part
            if fr is not None:
                foot_base = np.where(inside & (wgt > 0.5), np.maximum(Hb, np.float32(fr)), foot_base).astype(np.float32)
        alpha = alpha.astype(np.float32)
        info["anchors"] = sorted(set(anc))
    else:
        W = _group_weights(eid, gmap, len(groups), e["corner_radius_m"] / grid.mpp)
        alpha_out = np.zeros(Hb.shape, dtype=np.float32)
        for g, wgt in zip(groups, W):
            if g["type"] == "__ramp__" or not wgt.any():
                continue
            alpha_out += wgt * P.zone_alpha(g, d_out, D_abs, default_w)
        alpha = np.where(inside, np.float32(1.0), alpha_out).astype(np.float32)
    if isl_geom is not None:
        land = shapely.contains_xy(isl_geom, Xg, Yg)
        past = inside & ~land
        if past.any():
            info["past_coast_m2"] = round(float(past.sum()) * grid.mpp * grid.mpp, 1)
        alpha = (alpha * land).astype(np.float32)
        inside = inside & land
    if ramp_edges:
        d_r = _edge_distance_m(rs, grid, win, ramp_edges)[wsl]
        alpha = np.where(inside, alpha * P.smoothstep(d_r / layer["ramp"]["length_m"]), alpha).astype(np.float32)
    if layer["op"] in ("flatten", "pull"):
        alpha = alpha * np.float32(layer["strength"])
    return alpha, foot_base, inside, groups


def _eval_zone(project: Project, layer: dict, k: int, H_before: np.ndarray, results: list[LayerResult], grid: Grid, seed: int) -> LayerResult:
    res = grid.resolution
    sea = project.world["sea_level_m"]
    rs = resolve_shape(project, layer)
    info: dict = {"rule": layer["combine"] or DEFAULT_COMBINE[layer["op"]]}

    def passthrough(why: str) -> LayerResult:
        info["problem"] = why
        return LayerResult(layer["id"], layer["name"], "zone", H_before, rs, info=info)

    if rs.empty:
        return passthrough(rs.problem or "no shape")
    margin = _zone_margin(layer)
    frs = None
    if layer.get("foot"):
        frs = resolve_shape(project, {"id": layer["id"] + ":foot", "shape": layer["foot"]})
        if frs.empty:
            info["foot_problem"] = frs.problem or "no foot shape"
            frs = None
        else:
            fb, tb = frs.geom.bounds, rs.geom.bounds
            margin = max(margin, max(tb[0] - fb[0], tb[1] - fb[1], fb[2] - tb[2], fb[3] - tb[3]) + 2.0 * grid.mpp)
            info["foot_inside_top"] = not frs.geom.buffer(1.0).contains(rs.geom)
    win = rasterise(rs, grid, margin)
    if win is None:
        return passthrough("the zone is outside the map")
    rsl, csl, wsl = _crop(win, res)
    if rsl.stop <= rsl.start or csl.stop <= csl.start:
        return passthrough("the zone is outside the map")
    inside = win.inside[wsl]
    d_in, d_out, eid = win.d_in[wsl], win.d_out[wsl], win.edge_id[wsl]
    Hb = H_before[rsl, csl]
    X = grid.xs(csl.start, csl.stop)[None, :]
    Y = grid.ys(rsl.start, rsl.stop)[:, None]
    Xg, Yg = np.broadcast_arrays(X, Y)
    pt = centroid(rs)

    # --- parent and reference ----------------------------------------------------------
    ref, parent_idx = _zone_reference(project, layer, k, results, rsl, csl, Hb, pt, sea, info)

    # --- the top: reference + height + tilt + fill -----------------------------------------
    h = layer["height_m"]
    if layer["height_mode"] != "absolute" and layer["op"] == "inset":
        h = -abs(h)
    hf = np.float32(h)
    vt = layer["shape"].get("vtops") if layer.get("top") == "vertices" and layer["shape"]["kind"] in ("polygon", "spline") else None
    if vt is not None:
        #: the height comes from the vertices (mean value coordinates); a vertex with no value of its own takes height_m

        vv = [h if v is None else (-abs(v) if layer["height_mode"] != "absolute" and layer["op"] == "inset" else v) for v in vt]
        hf = mean_value_field(np.asarray(layer["shape"]["points"]), np.asarray(vv), Xg, Yg, inside)
        info["top"] = "vertices"
    top = ref.astype(np.float32) + hf
    if layer["height_mode"] == "absolute":
        top = (np.float32(sea) + hf) * np.ones(Hb.shape, dtype=np.float32)
    if layer["tilt_deg"] and pt is not None:
        az = np.radians(layer["tilt_azimuth_deg"])
        proj = (Xg - pt[0]) * np.sin(az) + (Yg - pt[1]) * np.cos(az)  # metres toward the descent direction
        top = top - (np.tan(np.radians(layer["tilt_deg"])) * proj).astype(np.float32)
    fill = layer["fill"]
    d_max = float(win.d_in.max())
    fill_off = _fill_offset(fill, d_in, d_max, inside, Xg, Yg, rs, grid, seed, info)
    top = top + fill_off
    ref_plane = top.copy()
    if layer["op"] == "flatten":
        sigma = layer["smooth_radius_m"] / grid.mpp
        top = blur(Hb.astype(np.float32), sigma, mode="nearest")
        ref_plane = Hb
    if layer["op"] == "pull":
        # v7.2 E1: the broad shape moves toward the target by `strength`, the detail finer than keep_detail_m stays: the target carries the ground's own detail, and the flatten blend (alpha x strength) does the rest
        s_ = layer["keep_detail_m"] / grid.mpp
        broad = blur(Hb.astype(np.float32), s_, mode="nearest") if s_ > 0 else Hb
        top = top + (Hb - broad)
        ref_plane = Hb
        info["pull"] = {"target_m": round(float(top[inside].mean()) if inside.any() else 0.0, 2), "strength": layer["strength"], "keep_detail_m": layer["keep_detail_m"]}
    if layer["op"] == "mask_only":
        alpha0 = inside.astype(np.float32)
        return LayerResult(layer["id"], layer["name"], "zone", H_before, rs, (rsl.start, rsl.stop, csl.start, csl.stop), inside.copy(), alpha0, top.astype(np.float32), {**info, "rule": "none"})

    # --- alpha: 1 inside, the edge profile outside, a ramp where asked ---------------------------
    alpha, foot_base, inside, groups = _zone_alpha(project, layer, results, rs, grid, win, wsl, frs, info, inside, d_in, d_out, eid, Xg, Yg, Hb, top)
    if layer.get("water"):  # a lake: its own basin, shore and approach replace the zone's height (the design notes 3.4)
        return _lake_result(project, layer, k, results, H_before, grid, seed, rs, (rsl, csl), (inside, d_in, d_out, eid), (Xg, Yg, Hb), info)

    # --- combine -------------------------------------------------------------------------------
    rule = info["rule"]
    lerp = foot_base + (top - foot_base) * alpha
    if rule == "over":
        new = lerp
    elif rule == "max":
        new = np.maximum(Hb, lerp)
    elif rule == "min":
        new = np.minimum(Hb, lerp)
    else:  # add: the zone's own relief (everything above its reference) laid on what is there
        new = Hb + alpha * (top - ref_plane)
    H = H_before.copy()
    H[rsl, csl] = new.astype(np.float32)
    if layer["height_mode"] == "relative" and layer["op"] == "extrude" and inside.any() and parent_idx is not None:
        info["min_above_parent_m"] = round(float((top - ref)[inside].min()), 2)
    info["area_km2"] = round(rs.geom.area / 1e6, 3)
    info["n_edge_profiles"] = len([g for g in groups if g["type"] != "__ramp__"])
    extras = {}
    if np.any(fill_off):
        extras["fill_off"] = fill_off.astype(np.float32)  # for a child zone with relative_to 'base'
    if layer["crisp"]:  # sharp cliffs: the whole edge band is protected from noise and erosion
        band = ((alpha > 0.004) & (alpha < 0.996)).astype(np.float32)
        extras["protect"] = np.clip(ndimage.gaussian_filter(band, 0.8) * 1.6, 0.0, 1.0).astype(np.float16)
    return LayerResult(layer["id"], layer["name"], "zone", H, rs, (rsl.start, rsl.stop, csl.start, csl.stop), inside.copy(), alpha, top.astype(np.float32), info, extras=extras)


def _lake_result(project: Project, layer: dict, k: int, results: list[LayerResult], H_before: np.ndarray, grid: Grid, seed: int, rs, crop: tuple, field: tuple, ground: tuple, info: dict) -> LayerResult:
    rsl, csl = crop
    inside, d_in, d_out, eid = field
    Xg, Yg, Hb = ground
    w = layer["water"]
    level = LK.level_of(w, project, results, k, Hb, inside, d_out, grid.mpp, info, H_before, grid, Xg, Yg)
    res, S = LK.surface(w, level, inside, d_in, d_out, eid, Hb, Xg, Yg, grid, seed)
    info.update({"rule": "min", "lake_level_m": round(level, 2), "lake_level": w["level"], "area_km2": round(rs.geom.area / 1e6, 3)})
    H = H_before.copy()
    H[rsl, csl] = res.astype(np.float32)
    alpha = (np.abs(res - Hb) > 1e-3).astype(np.float32)
    return LayerResult(layer["id"], layer["name"], "zone", H, rs, (rsl.start, rsl.stop, csl.start, csl.stop), inside.copy(), alpha, np.where(np.isnan(S), Hb, S).astype(np.float32), info)


def _evaluate(ctx, layer):
    r = _eval_zone(ctx.project, layer, ctx.k, ctx.H_before, ctx.results, ctx.grid, ctx.seed)
    if layer["shape"]["kind"] == "cell" and ctx.last_cell.get(layer["shape"]["partition"]) == ctx.k:
        r = seams.apply(ctx.project, layer["shape"]["partition"], ctx.results + [r], r, ctx.grid)  # v5 4.1
    return r


# --- validation and defaults (moved out of model.py in v6.2 R2) ---

from ridgelifter.kernel import ModelError
from ridgelifter.validate import _num
from typing import Any
import ridgelifter.gullies as _gullies
from ridgelifter.model import COMBINES, HEIGHT_MODES, OPS, _normalise_edges, normalise_edge_ids, normalise_fill, normalise_shape


def _defaults() -> dict:
    return {
                "shape": {"kind": "polygon", "points": [], "holes": []},
                "op": "extrude",
                "height_mode": "relative",
                "relative_to": "base",
                "height_m": 100.0,
                "parent": None,
                "combine": None,
                "top": "flat",
                "tilt_deg": 0.0,
                "tilt_azimuth_deg": 0.0,
                "ramp": None,
                "fill": {"type": "flat", "roughness_m": 0.0, "wavelength_m": 300.0},
                "edges": {"default": {"type": "smooth", "width_m": 200.0}, "overrides": [], "corner_radius_m": 0.0, "anchor": "top", "anchor_overrides": []},
                "crisp": False,
                "gullies": {},
                "strength": 1.0,
                "smooth_radius_m": 100.0,
                "keep_detail_m": 0.0,
                "noise_scale": 1.0,
                "erosion_scale": 1.0,
                "clip_to_island": True,
                "foot": None,
                "water": None,
            }


FIELDS = {
    "shape": fld("the footprint: {kind: polygon | spline | derived | cell, points: [[x, y], ...] in world metres, holes}"),
    "op": fld("what the zone does to the ground", values={"extrude": "raise (or lower) the ground to a height inside the footprint", "inset": "cut down into the ground", "set": "set the ground to a height", "pull": "pull the ground toward a height: strength 0..1 moves its broad shape toward the target and keep_detail_m leaves the finer relief alone (strength 1 with keep_detail_m 0 is the same as set)", "flatten": "flatten the footprint to a plane, smoothed over smooth_radius_m", "mask_only": "no height change: the zone only defines a region for others"}, related=['height_m', 'strength', 'smooth_radius_m', 'keep_detail_m']),
    "height_mode": fld("what height_m is measured from", values={"relative": "height_m is above the parent's ground", "under": "height_m is below it", "absolute": "height_m is metres above sea level"}),
    "relative_to": fld("for relative heights: what the height is measured from", values={"base": "the parent zone's plane WITHOUT its fill relief", "surface": "the parent's bumpy ground"}),
    "height_m": fld("the zone's height, metres, measured as height_mode says (relative: ABOVE the ground below it, so a 100 m zone on 60 m ground tops out at 160 m; absolute: above sea level). The fill's relief (a dome's rise_m, a mountain, roughness) is added on top, and the detail noise after that", units='m', range=(-10000.0, 10000.0)),
    "parent": fld("none = chosen from the stack (topmost zone below containing the centroid)"),
    "combine": fld("how the zone meets the ground below: null = the op's default; over, max, min or add", values={"over": "the zone replaces the ground", "max": "the higher of the two", "min": "the lower of the two", "add": "added to the ground"}),
    "top": fld("how the zone's top is set", values={"flat": "one height for the whole top", "vertices": "each vertex carries its own height (top_m), interpolated across the top"}, related=['height_m']),
    "tilt_deg": fld("tilts a flat top by this many degrees (toward tilt_azimuth_deg descending)", units='degrees', range=(-60.0, 60.0)),
    "tilt_azimuth_deg": fld("compass direction the top DESCENDS toward (0 = N, clockwise)", units='degrees'),
    "ramp": fld("{'edges': [i, ...], 'length_m': 400}"),
    "fill": fld("the zone's own relief: {type: flat | dome | terraces | mountain | hills, ...}; see schema fills"),
    "edges": fld("the edge slopes: {default: {type, width_m}, overrides, corner_radius_m, anchor, anchor_overrides}; see schema edge_profiles and anchors"),
    "crisp": fld("true: protect the zone from the detail noise and droplet erosion"),
    "gullies": fld("{density, depth_m} gullies inside this zone (overrides world.detail.gullies); {} = the world default"),
    "strength": fld("how fully a flatten or pull zone pulls the ground to its height (1 = completely, 0.5 = halfway at the broad scale); used by op flatten and pull only", range=(0.0, 1.0)),
    "keep_detail_m": fld("pull only: relief finer than this size is kept as it is (the ground is split into a broad shape, blurred over this distance, and the detail on top; only the broad shape moves). 0 keeps nothing, so strength 1 gives exactly op set", units='m', range=(0.0, 100000.0), related=['strength']),
    "smooth_radius_m": fld("blur radius of the ground a flatten zone settles to; used by op flatten only", units='m', range=(1.0, 100000.0)),
    "noise_scale": fld("multiplies the detail noise inside the footprint (0 = none)", range=(0.0, 20.0)),
    "erosion_scale": fld("multiplies the droplet erosion inside the footprint (0 = none, 1 = the world setting)", range=(0.0, 20.0)),
    "clip_to_island": fld("no land built into the sea; edges along the coast take anchor 'bottom'"),
    "foot": fld("optional second outline (a shape dict) enclosing the top shape; the slope runs between the two"),
    "water": fld("none | a lake (layers/lake.py: level, basin, shore, approach): a lake exists only where a zone says so; its height settings are then not used"),
}



def _normalise(d: dict, layer: dict) -> None:
    """Validate and complete `d` in place (`layer` is what the caller passed in, before defaults)."""
    d["shape"] = normalise_shape(d["shape"])
    d["fill"] = normalise_fill(d["fill"])
    d["gullies"] = _gullies.normalise_layer(d.get("gullies"))
    if d["op"] not in OPS:
        raise ModelError(f"op must be one of {list(OPS)}, got {d['op']!r}")
    if d["height_mode"] not in HEIGHT_MODES:
        raise ModelError(f"height_mode must be one of {list(HEIGHT_MODES)}, got {d['height_mode']!r}")
    if d["combine"] is not None and d["combine"] not in COMBINES:
        raise ModelError(f"combine must be null or one of {list(COMBINES)}, got {d['combine']!r}")
    d["height_m"] = _num(d, "height_m", -10000.0, 10000.0)
    d["tilt_deg"] = _num(d, "tilt_deg", -60.0, 60.0)
    d["tilt_azimuth_deg"] = _num(d, "tilt_azimuth_deg") % 360.0
    d["strength"] = _num(d, "strength", 0.0, 1.0)
    d["smooth_radius_m"] = _num(d, "smooth_radius_m", 1.0, 100000.0)
    d["keep_detail_m"] = _num(d, "keep_detail_m", 0.0, 100000.0)
    d["noise_scale"] = _num(d, "noise_scale", 0.0, 20.0)
    d["erosion_scale"] = _num(d, "erosion_scale", 0.0, 20.0)
    d["water"] = LK.normalise_water(d.get("water"))
    if d["relative_to"] not in ("base", "surface"):
        raise ModelError("relative_to must be 'base' (the parent zone's plane without its fill relief) or 'surface' (its actual ground)")
    if "relative_to" not in layer:
        d["relative_to"] = "surface"  # a layer saved before v4 keeps measuring from the parent's ground
    if "clip_to_island" not in layer:
        d["clip_to_island"] = False  # a layer saved before v4 keeps its old behaviour; new zones are clipped
    if not isinstance(d["clip_to_island"], bool):
        raise ModelError("clip_to_island must be true or false")
    if d["foot"] is not None:
        d["foot"] = normalise_shape(d["foot"], "foot.")
        if d["foot"]["kind"] == "cell" and d["shape"]["kind"] == "cell" and d["foot"] == d["shape"]:
            raise ModelError("foot and shape are the same cell")
    if d["parent"] is not None and not isinstance(d["parent"], str):
        raise ModelError("parent must be a layer id or null")
    if d["top"] not in ("flat", "vertices"):
        raise ModelError("top must be 'flat' or 'vertices'")
    if d["top"] == "vertices" and d["shape"]["kind"] not in ("polygon", "spline"):
        raise ModelError("top 'vertices' needs a drawn outline (polygon or spline): a cell or derived shape has no vertices of its own")
    if not isinstance(d["crisp"], bool):
        raise ModelError("crisp must be true or false")
    d["edges"] = _normalise_edges(d["edges"], False, "edges.")
    if d["shape"]["kind"] == "cell" and "anchor" not in (layer.get("edges") or {}):
        d["edges"]["anchor"] = "auto"  #: a zone bound to a cell lets the engine decide where each slope sits
    if d["edges"]["default"].get("width_m") is None:
        d["edges"]["default"]["width_m"] = 200.0
    r = d["ramp"]
    if r is not None:
        if not isinstance(r, dict) or "edges" not in r:
            raise ModelError("ramp must be null or {edges: [...], length_m: ...}")
        d["ramp"] = {"edges": normalise_edge_ids(r["edges"], "ramp.edges"), "length_m": _num({"length_m": r.get("length_m", 400.0)}, "length_m", 1.0, 100000.0, "ramp.")}


from ridgelifter.layers.shape_items import VERTICES as _VERTICES  # noqa: E402

def _reads(project, layer):
    """A zone bound to a partition cell looks at the zones bound to the neighbouring cells (their nominal height for the auto anchors, their edges for blending), and those may sit above it in the stack: their settings go into its cache key.
    A lake with outlets reads the outlet rivers (v7.3 C3): the level is that of their water wherever they sit in the stack, so a river above the lake is part of the lake's key."""
    out = []
    w = layer.get("water")
    if w and w.get("outlets"):
        refs = {o["layer"] for o in w["outlets"]}
        out.append(["outlets", [layer_signature(project, x) for x in project.layers if x["type"] == "network" and (x["name"] in refs or x["id"] in refs)]])
    sh = layer["shape"]
    if sh["kind"] == "cell":
        keys = ("id", "visible", "op", "height_m", "height_mode", "edges", "shape")
        out += [{k: z[k] for k in keys if k in z} for z in project.layers if z["type"] == "zone" and z["id"] != layer["id"] and z["shape"]["kind"] == "cell" and z["shape"]["partition"] == sh["partition"]]
    return out or None


register(LayerType("zone", _evaluate, _reads, defaults=_defaults, local=lambda l: not l.get("water") and l["op"] not in ("flatten", "pull") and l["shape"]["kind"] not in ("cell", "derived") and not l.get("foot"), fields=FIELDS, inert=INERT.zone, normalise=_normalise, items={"vertices": _VERTICES}, tools=(), creates=('zone', 'spline', 'freehand'), group='Terrain'))
