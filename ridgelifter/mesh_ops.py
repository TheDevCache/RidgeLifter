"""v5 W2 tools: the guide mesh. Placement and looking only: nothing here scores or fits the build against the mesh."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ridgelifter import guide as G
from ridgelifter.engine import Engine
from ridgelifter.model import ModelError, Project, default_layer, normalise_layer
from ridgelifter.toolkit import _locked, _ok, _pts
from ridgelifter import edges as E
from ridgelifter.engine import current_who
from ridgelifter.model import normalise_markup_item
from ridgelifter.markup_ops import _get_markup_layer


def _mesh(p: Project, layer: str) -> dict:
    lay = p.layer(layer)
    if lay["type"] != "mesh":
        raise ModelError(f"{lay['name']!r} is not a mesh layer")
    return lay


def _unique(p: Project, name: str) -> str:
    names = {x["name"] for x in p.layers}
    k, out = 2, name
    while out in names:
        out, k = f"{name} {k}", k + 1
    return out


def add_mesh(eng: Engine, name: str, path: str, kind: str | None = None, up: str | None = None, units_m: float | None = None, island_length_m: float | None = None, contour_m: float = 100.0, z_min_m: float | None = None, z_max_m: float | None = None, reason: str | None = None) -> dict:
    """Add a GUIDE MESH layer from a file under the generator folder: .obj, .glb (binary glTF), .fbx (binary 7.x, geometry only; FBX is usually in centimetres, so units_m=0.01) or a heightmap (.png 8/16-bit, .tif, .npy). It is rasterised from above (top surface only), never evaluated as terrain, never scored. kind: obj | glb | fbx | heightmap (inferred from the extension). up: which source axis is up ('y' for glTF, FBX and many OBJ exports, 'z' otherwise; default 'y' for .glb and .fbx, else 'z'). units_m: metres per source unit (a heightmap: metres per pixel). island_length_m: scale the mesh so its longer ground side is this long (default: leave the scale at 1). The mesh is centred on the island; use align_mesh to place it (scale, rotation, offset, sea level). A heightmap IS A GUIDE LIKE ANY MESH: to use its heights as the ground, put a Relief layer (band full, mode set) on it (the whole map as a base) or give the Relief layer placements (a stamp); schema('relief') has a worked example of each. A 16-bit (or 8-bit) PNG has no unit: z_min_m and z_max_m say what its black and its white are in metres (this tool's own heightmap.png: the z_min_m / z_max_m in metadata.json), otherwise its 0..1 is scaled by place.z_scale metres (default: world.max_elevation_m). A float32 TIFF (a DEM, or this tool's own tiff32 export) holds metres already, so set z_scale to 1 (no-data cells have no height)."""

    def fn(p: Project) -> dict:
        f = (eng.root / path).resolve()
        if not eng.access.ok(f):
            raise ModelError(f"{path!r} is outside the generator folder (only a file picked in the editor's file dialog is allowed there)")
        if not f.is_file():
            raise ModelError(f"no file {path!r} under the generator folder")
        ext = f.suffix.lower()
        k = kind or {".obj": "obj", ".glb": "glb", ".gltf": "glb", ".fbx": "fbx", ".png": "heightmap", ".tif": "heightmap", ".tiff": "heightmap", ".npy": "heightmap"}.get(ext)
        if k is None:
            raise ModelError(f"cannot tell the kind of {f.name}: give kind = obj | glb | fbx | heightmap")
        d = default_layer("mesh")
        d["name"] = _unique(p, name)
        d["source"] = {"path": Path(path).as_posix(), "kind": k, "sha1": G.sha1_of(f)}
        d["axis"]["up"] = up or ("y" if k in ("glb", "fbx") else "z")
        if units_m is not None:
            d["units_m"] = float(units_m)
        d["place"]["offset_m"] = [p.extent_m / 2.0, p.extent_m / 2.0]
        d["place"]["sea_level_m"] = 0.0
        d["contour_m"] = float(contour_m)
        if (z_min_m is None) != (z_max_m is None):
            raise ModelError("give z_min_m and z_max_m together: the height of the darkest pixel and of the whitest")
        if z_min_m is not None:
            if k != "heightmap":
                raise ModelError("z_min_m / z_max_m are for a heightmap")
            d["place"]["z_min_m"], d["place"]["z_max_m"] = float(z_min_m), float(z_max_m)
        if k == "heightmap":
            d["place"]["z_scale"] = 1.0 if G.holds_metres(f) else float(p.world["max_elevation_m"])  # v7.2 A12: a float TIFF holds metres already
            d["units_m"] = float(units_m) if units_m is not None else p.world["metres_per_pixel"]
        lay = normalise_layer(d)
        if island_length_m is not None and k != "heightmap":
            V, F = G.load_mesh(k, f)
            enu = G._axes(lay, V)
            span = float(max(np.ptp(enu[:, 0]), np.ptp(enu[:, 1]))) * lay["units_m"]
            if span > 0:
                lay["place"]["scale"] = float(island_length_m) / span
        p.layers.append(normalise_layer(lay))
        return {"layer_id": lay["id"], "name": lay["name"], "kind": k, "scale": lay["place"]["scale"]}

    return _ok(eng.edit("add_mesh", reason, fn))


def align_mesh(eng: Engine, layer: str, scale: float | None = None, island_length_m: float | None = None, known_height_m: float | None = None, known_at: list[float] | None = None, space: str = "norm", sea_level_m: float | None = None, rotation_deg: float | None = None, offset: list[float] | None = None, z_scale: float | None = None, opacity: float | None = None, contour_m: float | None = None, pairs: list[list[list[float]]] | None = None, reason: str | None = None) -> dict:
    """PLACE the guide mesh; nothing is fitted or scored. scale (a factor on top of units_m) or island_length_m (the mesh's longer ground side becomes this long, in metres); known_height_m with known_at [x, y] (in `space`): the vertical scale is set so the mesh is this high above sea level at that point; sea_level_m: the mesh's own up value (source units x scale) that is sea level; rotation_deg and offset [x, y] (world position of the mesh centre, in `space`); pairs: [[[from_x, from_y], [to_x, to_y]], ...] in `space` (two or more): where a feature of the mesh is NOW on the map and where it should be; the mesh is moved, scaled and turned (a similarity, least squares) so they meet, keeping its vertical scale (the existing pair idea: no fit beyond that); z_scale: vertical exaggeration of the mesh against its own horizontal scale (a heightmap: the metres of full white); opacity and contour_m (the contour interval). Reports where the mesh's coast (ground above sea level) lies compared with the island's: its centre and bounds, so you can see how far to nudge. No score."""

    def fn(p: Project) -> dict:
        lay = _mesh(p, layer)
        _locked(lay)
        pl = lay["place"]
        if scale is not None:
            pl["scale"] = float(scale)
        if island_length_m is not None:
            if lay["source"] is None:
                raise ModelError("the mesh has no source yet")
            f = G._file(eng, lay["source"])
            if lay["source"]["kind"] == "heightmap":
                a = G._load_heightmap(f)
                span = max(a.shape) * lay["units_m"]
            else:
                V, F = G.load_mesh(lay["source"]["kind"], f)
                enu = G._axes(lay, V)
                span = float(max(np.ptp(enu[:, 0]), np.ptp(enu[:, 1]))) * lay["units_m"]
            if span <= 0:
                raise ModelError("the mesh has no extent")
            pl["scale"] = float(island_length_m) / span
        if sea_level_m is not None:
            pl["sea_level_m"] = float(sea_level_m)
        if rotation_deg is not None:
            pl["rotation_deg"] = float(rotation_deg)
        if offset is not None:
            pl["offset_m"] = _pts(p, [offset], space)[0]
        if z_scale is not None:
            pl["z_scale"] = float(z_scale)
        if opacity is not None:
            lay["opacity"] = float(opacity)
        if contour_m is not None:
            lay["contour_m"] = float(contour_m)
        if pairs:
            if len(pairs) < 2:
                raise ModelError("pairs needs at least two [from, to] pairs (one pair can only move the mesh: use offset)")
            A = np.array([_pts(p, [pr[0]], space)[0] for pr in pairs], dtype=float)
            B = np.array([_pts(p, [pr[1]], space)[0] for pr in pairs], dtype=float)
            ca, cb = A.mean(axis=0), B.mean(axis=0)
            Am, Bm = A - ca, B - cb
            var = float((Am ** 2).sum())
            if var < 1e-9:
                raise ModelError("the 'from' points are all the same point")
            U, Sg, Vt = np.linalg.svd(Bm.T @ Am)
            d = np.sign(np.linalg.det(U @ Vt)) or 1.0
            R = U @ np.diag([1.0, d]) @ Vt
            s_ = float((Sg * np.array([1.0, d])).sum() / var)
            t_ = cb - s_ * R @ ca
            off = s_ * R @ np.asarray(pl["offset_m"], dtype=float) + t_
            pl["offset_m"] = [float(off[0]), float(off[1])]
            pl["rotation_deg"] = float(pl["rotation_deg"] + np.degrees(np.arctan2(R[1, 0], R[0, 0])))
            pl["scale"] = float(pl["scale"] * s_)
            pl["z_scale"] = float(pl["z_scale"] / s_)  # the vertical stays as it was
        if known_height_m is not None:
            if known_at is None:
                raise ModelError("known_height_m needs known_at [x, y]")
            (kx, ky), = _pts(p, [known_at], space)
            Z = G.height_grid(eng, lay)  # with the placement above (the raster is cached on it)
            mpp, res = p.world["metres_per_pixel"], p.world["resolution"]
            c, r_ = int(np.clip(round(kx / mpp), 0, res - 1)), int(np.clip(round((p.extent_m - ky) / mpp), 0, res - 1))
            h0 = float(Z[r_, c]) - p.world["sea_level_m"]
            if not np.isfinite(h0) or abs(h0) < 1e-6:
                raise ModelError("the mesh has no height above sea level at known_at: place it over the mesh first")
            pl["z_scale"] = float(pl["z_scale"]) * float(known_height_m) / h0
        return {}

    out = _ok(eng.edit("align_mesh", reason, fn))
    out.update(_coast_report(eng, layer))
    return out


def _coast_report(eng: Engine, layer: str) -> dict:
    p = eng.project
    lay = _mesh(p, layer)
    if lay["source"] is None:
        return {}
    Z = G.height_grid(eng, lay)
    sea = p.world["sea_level_m"]
    mpp = p.world["metres_per_pixel"]
    land = np.isfinite(Z) & (Z > sea)
    out: dict = {"mesh_has_data": bool(np.isfinite(Z).any())}
    if land.any():
        rr, cc = np.nonzero(land)
        out["mesh_land_centre_m"] = [round(float(cc.mean() * mpp), 1), round(float((p.world["resolution"] - 1 - rr).mean() * mpp), 1)]
        out["mesh_land_bounds_m"] = [round(float(cc.min() * mpp)), round(float((p.world["resolution"] - 1 - rr.max()) * mpp)), round(float(cc.max() * mpp)), round(float((p.world["resolution"] - 1 - rr.min()) * mpp))]
        out["mesh_peak_m"] = round(float(np.nanmax(Z)), 1)
    ev = eng.evaluation()
    bl = ev.height > sea
    if bl.any():
        rr, cc = np.nonzero(bl)
        out["build_land_centre_m"] = [round(float(cc.mean() * mpp), 1), round(float((p.world["resolution"] - 1 - rr).mean() * mpp), 1)]
        out["build_land_bounds_m"] = [round(float(cc.min() * mpp)), round(float((p.world["resolution"] - 1 - rr.max()) * mpp)), round(float(cc.max() * mpp)), round(float((p.world["resolution"] - 1 - rr.min()) * mpp))]
    if "mesh_land_centre_m" in out and "build_land_centre_m" in out:
        out["nudge_to_build_m"] = [round(out["build_land_centre_m"][0] - out["mesh_land_centre_m"][0], 1), round(out["build_land_centre_m"][1] - out["mesh_land_centre_m"][1], 1)]
    return out


def mesh_info(eng: Engine, layer: str) -> dict:
    """Where the guide mesh lies compared with the island (centres and bounds of the land, and the nudge that would line the centres up). Placement help only: no fit score."""
    return _coast_report(eng, layer)


def mesh_contours(eng: Engine, layer: str, interval_m: float | None = None, max_segments: int = 60000) -> dict:
    """The guide mesh's contour lines as segments [x0, y0, x1, y1] in world metres, grouped by level (metres above sea level), for the 2D overlay. interval_m default: the layer's contour_m."""
    p = eng.project
    lay = _mesh(p, layer)
    Z = G.height_grid(eng, lay)
    iv = float(interval_m or lay["contour_m"])
    sea = p.world["sea_level_m"]
    mpp, ext = p.world["metres_per_pixel"], p.extent_m
    if not np.isfinite(Z).any():
        return {"interval_m": iv, "levels": [], "note": "the mesh does not cover the map: check align_mesh (offset, scale)"}
    lo, hi = float(np.nanmin(Z)), float(np.nanmax(Z))
    levels, total = [], 0
    k0 = int(np.ceil((max(lo, sea) - sea) / iv)) if hi > sea else 0
    lv = sea + k0 * iv
    while lv <= hi and total < max_segments:
        if lv > sea + 1e-6:
            segs = G.contour_segments(Z, lv, mpp, ext)
            if segs:
                levels.append({"level_m": round(lv - sea, 1), "segments": segs})
                total += len(segs)
        lv += iv
    coast = G.contour_segments(Z, sea + 1e-3, mpp, ext)
    return {"interval_m": iv, "levels": levels, "coast": coast, "segments": total, "peak_m": round(hi - sea, 1)}


def mesh_heights(eng: Engine, layer: str, size: int = 257) -> dict:
    """The guide mesh's top surface resampled to size x size over the whole map (metres above sea level, matching the 3D scene; null = no data), row 0 = north, for the 3D ghost."""
    p = eng.project
    lay = _mesh(p, layer)
    Z = G.height_grid(eng, lay)
    n = int(np.clip(size, 17, 1025))
    res = Z.shape[0]
    idx = np.rint(np.linspace(0, res - 1, n)).astype(int)
    sub = Z[np.ix_(idx, idx)]
    return {"size": n, "extent_m": p.extent_m, "sea_m": p.world["sea_level_m"], "heights": [[None if not np.isfinite(v) else round(float(v) - p.world["sea_level_m"], 1) for v in row] for row in sub]}


def mesh_profile(eng: Engine, layer: str, p0: list[float], p1: list[float], space: str = "norm", samples: int = 400) -> dict:
    """The guide mesh's height along a straight line (for scale next to cross_section's profile): distance_m and mesh_m (metres above sea level, null where the mesh has no data)."""
    p = eng.project
    lay = _mesh(p, layer)
    Z = G.height_grid(eng, lay)
    a, b = _pts(p, [p0, p1], space)
    t = np.linspace(0, 1, max(int(samples), 2))
    xs, ys = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
    mpp, res = p.world["metres_per_pixel"], p.world["resolution"]
    cc = np.clip(np.rint(xs / mpp).astype(int), 0, res - 1)
    rr = np.clip(np.rint((p.extent_m - ys) / mpp).astype(int), 0, res - 1)
    v = Z[rr, cc]
    L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
    return {"distance_m": [round(float(d), 1) for d in t * L], "mesh_m": [None if not np.isfinite(x) else round(float(x - p.world["sea_level_m"]), 1) for x in v]}


def _coast_samples(eng: Engine, p: Project, lay: dict, band_px: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x, y relative to the mesh offset, height above sea) of the cells along the edge of the mesh's footprint, the mesh's own coast."""
    from scipy import ndimage

    Z = G.height_grid(eng, lay)
    fp = np.isfinite(Z)
    if int(fp.sum()) < 100:
        raise ModelError("the mesh covers almost none of the map: place it over the island first (align_mesh)")
    pl = lay["place"]
    edge = fp & ~ndimage.binary_erosion(fp, iterations=max(int(band_px), 1), border_value=0)
    res, mpp = p.world["resolution"], p.world["metres_per_pixel"]
    rr, cc = np.nonzero(edge)
    # cells where the footprint is cut by the map border are not the mesh's own edge
    keep = (rr > 1) & (rr < res - 2) & (cc > 1) & (cc < res - 2)
    rr, cc = rr[keep], cc[keep]
    if len(rr) < 20:
        raise ModelError("the mesh's edge lies on the map border: it is cut off, so there is no coast to level to")
    x = cc * mpp - pl["offset_m"][0]
    y = (res - 1 - rr) * mpp - pl["offset_m"][1]
    z = Z[rr, cc].astype(np.float64) - p.world["sea_level_m"]
    return x, y, z


def _fit_plane(x: np.ndarray, y: np.ndarray, z: np.ndarray, w0: np.ndarray | None = None, rounds: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """z = a x + b y + c by least squares (weights w0), dropping the points more than two standard deviations off for a few rounds. Returns (coefficients, kept mask)."""
    A = np.column_stack([x, y, np.ones_like(x)])
    w = np.ones(len(z), dtype=bool)
    w0 = np.ones(len(z)) if w0 is None else w0
    coef = np.zeros(3)
    for _ in range(rounds):
        sw = np.sqrt(w0[w])[:, None]
        coef, *_r = np.linalg.lstsq(A[w] * sw, z[w] * sw[:, 0], rcond=None)
        resid = z - A @ coef
        s = float(resid[w].std()) or 1.0
        w = np.abs(resid) < 2.0 * s
        if w.sum() < 10:
            w[:] = True
            break
    return coef, w


def _spread(z: np.ndarray) -> dict:
    return {"min_m": round(float(z.min()), 2), "mean_m": round(float(z.mean()), 2), "max_m": round(float(z.max()), 2), "spread_m": round(float(z.max() - z.min()), 2)}


def level_mesh_to_coast(eng: Engine, layer: str, band_px: int = 3, to_sea: bool = True, reason: str | None = None) -> dict:
    """Tilt the guide mesh so the edge of its footprint (its coast, where the model ends) sits level. A scanned or sculpted island is often a little lopsided: one side's shore a few metres above the sea, the other below. This fits a plane (least squares, outliers dropped) to the heights along the footprint edge, a band `band_px` cells wide, and takes that plane off (place.tilt, about the mesh's offset). to_sea (default true) also moves the mesh up or down (place.sea_level_m) so the levelled edge's average height is the project's sea level. Placement only: nothing is scored. Reports the edge heights before and after (min / mean / max, metres above sea)."""

    def fn(p: Project) -> dict:
        lay = _mesh(p, layer)
        _locked(lay)
        pl = lay["place"]
        pl["tilt"] = [0.0, 0.0]
        x, y, z = _coast_samples(eng, p, lay, band_px)
        before = (float(z.min()), float(z.mean()), float(z.max()))
        coef, w = _fit_plane(x, y, z)
        pl["tilt"] = [float(coef[0]), float(coef[1])]
        after = z - (coef[0] * x + coef[1] * y)
        shift = float(after[w].mean())
        if to_sea:
            pl["sea_level_m"] = float(pl["sea_level_m"] + shift / float(pl["z_scale"]))
            after = after - shift
        return {"tilt_rise_per_m": [round(pl["tilt"][0], 6), round(pl["tilt"][1], 6)], "tilt_deg": [round(float(np.degrees(np.arctan(t))), 3) for t in pl["tilt"]],
                "edge_cells": int(len(z)), "edge_before_m": [round(v, 2) for v in before],
                "edge_after_m": [round(float(after.min()), 2), round(float(after.mean()), 2), round(float(after.max()), 2)], "coast_spread_before_m": round(before[2] - before[0], 2),
                "coast_spread_after_m": round(float(after.max() - after.min()), 2), "sea_level_m": pl["sea_level_m"]}

    return _ok(eng.edit("level_mesh_to_coast", reason, fn))


def level_mesh_base(eng: Engine, layer: str, max_tilt_deg: float = 60.0, reason: str | None = None) -> dict:
    """Level a scanned mesh by its flat underside. A scan or a 3D print model often stands on a flat base that is not flat in the mesh's frame (the whole model leans). This takes the mesh's downward-facing faces (normals within max_tilt_deg of straight down; the faces' winding says which way is out), fits a plane to them by area (outliers dropped) and writes place.tilt so that plane is level. Needs a closed mesh (obj / glb / fbx) with a base; a heightmap has none (use level_coast). Reports e.g. 'levelled 23.1 deg, residual 0.4 deg' (the residual is how far the base faces still lean, on average, once levelled) and the height spread along the mesh's coast before and after. Placement only: nothing is scored."""

    def fn(p: Project) -> dict:
        lay = _mesh(p, layer)
        _locked(lay)
        if lay["source"] is None:
            raise ModelError("the mesh has no source yet")
        if lay["source"]["kind"] == "heightmap":
            raise ModelError("a heightmap has no underside to level by: use align op=level_coast")
        V, F = G.load_mesh(lay["source"]["kind"], G._file(eng, lay["source"]))
        lay0 = {**lay, "place": {**lay["place"], "tilt": [0.0, 0.0]}}
        sea = p.world["sea_level_m"]
        P = G._place(lay0, G._axes(lay0, V), sea)
        T = P[F]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        area = np.linalg.norm(n, axis=1) / 2.0
        good = area > 1e-12
        # the winding: a closed mesh with outward normals has a positive signed volume
        vol = float(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6.0)
        sign = 1.0 if vol >= 0 else -1.0
        nz = np.where(good, sign * n[:, 2] / np.maximum(2.0 * area, 1e-30), 0.0)
        down = good & (nz < -np.cos(np.radians(max_tilt_deg)))
        if int(down.sum()) < 4:
            raise ModelError("the mesh has no downward-facing base (fewer than 4 faces point down): it may be an open surface; use align op=level_coast, or raise max_tilt_deg")
        c = T[down].mean(axis=1)
        coef, kept = _fit_plane(c[:, 0] - lay["place"]["offset_m"][0], c[:, 1] - lay["place"]["offset_m"][1], c[:, 2], area[down])
        a, b = float(coef[0]), float(coef[1])
        # the leaning of the base faces after the plane is taken off
        nn = n[down] * sign
        nx, ny, nzz = nn[:, 0], nn[:, 1], nn[:, 2]
        # subtracting h' = h - a dx - b dy turns a normal (nx, ny, nz) into (nx + a nz, ny + b nz, nz) (before normalising)
        nx2, ny2 = nx + a * nzz, ny + b * nzz
        nz2 = nzz
        ang = np.degrees(np.arccos(np.clip(-nz2 / np.maximum(np.sqrt(nx2 ** 2 + ny2 ** 2 + nz2 ** 2), 1e-30), -1, 1)))
        wts = area[down]
        residual = float((ang[kept] * wts[kept]).sum() / wts[kept].sum())
        try:
            sp_before = _spread(_coast_samples(eng, p, lay)[2])
        except ModelError:
            sp_before = None
        before_tilt = list(lay["place"]["tilt"])
        lay["place"]["tilt"] = [a, b]
        try:
            sp_after = _spread(_coast_samples(eng, p, lay)[2])
        except ModelError:
            sp_after = None
        deg = float(np.degrees(np.arctan(np.hypot(a, b))))
        out = {"message": f"levelled {deg:.1f} deg, residual {residual:.1f} deg", "levelled_deg": round(deg, 2), "residual_deg": round(residual, 2), "tilt_rise_per_m": [round(a, 6), round(b, 6)], "previous_tilt": before_tilt,
               "base_faces": int(down.sum()), "base_area_share": round(float(area[down].sum() / area[good].sum()), 3), "coast_height_before": sp_before, "coast_height_after": sp_after}
        if sp_before is None:
            out["coast_note"] = "the mesh's coast could not be read (its edge lies on the map border or it covers almost none of it), so no coast spread is given"
        return out

    return _ok(eng.edit("level_mesh_base", reason, fn))


def trace_edges(eng: Engine, mesh: str, region: list[float] | None = None, space: str = "norm", min_break_deg: float = 25.0, min_length_m: float = 150.0, probe_m: float | None = None, max_lines: int = 40, markup_layer: str | None = None, reason: str | None = None) -> dict:
    """v6 X3: find the lines where a guide mesh's slope changes sharply (cliff tops, plateau rims, knife crests, the foot of a scarp) and PROPOSE them as lines in the Proposals markup layer. Nothing about the terrain changes: the person (or the agent, with their say-so) turns a proposal into a cliff, a ridge or a valley, edits it, or rejects it. It reports breaks in slope, not what they are. region: [x0, y0, x1, y1] in `space` (default: the whole map). min_break_deg: the least change of slope angle across the line (the slope a probe distance behind and ahead of it are compared; 25 default). min_length_m: shorter lines are dropped. probe_m: how far each side the slopes are read (default 3 cells, at least 30 m). Each proposal carries its length, the mean break, the slope angle on its left and right (looking along the line) and its mean height; the longest max_lines are written."""

    p = eng.project
    lay = _mesh(p, mesh)
    Z = G.height_grid(eng, lay)
    mpp, res, ext = p.world["metres_per_pixel"], p.world["resolution"], p.extent_m
    reg = None
    if region is not None:
        if len(region) != 4:
            raise ModelError("region is [x0, y0, x1, y1]")
        (xa, ya), (xb, yb) = _pts(p, [[region[0], region[1]], [region[2], region[3]]], space)
        c0, c1 = sorted((int(np.floor(min(xa, xb) / mpp)), int(np.ceil(max(xa, xb) / mpp)) + 1))
        r0, r1 = sorted((int(np.floor((ext - max(ya, yb)) / mpp)), int(np.ceil((ext - min(ya, yb)) / mpp)) + 1))
        reg = (max(r0, 0), min(r1, res), max(c0, 0), min(c1, res))
    if not np.isfinite(Z).any():
        raise ModelError("the mesh has no data on the map: place it first (align_mesh)")
    out = E.trace(Z, mpp, ext, reg, float(min_break_deg), float(min_length_m), probe_m, int(max_lines))
    lines = out["lines"]

    def fn(proj: Project) -> dict:
        ml = _get_markup_layer(proj, markup_layer, "proposal", current_who(), True)
        ids = []
        for k, ln in enumerate(lines):
            txt = f"edge {k + 1}: {ln['length_m']:.0f} m, slope {ln['slope_left_deg']:.0f} deg left / {ln['slope_right_deg']:.0f} deg right, break {ln['break_deg']:.0f} deg"
            it = normalise_markup_item({"kind": "line", "points": ln["points"], "text": txt, "status": "open", "author": current_who(),
                                        "props": {"from_mesh": lay["name"], "traced_edge": k + 1, "length_m": ln["length_m"], "slope_left_deg": ln["slope_left_deg"], "slope_right_deg": ln["slope_right_deg"], "break_deg": ln["break_deg"], "height_m": ln["height_m"]}})
            ml["items"].append(it)
            ids.append(it["id"])
        return {"markup_layer": ml["name"], "items": ids}

    res_ = _ok(eng.edit("trace_edges", reason or f"proposed {len(lines)} traced edges from {lay['name']}", fn)) if lines else {"markup_layer": None, "items": []}
    return {**res_, "found": out["total"], "written": len(lines), "probe_m": out["probe_m"],
            "lines": [{k: v for k, v in ln.items() if k != "points"} | {"item_id": i} for ln, i in zip(lines, res_.get("items", []))],
            "note": "proposals only: the terrain is unchanged. Turn one into a cliff / ridge / valley (markup_to_layer or draw it with the Line tool), or reject it." if lines else "no breaks that sharp and long: lower min_break_deg or min_length_m"}
