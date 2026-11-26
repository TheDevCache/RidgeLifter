# core/rivers.py: copied from ridgelifter/rivers.py + _sample_spline from ridgelifter/stages/structure.py in v6.2 R1 (5.3d section 4); _sample_spline moved in so that nothing needs the v2 structure stage. The v2 original is deleted in R7.
"""the design notes: authored rivers (`FeatureSpec(kind="river")`).

A river is a path (`points`, source -> mouth). Its BED is forced downhill:
the terrain is sampled along the path, the running minimum from source to
mouth is taken (minus `depth_m`), a minimum gradient is enforced, and the
bed is pinned to reach sea level at the coast (or the bed of the river it
`joins`). The valley around the channel is carved with smooth side slopes,
plus an optional extra `valley_depth_m` for canyons.

Carved twice: before erosion (carve_rivers) and again, bed only, after it
(recarve_beds), so erosion cannot dam a river. The channel + banks are
published as layers["river"] (water) and folded into layers["protect"], so
noise, erosion and hills leave them alone.

This is a library module (called from stages/erosion.py and water.py), not
a pipeline stage: carving needs the post-noise terrain, and adding a stage
would renumber everything for no gain.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy import interpolate


def _sample_spline(points: list[tuple[float, float]], res: int, n_samples: int = 400, closed: bool = False):
    """Fit a Catmull-Rom-ish spline through normalised (0..1) control
    points and return (dense_points_px, tangents) in pixel space.
    Falls back to a straight line for <3 points, since scipy's spline
    fitting needs at least a few points to be well-posed.

    closed=True fits a PERIODIC spline: the last point joins the
    first smoothly, with no end caps; needs >= 3 points. The dense samples
    do not repeat the start point."""
    pts = np.array(points, dtype=np.float64) * (res - 1)
    if len(pts) < 2:
        raise ValueError("FeatureSpec needs at least 2 points")
    if closed:
        if len(pts) < 3:
            raise ValueError("a closed feature needs at least 3 points")
        ring = np.vstack([pts, pts[:1]])
        seg = np.hypot(*np.diff(ring, axis=0).T)
        u = np.concatenate([[0], np.cumsum(seg)])
        tck, _ = interpolate.splprep([ring[:, 0], ring[:, 1]], u=u, k=3, s=0, per=True)
        u_dense = np.linspace(u[0], u[-1], n_samples, endpoint=False)
        x_dense, y_dense = interpolate.splev(u_dense, tck)
        dense = np.stack([x_dense, y_dense], axis=1)
        tangents = np.roll(dense, -1, axis=0) - np.roll(dense, 1, axis=0)  # periodic central difference
        norms = np.hypot(tangents[:, 0], tangents[:, 1])
        norms[norms == 0] = 1.0
        return dense, tangents / norms[:, None]
    if len(pts) == 2:
        t = np.linspace(0, 1, n_samples)
        dense = pts[0][None, :] * (1 - t)[:, None] + pts[1][None, :] * t[:, None]
    else:
        # Parametrise by cumulative chord length for a more even spline.
        deltas = np.diff(pts, axis=0)
        seg_len = np.hypot(deltas[:, 0], deltas[:, 1])
        u = np.concatenate([[0], np.cumsum(seg_len)])
        if u[-1] == 0:
            u = np.arange(len(pts), dtype=np.float64)
        k = min(3, len(pts) - 1)
        tck, _ = interpolate.splprep([pts[:, 0], pts[:, 1]], u=u, k=k, s=0)
        u_dense = np.linspace(u[0], u[-1], n_samples)
        x_dense, y_dense = interpolate.splev(u_dense, tck)
        dense = np.stack([x_dense, y_dense], axis=1)

    tangents = np.gradient(dense, axis=0)
    norms = np.hypot(tangents[:, 0], tangents[:, 1])
    norms[norms == 0] = 1.0
    tangents = tangents / norms[:, None]
    return dense, tangents



DEFAULTS = {"width_m": 20.0, "depth_m": 6.0, "valley_width_m": 150.0, "valley_depth_m": 0.0, "min_gradient": 0.002}
BANK_PROTECT_M = 10.0


def river_features(cfg):
    """Enabled river features, ordered so every river comes after the one it joins."""
    groups = {g.name: g for g in cfg.structure.groups}
    rivers = [f for f in cfg.structure.features
              if f.kind == "river" and f.enabled and not (f.group and f.group in groups and not groups[f.group].enabled)]
    by_name = {f.name: f for f in rivers}
    ordered, seen = [], set()

    def visit(f, stack=()):
        if f.name in seen:
            return
        if f.name in stack:
            raise ValueError(f"rivers join in a loop: {' -> '.join(stack + (f.name,))}")
        j = f.params.get("joins")
        if j:
            if j not in by_name:
                raise ValueError(f"river {f.name!r} joins {j!r}, which is not an enabled river")
            visit(by_name[j], stack + (f.name,))
        seen.add(f.name)
        ordered.append(f)

    for f in rivers:
        visit(f)
    return ordered


def _bilinear(h, x, y):
    x0 = np.clip(np.floor(x).astype(int), 0, h.shape[1] - 2)
    y0 = np.clip(np.floor(y).astype(int), 0, h.shape[0] - 2)
    tx, ty = x - x0, y - y0
    return (h[y0, x0] * (1 - tx) * (1 - ty) + h[y0, x0 + 1] * tx * (1 - ty)
            + h[y0 + 1, x0] * (1 - tx) * ty + h[y0 + 1, x0 + 1] * tx * ty)


def _params(f):
    p = {**DEFAULTS, **{k: float(v) for k, v in f.params.items() if k in DEFAULTS}}
    return p


def _bed_profile(h_s, ds_m, depth, gradient, end_target):
    """Non-increasing bed from source to mouth (see module docstring)."""
    n = len(h_s)
    b = np.empty(n)
    b[0] = h_s[0] - depth
    drop = gradient * ds_m
    for i in range(1, n):
        b[i] = min(h_s[i] - depth, b[i - 1] - drop)
    line = end_target + drop * (n - 1 - np.arange(n))  # lowest allowed: reaches end_target at the mouth
    return np.maximum(b, line)


def _carve_one(height, land, f, path_px, bed, width_m, valley_m, valley_depth, mpp, only_bed):
    """Carve one river into `height` (returns the crop slices and the
    channel/bank masks)."""
    res = height.shape[0]
    w2_px = 0.5 * width_m / mpp
    vw_px = valley_m / mpp
    reach = w2_px + vw_px + BANK_PROTECT_M / mpp + 3.0
    x0 = max(0, int(np.floor(path_px[:, 0].min() - reach)))
    x1 = min(res, int(np.ceil(path_px[:, 0].max() + reach)) + 1)
    y0 = max(0, int(np.floor(path_px[:, 1].min() - reach)))
    y1 = min(res, int(np.ceil(path_px[:, 1].max() + reach)) + 1)
    bh, bw = y1 - y0, x1 - x0
    local = path_px - np.array([x0, y0])
    xi = np.clip(np.round(local[:, 0]).astype(int), 0, bw - 1)
    yi = np.clip(np.round(local[:, 1]).astype(int), 0, bh - 1)
    free = np.ones((bh, bw), dtype=bool)
    free[yi, xi] = False
    dist, (ny, nx) = ndimage.distance_transform_edt(free, return_indices=True)
    lut = np.zeros((bh, bw), dtype=np.int32)
    lut[yi, xi] = np.arange(len(path_px), dtype=np.int32)  # later samples win on a shared pixel: fine (monotone bed)
    k = lut[ny, nx]
    bed_px = bed[k].astype(np.float32)
    d_m = (dist * mpp).astype(np.float32)

    reg = height[y0:y1, x0:x1]
    reg_land = land[y0:y1, x0:x1]
    half_w = 0.5 * width_m
    channel = d_m <= half_w
    if only_bed:
        new = np.where(channel & reg_land, np.minimum(reg, bed_px), reg)
    else:
        v_total = max(half_w + valley_m, 1e-6)
        t_all = np.clip(d_m / v_total, 0.0, 1.0)
        base_h = reg - valley_depth * (1.0 - t_all * t_all * (3.0 - 2.0 * t_all))
        u = np.clip((d_m - half_w) / max(valley_m, 1e-6), 0.0, 1.0)
        su = u * u * (3.0 - 2.0 * u)
        carved = np.where(channel, np.minimum(base_h, bed_px), np.minimum(base_h, bed_px + (base_h - bed_px) * su))
        new = np.where(reg_land, np.minimum(reg, carved), reg)
    height[y0:y1, x0:x1] = new
    water = channel & reg_land
    protect = reg_land * (1.0 - np.clip((d_m - half_w) / BANK_PROTECT_M, 0.0, 1.0))
    return (y0, y1, x0, x1), water, protect.astype(np.float32)


JOIN_TOLERANCE_M = 40.0  # default river-join tolerance, metres (params.join_tolerance_m overrides)


def carve_rivers(ctx):
    """Pre-erosion carve. Mutates ctx.height; sets layers["river"] (water)
    and raises layers["protect"] along the channel and banks. Returns the
    list of per-river records (also stored in ctx.meta["rivers"])."""
    cfg = ctx.cfg
    res = cfg.world.resolution
    mpp = cfg.world.metres_per_pixel
    sea = cfg.world.sea_level
    feats = river_features(cfg)
    ctx.meta["rivers"] = []
    if not feats:
        return []
    height = ctx.height
    land = ctx.land_mask
    river_mask = np.zeros((res, res), dtype=bool)
    prot = ctx.layers.get("protect")
    prot = np.zeros((res, res), dtype=np.float16) if prot is None else prot
    records, beds = [], {}
    for f in feats:
        label = f.name or "river"
        if len(f.points) < 2:
            raise ValueError(f"river {label!r} needs at least 2 points (source -> mouth)")
        p = _params(f)
        pts_px = np.array(f.points, dtype=np.float64) * (res - 1)
        length_px = float(np.hypot(*np.diff(pts_px, axis=0).T).sum())
        n_samples = int(max(60, np.ceil(length_px * 1.2)))
        dense, _ = _sample_spline(f.points, res, n_samples=n_samples, closed=False)
        ds_m = length_px * mpp / (n_samples - 1) * (1.0)
        # mouth: on water (sea), or on the river it joins
        mouth = dense[-1]
        joins = f.params.get("joins")
        if joins:
            tgt_path, tgt_bed = beds[joins]
            dd = np.hypot(*(tgt_path - mouth).T)
            j = int(np.argmin(dd))
            # v3 P0 (TEMP 47): the tolerance is in METRES and the distance is to the target
            # polyline itself, so a join that passes in the preview passes at 4033 and back.
            a_, b_ = tgt_path[:-1], tgt_path[1:]
            ab = b_ - a_
            t_ = np.clip(((mouth - a_) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-12), 0.0, 1.0)
            d_line_m = float(np.hypot(*(a_ + ab * t_[:, None] - mouth).T).min()) * mpp
            tol_m = max(float(f.params.get("join_tolerance_m", JOIN_TOLERANCE_M)), float(_params_by_name(feats, joins)["width_m"]))
            if d_line_m > tol_m:
                raise ValueError(f"river {label!r}: its mouth is {d_line_m:.0f} m from the river {joins!r} it should join "
                                 f"(tolerance {tol_m:.0f} m)")
            end_target = float(tgt_bed[j])
        else:
            mx, my = int(round(mouth[0])), int(round(mouth[1]))
            win = ~land[max(0, my - 2):my + 3, max(0, mx - 2):mx + 3]
            if not win.any():
                raise ValueError(f"river {label!r}: its mouth ({f.points[-1][0]:.3f}, {f.points[-1][1]:.3f}) is not on water; "
                                 "end the river in the sea or set params.joins to another river")
            end_target = sea
        h_s = _bilinear(height, dense[:, 0], dense[:, 1]).astype(np.float64)
        bed = _bed_profile(h_s, ds_m, p["depth_m"], p["min_gradient"], end_target)
        beds[f.name] = (dense, bed)
        box, water, protect = _carve_one(height, land, f, dense, bed, p["width_m"], p["valley_width_m"], p["valley_depth_m"], mpp, False)
        y0, y1, x0, x1 = box
        river_mask[y0:y1, x0:x1] |= water
        prot[y0:y1, x0:x1] = np.maximum(prot[y0:y1, x0:x1], protect.astype(np.float16))
        reached = abs(float(bed[-1]) - end_target) < 1.0
        records.append({"name": label, "ok": bool(reached), "source_bed_m": float(bed[0]), "mouth_bed_m": float(bed[-1]),
                        "end_target_m": float(end_target), "mouth_x": float(f.points[-1][0]), "mouth_y": float(f.points[-1][1]),
                        "dense": dense, "bed": bed, "width_m": p["width_m"]})
    ctx.height = height
    ctx.layers["river"] = river_mask.astype(np.float16)
    ctx.layers["protect"] = prot
    ctx.meta["rivers"] = records
    return records


def _params_by_name(feats, name):
    return _params(next(f for f in feats if f.name == name))


def recarve_beds(ctx):
    """Post-erosion: force the channel bed back down to the planned bed
    (bed only; the valley is left as erosion shaped it)."""
    recs = ctx.meta.get("rivers") or []
    if not recs:
        return
    cfg = ctx.cfg
    mpp = cfg.world.metres_per_pixel
    height = ctx.height
    for r in recs:
        _carve_one(height, ctx.land_mask, None, r["dense"], r["bed"], r["width_m"], 1.0, 0.0, mpp, True)
        # Guarantee: the bed along the path never rises (a neighbouring-sample
        # pick at a pixel boundary can leave sub-metre bumps): take the running
        # minimum of the heights at the path's own pixels, source -> mouth.
        res = height.shape[0]
        xi = np.clip(np.round(r["dense"][:, 0]).astype(int), 0, res - 1)
        yi = np.clip(np.round(r["dense"][:, 1]).astype(int), 0, res - 1)
        on_land = ctx.land_mask[yi, xi]
        vals = height[yi, xi].astype(np.float64)
        cm = np.minimum.accumulate(vals)
        height[yi[on_land], xi[on_land]] = np.minimum(vals, cm)[on_land].astype(height.dtype)
    ctx.height = height
