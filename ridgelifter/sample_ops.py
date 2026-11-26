"""Numbers, not pictures: probes, the stack at a point, cross-sections, profiles along a line, a height array of a region, the edge-profile curves."""

from __future__ import annotations

from ridgelifter.vertices import OUTLINE_TYPES
import time

import numpy as np
from ridgelifter.engine import Engine
from ridgelifter.model import ModelError
from ridgelifter.toolkit import _pts
from ridgelifter.log import swallowed
from ridgelifter import render as R
from ridgelifter.toolkit import ImageResult
from ridgelifter.compose import stack_at as _stack_at
from ridgelifter.geom import resolve_shape
from ridgelifter import fills as F, profiles as P, guide as _G
from ridgelifter.model import normalise_profile
import ridgelifter.layers.network as NET
from ridgelifter.layers.network_routes import route_of_link


def _along(pts: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.linspace(0.0, cum[-1], max(int(n), 2))
    return s, np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])


def layer_profile(eng: Engine, layer: str, samples: int = 200) -> dict:
    """The profile strip: height along a layer's own line, before this layer ('before_m': what the layers below give) and after it ('after_m'), in metres above sea level. Island / zone: along its outline (closed); network: along each link; hill: along its long axis through the centre; ridge: use ridge_profile. Returns chains [{label, distance_m, before_m, after_m}]. It shows where this layer raises or lowers the ground along its edge, which is what you check when editing its nodes."""

    p = eng.project
    lay = p.layer(layer)
    ev = eng.evaluation()
    k = p.index_of(lay["id"])
    sea = p.world["sea_level_m"]
    below = ev.results[k - 1].H_after if k > 0 else np.full_like(ev.height, sea)
    after = ev.results[k].H_after
    mpp, res = p.world["metres_per_pixel"], p.world["resolution"]
    lines: list[tuple[str, np.ndarray]] = []
    routes_of: dict[str, dict] = {}
    t = lay["type"]
    if t in OUTLINE_TYPES:
        rs = resolve_shape(p, lay)
        if rs.empty or not rs.rings:
            raise ModelError(f"{lay['name']!r} has no outline yet")
        ring = np.asarray(rs.rings[0][0], dtype=float)
        if not np.allclose(ring[0], ring[-1]):
            ring = np.vstack([ring, ring[:1]])
        lines.append(("outline", ring))
    elif t == "network":
        tang = NET._tangents(lay)
        step = max(p.extent_m / 300.0, 20.0)
        for a, b in lay["links"]:
            rt = route_of_link(lay, a, b)
            routes_of[f"{a}-{b}"] = rt
            lines.append((f"{a}-{b}", np.asarray(NET.link_polyline(lay, a, b, step, tang), dtype=float)))
    elif t == "hill":
        el, _ = F.hill_effective(lay)
        a_ = lay["radius_m"] * np.sqrt(el)
        rot = np.radians(lay["rotation_deg"])
        d = np.array([np.sin(rot), np.cos(rot)])
        c = np.asarray(lay["center"], dtype=float)
        lines.append(("long axis", np.array([c - d * a_ * 1.2, c + d * a_ * 1.2])))
    else:
        raise ModelError(f"no profile for a {t} layer (ridges: ridge_profile)")
    out = []
    for label, pts in lines:
        if len(pts) < 2:
            continue
        s, x, y = _along(pts, samples)
        cc = np.clip(np.rint(x / mpp).astype(int), 0, res - 1)
        rr = np.clip(np.rint((p.extent_m - y) / mpp).astype(int), 0, res - 1)
        rt = routes_of.get(label)
        out.append({"label": label, **({"route": rt["name"], "route_id": rt["id"]} if rt else {}), "distance_m": [round(float(v), 1) for v in s], "before_m": [round(float(v - sea), 1) for v in below[rr, cc]], "after_m": [round(float(v - sea), 1) for v in after[rr, cc]]})
    return {"chains": out}


def profile_curve(eng: Engine, profile: dict | str, coast: bool = False, width_m: float | None = None, drop_m: float = 100.0, top_m: float = 40.0, samples: int = 61) -> dict:
    """The cross-section of one edge profile, for the profile picker. Zone profile: points [[metres_out, height_m]] from the top of the slope (height = drop_m) down to the foot (0), over the profile's run (width_m, default 200). A cliff's shape depends on drop_m. Coast profile (coast=true): points [[metres_seaward, height_m]] with negative metres inland, for an island whose top is top_m above sea level (sea level = 0)."""

    prof = normalise_profile(profile, "profile.", coast)
    if coast:
        sw = float(prof.get("shelf_width_m", 800.0))
        inland = float(prof.get("shore_ramp_m", 0.0)) if prof["type"] != "cliff_beach" else float(prof["beach_width_m"]) + 300.0
        inland = max(inland, 200.0) * 1.2
        seaward = 4.0 * sw + 400.0
        xs = np.linspace(-inland, seaward, samples)
        s_in, d_out = np.maximum(-xs, 0.0), np.maximum(xs, 0.0)
        top = np.full(xs.shape, top_m, dtype=np.float32)
        h = P.coast_height(prof, s_in.astype(np.float32), d_out.astype(np.float32), top, 0.0, None)
        return {"coast": True, "type": prof["type"], "points": [[round(float(a), 2), round(float(b), 2)] for a, b in zip(xs, h)]}
    w = float(width_m or prof.get("width_m") or 200.0)
    xs = np.linspace(0.0, w * 1.05, samples)
    alpha = P.zone_alpha(prof, xs.astype(np.float32), np.full(xs.shape, drop_m, dtype=np.float32), w)
    return {"coast": False, "type": prof["type"], "width_m": w, "drop_m": drop_m, "points": [[round(float(a), 2), round(float(b) * drop_m, 2)] for a, b in zip(xs, alpha)]}


def _guide_line(eng: Engine, a, b, n: int):
    """The first visible guide mesh's heights (m above sea, null = no data) along a line, or None."""

    p = eng.project
    lay = next((x for x in p.layers if x["type"] == "mesh" and x["visible"] and x["source"] is not None), None)
    if lay is None:
        return None
    try:
        Z = _G.height_grid(eng, lay)
    except ModelError:
        return None
    t = np.linspace(0.0, 1.0, max(int(n), 2))
    mpp, res = p.world["metres_per_pixel"], p.world["resolution"]
    cc = np.clip(np.rint((a[0] + (b[0] - a[0]) * t) / mpp).astype(int), 0, res - 1)
    rr = np.clip(np.rint((p.extent_m - (a[1] + (b[1] - a[1]) * t)) / mpp).astype(int), 0, res - 1)
    v = Z[rr, cc] - p.world["sea_level_m"]
    return {"layer": lay["name"], "mesh_m": [None if not np.isfinite(x) else round(float(x), 1) for x in v]}


def _guide_strip(eng: Engine, png: bytes, a, b, g: dict, final: bool) -> bytes:
    """Append a panel to the cross-section picture: the build's profile (solid) and the guide mesh's (dotted), on one true-scale height axis."""
    import io

    from PIL import Image, ImageDraw

    p = eng.project
    n = len(g["mesh_m"])
    t = np.linspace(0.0, 1.0, n)
    mpp, res = p.world["metres_per_pixel"], p.world["resolution"]
    H = eng.finished().height if final else eng.evaluation().height
    cc = np.clip(np.rint((a[0] + (b[0] - a[0]) * t) / mpp).astype(int), 0, res - 1)
    rr = np.clip(np.rint((p.extent_m - (a[1] + (b[1] - a[1]) * t)) / mpp).astype(int), 0, res - 1)
    ground = H[rr, cc] - p.world["sea_level_m"]
    mesh = np.array([np.nan if v is None else v for v in g["mesh_m"]], dtype=float)
    top = float(np.nanmax(np.concatenate([ground, mesh[np.isfinite(mesh)]]))) if np.isfinite(mesh).any() else float(ground.max())
    bot = float(min(0.0, ground.min(), np.nanmin(mesh) if np.isfinite(mesh).any() else 0.0))
    top = max(top, bot + 1.0)
    base = Image.open(io.BytesIO(png)).convert("RGB")
    W, hh = base.size[0], 170
    pad = 40
    strip = Image.new("RGB", (W, hh), (21, 24, 29))
    dr = ImageDraw.Draw(strip)
    X = lambda i: pad + (W - 2 * pad) * i / max(n - 1, 1)  # noqa: E731
    Y = lambda v: hh - 22 - (hh - 44) * (v - bot) / (top - bot)  # noqa: E731
    dr.line([(pad, Y(0.0)), (W - pad, Y(0.0))], fill=(59, 110, 168))  # sea level
    dr.line([(X(i), Y(float(ground[i]))) for i in range(n)], fill=(255, 207, 74), width=2)
    seg = []
    for i in range(n):
        if np.isfinite(mesh[i]):
            seg.append((X(i), Y(float(mesh[i]))))
        else:
            seg = []
        if len(seg) >= 2 and (i // 3) % 2 == 0:
            dr.line(seg[-2:], fill=(159, 196, 255), width=2)
    dr.text((pad, 4), f"build (solid) and guide mesh '{g['layer']}' (dotted), metres above sea level: {bot:.0f} to {top:.0f} m, true scale per metre of height", fill=(190, 200, 210))
    out = Image.new("RGB", (W, base.size[1] + hh))
    out.paste(base, (0, 0))
    out.paste(strip, (0, base.size[1]))
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def _rivers_along(ev, rr: np.ndarray, cc: np.ndarray) -> dict:
    """For every network layer: the water surface along the section (null where the river is not), the ground the layer left, and how much it cut or filled there (positive = cut)."""
    out = {}
    for k, r in enumerate(ev.results):
        if r.kind != "network" or r.crop is None or "level" not in r.extras:
            continue
        r0, r1, c0, c1 = r.crop
        before = ev.results[k - 1].H_after if k > 0 else None
        inside = (rr >= r0) & (rr < r1) & (cc >= c0) & (cc < c1)
        lv = np.full(len(rr), np.nan)
        lv[inside] = r.extras["level"][rr[inside] - r0, cc[inside] - c0]
        after = r.H_after[rr, cc].astype(np.float64)
        carve = (before[rr, cc].astype(np.float64) - after) if before is not None else np.zeros(len(rr))
        if not (np.isfinite(lv).any() or np.abs(carve).max() > 0.05):
            continue
        out[r.name] = {"water_m": [None if not np.isfinite(v) else round(float(v), 2) for v in lv], "ground_after_m": [round(float(v), 2) for v in after], "carve_m": [round(float(v), 2) for v in carve]}
    return out


def cross_section(eng: Engine, p0: list[float], p1: list[float], space: str = "norm", samples: int = 800, final: bool = False, output: str = "image", mode: str = "full"):
    """Height profile along a straight line from p0 to p1 (each [x, y] in `space`): a true-scale 1:1 panel and an exaggerated one, with max slope and where it is. The way to check a cliff angle, a ramp, or a river's cross-section (data: `layers_after` has every layer that changes the height, and `rivers` the water surface, the ground and the carve of each river the line crosses). final: on the finished result. output="data" returns arrays instead of a picture (distance, ground height, and the running height after each layer; the guide mesh joins them in v5 W2). mode="ground" (with output="data") leaves out the per-layer arrays: just distance and ground (and the guide mesh), a fraction of the size."""
    p = eng.project
    a, b = _pts(p, [p0, p1], space)
    if output == "data":
        #: numbers instead of a picture: distance along the line, the ground, and the running height after every terrain layer
        ev = eng.evaluation()
        n = max(int(samples), 2)
        t = np.linspace(0.0, 1.0, n)
        xs, ys = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
        mpp = p.world["metres_per_pixel"]
        res = p.world["resolution"]
        cc = np.clip(np.rint(xs / mpp).astype(int), 0, res - 1)
        rr = np.clip(np.rint((p.extent_m - ys) / mpp).astype(int), 0, res - 1)
        # v7.2 A7: every layer that changes the height has its running height here (rivers, lines, dunes, relief, base, land, shore too), and a river has its water and its carve
        layers = {} if mode == "ground" else {r.name: [round(float(v), 2) for v in r.H_after[rr, cc]] for r in ev.results if r.kind not in ("paint", "markup", "reference", "mesh", "partition")}
        rivers = {} if mode == "ground" else _rivers_along(ev, rr, cc)
        gl = _guide_line(eng, a, b, n)
        return {**({"guide_mesh": gl} if gl is not None else {}), "space": "m", "from_m": a, "to_m": b, "length_m": round(float(np.hypot(b[0] - a[0], b[1] - a[1])), 1), "distance_m": [round(float(d), 2) for d in t * np.hypot(b[0] - a[0], b[1] - a[1])], "ground_m": [round(float(v), 2) for v in ev.height[rr, cc]], **({} if mode == "ground" else {"layers_after": layers, **({"rivers": rivers} if rivers else {})})}
    png, stats = R.cross_section(p, eng.evaluation(), a, b, samples, eng.finished() if final else None)
    g = _guide_line(eng, a, b, 400)
    if g is not None:
        if isinstance(stats, dict):
            stats = {**stats, "guide_mesh": g}
        try:
            png = _guide_strip(eng, png, a, b, g, final)  # a panel under the picture: the build (solid) and the mesh (dotted), to the same scale
        except Exception:  # noqa: BLE001 - the picture is still good without the panel
            swallowed("cross_section", "the guide strip could not be drawn")
    return ImageResult(stats, png, "cross_section")


def probe(eng: Engine, points: list[list[float]], space: str = "norm", final: bool = False) -> list[dict]:
    """Numbers at points ([x, y] in `space`): ground height, slope, aspect, whether it is land, and the surface type. final: on the finished result."""
    p = eng.project
    return R.probe(p, eng.evaluation(), _pts(p, points, space), eng.finished() if final else None)


def stack_at(eng: Engine, x: float, y: float, space: str = "norm", all: bool = False) -> dict:  # noqa: A002
    """Explain one point: each layer's contribution there (height before, the layer's target, its alpha weight, height after) and which layer won. The answer to 'why is the ground this high here?'. Lists only the visible layers that changed the height there; all=true lists every layer."""
    p = eng.project
    (xm, ym), = _pts(p, [[x, y]], space)
    return _stack_at(p, eng.evaluation(), xm, ym, only_changed=not all)


REGION_MAX_CELLS = 10000  # about 60 KB as JSON: an exact window of cells is refused above this


def _window(name: str, v) -> list[int] | None:
    """rows / cols: None, or [from, to) as two whole numbers (a clear error otherwise)."""
    if v is None:
        return None
    if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and float(x) == int(x) for x in v)):
        raise ModelError(f"{name} is [from, to): two whole numbers (cells of the region, row 0 = its north edge), got {v!r}")
    return [int(v[0]), int(v[1])]


def height_region(eng: Engine, region: list[float] | None = None, space: str | None = None, size: int = 48, final: bool = False, rows: list[int] | None = None, cols: list[int] | None = None, file: bool = False) -> dict:
    """The height field of a part of the map, as numbers in the reply (metres above the project's zero, row 0 = north), with stats. region: [x0, y0, x1, y1] in `space` (default: the whole map). size: the longest side of the array in cells at most (default 48; the field is averaged down to that, never up). rows / cols: [from, to) in the region's own cells at the map's grid (row 0 = the region's north edge): the exact cells of that window instead of the averaged array (at most 10000 cells). final: the finished result instead of the composition. The reply carries `step` (cells per array cell), the world rectangle the array covers and the pixel size in metres, so heights can be put back on the map. For a whole-map array of more cells, ask for windows (rows / cols), file=true or export. file: true writes the cells themselves (the whole region at the editing resolution, or the rows / cols window; no averaging, no size cap) to out/samples/<name>.npy (float32 metres, row 0 = north) and the reply gives the path, shape, cell size, datum and stats instead of the numbers."""
    p = eng.project
    ev_h = eng.finished().height if final else eng.evaluation().height
    res = p.world["resolution"]
    mpp = p.world["metres_per_pixel"]
    ext = p.extent_m
    if region is None:
        x0, y0, x1, y1 = 0.0, 0.0, ext, ext
    else:
        (xa, ya), (xb, yb) = _pts(p, [[region[0], region[1]], [region[2], region[3]]], space or "norm")
        x0, x1, y0, y1 = min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb)
    c0, c1 = max(int(np.floor(x0 / mpp)), 0), min(int(np.ceil(x1 / mpp)) + 1, res)
    r0, r1 = max(int(np.floor((ext - y1) / mpp)), 0), min(int(np.ceil((ext - y0) / mpp)) + 1, res)
    if c1 - c0 < 2 or r1 - r0 < 2:
        raise ModelError("the region is outside the map or smaller than two pixels")
    full = np.ascontiguousarray(ev_h[r0:r1, c0:c1], dtype=np.float32)
    a, step, decimals = full, 1, 2
    rows, cols = _window("rows", rows), _window("cols", cols)
    if rows is not None or cols is not None:
        ra, rb = (rows or [0, full.shape[0]])
        ca, cb = (cols or [0, full.shape[1]])
        if not (0 <= ra < rb <= full.shape[0] and 0 <= ca < cb <= full.shape[1]):
            raise ModelError(f"rows and cols are [from, to) inside the region's {full.shape[0]} rows x {full.shape[1]} columns, got rows {rows} cols {cols}")
        if (rb - ra) * (cb - ca) > REGION_MAX_CELLS and not file:
            raise ModelError(f"a window of {(rb - ra) * (cb - ca)} cells is over the {REGION_MAX_CELLS} a reply holds (about {int(REGION_MAX_CELLS ** 0.5)} x {int(REGION_MAX_CELLS ** 0.5)}); ask for a smaller window")
        a = full[ra:rb, ca:cb]
        r0, c0 = r0 + ra, c0 + ca
        r1, c1 = r0 + a.shape[0], c0 + a.shape[1]
    elif not file:
        size = max(2, min(int(size), int(REGION_MAX_CELLS ** 0.5)))
        if max(a.shape) > size:
            step = int(np.ceil(max(a.shape) / float(size)))
            h2, w2 = (a.shape[0] // step) * step, (a.shape[1] // step) * step
            a = a[:h2, :w2].reshape(h2 // step, step, w2 // step, step).mean(axis=(1, 3)).astype(np.float32)
        decimals = 1
    sea = p.world["sea_level_m"]
    land = (full > sea) if p.world["sea"] else np.ones(full.shape, dtype=bool)
    out = {"ok": True, "shape": [int(a.shape[0]), int(a.shape[1])], "step": step, "pixel_m": round(mpp * step, 3), "sea_level_m": sea,
           "world_rect_m": [round(c0 * mpp, 2), round(ext - (r0 + a.shape[0] * step - 1) * mpp, 2), round((c0 + a.shape[1] * step - 1) * mpp, 2), round(ext - r0 * mpp, 2)],
           "final": bool(final), "region_cells": [int(full.shape[0]), int(full.shape[1])], "min_m": round(float(full.min()), 2), "max_m": round(float(full.max()), 2), "mean_m": round(float(full.mean()), 2),
           "land_fraction": round(float(land.mean()), 4)}
    if file:
        dst = eng.root / "out" / "samples"
        dst.mkdir(parents=True, exist_ok=True)
        name = f"heights_{time.strftime('%Y%m%d_%H%M%S')}_{a.shape[0]}x{a.shape[1]}{'_final' if final else ''}.npy"
        np.save(dst / name, np.ascontiguousarray(a, dtype=np.float32))
        out.update({"file": str(dst / name), "dtype": "float32", "row0": "north", "datum": f"metres above the project's zero; sea level is {sea:g} m", "window_min_m": round(float(a.min()), 2), "window_max_m": round(float(a.max()), 2), "window_mean_m": round(float(a.mean()), 2)})
        return out
    out["heights_m"] = np.round(a.astype(np.float64), decimals).tolist()
    return out
