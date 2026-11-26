"""v7.2 D: working from the picture in metres (the design notes-D6): the terrain seen through the solved camera over the picture, the picture
rectified onto the map (stored on the reference layer as an image in metres), shapes from its colours, and a close-up with a metre grid."""

from __future__ import annotations

import hashlib
import io
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from ridgelifter import guide as G
from ridgelifter import refcam as RC
from ridgelifter import render as R
from ridgelifter.engine import Engine, current_who
from ridgelifter.markup_ops import _get_markup_layer
from ridgelifter.model import ModelError, Project, normalise_markup_item, to_world_points
from ridgelifter.reference_base import _ground, _need_solve, _ref, load_image
from ridgelifter.refcam_image import CAMERA_BASES, _raster_wh, rgb_to_lab
from ridgelifter.toolkit import ImageResult, _ok

FIT_WARN_PX = 15.0  # a camera fit worse than this is not trustworthy
STALE_WARN_M = 5.0  # terrain edits that would move picture features on the map by more than this need a new rectify
RECT_MAX = 2000
PRESETS = ("land", "sand", "water")


def _png(arr: np.ndarray, mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr), mode).save(buf, format="PNG")
    return buf.getvalue()


def _fit_warning(sol: dict) -> str | None:
    e = float(sol.get("mean_error_px") or 0.0)
    if e > FIT_WARN_PX:
        return f"the camera fit error is {e:.1f} px (over {FIT_WARN_PX:.0f}): lines will not sit on the picture; check the pairs (get_layer detail=stats) before trusting this view"
    return None


# ---------------------------------------------------------------------------
# D1 the camera view
# ---------------------------------------------------------------------------


def camera_view(eng: Engine, reference: str | None = None, base: str = "hillshade", overlay: float | None = None, size: int = 1024, colour: str = "surface", contour_m: float | None = None, final: bool = False, layer: str | None = None):
    """The terrain seen through the reference's solved camera, with hidden surfaces removed, set against the picture it was solved from. base: hillshade (grey relief), contours (hillshade with a line every contour_m metres of height), outlines (the coast as a bold line over the hillshade; with `overlay` only the line is laid over the picture) or surface (the surface colours). overlay: 0..1 = how much of the terrain is blended over the picture (0.5 half and half), left out = side by side (picture | terrain). Needs a perspective (pinhole) solve. Warns when the camera's fit error is over 15 px: then lines will not sit on the picture."""
    p, ev, fin, _terrain = _ground(eng, final)
    lay = _ref(p, reference or layer)
    sol = _need_solve(lay)
    if not sol.get("camera"):
        raise ModelError("render view 'camera' needs a perspective (pinhole) solve; this reference is a homography (a top-down picture): use view 'picture' after generate kind=rectify, or reference_warp")
    if overlay is not None and not 0.0 <= float(overlay) <= 1.0:
        raise ModelError("overlay must be between 0 (the picture only) and 1 (the terrain only), or left out for side by side")
    if base not in (*CAMERA_BASES, "surface"):
        raise ModelError(f"base must be one of {[*CAMERA_BASES, 'surface']}, got {base!r}")
    arr = load_image(eng, lay)
    cam = RC.Camera.from_dict(sol["camera"])
    mine, cover = RC.render_from_camera(p, ev, cam, size, colour, fin, base=None if base == "surface" else base, contour_m=contour_m)
    H, W = mine.shape[:2]
    pic = np.asarray(Image.fromarray(arr).resize((W, H), Image.LANCZOS)).astype(np.float32)
    m = mine.astype(np.float32)
    if overlay is None:
        out = np.concatenate([pic, np.full((H, 6, 3), 255, np.float32), m], axis=1)
    else:
        a = np.where(cover, float(overlay), 0.0)
        if base == "outlines":
            a = a * (mine == np.array([220, 30, 30], np.uint8)).all(axis=-1)
            a = np.maximum(a, 0.0) if overlay == 0 else np.where(a > 0, np.maximum(a, 0.85), 0.0)
        out = pic * (1 - a[..., None]) + m * a[..., None]
    im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    warns = [w for w in (_fit_warning(sol), _stale_note(eng, lay)) if w]
    info = {"reference": lay["name"], "view": "camera", "base": base, "overlay": overlay, "camera": sol["camera"], "fit_error_px": sol.get("mean_error_px"), "max_error_px": sol.get("max_error_px"),
            "image_size": list(im.size), **({"warnings": warns} if warns else {})}
    return ImageResult(info, _png(np.asarray(im)), "camera_view")


# ---------------------------------------------------------------------------
# D2 rectify
# ---------------------------------------------------------------------------


def _coarse(terrain: RC.Terrain, n: int = 257) -> tuple[np.ndarray, int]:
    step = max(1, int(math.ceil(terrain.res / n)))
    return terrain.h[::step, ::step].astype(np.float32), step


def _depth_buffer(terrain: RC.Terrain, cam: RC.Camera, max_cells: int = 1025) -> np.ndarray:
    """Depth (distance along the view axis) of the nearest terrain in every picture pixel; inf where none."""
    step = max(1, int(math.ceil(terrain.res / max_cells)))
    h = np.maximum(terrain.h[::step, ::step].astype(np.float64), terrain.sea)
    n = h.shape[0]
    cell = terrain.mpp * step
    xs = np.arange(n) * cell
    X, Y = np.meshgrid(xs, (n - 1) * cell - xs)
    uv, z = cam.project(np.stack([X, Y, h], axis=-1).reshape(-1, 3))
    ok = (z > terrain.extent * 0.002).reshape(n, n)
    zbuf = np.full((cam.H, cam.W), np.inf)
    img = np.zeros((cam.H, cam.W, 3))
    _raster_wh(np.ascontiguousarray(uv[:, 0].reshape(n, n)), np.ascontiguousarray(uv[:, 1].reshape(n, n)), np.ascontiguousarray(z.reshape(n, n)), np.ascontiguousarray(ok), np.zeros((n, n, 3)), cam.W, cam.H, zbuf, img)
    return zbuf


def _metres_per_pixel_at(sol: dict, terrain: RC.Terrain, xy: np.ndarray) -> np.ndarray:
    """Picture pixels per metre on the ground at each map point (the least foreshortened direction), to turn a picture error into metres."""
    uv, _ = RC.world_to_img(sol, xy, terrain)
    ux, _ = RC.world_to_img(sol, xy + np.array([10.0, 0.0]), terrain)
    uy, _ = RC.world_to_img(sol, xy + np.array([0.0, 10.0]), terrain)
    return np.maximum(np.hypot(*(ux - uv).T), np.hypot(*(uy - uv).T)) / 10.0


def _errors_m(sol: dict, terrain: RC.Terrain, rows: list[tuple[float, float, float, float, float | None]], corr=None) -> dict:
    """The warp's error at matches (px, py, x, y, height or None): where the camera (plus the smooth correction) puts the map point, against where the picture shows it, in metres on the ground."""
    if not rows:
        return {"n": 0}
    a = np.array([[r[0], r[1]] for r in rows])
    xy = np.array([[r[2], r[3]] for r in rows])
    hts = np.array([np.nan if r[4] is None else r[4] for r in rows])
    z = np.where(np.isnan(hts), terrain.z(xy[:, 0], xy[:, 1]), hts)
    world = np.c_[xy, z]
    if sol.get("camera"):
        uv, _ = RC.Camera.from_dict(sol["camera"]).project(world)
    else:
        uv, _ = RC.world_to_img(sol, xy, terrain)
    if corr is not None:
        uv = uv + corr(xy)
    ppm = np.maximum(_metres_per_pixel_at(sol, terrain, xy), 1e-9)
    e_px = np.hypot(*(uv - a).T)
    e_m = e_px / ppm
    return {"n": int(len(rows)), "mean_m": round(float(e_m.mean()), 2), "max_m": round(float(e_m.max()), 2), "mean_px": round(float(e_px.mean()), 2), "max_px": round(float(e_px.max()), 2)}


def _correction(rows_match: list, sol: dict, terrain: RC.Terrain, ext: float, smoothing: float):
    """A smooth picture-space shift as a function of the map position: a thin-plate spline through the matches' residuals, whose far field is a plane (a low-order extension beyond the matches)."""
    from scipy.interpolate import RBFInterpolator

    pts = np.array([[r[2], r[3]] for r in rows_match]) / ext
    if len(pts) < 3:
        raise ModelError("matches needs at least 3 points [px, py, x, y] to fit a smooth correction")
    z = terrain.z(pts[:, 0] * ext, pts[:, 1] * ext)
    if sol.get("camera"):
        uv0, _ = RC.Camera.from_dict(sol["camera"]).project(np.c_[pts * ext, z])
    else:
        uv0, _ = RC.world_to_img(sol, pts * ext, terrain)
    d = np.array([[r[0], r[1]] for r in rows_match]) - uv0
    try:
        rbf = RBFInterpolator(pts, d, kernel="thin_plate_spline", smoothing=smoothing, degree=1)
    except np.linalg.LinAlgError:
        raise ModelError("the matches are all on one line: they cannot fix a correction over the map") from None
    g = np.linspace(0.0, 1.0, 65)
    GX, GY = np.meshgrid(g, g)
    field = rbf(np.c_[GX.ravel(), GY.ravel()]).reshape(65, 65, 2)

    def corr(xy: np.ndarray) -> np.ndarray:
        q = np.clip(np.asarray(xy, dtype=np.float64) / ext, 0.0, 1.0) * 64.0
        return np.stack([ndimage.map_coordinates(field[..., k], [q[:, 1], q[:, 0]], order=1) for k in range(2)], axis=1)

    return corr


def _rect_sample(sol: dict, arr: np.ndarray, terrain: RC.Terrain, N: int, corr, zbuf: np.ndarray | None) -> tuple[np.ndarray, int]:
    """The picture sampled for every cell of an N x N metre grid over the whole map: RGBA, alpha 0 where the picture does not cover or a nearer hill hides the ground; and the number of hidden cells."""
    ext = terrain.extent
    s = N / ext
    xs = (np.arange(N) + 0.5) / s
    ys = ext - (np.arange(N) + 0.5) / s
    X, Y = np.meshgrid(xs, ys)
    xy = np.c_[X.ravel(), Y.ravel()]
    z = terrain.z(xy[:, 0], xy[:, 1])
    if sol.get("camera"):
        cam = RC.Camera.from_dict(sol["camera"])
        uv, depth = cam.project(np.c_[xy, z])
        front = depth > 0
    else:
        uv, front = RC.world_to_img(sol, xy, terrain)
        depth = None
    if corr is not None:
        uv = uv + corr(xy)
    Hh, Ww = arr.shape[:2]
    u, v = uv[:, 0], uv[:, 1]
    inside = front & (u >= -0.5) & (u <= Ww - 0.5) & (v >= -0.5) & (v <= Hh - 0.5)
    hidden = 0
    if zbuf is not None and depth is not None and inside.any():
        zb = zbuf[np.clip(np.round(v[inside]).astype(int), 0, zbuf.shape[0] - 1), np.clip(np.round(u[inside]).astype(int), 0, zbuf.shape[1] - 1)]
        dd = depth[inside]
        seen = ~np.isfinite(zb) | (dd <= zb + np.maximum(0.006 * dd, 3.0 * terrain.mpp))
        idx = np.nonzero(inside)[0]
        hidden = int((~seen).sum())
        inside[idx[~seen]] = False
    out = np.zeros((N * N, 4), dtype=np.uint8)
    if inside.any():
        for c in range(3):
            out[inside, c] = np.clip(ndimage.map_coordinates(arr[..., c].astype(np.float32), [v[inside], u[inside]], order=1, mode="nearest"), 0, 255).astype(np.uint8)
        out[inside, 3] = 255
    return out.reshape(N, N, 4), hidden


def _merged_terrain(eng: Engine, terrain: RC.Terrain, mesh: str | None) -> RC.Terrain:
    if not mesh:
        return terrain
    lay = eng.project.layer(mesh)
    if lay["type"] != "mesh":
        raise ModelError(f"{lay['name']!r} is not a mesh layer")
    Z = G.height_grid(eng, lay)
    h = np.where(np.isfinite(Z), Z, terrain.h)
    return RC.Terrain(h, terrain.mpp, terrain.sea)


def stale_shift_m(eng: Engine, lay: dict) -> dict | None:
    """How far features of the rectified picture would move on the map if it were rectified again now: the terrain heights changed since it was made, and a perspective picture shows a changed height as a sideways shift. None when there is no rectified picture; a homography picture does not shift."""
    rect = lay.get("rectified")
    if not rect:
        return None
    sol = lay.get("solve")
    if not sol or not sol.get("camera"):
        return {"max_m": 0.0, "p95_m": 0.0}
    path = (eng.root / rect["heights_file"]).resolve()
    if not path.exists():
        return {"max_m": None, "note": "the heights the rectified picture was made on are missing"}
    old = np.load(path)["height"].astype(np.float64)
    _, _, _, terrain = _ground(eng)
    step = max(1, int(math.ceil(terrain.res / 257)))
    new = np.maximum(terrain.h[::step, ::step].astype(np.float64), terrain.sea)
    old = np.maximum(old, terrain.sea)
    if new.shape != old.shape:
        return {"max_m": None, "note": "the map grid changed since the picture was rectified"}
    dz = new - old
    if not np.any(np.abs(dz) > 1e-6):
        return {"max_m": 0.0, "p95_m": 0.0}
    cam = RC.Camera.from_dict(sol["camera"])
    n = new.shape[0]
    cell = terrain.mpp * step
    xs = np.arange(n) * cell
    X, Y = np.meshgrid(xs, (n - 1) * cell - xs)
    uv, depth = cam.project(np.stack([X, Y, old], axis=-1).reshape(-1, 3))
    ok = (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.W) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.H)
    dh = np.hypot(X.ravel() - cam.C[0], Y.ravel() - cam.C[1])
    shift = np.abs(dz.ravel()) * dh / np.maximum(cam.C[2] - np.maximum(old, new).ravel(), 1.0)
    shift = shift[ok]
    if shift.size == 0:
        return {"max_m": 0.0, "p95_m": 0.0}
    return {"max_m": round(float(shift.max()), 1), "p95_m": round(float(np.percentile(shift, 95)), 1)}


def _stale_note(eng: Engine, lay: dict) -> str | None:
    s = stale_shift_m(eng, lay)
    if s and s.get("max_m") and s["max_m"] > STALE_WARN_M:
        return f"the terrain has changed since the picture was rectified enough to move its features by up to {s['max_m']} m on the map (over {STALE_WARN_M:.0f} m): generate kind=rectify again"
    return None


def rectify(eng: Engine, layer: str | None = None, size: int = 1024, matches: list[list[float]] | None = None, space: str = "m", mesh: str | None = None, smoothing: float = 1e-3, reason: str | None = None) -> dict:
    """Warp the reference picture into map metres: every map cell takes the colour where its terrain point appears in the picture (through the solved camera, at the terrain's current height; ground hidden behind a nearer hill is left empty). The result is stored on the reference layer as an image of the whole map (size cells on its long side, at most 2000; alpha 0 where the picture does not cover) and shows in the editor as an underlay (opacity slider); render(view='picture') crops it with a metre grid and derive_shape(op='from_picture') reads shapes from its colours. matches: optional dense matches [[px, py, x, y], ...] (picture pixel, map point in `space`, default metres): a smooth correction (a thin-plate spline, a plane beyond the matches) is fitted to the camera's misses at them and applied. mesh: a guide mesh layer whose surface is used instead of the terrain where it has data (the ground the picture really shows). The reply gives the warp's error at the matches (the pairs when there are none) in metres, how much ground is hidden or uncovered, and warns when the terrain changed since the last rectify enough to move features by more than 5 m."""
    p, ev, fin, terrain0 = _ground(eng)
    lay0 = _ref(p, layer)
    sol = _need_solve(lay0)
    arr = load_image(eng, lay0)
    terrain = _merged_terrain(eng, terrain0, mesh)
    ext = terrain.extent
    N = int(min(max(int(size), 64), RECT_MAX))
    rows_match = None
    if matches:
        mp = np.array(to_world_points([[m[2], m[3]] for m in matches], space, p.extent_m))
        rows_match = [(float(m[0]), float(m[1]), float(mp[i, 0]), float(mp[i, 1]), None) for i, m in enumerate(matches)]
        if len(rows_match) > 1500:
            rows_match = [rows_match[i] for i in np.linspace(0, len(rows_match) - 1, 1500).astype(int)]
    rows_pairs = [(q["img"][0], q["img"][1], q["map"][0], q["map"][1], q["height_m"]) for q in lay0["pairs"] if q["enabled"]]
    corr = _correction(rows_match, sol, terrain, ext, float(smoothing)) if rows_match else None
    where = "matches" if rows_match else "pairs"
    err = _errors_m(sol, terrain, rows_match or rows_pairs, corr)
    err_before = _errors_m(sol, terrain, rows_match, None) if rows_match else None
    zbuf = _depth_buffer(terrain, RC.Camera.from_dict(sol["camera"])) if sol.get("camera") else None
    rgba, hidden = _rect_sample(sol, arr, terrain, N, corr, zbuf)
    covered = float((rgba[..., 3] > 0).mean())
    prev_stale = stale_shift_m(eng, lay0)
    th = ev.keys[-1][:12]
    png = _png(rgba, "RGBA")
    sha = hashlib.sha1(png).hexdigest()[:10]
    rel = f"references/{lay0['id']}_rect_{sha}.png"
    hrel = f"references/_basis/{lay0['id']}_rect_{sha}_h.npz"
    path, hpath = (eng.root / rel).resolve(), (eng.root / hrel).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    hpath.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".tmp.png")
        tmp.write_bytes(png)
        tmp.replace(path)
    coarse, _step = _coarse(terrain0)
    tmp = hpath.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, height=coarse)
    tmp.replace(hpath)
    meta = {"file": rel, "heights_file": hrel, "region_m": [0.0, 0.0, ext, ext], "width": N, "height": N, "m_per_px": round(ext / N, 4), "error": {**err, "at": where}, "model": sol["model"], "terrain_hash": th, "mesh": mesh, "matches": len(rows_match or [])}

    def fn(pp: Project) -> dict:
        l = _ref(pp, lay0["name"])
        l["rectified"] = {**meta, "serial": int((l.get("rectified") or {}).get("serial", 0)) + 1}
        return {}

    done = _ok(eng.edit("rectify", reason or f"rectified {lay0['name']} onto the map", fn))
    warns = []
    if prev_stale and prev_stale.get("max_m") and prev_stale["max_m"] > STALE_WARN_M:
        warns.append(f"the terrain had changed since the last rectify enough to move features by up to {prev_stale['max_m']} m (over {STALE_WARN_M:.0f} m): this one replaces it")
    if err.get("max_m", 0) > 30:
        warns.append(f"the warp misses its {where} by up to {err['max_m']} m: improve the camera (add or fix pairs) or add matches")
    fw = _fit_warning(sol)
    if fw:
        warns.append(fw)
    out = {**done, "reference": lay0["name"], "file": rel, "size_px": [N, N], "m_per_px": meta["m_per_px"], "error_at_" + where: err, "covered_share": round(covered, 3), "hidden_cells": hidden,
           "model": sol["model"], "matches": meta["matches"], "note": "stored on the reference layer; render view=picture crops it with a metre grid, derive_shape op=from_picture reads shapes from it"}
    if err_before is not None:
        out["error_at_matches_before_correction"] = err_before
    if warns:
        out["warnings"] = warns
    return out


def _rect(eng: Engine, lay: dict) -> tuple[dict, np.ndarray]:
    rect = lay.get("rectified")
    if not rect:
        raise ModelError(f"reference {lay['name']!r} has no rectified picture yet: generate(kind='rectify', layer='{lay['name']}')")
    path = (eng.root / rect["file"]).resolve()
    if not eng.access.ok(path) or not path.is_file():
        raise ModelError(f"the rectified picture {rect['file']!r} is missing: generate(kind='rectify', layer='{lay['name']}') again")
    return rect, np.asarray(Image.open(path).convert("RGBA"))


# ---------------------------------------------------------------------------
# D6 the rectified picture with a metre grid
# ---------------------------------------------------------------------------


def _nice_step(span_m: float, target: int = 8) -> float:
    raw = span_m / target
    mag = 10 ** math.floor(math.log10(max(raw, 1e-9)))
    for f in (1, 2, 5, 10):
        if raw <= f * mag:
            return f * mag
    return 10 * mag


def picture_view(eng: Engine, reference: str | None = None, region: list[float] | None = None, space: str = "norm", size: int = 1024, grid: bool = True, layer: str | None = None):
    """A crop of the rectified picture (generate kind=rectify) with a labelled metre grid: x along the bottom, y up the left side, in map metres. region [x0, y0, x1, y1] in `space` (default the whole map); size: the long side in pixels."""
    p = eng.project
    lay = _ref(p, reference or layer)
    rect, rgba = _rect(eng, lay)
    ext = p.extent_m
    if region:
        a = to_world_points([region[:2], region[2:4]], space, ext)
        x0, x1 = sorted((float(a[0][0]), float(a[1][0])))
        y0, y1 = sorted((float(a[0][1]), float(a[1][1])))
    else:
        x0, y0, x1, y1 = 0.0, 0.0, ext, ext
    x0, x1, y0, y1 = max(x0, 0.0), min(x1, ext), max(y0, 0.0), min(y1, ext)
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise ModelError("the region is too small")
    mp = rect["m_per_px"]
    c0, c1 = int(math.floor(x0 / mp)), int(math.ceil(x1 / mp))
    r0, r1 = int(math.floor((ext - y1) / mp)), int(math.ceil((ext - y0) / mp))
    crop = rgba[max(r0, 0):r1, max(c0, 0):c1]
    if crop.size == 0:
        raise ModelError("the region is outside the map")
    bg = np.full((crop.shape[0], crop.shape[1], 3), 48, np.uint8)
    a = crop[..., 3:4] / 255.0
    rgb = (crop[..., :3] * a + bg * (1 - a)).astype(np.uint8)
    s = size / max(x1 - x0, y1 - y0)
    ow, oh = max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s)))
    im = Image.fromarray(rgb).resize((ow, oh), Image.BILINEAR)
    step = _nice_step(max(x1 - x0, y1 - y0))
    if grid:
        d = ImageDraw.Draw(im, "RGBA")
        f = R._font(max(11, ow // 70))
        gx = math.ceil(x0 / step) * step
        while gx <= x1:
            X = (gx - x0) * s
            d.line([(X, 0), (X, oh)], fill=(255, 255, 255, 110), width=1)
            d.text((X + 3, oh - 16), f"{gx:.0f}", fill=(255, 255, 255, 255), font=f, stroke_width=2, stroke_fill=(0, 0, 0, 255))
            gx += step
        gy = math.ceil(y0 / step) * step
        while gy <= y1:
            Y = (y1 - gy) * s
            d.line([(0, Y), (ow, Y)], fill=(255, 255, 255, 110), width=1)
            d.text((3, Y - 14), f"{gy:.0f}", fill=(255, 255, 255, 255), font=f, stroke_width=2, stroke_fill=(0, 0, 0, 255))
            gy += step
    warns = [w for w in (_stale_note(eng, lay),) if w]
    info = {"reference": lay["name"], "view": "picture", "region_m": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)], "grid_step_m": step if grid else None, "m_per_px": round(1.0 / s, 3), "rectified_m_per_px": mp, "image_size": [ow, oh],
            "error": rect.get("error"), **({"warnings": warns} if warns else {})}
    return ImageResult(info, _png(np.asarray(im)), "picture_view")


# ---------------------------------------------------------------------------
# D3 shapes from the picture's colours
# ---------------------------------------------------------------------------


def _preset_mask(name: str, rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float32)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    mx, mn = c.max(axis=-1), c.min(axis=-1)
    v = mx / 255.0
    s = (mx - mn) / np.maximum(mx, 1.0)
    water = (b - r >= 12.0) & (b >= g - 18.0)
    if name == "water":
        return water
    if name == "sand":
        return (~water) & (v > 0.62) & (s > 0.08) & (s < 0.55) & (r >= g - 2.0) & (g >= b - 4.0) & (r - b > 18.0)
    cloud = (v > 0.93) & (s < 0.06)
    return (~water) & (~cloud)


def _outline(mask: np.ndarray) -> tuple[np.ndarray | None, int]:
    """The outer boundary (pixel-corner coordinates x, y down) of a connected mask and the number of holes it has."""
    from shapely import box, union_all

    boxes = []
    for r in range(mask.shape[0]):
        row = mask[r]
        if not row.any():
            continue
        d = np.diff(np.r_[0, row.astype(np.int8), 0])
        for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            boxes.append(box(a, r, b, r + 1))
    if not boxes:
        return None, 0
    g = union_all(boxes)
    if g.geom_type == "MultiPolygon":
        g = max(g.geoms, key=lambda q: q.area)
    return g, len(g.interiors)


def shape_from_picture(eng: Engine, reference: str | None = None, samples: list[list[float]] | None = None, space: str = "norm", preset: str | None = None, tolerance: float = 18.0, min_area_m2: float | None = None, smooth_m: float | None = None, max_pieces: int = 20, text: str = "", markup_layer: str | None = None, reason: str | None = None, layer: str | None = None) -> dict:
    """Outlines, in map metres, of the areas of the rectified picture that match a colour. samples: points [[x, y], ...] in `space` (norm, m, or img = picture pixels of the original) whose colour is wanted (all areas within `tolerance`, CIE Lab distance: 10 tight, 25 loose); or preset: land (anything that is not water), sand, water, for the usual colours of an aerial picture, alone or with samples (then only the pieces that contain a sample are kept). min_area_m2 drops smaller pieces (default 0.2 % of the covered map); smooth_m rounds the outline off (default 1.5 cells of the picture). The outlines are PROPOSED as polygons in 'Proposals (agent)', never put into the terrain: markup_to_layer turns one into a zone or paint. The reply gives each piece's area and the totals. A sample that does not land on the picture is an error naming it and why."""
    p = eng.project
    lay0 = _ref(p, reference or layer)
    rect, rgba = _rect(eng, lay0)
    if preset is not None and preset not in PRESETS:
        raise ModelError(f"preset must be one of {list(PRESETS)}, got {preset!r}")
    if not preset and not samples:
        raise ModelError("give samples [[x, y], ...] (points of the colour wanted) or a preset (land, sand, water)")
    mpp = rect["m_per_px"]
    N = rect["width"]
    ext = rect["region_m"][2]
    cover = rgba[..., 3] > 0
    rgb = rgba[..., :3]
    pix = []
    if samples:
        pts = np.array([[float(q[0]), float(q[1])] for q in samples]).reshape(-1, 2)
        if space == "img":
            sol = _need_solve(lay0)
            _, _, _, terrain = _ground(eng)
            try:
                world = RC.img_to_world_strict(sol, pts, terrain, None, "sample")
            except RC.RefError as e:
                raise ModelError(str(e)) from None
            xy = world[:, :2]
        else:
            xy = np.array(to_world_points(pts.tolist(), space, p.extent_m))
        for i, (x, y) in enumerate(xy):
            col, row = int(math.floor(x / mpp)), int(math.floor((ext - y) / mpp))
            if not (0 <= col < N and 0 <= row < N):
                raise ModelError(f"sample {i + 1} (map {x:.0f}, {y:.0f} m) is outside the map")
            if not cover[row, col]:
                raise ModelError(f"sample {i + 1} (map {x:.0f}, {y:.0f} m) is not covered by the rectified picture (the picture does not reach it, or a nearer hill hides it)")
            pix.append((row, col))
    if preset:
        mask = _preset_mask(preset, rgb)
        cols = None
    else:
        lab = rgb_to_lab(rgb)
        mask = np.zeros(cover.shape, dtype=bool)
        cols = []
        for row, col in pix:
            patch = rgb[max(0, row - 2): row + 3, max(0, col - 2): col + 3].reshape(-1, 3)
            c = np.median(patch, axis=0)
            cols.append([int(v) for v in c])
            ref = rgb_to_lab(c.reshape(1, 1, 3))[0, 0]
            mask |= np.sqrt(((lab - ref) ** 2).sum(axis=-1)) <= tolerance
    mask &= cover
    rr = max(1, int(round(N / 500)))
    mask = ndimage.binary_closing(ndimage.binary_opening(mask, iterations=rr), iterations=rr)
    lbl, nl = ndimage.label(mask)
    if nl == 0:
        raise ModelError("no area of that colour was found" + (": raise tolerance or pick other samples" if samples else ""))
    keep = None
    if preset and pix:
        keep = set()
        for i, (row, col) in enumerate(pix):
            k = int(lbl[row, col])
            if k == 0:
                raise ModelError(f"sample {i + 1} is not inside the {preset} area of the picture")
            keep.add(k)
    areas = ndimage.sum(mask, lbl, index=np.arange(1, nl + 1)) * mpp * mpp
    floor_ = float(min_area_m2) if min_area_m2 is not None else 0.002 * float(cover.sum()) * mpp * mpp
    order = [int(k) + 1 for k in np.argsort(areas)[::-1] if areas[int(k)] >= floor_ and (keep is None or int(k) + 1 in keep)]
    if not order:
        raise ModelError(f"no piece of that colour is as big as min_area_m2 ({floor_:.0f} m2): lower it, or raise the tolerance")
    sm = float(smooth_m) if smooth_m is not None else 1.5 * mpp
    placed = []
    for k in order[:max_pieces]:
        g, holes = _outline(lbl == k)
        if g is None:
            continue
        g = g.buffer(sm / mpp / 2.0).buffer(-sm / mpp / 2.0).simplify(max(sm / mpp / 3.0, 0.3), preserve_topology=True)
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda q: q.area)
        if g.is_empty or g.geom_type != "Polygon":
            continue
        xy = np.array(g.exterior.coords)[:-1]
        world = np.c_[xy[:, 0] * mpp, ext - xy[:, 1] * mpp]
        placed.append((world, float(g.area) * mpp * mpp, holes))
    if not placed:
        raise ModelError("the areas found were too thin to outline")
    col_note = cols[0] if cols and len(cols) == 1 else None

    def fn(pp: Project) -> dict:
        ml = _get_markup_layer(pp, markup_layer, "proposal", current_who(), True)
        items = []
        for k, (w, area, holes) in enumerate(placed):
            lbl_ = (text or (f"{preset} from the picture" if preset else "area of the picture colour")) + (f" ({k + 1})" if len(placed) > 1 else "")
            it = normalise_markup_item({"kind": "polygon", "points": [[float(a), float(b)] for a, b in w], "text": lbl_, "status": "open", "author": current_who(), "props": {"from_reference": lay0["name"], "preset": preset, "tolerance": tolerance, "area_m2": round(area)}})
            ml["items"].append(it)
            items.append({"item_id": it["id"], "vertices": len(w), "area_m2": round(area), "area_km2": round(area / 1e6, 3), "holes_not_kept": holes})
        return {"markup_layer": ml["name"], "pieces": len(items), "area_m2": round(sum(a for _, a, _ in placed)), "area_km2": round(sum(a for _, a, _ in placed) / 1e6, 3), "proposals": items,
                **({"picture_colour_rgb": col_note} if col_note else {}), "preset": preset, "note": "proposals only: nothing in the terrain changed; markup_to_layer builds a zone or paint from one. Holes (lakes inside) are not kept in an outline."}

    out = _ok(eng.edit("from_picture", reason or "proposed outlines from the rectified picture", fn))
    w = _stale_note(eng, lay0)
    if w:
        out["warnings"] = [w]
    if len(order) > max_pieces:
        out["pieces_left_out"] = len(order) - max_pieces
    return out
