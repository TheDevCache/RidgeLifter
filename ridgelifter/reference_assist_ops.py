"""The reference tools that read the picture: warped view, comparison, segmentation, edge snapping, measuring (the design notes: split out of reference_ops.py)."""

from __future__ import annotations

import io
from ridgelifter.vertices import OUTLINE_TYPES
import numpy as np
from PIL import Image, ImageDraw
from ridgelifter import refcam as RC
from ridgelifter import render as R
from ridgelifter.engine import Engine, current_who
from ridgelifter.model import ModelError, Project, to_world_points
from ridgelifter.toolkit import ImageResult, _ok
from ridgelifter.reference_base import _ground, _need_solve, _overlay_terrain, _ref, load_image
from ridgelifter.markup_ops import _get_markup_layer
from ridgelifter.model import normalise_markup_item


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr[..., :3] if arr.shape[2] == 4 else arr)).save(buf, format="PNG")
    return buf.getvalue()


def _label(im: Image.Image, text: str) -> Image.Image:
    d = ImageDraw.Draw(im, "RGBA")
    f = R._font(max(12, im.size[0] // 55))
    d.text((8, 6), text, fill=(255, 255, 255, 255), font=f, stroke_width=2, stroke_fill=(0, 0, 0, 255))
    return im


def _pair_markers(im: Image.Image, lay: dict, px) -> None:
    d = ImageDraw.Draw(im, "RGBA")
    f = R._font(max(11, im.size[0] // 70))
    r = max(5, im.size[0] // 120)
    for i, q in enumerate(lay["pairs"]):
        x, y = px(q)
        col = (60, 220, 120, 255) if q["enabled"] else (160, 160, 160, 255)
        d.ellipse([x - r, y - r, x + r, y + r], outline=col, width=2)
        d.text((x + r + 2, y - r), str(i + 1), fill=(255, 255, 255, 255), font=f, stroke_width=2, stroke_fill=(0, 0, 0, 255))


def reference_warp(eng: Engine, layer: str | None = None, size: int = 1024, region: list[float] | None = None, space: str = "norm", opacity: float | None = None, base: str = "hillshade", pairs: bool = True, final: bool = False):
    """The reference picture draped onto the map: a top-down picture of the solved reference blended over the terrain (`base` hillshade, surface, height...), with the pairs' map points numbered. For a perspective photo every map cell takes the colour where its terrain point appears in the photo, so a hill lands where it is (cells hidden behind a nearer hill are not removed). opacity default: the layer's. region [x0, y0, x1, y1] in `space` zooms in. Use it to see whether the terrain agrees with the picture; compare_reference does the same from the picture's own viewpoint."""
    p, ev, fin, terrain = _ground(eng, final)
    lay = _ref(p, layer)
    sol = _need_solve(lay)
    arr = load_image(eng, lay)
    reg = None
    if region:
        a = to_world_points([region[:2], region[2:4]], space, p.extent_m)
        reg = (a[0][0], a[0][1], a[1][0], a[1][1])
    png, info = R.render_view(p, ev, base, reg, size, False, False, True, None, 2.0, None, None, fin, False)
    baseim = Image.open(io.BytesIO(png)).convert("RGB")
    wterrain, basis_used = (terrain, "live") if final else _overlay_terrain(eng, lay, terrain)
    rgba, wreg = RC.warp_to_map(sol, arr, wterrain, tuple(info["region_m"]), max(baseim.size))
    w = Image.fromarray(rgba, "RGBA").resize(baseim.size, Image.BILINEAR)
    a = float(lay["opacity"] if opacity is None else opacity)
    wa = np.asarray(w).astype(np.float32)
    alpha = (wa[..., 3:4] / 255.0) * a
    out = np.asarray(baseim).astype(np.float32) * (1 - alpha) + wa[..., :3] * alpha
    im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    x0, y0, x1, y1 = info["region_m"]
    if pairs:
        sx, sy = im.size[0] / (x1 - x0), im.size[1] / (y1 - y0)
        _pair_markers(im, lay, lambda q: ((q["map"][0] - x0) * sx, (y1 - q["map"][1]) * sy))
    info = {**info, "reference": lay["name"], "overlay_basis": basis_used, "model": sol["model"], "opacity": a, "mean_error_px": sol["mean_error_px"], "note": "picture draped on the map; the pairs' map points are numbered"}
    return ImageResult(info, _png(np.asarray(im)), "reference_warp")


def compare_reference(eng: Engine, layer: str | None = None, view: str = "3d", mode: str = "side_by_side", alpha: float = 0.5, size: int = 1100, colour: str = "surface", final: bool = False):
    """Put the terrain next to (or over) the reference. view '3d' renders the terrain from the solved camera (a perspective photo: same position, heading, pitch, field of view) at the picture's size; a top-down reference (or view 'hillshade' / 'surface' / 'height') compares on the map instead. mode: 'side_by_side' (picture | terrain), 'blend' (cross-fade with `alpha` = share of the picture), 'split' (left half picture, right half terrain: edges should continue across the seam), 'difference'. The honest way to check a camera solve, and to see what is still different from the picture."""
    p, ev, fin, terrain = _ground(eng, final)
    lay = _ref(p, layer)
    sol = _need_solve(lay)
    arr = load_image(eng, lay)
    info: dict = {"reference": lay["name"], "model": sol["model"], "mode": mode}
    if view == "3d":
        if not sol.get("camera"):
            raise ModelError("view '3d' needs a perspective (pinhole) solve; this reference is a homography: use view 'hillshade' to compare on the map")
        cam = RC.Camera.from_dict(sol["camera"])
        mine, cover = RC.render_from_camera(p, ev, cam, size, colour, fin)
        H, W = mine.shape[:2]
        ref = np.asarray(Image.fromarray(arr).resize((W, H), Image.LANCZOS))
        info["camera"] = sol["camera"]
    else:
        png, i2 = R.render_view(p, ev, view, None, size, False, False, False, None, 2.0, None, None, fin, False)
        mine_im = Image.open(io.BytesIO(png)).convert("RGB")
        rgba, _ = RC.warp_to_map(sol, arr, terrain, tuple(i2["region_m"]), max(mine_im.size))
        w = Image.fromarray(rgba, "RGBA").resize(mine_im.size, Image.BILINEAR)
        mine = np.asarray(mine_im)
        wa = np.asarray(w)
        ref = np.where(wa[..., 3:4] > 0, wa[..., :3], np.array([40, 40, 40], dtype=np.uint8))
        H, W = mine.shape[:2]
        info.update({"region_m": i2["region_m"]})
    if mode == "side_by_side":
        out = np.concatenate([ref, np.full((H, 6, 3), 255, np.uint8), mine], axis=1)
    elif mode == "blend":
        out = np.clip(ref.astype(np.float32) * alpha + mine.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)
    elif mode == "split":
        out = mine.copy()
        out[:, : W // 2] = ref[:, : W // 2]
        out[:, W // 2 - 1: W // 2 + 1] = 255
    elif mode == "difference":
        d = np.abs(ref.astype(np.int16) - mine.astype(np.int16)).sum(axis=2)
        d = np.clip(d / 3.0 * 2.0, 0, 255).astype(np.uint8)
        out = np.stack([d, d // 2, 255 - d], axis=2).astype(np.uint8)
    else:
        raise ModelError("mode must be side_by_side, blend, split or difference")
    im = Image.fromarray(out)
    if mode == "side_by_side":
        _label(im, "picture")
        d = ImageDraw.Draw(im)
        d.text((W + 14, 6), "terrain", fill=(255, 255, 255), font=R._font(max(12, im.size[0] // 55)), stroke_width=2, stroke_fill=(0, 0, 0))
    info["image_size"] = list(im.size)
    return ImageResult(info, _png(np.asarray(im)), "reference_compare")


def _proposal_layer(p: Project, name: str | None):
    return _get_markup_layer(p, name, "proposal", current_who(), True)


def _edge_shift(sol: dict, terrain: RC.Terrain, E: np.ndarray, world_pts: np.ndarray, max_m: float, im_wh: tuple[int, int]) -> list[dict]:
    uv, front = RC.world_to_img(sol, world_pts, terrain)
    uv2, _ = RC.world_to_img(sol, world_pts + np.array([50.0, 0.0]), terrain)
    uv3, _ = RC.world_to_img(sol, world_pts + np.array([0.0, 50.0]), terrain)
    ppm = np.minimum(np.hypot(*(uv2 - uv).T), np.hypot(*(uv3 - uv).T)) / 50.0  # picture pixels per metre along the most foreshortened ground direction
    Hh, Ww = E.shape
    out = []
    z = terrain.z(world_pts[:, 0], world_pts[:, 1])
    for i, (u, v) in enumerate(uv):
        if not front[i] or not (0 <= u < Ww and 0 <= v < Hh) or ppm[i] <= 1e-6:
            out.append({"ok": False})
            continue
        r = int(max(2, min(max_m * ppm[i], max(Ww, Hh) / 8)))
        x0, x1, y0, y1 = max(0, int(u) - r), min(Ww, int(u) + r + 1), max(0, int(v) - r), min(Hh, int(v) + r + 1)
        win = E[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx - u, yy - v)
        score = win * np.clip(1 - d / (r + 1), 0, 1) ** 0.5
        k = np.unravel_index(int(np.argmax(score)), score.shape)
        pu, pv = float(xx[k]), float(yy[k])
        h = np.array([z[i]])
        w2, ok2 = RC.img_to_world(sol, np.array([[pu, pv]]), terrain, h)
        if not ok2[0]:
            out.append({"ok": False})
            continue
        shift = float(np.hypot(w2[0, 0] - world_pts[i, 0], w2[0, 1] - world_pts[i, 1]))
        if shift > max_m * 1.05:
            out.append({"ok": False, "note": f"the nearest edge is {shift:.0f} m away (more than max_m)"})
            continue
        out.append({"ok": True, "to": [float(w2[0, 0]), float(w2[0, 1])], "shift_m": round(shift, 1), "edge": round(float(win[k]), 3), "search_m": round(r / ppm[i], 1)})
    return out


def snap_to_reference_edge(eng: Engine, target: str, vertices: list[int] | None = None, layer: str | None = None, max_m: float = 60.0, markup_layer: str | None = None, reason: str | None = None) -> dict:
    """Where would the outline of layer `target` (a zone, island, paint polygon or network) move to follow the strongest picture edges near it? Each vertex (or only `vertices`, 0-based indices) looks within `max_m` metres of itself for the strongest edge in the reference picture and is PROPOSED there: the target layer is NOT changed. The proposal is drawn as markup in 'Proposals (agent)' and every vertex's shift is returned, so a vertex that wants to jump far (a different edge) is easy to spot; apply the ones you trust with update_layer. Needs a solved reference."""
    p0 = eng.project
    lay = _ref(p0, layer)
    sol = _need_solve(lay)
    arr = load_image(eng, lay)
    tl = p0.layer(target)
    if tl["type"] in OUTLINE_TYPES:
        if tl["shape"]["kind"] in ("derived", "cell") or len(tl["shape"].get("points", [])) < 2:
            raise ModelError(f"layer {tl['name']!r} has no editable outline of its own to snap")
        pts = np.array(tl["shape"]["points"], dtype=np.float64)
        kind = "polygon"
    elif tl["type"] == "network":
        pts = np.array([[n["x"], n["y"]] for n in tl["nodes"]], dtype=np.float64)
        kind = "line"
    else:
        raise ModelError("snap_to_reference_edge works on layers with an outline (island, zone, paint, dunes, relief, land) and network layers")
    idx = list(range(len(pts))) if vertices is None else [int(i) for i in vertices]
    if any(not 0 <= i < len(pts) for i in idx):
        raise ModelError(f"vertices must be 0..{len(pts) - 1}")
    _, _, _, terrain = _ground(eng)
    E = RC.edge_strength(arr)
    res = _edge_shift(sol, terrain, E, pts[idx], max_m, (arr.shape[1], arr.shape[0]))
    prop = pts.copy()
    rows = []
    for j, i in enumerate(idx):
        r = res[j]
        if r.get("ok"):
            prop[i] = r["to"]
        rows.append({"vertex": i, "from": [round(float(pts[i, 0]), 1), round(float(pts[i, 1]), 1)], **({"to": [round(r["to"][0], 1), round(r["to"][1], 1)], "shift_m": r["shift_m"], "edge_strength": r["edge"]} if r.get("ok") else {"note": r.get("note", "not in the picture")})})
    moved = [r["shift_m"] for r in res if r.get("ok")]

    def fn(p: Project) -> dict:
        ml = _proposal_layer(p, markup_layer)
        it = normalise_markup_item({"kind": kind, "points": [[float(a), float(b)] for a, b in prop], "text": f"snap proposal for {tl['name']}", "status": "open", "author": current_who(), "props": {"from_reference": lay["name"], "target": tl["id"], "max_m": max_m}})
        ml["items"].append(it)
        return {"markup_layer": ml["name"], "item_id": it["id"]}

    out = _ok(eng.edit("snap_to_reference_edge", reason or f"proposed an edge snap for {tl['name']}", fn))
    out.update({"target": tl["name"], "vertices": rows, "largest_shift_m": max(moved) if moved else 0.0, "mean_shift_m": round(float(np.mean(moved)), 1) if moved else 0.0, "note": "proposal only: the layer is unchanged; update_layer applies chosen vertices"})
    return out


def measure_reference(eng: Engine, shapes: list[dict], layer: str | None = None, space: str = "img") -> dict:
    """Measure things in the picture in metres on the map. shapes: [{"kind": "line" | "polygon", "points": [[x, y], ...], "label": ""}, ...] in `space` ('img' = picture pixels, the default; or 'norm' / 'm' on the map). Lines give horizontal length, length along the ground (the terrain's slope included), start/end heights and the rise; polygons give area, perimeter, extent (width x depth) and the long/short ratio. Picture points are mapped to the ground through the solved reference; a point in the sky, outside the picture or off the map is an error that names it and says why, never skipped."""
    p = eng.project
    lay = _ref(p, layer)
    sol = _need_solve(lay) if space.startswith("img") else None
    _, _, _, terrain = _ground(eng)
    out = []
    for sh in shapes:
        kind = sh.get("kind", "line")
        pts = sh.get("points") or []
        if kind not in ("line", "polygon") or len(pts) < (2 if kind == "line" else 3):
            raise ModelError("each shape needs kind 'line' (2+ points) or 'polygon' (3+ points)")
        if space.startswith("img"):
            arr = np.array([[q[0], q[1]] for q in pts], dtype=np.float64)
            hts = np.array([float(q[2]) if len(q) > 2 and q[2] is not None else np.nan for q in pts])
            try:
                world = RC.img_to_world_strict(sol, arr, terrain, hts, f"shape {sh.get('label') or len(out) + 1}: point")
            except RC.RefError as e:
                raise ModelError(str(e)) from None
            xy = world[:, :2]
        else:
            xy = np.array(to_world_points(pts, space, p.extent_m))
        row: dict = {"label": sh.get("label", ""), "kind": kind}
        seq = np.vstack([xy, xy[:1]]) if kind == "polygon" else xy
        horiz = ground = 0.0
        for a, b in zip(seq[:-1], seq[1:]):
            n = max(2, int(np.hypot(*(b - a)) / (terrain.mpp * 0.5)) + 1)
            t = np.linspace(0, 1, n)
            xs, ys = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            zs = terrain.z(xs, ys)
            horiz += float(np.hypot(*(b - a)))
            ground += float(np.sum(np.hypot(np.hypot(np.diff(xs), np.diff(ys)), np.diff(zs))))
        z0, z1 = float(terrain.z(*xy[0])), float(terrain.z(*xy[-1]))
        if kind == "line":
            row.update({"length_m": round(horiz, 1), "along_ground_m": round(ground, 1), "start_height_m": round(z0, 1), "end_height_m": round(z1, 1), "rise_m": round(z1 - z0, 1)})
        else:
            area = abs(float(np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], -1)))) / 2
            ev = np.linalg.eigvalsh(np.cov((xy - xy.mean(axis=0)).T)) if len(xy) > 2 else np.array([1.0, 1.0])
            long_, short_ = float(np.sqrt(max(ev[-1], 1e-9)) * 3.46), float(np.sqrt(max(ev[0], 1e-9)) * 3.46)
            row.update({"area_m2": round(area), "area_km2": round(area / 1e6, 3), "perimeter_m": round(horiz, 1), "extent_m": [round(float(np.ptp(xy[:, 0])), 1), round(float(np.ptp(xy[:, 1])), 1)], "long_short_ratio": round(long_ / max(short_, 1e-9), 2)})
        row["points_m"] = [[round(float(a), 1), round(float(b), 1)] for a, b in xy]
        out.append(row)
    return {"reference": lay["name"], "model": (lay["solve"] or {}).get("model"), "space": space, "shapes": out}


def warp_rgba(eng: Engine, ref: str, size: int, region: tuple | None) -> tuple[bytes, list[float], int]:
    """The reference draped on the map as an RGBA PNG (alpha 0 where the picture does not cover), for the editor's 2D overlay: the stored rectified picture when there is one (and no zoom window), else warped on the spot."""
    p, _, _, terrain = _ground(eng)
    lay = _ref(p, ref)
    rect = lay.get("rectified")
    if rect and region is None:  # v7.2 D2: the rectified picture (hidden ground removed, matches applied) is the underlay once there is one
        f = (eng.root / rect["file"]).resolve()
        if eng.access.ok(f) and f.is_file():
            return f.read_bytes(), list(rect["region_m"]), eng.version
    sol = _need_solve(lay)
    arr = load_image(eng, lay)
    terrain, _basis = _overlay_terrain(eng, lay, terrain)
    try:
        rgba, reg = RC.warp_to_map(sol, arr, terrain, region, size)
    except RC.RefError as e:
        raise ModelError(str(e)) from None
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG", compress_level=1)
    return buf.getvalue(), reg, eng.version
