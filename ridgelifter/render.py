"""Renders for the v3 engine: 2D views with a layer overlay (edge numbers!), 3D, sections, probes.

The 3D view, section and probe reuse the v2 renderers through a minimal GenContext adapter, so the
two generations look the same. Coordinates: callers pass world metres; the v2 helpers want the
v2 normalised space (x east, y SOUTH), converted here.
"""

from __future__ import annotations

import math
import threading

import io

import numpy as np
from PIL import Image, ImageDraw

from core.settings import RootConfig
from core.context import GenContext
from core.shade import hillshade
from core.masks import SURFACE_IDS, _surface_ids
from ridgelifter.compose import Evaluation, overlap_maps
from ridgelifter.model import Project
from ridgelifter.finish import lake_cells, paint_surface, v2_config
from core.shade import _ELEVATION_RAMP, _elevation_ramp
from core.views import _height_colours, SURFACE_PALETTE
from ridgelifter import fills as F, partition as PT
import ridgelifter.layers.network as NET
import ridgelifter.layers.deck as DK
import ridgelifter.detail3d as D3
from ridgelifter.kernel import ModelError

try:
    from core import views as v2views
except Exception:  # noqa: BLE001 - the optional core.views import may fail for any reason (missing numpy build, say); the 3D view then says so
    v2views = None

WATER = (50, 100, 230)
_PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
            (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195)]


def png_of(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _font(size: int):
    from PIL import ImageFont

    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def surface_mask(project: Project, height: np.ndarray, water: np.ndarray) -> np.ndarray:
    """The surface map of the COMPOSITION preview: the same rules, with the same thresholds, that the finished masks use (world.detail.masks.surface), without flow, cliff faces and dunes (those only
    exist after the finishing pass). It used to be a separate rule of its own (rock above 75 % of the highest ground), which painted the top of a low mesa grey on an inland map (5.3b item 87)."""
    cfg = v2_config(project)
    mpp = project.world["metres_per_pixel"]
    h = height.astype(np.float64)
    gy, gx = np.gradient(h, mpp)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = np.degrees(np.arctan2(-gx, gy)) % 360.0
    zeros = np.zeros(h.shape, dtype=np.float32)
    return _surface_ids(height=h, slope_deg=slope, aspect_deg=aspect, flow_mask=zeros, water=water, cliff=zeros > 0.5, sand_mask=zeros, beach_strip=None, cliff_weight=None,
                        sfc=cfg.masks.surface, mpp=mpp, region_surface=None)


def preview_water(project: Project, ev: Evaluation) -> tuple[np.ndarray, np.ndarray]:
    """(water mask, water surface) of the COMPOSITION: the sea, the water standing in river channels and plunge pools, and (v6) lakes."""
    h, sea = ev.height, project.world["sea_level_m"]
    wm = (h <= sea) if project.world["sea"] else np.zeros(h.shape, dtype=bool)
    ws = np.full(h.shape, np.nan, dtype=np.float32)
    ws[wm] = sea
    for layer, r in zip(project.layers, ev.results):
        if layer["type"] != "network" or not layer["visible"] or r.crop is None or "level" not in r.extras:
            continue
        nd = r.data.get("net")
        if nd is None or nd.kind == "path":
            continue
        r0, r1, c0, c1 = r.crop
        lv = r.extras["level"]
        wet = np.isfinite(lv) & (h[r0:r1, c0:c1] < lv + 0.02)
        cur = np.where(np.isnan(ws[r0:r1, c0:c1]), -1e9, ws[r0:r1, c0:c1])
        ws[r0:r1, c0:c1] = np.where(wet, np.maximum(cur, lv), ws[r0:r1, c0:c1])
        wm[r0:r1, c0:c1] |= wet
    # v6 G18: a zone flagged as a lake shows its water in the preview too (on the composition; the finished result may differ by erosion)

    lake_mask, lake_level, _ = lake_cells(project, ev, h)
    if lake_mask.any():
        cur = np.where(np.isnan(ws), -1e9, ws)
        ws = np.where(lake_mask, np.maximum(cur, lake_level), ws).astype(np.float32)
        wm = wm | lake_mask
    return wm, ws


def preview_surface(project: Project, ev: Evaluation, wm: np.ndarray) -> np.ndarray:
    """Surface ids for the composition: the rule-based base, then every Paint layer and implicit surface in stack order."""

    w = project.world
    res = w["resolution"]
    rec = {}
    for layer, r in zip(project.layers, ev.results):
        if layer["type"] == "network" and r.crop is not None and "core" in r.extras:
            fp = np.zeros((res, res), dtype=np.float32)
            r0, r1, c0, c1 = r.crop
            fp[r0:r1, c0:c1] = r.extras["core"]
            rec[layer["id"]] = {"footprint": fp}
    base = surface_mask(project, ev.height, wm)
    region, _ = paint_surface(project, ev, ev.height, wm, rec)
    s = np.where(region != 255, region, base).astype(np.uint8)
    s[wm] = SURFACE_IDS["water"]
    return s


def v2_context(project: Project, ev: Evaluation, fin=None) -> GenContext:
    if fin is not None:
        return fin.ctx
    w = project.world
    cfg = RootConfig()
    cfg.world.resolution = w["resolution"]
    cfg.world.metres_per_pixel = w["metres_per_pixel"]
    cfg.world.sea_level = w["sea_level_m"]
    cfg.world.sea = w["sea"]
    cfg.world.max_elevation = w["max_elevation_m"]
    h = ev.height
    wm, ws = preview_water(project, ev)
    surf = preview_surface(project, ev, wm)
    return GenContext(cfg=cfg, height=h, land_mask=(h > w["sea_level_m"]) if w["sea"] else np.ones(h.shape, dtype=bool), masks={"surface": surf, "water": wm.astype(np.float32)}, water_mask=wm, layers={"water_surface": ws})


def to_norm(project: Project, x_m: float, y_m: float) -> tuple[float, float]:
    e = project.extent_m
    return x_m / e, 1.0 - y_m / e


# ---------------------------------------------------------------------------
# 2D
# ---------------------------------------------------------------------------


_RAMP_LUT = None
_RAMP_LOCK = threading.Lock()


def _ramp_lut(n: int = 4096):
    """The elevation colour ramp pre-sampled: a lookup instead of a per-pixel interpolation (the editor redraws on every edit)."""
    global _RAMP_LUT
    if _RAMP_LUT is None:
        with _RAMP_LOCK:
            if _RAMP_LUT is None:
                lo, hi = _ELEVATION_RAMP[0][0], _ELEVATION_RAMP[-1][0]
                xs = np.linspace(lo, hi, n)
                _RAMP_LUT = (lo, hi, _elevation_ramp(xs).astype(np.float32))
    return _RAMP_LUT


def fast_hillshade(height: np.ndarray, mpp: float, z_factor: float = 2.0, sea_level: float = 0.0, azimuth_deg: float = 315.0, altitude_deg: float = 45.0) -> np.ndarray:
    """Same picture as ridgelifter.render.hillshade (to within one grey level), in float32 with a ramp lookup: about 3x faster."""
    h32 = height.astype(np.float32, copy=False)
    max_el = max(float(h32.max()) - sea_level, 1.0)
    dy, dx = np.gradient(h32 * np.float32(z_factor), np.float32(mpp))
    g2 = dx * dx + dy * dy
    # cos(slope) = 1/sqrt(1+g2); sin(slope) = |g| / sqrt(1+g2); aspect terms use dx, dy directly
    inv = 1.0 / np.sqrt(1.0 + g2)
    az, alt = math.radians(azimuth_deg), math.radians(altitude_deg)
    # cos(az - aspect) with aspect = atan2(-dx, dy):  cos(az)cos(aspect) + sin(az)sin(aspect); cos(aspect)=dy/|g|, sin(aspect)=-dx/|g|
    shade = math.sin(alt) * inv + math.cos(alt) * inv * (math.cos(az) * dy - math.sin(az) * dx)
    np.clip(shade, 0.0, 1.0, out=shade)
    lo, hi, lut = _ramp_lut()
    idx = np.clip(((h32 - np.float32(sea_level)) / np.float32(max_el) - lo) * ((len(lut) - 1) / (hi - lo)), 0, len(lut) - 1).astype(np.int32)
    out = lut[idx]
    out *= shade[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _base_image(project: Project, ev: Evaluation, view: str, z_factor: float, fin=None):
    w = project.world
    sea, mpp = w["sea_level_m"], w["metres_per_pixel"]
    h = fin.height if fin is not None else ev.height
    wm = fin.water_mask if fin is not None else preview_water(project, ev)[0]
    categorical = False
    if view == "hillshade":
        img = fast_hillshade(h, mpp, z_factor, sea)
        img[wm] = WATER
    elif view == "height":
        img = _height_colours(h - sea)
        img[wm] = WATER
    elif view == "surface":
        sm = fin.masks["surface"] if fin is not None else preview_surface(project, ev, wm)
        img = SURFACE_PALETTE[sm]
        categorical = True
    elif view == "overlap":
        count, _ = overlap_maps(project, ev)
        c = np.clip(count, 0, 6).astype(np.float64) / 6.0
        img = np.stack([40 + 215 * c, 60 + 120 * (1 - np.abs(c - 0.5) * 2), 200 * (1 - c) + 30], axis=-1).astype(np.uint8)
        categorical = True
    elif view == "winner":
        _, win = overlap_maps(project, ev)
        pal = np.array([(25, 25, 30)] + [_PALETTE[i % len(_PALETTE)] for i in range(len(project.layers))], dtype=np.uint8)
        img = pal[win.astype(np.int64) + 1]
        categorical = True
    else:
        raise KeyError(f"unknown view {view!r}; views: hillshade, height, surface, overlap, winner")
    return img, categorical


def _draw_frame(draw, px, font, ow: int, oh: int, region: tuple[float, float, float, float], ext: float) -> None:
    """v7.1 A3: the frame of a 2D render. A light grid with its metres on all four edges (x along top and bottom, y down both sides), a north arrow, and the `norm` value (0..1 of the whole map,
    x east, y north) of each corner, so a position read off the picture can be given back in either space. `render(grid=False)` leaves it out."""

    x0, y0, x1, y1 = region
    ink, halo = (255, 255, 255, 235), (0, 0, 0, 255)

    def label(xy, text, anchor="la"):
        draw.text(xy, text, fill=ink, font=font, stroke_width=2, stroke_fill=halo, anchor=anchor)

    step = _nice_step((x1 - x0) / 8)
    tick = 6
    gx = np.ceil(x0 / step) * step
    while gx <= x1:
        a, _ = px(gx, 0)
        draw.line([(a, 0), (a, oh)], fill=(255, 255, 255, 60))
        draw.line([(a, 0), (a, tick)], fill=ink, width=2)
        draw.line([(a, oh - tick), (a, oh)], fill=ink, width=2)
        label((a + 3, 2 + 14), f"{gx:.0f}", "la")
        label((a + 3, oh - 2 - 14), f"{gx:.0f}", "ld")
        gx += step
    gy = np.ceil(y0 / step) * step
    while gy <= y1:
        _, b = px(0, gy)
        draw.line([(0, b), (ow, b)], fill=(255, 255, 255, 60))
        draw.line([(0, b), (tick, b)], fill=ink, width=2)
        draw.line([(ow - tick, b), (ow, b)], fill=ink, width=2)
        if 52 < b < oh - 52:  # the corners belong to the norm labels
            label((tick + 3, b - 1), f"{gy:.0f}", "lb")
            label((ow - tick - 3, b - 1), f"{gy:.0f}", "rb")
        gy += step
    draw.rectangle([0, 0, ow - 1, oh - 1], outline=(255, 255, 255, 200), width=1)
    # corners in norm (the whole map is 0..1); the metres ruler runs along the edges, so the corner label goes in the box just inside
    fs = lambda v: f"{v / ext:.2f}"  # noqa: E731
    pad = 4
    corners = ((pad, 36, "la", (x0, y1)), (ow - pad, 36, "ra", (x1, y1)), (pad, oh - 36, "ld", (x0, y0)), (ow - pad, oh - 36, "rd", (x1, y0)))
    for cx, cy, anc, (wx, wy) in corners:
        label((cx, cy), f"norm {fs(wx)}, {fs(wy)}", anc)
    # north arrow, top centre-right
    ax, ay, h = ow - 34, 66, 26
    draw.polygon([(ax, ay), (ax - 8, ay + h), (ax, ay + h - 8), (ax + 8, ay + h)], fill=(255, 255, 255, 235), outline=halo)
    label((ax, ay - 2), "N", "ms")


def render_view(
    project: Project,
    ev: Evaluation,
    view: str = "hillshade",
    region_m: tuple[float, float, float, float] | None = None,
    size: int = 1024,
    outlines: bool = True,
    edge_numbers: bool = True,
    grid: bool = True,
    warnings: list[dict] | None = None,
    z_factor: float = 2.0,
    contours_m: float | None = None,
    highlight: str | None = None,
    fin=None,
    markup: bool | str = True,
) -> tuple[bytes, dict]:
    w = project.world
    res, mpp, ext = w["resolution"], w["metres_per_pixel"], project.extent_m
    base, categorical = _base_image(project, ev, view, z_factor, fin)
    x0, y0, x1, y1 = region_m or (0.0, 0.0, ext, ext)
    x0, x1 = sorted((float(np.clip(x0, 0, ext)), float(np.clip(x1, 0, ext))))
    y0, y1 = sorted((float(np.clip(y0, 0, ext)), float(np.clip(y1, 0, ext))))
    if x1 - x0 < mpp * 4 or y1 - y0 < mpp * 4:
        raise ValueError("the region is too small")
    size = int(min(max(size, 64), 1600))
    c0, c1 = int(round(x0 / mpp)), int(round(x1 / mpp)) + 1
    r0, r1 = int(round((ext - y1) / mpp)), int(round((ext - y0) / mpp)) + 1
    crop = base[r0:r1, c0:c1]
    if highlight == "decks":
        crop = _colour_deck_cells(crop, DK.fit_report(project, fin.height if fin is not None else ev.height), r0, c0)
    ch, cw = crop.shape[:2]
    scale = size / max(ch, cw)
    ow, oh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    im = Image.fromarray(crop).resize((ow, oh), Image.NEAREST if categorical else Image.BILINEAR)
    if contours_m:
        from scipy import ndimage

        hz = ndimage.zoom((fin.height if fin is not None else ev.height)[r0:r1, c0:c1], (oh / ch, ow / cw), order=1)[:oh, :ow]
        lev = np.floor(hz / contours_m)
        edge = np.zeros(lev.shape, dtype=bool)
        edge[:, 1:] |= lev[:, 1:] != lev[:, :-1]
        edge[1:, :] |= lev[1:, :] != lev[:-1, :]
        arr = np.asarray(im).copy()
        arr[edge] = (arr[edge] * 0.45).astype(np.uint8)
        im = Image.fromarray(arr)

    def px(x: float, y: float) -> tuple[float, float]:
        # grid sample k sits at the CENTRE of image pixel k (pixel k spans [k, k+1) x scale), so world x = k*mpp
        # lands at (k + 0.5) * scale: the half-cell offset the first P1 render had (a vertex dot half a cell off).
        return (x / mpp - c0 + 0.5) * scale, ((ext - y) / mpp - r0 + 0.5) * scale

    draw = ImageDraw.Draw(im, "RGBA")
    font = _font(max(11, size // 80))
    if grid:
        _draw_frame(draw, px, font, ow, oh, (x0, y0, x1, y1), ext)
    if outlines:
        for k, (layer, r) in enumerate(zip(project.layers, ev.results)):
            if layer["type"] not in ("island", "zone") or not layer["visible"] or r.shape is None or r.shape.empty:
                continue
            col = _PALETTE[k % len(_PALETTE)]
            hot = highlight is not None and highlight in (layer["id"], layer["name"])
            width = 3 if hot else 2
            for ring, ids in r.shape.rings:
                pts = [px(float(a), float(b)) for a, b in ring]
                draw.line(pts, fill=col + (255,), width=width)
            if edge_numbers and layer["shape"]["kind"] in ("polygon", "spline"):
                ctrl = layer["shape"]["points"]
                for i, p in enumerate(ctrl):
                    q = ctrl[(i + 1) % len(ctrl)]
                    mx, my = px((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
                    vx, vy = px(p[0], p[1])
                    if 0 <= vx <= ow and 0 <= vy <= oh:
                        draw.ellipse([vx - 3, vy - 3, vx + 3, vy + 3], fill=(255, 235, 120, 255), outline=(0, 0, 0, 255))
                    if 0 <= mx <= ow and 0 <= my <= oh and size >= 500:
                        draw.text((mx, my), f"e{i}", fill=col + (255,), font=font, stroke_width=2, stroke_fill=(0, 0, 0, 255))
            cx, cy = px(*_label_point(r.shape))
            if 0 <= cx <= ow and 0 <= cy <= oh:
                draw.text((cx, cy), layer["name"], fill=(255, 255, 255, 255), font=font, stroke_width=2, stroke_fill=col + (255,))
    if outlines:
        _draw_layers_extra(draw, px, project, ev, size, font, ow, oh, highlight)
    if markup and markup != "none":
        draw_markup(draw, px, project, font, size, ow, oh, "follow" if markup is True else markup)
    shown = []
    for wn in warnings or []:
        if not (x0 <= wn["x_m"] <= x1 and y0 <= wn["y_m"] <= y1):
            continue
        a, b = px(wn["x_m"], wn["y_m"])
        r_ = max(7.0, size / 90)
        draw.polygon([(a, b - r_), (a + r_, b + r_), (a - r_, b + r_)], fill=(255, 150, 0, 230), outline=(0, 0, 0, 255))
        draw.text((a + r_ + 2, b - r_), wn["code"].replace("W_", ""), fill=(255, 210, 120, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0, 255))
        shown.append(wn["code"])
    # where the picture sits in world metres: pixel k is the sample at k * mpp, so the picture spans half a cell more on every side
    image_extent = [(c0 - 0.5) * mpp, ext - (r1 - 0.5) * mpp, (c1 - 0.5) * mpp, ext - (r0 - 0.5) * mpp]
    info = {"view": view, "region_m": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)], "image_extent_m": [round(v, 3) for v in image_extent], "image_size": [ow, oh],
            "metres_per_image_px": round(mpp / scale, 2), "coordinates": "world metres: x east, y north, origin south-west corner"}
    if shown:
        info["warnings_drawn"] = shown
    if view == "winner":
        info["legend"] = {layer["name"]: "#%02x%02x%02x" % _PALETTE[k % len(_PALETTE)] for k, layer in enumerate(project.layers)}
    if view == "overlap":
        info["legend"] = "blue = no zone, red = 6+ zones overlapping; use stack_at for the explanation of one point"
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    return buf.getvalue(), info


_NET_RGB = {"river": (74, 168, 255), "canyon": (215, 154, 82), "path": (241, 224, 90)}


_DECK_CELLS = {"through": (230, 40, 40), "low": (255, 150, 30), "float": (60, 140, 255), "buried": (170, 60, 220)}


def _colour_deck_cells(crop: np.ndarray, reports: list[dict], r0: int, c0: int) -> np.ndarray:
    """highlight='decks': the cells where the ground fails a deck, painted over the picture: red where it passes through, orange where there is too little room under it, blue where it floats above the ground it should meet, purple where it is buried."""
    out = np.asarray(crop).copy()
    for rec in reports:
        cells = rec.get("_cells")
        if not cells:
            continue
        a0, a1, b0, b1 = cells["window"]
        for key, col in _DECK_CELLS.items():
            m = cells[key]
            ys, xs = np.nonzero(m)
            ys, xs = ys + a0 - r0, xs + b0 - c0
            ok = (ys >= 0) & (ys < out.shape[0]) & (xs >= 0) & (xs < out.shape[1])
            if ok.any():
                out[ys[ok], xs[ok], :3] = (0.35 * out[ys[ok], xs[ok], :3] + 0.65 * np.array(col)).astype(np.uint8)
    return out


def _draw_decks(draw, px, project: Project, highlight) -> None:
    """Every visible deck's outline (a slab's drawn shape, a model's footprint) with its name, kind and top height."""
    for layer in project.layers:
        if layer["type"] != "deck" or not layer["visible"]:
            continue
        try:
            fp = DK.footprint(project, layer)
        except ModelError:
            continue
        if fp is None or fp.is_empty:
            continue
        hot = highlight in (layer["id"], layer["name"], "decks")
        polys = list(fp.geoms) if hasattr(fp, "geoms") else [fp]
        for poly in polys:
            pts = [px(float(a), float(b)) for a, b in poly.exterior.coords]
            draw.line(pts, fill=(0, 0, 0, 255), width=5 if hot else 4)
            draw.line(pts, fill=(235, 228, 200, 255), width=3 if hot else 2)
        cx, cy = px(*fp.representative_point().coords[0])
        draw.text((cx, cy), f"{layer['name']} {layer['kind']}", fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))


def _draw_layers_extra(draw, px, project: Project, ev: Evaluation, size: int, font, ow: int, oh: int, highlight) -> None:
    """Outlines of the layers that are not island / zone: hills (footprint ellipse), networks (the drawn curve), paint (polygon + strokes), decks."""

    _draw_decks(draw, px, project, highlight)

    for k, layer in enumerate(project.layers):
        t = layer["type"]
        if not layer["visible"] or t not in ("hill", "network", "paint", "partition"):
            continue
        col = _PALETTE[k % len(_PALETTE)]
        if t == "partition":
            for ln in layer["lines"]:
                pts = [px(float(x), float(y)) for x, y in ln["points"]]
                draw.line(pts, fill=(255, 255, 255, 235), width=3, joint="curve")
                draw.line(pts, fill=col + (255,), width=1, joint="curve")

            res = PT.compute(project, layer)
            for c in res.cells:
                if c["label"] is None:
                    continue
                lp = next(((q["x"], q["y"]) for q in layer["cells"] if q["label"] == c["label"]), None)
                if lp is not None:
                    cx, cy = px(*lp)
                    if 0 <= cx <= ow and 0 <= cy <= oh:
                        draw.text((cx, cy), c["label"], fill=(255, 255, 255, 255), font=font, stroke_width=2, stroke_fill=col + (255,))
            continue
        hot = highlight is not None and highlight in (layer["id"], layer["name"])
        width = 3 if hot else 2
        label_at = None
        if t == "hill":
            el, _ = F.hill_effective(layer)
            a, b = layer["radius_m"] * np.sqrt(el), layer["radius_m"] / np.sqrt(el)
            rot = np.radians(layer["rotation_deg"])
            eu, ev_ = np.array([np.sin(rot), np.cos(rot)]), np.array([np.cos(rot), -np.sin(rot)])
            th = np.linspace(0, 2 * np.pi, 73)
            pts = np.asarray(layer["center"]) + np.outer(a * np.cos(th), eu) + np.outer(b * np.sin(th), ev_)
            draw.line([px(float(x), float(y)) for x, y in pts], fill=col + (255,), width=width)
            label_at = px(*layer["center"])
        elif t == "network":
            tang = NET._tangents(layer)
            step = max(project.extent_m / 300.0, 20.0)
            rgb = _NET_RGB.get(layer["kind"], col)
            first = None
            for a_, b_ in layer["links"]:
                line = [px(float(x), float(y)) for x, y in NET.link_polyline(layer, a_, b_, step, tang)]
                if len(line) > 1:
                    draw.line(line, fill=rgb + (255,), width=width + 1)
                    first = first or line[len(line) // 2]
            label_at = first
        else:
            for st in layer["strokes"]:
                line = [px(float(x), float(y)) for x, y in st["points"]]
                rpx = max(2.0, st["radius_m"] / max(project.world["metres_per_pixel"], 1e-9) * (size / max(ow, oh)) / 1.0 * 0.0 + 2.0)
                draw.line(line, fill=col + (150,), width=max(3, int(2 * st["radius_m"] / max(project.extent_m, 1.0) * size)), joint="curve")
                label_at = label_at or line[0]
            sh = layer["shape"]
            if sh["kind"] in ("polygon", "spline") and len(sh.get("points", [])) >= 3:
                pts = [px(float(x), float(y)) for x, y in sh["points"]]
                draw.line(pts + [pts[0]], fill=col + (255,), width=width)
                label_at = label_at or pts[0]
        if label_at is not None and 0 <= label_at[0] <= ow and 0 <= label_at[1] <= oh:
            draw.text(label_at, layer["name"], fill=(255, 255, 255, 255), font=font, stroke_width=2, stroke_fill=col + (255,))


_STATUS_ALPHA = {"open": 255, "acknowledged": 190, "done": 110}


def _hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def draw_markup(draw, px, project: Project, font, size: int, ow: int, oh: int, mode: str = "follow") -> None:
    """Markup layers on a render: pens, lines, arrows, polygons, text, pins; done items are faded, each labelled with its text.
    mode: 'follow' = what the editor shows (layer visible, in_renders, hide_done, layer opacity); 'all' = every item of every markup
    layer; 'open' = only items still open. Each item uses its own colour when it has one."""
    for layer in project.layers:
        if layer["type"] != "markup":
            continue
        if mode == "follow" and (not layer["visible"] or not layer.get("in_renders", True)):
            continue
        layer_a = float(layer.get("opacity", 1.0)) if mode == "follow" else 1.0
        for n, it in enumerate(layer["items"], 1):
            if mode == "open" and it["status"] != "open":
                continue
            if mode == "follow" and layer.get("hide_done") and it["status"] == "done":
                continue
            rgb = _hex_rgb(it.get("colour") or layer["colour"])
            a = int(_STATUS_ALPHA.get(it["status"], 255) * layer_a)
            pts = [px(float(x), float(y)) for x, y in it["points"]]
            kind = it["kind"]
            if kind in ("pen", "line", "arrow") and len(pts) >= 2:
                draw.line(pts, fill=rgb + (a,), width=3, joint="curve")
                if kind == "arrow":
                    (x0, y0), (x1, y1) = pts[-2], pts[-1]
                    ang = np.arctan2(y1 - y0, x1 - x0)
                    for da in (2.6, -2.6):
                        draw.line([(x1, y1), (x1 + 14 * np.cos(ang + da), y1 + 14 * np.sin(ang + da))], fill=rgb + (a,), width=3)
            elif kind == "polygon" and len(pts) >= 3:
                draw.polygon(pts, fill=rgb + (a // 6,), outline=rgb + (a,))
                draw.line(pts + [pts[0]], fill=rgb + (a,), width=3)
            elif kind == "pin":
                x, y = pts[0]
                draw.ellipse([x - 7, y - 7, x + 7, y + 7], fill=rgb + (a,), outline=(0, 0, 0, 255), width=2)
                draw.text((x + 10, y - 8), str(n), fill=(255, 255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0, 255))
            label = it["text"] or it["label"]
            if label and kind != "pin" or kind == "text":
                x, y = pts[0]
                if 0 <= x <= ow and 0 <= y <= oh:
                    draw.text((x + 4, y - 14), label[:60], fill=(255, 255, 255, a), font=font, stroke_width=2, stroke_fill=rgb + (255,))
            elif kind == "pin" and label:
                x, y = pts[0]
                draw.text((x + 22, y - 8), label[:60], fill=(255, 255, 255, a), font=font, stroke_width=2, stroke_fill=rgb + (255,))


def _label_point(shape) -> tuple[float, float]:
    p = shape.geom.representative_point()
    return float(p.x), float(p.y)


def _nice_step(raw: float) -> float:
    if raw <= 0:
        return 1.0
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * mag:
            return float(m * mag)
    return float(10 * mag)


# ---------------------------------------------------------------------------
# 3D, section, probe: through the v2 renderers
# ---------------------------------------------------------------------------


def render_3d(project: Project, ev: Evaluation, azimuth_deg: float, elevation_deg: float, distance: float, vert_exag: float, size: int, colour: str, fin=None, target_m=None, window=None, markup: str | None = "follow"):
    """The angled view. window (v8 D2): x0, y0, x1, y1 in map metres: the picture is made from that part of the ground only, at the grid's own cell size. markup (v8 D1): 'follow' | 'all' | 'open' draws the markup layers on the terrain; None leaves them off."""
    if v2views is None:
        raise RuntimeError("the 3D renderer needs the ridgelifter_mcp package")
    ctx = v2_context(project, ev, fin)
    centre = (project.extent_m / 2, project.extent_m / 2)
    if window is not None:
        ctx, centre = D3.cut_context(ctx, project, window)
    t = None if target_m is None else (target_m[0] - centre[0], target_m[1] - centre[1])
    overlay = D3.markup_overlay(project, ctx, centre, vert_exag, markup) if markup else None
    png, info = v2views.render_3d(ctx, azimuth_deg, elevation_deg, distance, vert_exag, size, colour, target_xy=t, overlay=overlay)
    if window is not None:
        info["window_m"] = [round(float(v), 1) for v in window]
    return png, info


def cross_section(project: Project, ev: Evaluation, p0_m, p1_m, samples: int = 800, fin=None):
    return v2views.cross_section(v2_context(project, ev, fin), to_norm(project, *p0_m), to_norm(project, *p1_m), samples)


def probe(project: Project, ev: Evaluation, points_m: list, fin=None) -> list[dict]:
    pts = [to_norm(project, x, y) for x, y in points_m]
    out = v2views.probe(v2_context(project, ev, fin), pts)
    for entry, (x, y) in zip(out, points_m):
        entry["point_m"] = [x, y]
        px, py = entry.pop("point")
        entry["point_norm"] = [px, round(1.0 - py, 6)]  # the v2 helper answers with y south; replies are y north like every other space (v7.1 A4)
    return out
