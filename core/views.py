# core/views.py: copied from ridgelifter_mcp/views.py in v6.2 R1 (5.3d section 4); unchanged apart from the import lines. The v2 original is deleted in R7.
"""Rendering helpers for the MCP server: everything returns PNG
bytes (plus text stats). Reuses ridgelifter.render for hillshade and mask
colour maps; overlays and plots are drawn with Pillow only (no
matplotlib dependency)."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.ndimage import map_coordinates

from core.context import GenContext
from core.readout import crosshair_readout
from core.shade import hillshade, render_mask
from core.masks import SURFACE_IDS
from core.rivers import _sample_spline
from core.reference import warp as _warp

SURFACE_COLOURS = {
    "water": (50, 100, 230),
    "sand": (242, 201, 76),
    "grass": (150, 205, 120),
    "forest": (40, 110, 50),
    "rock": (130, 130, 130),
    "desert": (214, 170, 110),
    "snow": (240, 244, 250),
}
SURFACE_PALETTE = np.zeros((max(SURFACE_IDS.values()) + 1, 3), dtype=np.uint8)
for _name, _id in SURFACE_IDS.items():
    SURFACE_PALETTE[_id] = SURFACE_COLOURS[_name]

BASE_VIEWS = ["hillshade", "height", "slope", "aspect", "flow", "water", "sand", "surface", "cliff", "protect"]

HEIGHT_STOPS = [  # metres relative to sea level, RGB
    (-200.0, (15, 45, 100)),
    (-1.0, (70, 125, 190)),
    (0.0, (230, 215, 160)),
    (20.0, (120, 170, 80)),
    (300.0, (70, 120, 55)),
    (650.0, (140, 110, 80)),
    (900.0, (180, 170, 160)),
    (1300.0, (245, 245, 245)),
]


def _font(size: int = 14):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def available_views(ctx: GenContext) -> list[str]:
    names = list(BASE_VIEWS)
    for k in ctx.masks:
        if k not in names:
            names.append(k)
    return names


def _height_colours(h: np.ndarray) -> np.ndarray:
    xs = np.array([s[0] for s in HEIGHT_STOPS])
    cols = np.array([s[1] for s in HEIGHT_STOPS], dtype=np.float64)
    out = np.empty(h.shape + (3,), dtype=np.float64)
    for c in range(3):
        out[..., c] = np.interp(h, xs, cols[:, c])
    return out.astype(np.uint8)


def height_legend() -> str:
    return "height ramp (m vs sea level): " + ", ".join(f"{int(v)}m" for v, _ in HEIGHT_STOPS)


def _base_image(ctx: GenContext, view: str, mpp: float, z_factor: float):
    """(uint8 RGB image of the whole map, is_categorical)."""
    h = ctx.height
    sea = ctx.cfg.world.sea_level
    if view == "hillshade":
        img = hillshade(h, mpp, z_factor=z_factor, sea_level=sea).copy()
        water = ctx.masks.get("water")
        if water is not None:
            img[water > 0.5] = SURFACE_COLOURS["water"]
        elif ctx.water_mask is not None:
            img[ctx.water_mask] = SURFACE_COLOURS["water"]
        else:
            img[~ctx.land_mask] = SURFACE_COLOURS["water"]
        return img, False
    if view == "height":
        return _height_colours(h - sea), False
    if view == "surface":
        if "surface" not in ctx.masks:
            raise KeyError("no 'surface' mask yet - generate through the masks stage")
        return SURFACE_PALETTE[ctx.masks["surface"]], True
    if view in ("protect", "cliff_weight", "cliff_face", "beach_strip"):
        layer = ctx.layers.get(view)
        if layer is None:
            layer = np.zeros(h.shape, dtype=np.float32)
        return render_mask(layer.astype(np.float32), "viridis"), False
    if view in ctx.masks:
        m = ctx.masks[view]
        binary = view in ("water", "sand", "cliff")
        return render_mask(m.astype(np.float32), "binary" if binary else "viridis"), binary
    raise KeyError(f"unknown view {view!r}; available: {available_views(ctx)}")


def _crop(img: np.ndarray, region):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = region
    ix0, ix1 = int(round(x0 * (w - 1))), int(round(x1 * (w - 1))) + 1
    iy0, iy1 = int(round(y0 * (h - 1))), int(round(y1 * (h - 1))) + 1
    return img[iy0:iy1, ix0:ix1], (ix0, iy0, ix1, iy1)


def render_view(
    ctx: GenContext,
    view: str = "hillshade",
    region=(0.0, 0.0, 1.0, 1.0),
    size: int = 1024,
    grid: bool = True,
    features: bool = True,
    contours_m: float | None = None,
    z_factor: float = 2.0,
    warnings: list | None = None,
    pins: list | None = None,
    reference=None,
    reference_alpha: float = 0.0,
) -> tuple[bytes, dict]:
    mpp = ctx.cfg.world.metres_per_pixel
    res = ctx.height.shape[0]
    x0, y0, x1, y1 = (float(np.clip(v, 0.0, 1.0)) for v in region)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("region must be [x0, y0, x1, y1] with x1 > x0 and y1 > y0 (normalised 0..1)")
    size = int(min(max(size, 64), 1600))

    base, categorical = _base_image(ctx, view, mpp, z_factor)
    crop, (ix0, iy0, ix1, iy1) = _crop(base, (x0, y0, x1, y1))
    ch, cw = crop.shape[:2]
    scale = size / max(ch, cw)
    out_w, out_h = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resample = Image.NEAREST if categorical else Image.BILINEAR
    im = Image.fromarray(crop).resize((out_w, out_h), resample)

    if contours_m:
        h_crop = ctx.height[iy0:iy1, ix0:ix1]
        hz = ndimage.zoom(h_crop, (out_h / ch, out_w / cw), order=1)[:out_h, :out_w]
        lev = np.floor(hz / contours_m)
        edge = np.zeros(lev.shape, dtype=bool)
        edge[:, 1:] |= lev[:, 1:] != lev[:, :-1]
        edge[1:, :] |= lev[1:, :] != lev[:-1, :]
        arr = np.asarray(im).copy()
        arr[edge] = (arr[edge] * 0.45).astype(np.uint8)
        im = Image.fromarray(arr)

    if reference is not None and reference_alpha > 0:
        wimg = _warp(reference, max(out_w, out_h), (x0, y0, x1, y1)).resize((out_w, out_h), Image.BILINEAR)
        a = np.asarray(wimg.getchannel("A"), dtype=np.float32) / 255.0 * float(np.clip(reference_alpha, 0, 1))
        base_arr = np.asarray(im.convert("RGB"), dtype=np.float32)
        top = np.asarray(wimg.convert("RGB"), dtype=np.float32)
        im = Image.fromarray((base_arr * (1 - a[..., None]) + top * a[..., None]).astype(np.uint8))

    draw = ImageDraw.Draw(im, "RGBA")
    font = _font(max(11, size // 80))

    def to_px(nx: float, ny: float) -> tuple[float, float]:
        px = (nx * (res - 1) - ix0) * scale
        py = (ny * (res - 1) - iy0) * scale
        return px, py

    if grid:
        for k in range(0, 11):
            v = k / 10.0
            if x0 <= v <= x1:
                px, _ = to_px(v, 0)
                draw.line([(px, 0), (px, out_h)], fill=(255, 255, 255, 90), width=1)
                draw.text((px + 2, 2), f"{v:.1f}", fill=(255, 255, 255, 230), font=font, stroke_width=2, stroke_fill=(0, 0, 0, 255))
            if y0 <= v <= y1:
                _, py = to_px(0, v)
                draw.line([(0, py), (out_w, py)], fill=(255, 255, 255, 90), width=1)
                draw.text((2, py + 2), f"{v:.1f}", fill=(255, 255, 255, 230), font=font, stroke_width=2, stroke_fill=(0, 0, 0, 255))

    if features:
        off_groups = {g.name for g in ctx.cfg.structure.groups if not g.enabled}
        for i, feat in enumerate(ctx.cfg.structure.features):
            pts = list(feat.points)
            on = feat.enabled and not (feat.group and feat.group in off_groups)
            col = (255, 60, 60, 255) if on else (150, 150, 150, 160)
            label = f"{feat.name or i}:{feat.kind}" + ("" if on else " (off)")
            if feat.kind == "dome" or len(pts) == 1:
                cx, cy = to_px(*pts[0])
                r = max(4.0, feat.width / mpp * scale * 0.15)
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=2)
                lab = (cx + r + 2, cy - r)
            else:
                closed = bool(getattr(feat, "closed", False)) or feat.kind == "plateau"
                try:
                    dense, _ = _sample_spline(pts, res, closed=closed) if closed and len(pts) >= 3 else _sample_spline(pts, res)
                except Exception:  # noqa: BLE001 - never let overlay drawing fail a render
                    dense = np.array([(x * (res - 1), y * (res - 1)) for x, y in pts])
                poly = [to_px(float(x) / (res - 1), float(y) / (res - 1)) for x, y in dense]
                if closed and len(poly) > 2:
                    poly = poly + [poly[0]]
                draw.line(poly, fill=col, width=2)
                for k, pt in enumerate(pts):
                    px_, py_ = to_px(*pt)
                    draw.ellipse([px_ - 3, py_ - 3, px_ + 3, py_ + 3], fill=(255, 220, 0, 255) if on else (190, 190, 120, 160))
                    if size >= 700:
                        draw.text((px_ + 4, py_ + 2), str(k), fill=(255, 235, 120, 255), font=font, stroke_width=1, stroke_fill=(0, 0, 0, 255))
                lab = poly[len(poly) // 2]
            draw.text(lab, label, fill=(255, 255, 255, 255), font=font, stroke_width=2, stroke_fill=(120, 0, 0, 255))

    shown_warnings: list = []
    if warnings:
        for w in warnings:
            if not (x0 <= w["x"] <= x1 and y0 <= w["y"] <= y1):
                continue
            wx, wy = to_px(w["x"], w["y"])
            r = max(7.0, size / 90)
            draw.polygon([(wx, wy - r), (wx + r, wy + r), (wx - r, wy + r)], fill=(255, 150, 0, 230), outline=(0, 0, 0, 255))
            draw.text((wx + r + 2, wy - r), w["code"].replace("W_", "") + (f" {w['name']}" if w.get("name") else ""),
                      fill=(255, 210, 120, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0, 255))
            shown_warnings.append(w["code"])
    if pins:
        for pin in pins:
            if not (x0 <= pin["x"] <= x1 and y0 <= pin["y"] <= y1):
                continue
            qx, qy = to_px(pin["x"], pin["y"])
            r = max(6.0, size / 100)
            colr = (80, 200, 255, 240) if pin.get("author") == "user" else (190, 120, 255, 240)
            draw.ellipse([qx - r, qy - r, qx + r, qy + r], fill=colr, outline=(0, 0, 0, 255), width=2)
            draw.text((qx + r + 2, qy - r), f"#{pin['id']} {pin['text'][:28]}", fill=(255, 255, 255, 255), font=font,
                      stroke_width=2, stroke_fill=(0, 0, 80, 255))

    info = {
        "view": view,
        "region": [x0, y0, x1, y1],
        "image_size": [out_w, out_h],
        "map_px_per_image_px": round(1.0 / scale, 3),
        "metres_per_image_px": round(mpp / scale, 2),
    }
    if shown_warnings:
        info["warnings_drawn"] = shown_warnings
    if reference is not None and reference_alpha > 0:
        info["reference_alpha"] = reference_alpha
    if view == "height":
        info["legend"] = height_legend()
    if view == "surface":
        info["legend"] = SURFACE_COLOURS | {"ids": SURFACE_IDS}
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    return buf.getvalue(), info


# ---------------------------------------------------------------------------
# Cross-section
# ---------------------------------------------------------------------------


def cross_section(ctx: GenContext, p0, p1, samples: int = 800) -> tuple[bytes, dict]:
    h = ctx.height
    res = h.shape[0]
    mpp = ctx.cfg.world.metres_per_pixel
    n = int(min(max(samples, 8), 4000))
    t = np.linspace(0.0, 1.0, n)
    xs = (p0[0] + t * (p1[0] - p0[0])) * (res - 1)
    ys = (p0[1] + t * (p1[1] - p0[1])) * (res - 1)
    elev = map_coordinates(h, [ys, xs], order=1, mode="nearest").astype(np.float64)
    length_m = float(np.hypot((p1[0] - p0[0]) * (res - 1), (p1[1] - p0[1]) * (res - 1)) * mpp)
    dist = t * length_m
    dd = np.maximum(np.diff(dist), 1e-9)
    slope = np.degrees(np.arctan(np.abs(np.diff(elev)) / dd))
    k = int(np.argmax(slope))
    mid = (k + 0.5) / (n - 1)
    where = [round(p0[0] + mid * (p1[0] - p0[0]), 4), round(p0[1] + mid * (p1[1] - p0[1]), 4)]
    stats = {
        "length_m": round(length_m, 1),
        "min_height_m": round(float(elev.min()), 2),
        "max_height_m": round(float(elev.max()), 2),
        "max_slope_deg": round(float(slope[k]), 1),
        "max_slope_at_normalised": where,
        "max_slope_at_distance_m": round(float(dist[k]), 1),
        "samples": n,
    }

    W, H_ = 1200, 900
    img = Image.new("RGB", (W, H_), (250, 250, 250))
    d = ImageDraw.Draw(img)
    font = _font(14)
    zmin, zmax = float(min(elev.min(), 0.0)), float(elev.max())
    zmax = max(zmax, zmin + 1.0)

    def panel(top: int, height_px: int, title: str, equal: bool):
        left, right = 80, W - 30
        pw = right - left
        if equal:
            # 1:1 - vertical scale equals horizontal scale, centred
            vspan_m = height_px / pw * length_m
            zc = (zmin + zmax) / 2
            lo, hi = zc - vspan_m / 2, zc + vspan_m / 2
        else:
            pad = 0.05 * (zmax - zmin)
            lo, hi = zmin - pad, zmax + pad
        d.rectangle([left, top, right, top + height_px], outline=(120, 120, 120))
        d.text((left + 6, top + 4), title, fill=(0, 0, 0), font=font)
        xs_px = left + (dist / max(length_m, 1e-9)) * pw
        ys_px = top + height_px - (elev - lo) / (hi - lo) * height_px
        pts = [(float(a), float(np.clip(b, top, top + height_px))) for a, b in zip(xs_px, ys_px)]
        if lo < 0 < hi:
            y0 = top + height_px - (0 - lo) / (hi - lo) * height_px
            d.line([(left, y0), (right, y0)], fill=(70, 120, 200), width=1)
            d.text((right - 70, y0 - 16), "sea level", fill=(70, 120, 200), font=font)
        d.line(pts, fill=(160, 40, 30), width=2)
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            x = left + frac * pw
            d.text((x - 20, top + height_px + 4), f"{frac * length_m:.0f}m", fill=(0, 0, 0), font=font)
        for v in np.linspace(lo, hi, 5):
            y = top + height_px - (v - lo) / (hi - lo) * height_px
            d.text((6, y - 7), f"{v:.0f}", fill=(0, 0, 0), font=font)

    panel(30, 380, f"true scale 1:1 - length {length_m:.0f} m, max slope {slope[k]:.1f} deg", True)
    panel(470, 380, f"exaggerated - {zmin:.0f}..{zmax:.0f} m", False)
    d.text((80, 6), f"cross-section {p0} -> {p1}", fill=(0, 0, 0), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), stats


# ---------------------------------------------------------------------------
# Probe, compare
# ---------------------------------------------------------------------------


def probe(ctx: GenContext, points) -> list[dict]:
    h = ctx.height
    res = h.shape[0]
    mpp = ctx.cfg.world.metres_per_pixel
    out = []
    for p in points:
        x, y = float(p[0]) * (res - 1), float(p[1]) * (res - 1)
        r = crosshair_readout(h, x, y, mpp)
        if r is None:
            out.append({"point": list(p), "error": "outside the map"})
            continue
        iy, ix = int(round(y)), int(round(x))
        entry = {
            "point": [float(p[0]), float(p[1])],
            "height_m": round(r.elevation_m, 2),
            "slope_deg": round(r.slope_deg, 1),
            "aspect_deg": round(r.aspect_deg, 1),
            "aspect": r.aspect_compass,
            "land": bool(ctx.land_mask[iy, ix]),
            "masks": {},
        }
        for name, m in ctx.masks.items():
            v = m[iy, ix]
            entry["masks"][name] = int(v) if m.dtype == np.uint8 else round(float(v), 3)
        if name := "surface":
            if "surface" in ctx.masks:
                ids = {v: k for k, v in SURFACE_IDS.items()}
                entry["surface"] = ids.get(int(ctx.masks["surface"][iy, ix]))
        for lname, layer in ctx.layers.items():
            if lname == "water_surface":
                v = float(layer[iy, ix])
                entry["water_surface_m"] = None if np.isnan(v) else round(v, 2)  # ground height_m is never raised by water
                continue
            entry.setdefault("layers", {})[lname] = round(float(layer[iy, ix]), 3)
        out.append(entry)
    return out


def diff_image(a: np.ndarray, b: np.ndarray, size: int = 1024) -> tuple[bytes, dict]:
    """Diverging image of a - b (blue = lower, red = higher) and stats."""
    d = a.astype(np.float64) - b.astype(np.float64)
    res = d.shape[0]
    mx = float(np.abs(d).max())
    k = int(np.argmax(np.abs(d)))
    iy, ix = divmod(k, d.shape[1])
    scale = max(mx, 1e-9)
    t = np.clip(d / scale, -1.0, 1.0)
    rgb = np.empty(d.shape + (3,), dtype=np.float64)
    pos, neg = np.clip(t, 0, 1), np.clip(-t, 0, 1)
    rgb[..., 0] = 255 * (1 - neg * 0.8)
    rgb[..., 1] = 255 * (1 - np.maximum(pos, neg) * 0.8)
    rgb[..., 2] = 255 * (1 - pos * 0.8)
    im = Image.fromarray(rgb.astype(np.uint8)).resize((size, size), Image.NEAREST)
    stats = {
        "max_abs_delta": round(mx, 3),
        "max_abs_delta_at_normalised": [round(ix / (res - 1), 4), round(iy / (res - 1), 4)],
        "mean_abs_delta": round(float(np.abs(d).mean()), 4),
        "changed_pixels": int((np.abs(d) > 1e-6).sum()),
        "colour_scale": f"full red = +{mx:.2f}, full blue = -{mx:.2f}, white = 0",
    }
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue(), stats


# ---------------------------------------------------------------------------
# Angled 3D view (render_3d): numba triangle rasteriser with a z-buffer
# ---------------------------------------------------------------------------

from numba import njit  # noqa: E402  (numba is a hard dependency of the generator stages)


@njit(cache=True)
def _raster_grid(u, v, zc, ok, col, size, zbuf, img):
    """Rasterise an n x n vertex grid as 2 triangles per cell into `img`
    (size x size x 3, float) with depth buffer `zbuf` (size x size).

    u, v: screen coordinates (pixels); zc: camera-space depth; ok: vertex is in
    front of the near plane; col: per-vertex colour (n x n x 3). Colour and
    depth are interpolated linearly in screen space, which is indistinguishable
    from perspective-correct at this cell size."""
    n = u.shape[0]
    for i in range(n - 1):
        for j in range(n - 1):
            for t in range(2):
                if t == 0:
                    i0, j0, i1, j1, i2, j2 = i, j, i, j + 1, i + 1, j
                else:
                    i0, j0, i1, j1, i2, j2 = i, j + 1, i + 1, j + 1, i + 1, j
                if not (ok[i0, j0] and ok[i1, j1] and ok[i2, j2]):
                    continue
                x0 = u[i0, j0]
                y0 = v[i0, j0]
                x1 = u[i1, j1]
                y1 = v[i1, j1]
                x2 = u[i2, j2]
                y2 = v[i2, j2]
                xmin = min(x0, x1, x2)
                xmax = max(x0, x1, x2)
                ymin = min(y0, y1, y2)
                ymax = max(y0, y1, y2)
                if xmax < 0 or ymax < 0 or xmin > size - 1 or ymin > size - 1:
                    continue
                den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
                if abs(den) < 1e-12:
                    continue
                px0 = max(0, int(np.floor(xmin)))
                px1 = min(size - 1, int(np.ceil(xmax)))
                py0 = max(0, int(np.floor(ymin)))
                py1 = min(size - 1, int(np.ceil(ymax)))
                z0 = zc[i0, j0]
                z1 = zc[i1, j1]
                z2 = zc[i2, j2]
                for py in range(py0, py1 + 1):
                    for px in range(px0, px1 + 1):
                        fx = px + 0.0
                        fy = py + 0.0
                        w0 = ((y1 - y2) * (fx - x2) + (x2 - x1) * (fy - y2)) / den
                        w1 = ((y2 - y0) * (fx - x2) + (x0 - x2) * (fy - y2)) / den
                        w2 = 1.0 - w0 - w1
                        if w0 < -1e-4 or w1 < -1e-4 or w2 < -1e-4:
                            continue
                        z = w0 * z0 + w1 * z1 + w2 * z2
                        if z < zbuf[py, px]:
                            zbuf[py, px] = z
                            for c in range(3):
                                img[py, px, c] = w0 * col[i0, j0, c] + w1 * col[i1, j1, c] + w2 * col[i2, j2, c]


def render_3d(
    ctx: GenContext,
    azimuth_deg: float = 180.0,
    elevation_deg: float = 35.0,
    distance: float = 1.0,
    vert_exag: float = 1.5,
    size: int = 1024,
    colour: str = "surface",
    max_cells: int = 1025,
    target_xy: tuple[float, float] | None = None,
    overlay=None,
) -> tuple[bytes, dict]:
    """Perspective view of the island, comparable to concept art.

    overlay (v8 D1): a function (image uint8, depth buffer, project) -> image called last, with project(x, y, z) -> (u, v, depth) for world metres (x east, y north from the map centre, z the exaggerated height above sea); it draws what sits on the terrain (the markup).

    azimuth_deg: compass direction the camera looks FROM (180 = from the
    south looking north, 270 = from the west). elevation_deg: camera tilt
    above the horizon (90 = straight down). distance: 1.0 frames the whole
    map; smaller is closer. The heightfield is decimated to <= max_cells^2,
    coloured by surface (or height) times a Lambert shade, and drawn as a
    triangle mesh with a z-buffer and smooth (Gouraud) colour, so steep
    walls seen edge-on are solid surfaces rather than scattered points."""
    t0 = __import__("time").perf_counter()
    cfg = ctx.cfg
    mpp = cfg.world.metres_per_pixel
    sea = cfg.world.sea_level
    h_full = ctx.height
    res = h_full.shape[0]
    step = max(1, int(np.ceil(res / max_cells)))
    h = h_full[::step, ::step].astype(np.float64)
    n = h.shape[0]
    cell = mpp * step
    size = int(min(max(size, 128), 1600))

    if colour == "surface":
        if "surface" not in ctx.masks:
            raise KeyError("no 'surface' mask yet - generate through the masks stage")
        col = SURFACE_PALETTE[ctx.masks["surface"][::step, ::step]].astype(np.float64)
        water = ctx.masks["surface"][::step, ::step] == SURFACE_IDS["water"]
    elif colour == "height":
        col = _height_colours(h - sea).astype(np.float64)
        water = h <= sea
        col[water] = SURFACE_COLOURS["water"]
    else:
        raise ValueError("colour must be 'surface' or 'height'")
    # water sits at its own level (sea level, or a lake / river surface when the context carries one), whatever the bed does underneath
    ws_full = ctx.layers.get("water_surface") if getattr(ctx, "layers", None) else None
    if ws_full is not None:
        ws = ws_full[::step, ::step].astype(np.float64)
        h = np.where(water, np.where(np.isnan(ws), sea, ws), h)
    else:
        h = np.where(water, sea, h)

    # Lambert shade from the NW, on the exaggerated surface
    gy, gx = np.gradient(h * vert_exag, cell)
    nx, ny, nz = -gx, gy, np.ones_like(gx)  # rows run south, so d/dnorth = -gy and the normal's y is +gy
    norm = np.sqrt(nx**2 + ny**2 + nz**2)
    L = np.array([-0.5, 0.6, 0.62])
    L /= np.linalg.norm(L)
    shade = np.clip((nx * L[0] + ny * L[1] + nz * L[2]) / norm, 0.0, 1.0)
    shade = 0.35 + 0.75 * shade
    col = np.clip(col * shade[..., None], 0, 255)

    # world coordinates (x east, y north, z up), metres, map centre at origin
    ext = (n - 1) * cell
    xs = (np.arange(n) * cell - ext / 2)
    X, Y = np.meshgrid(xs, -xs)  # row 0 is the north edge
    Z = (h - sea) * vert_exag

    az, el = np.radians(azimuth_deg), np.radians(np.clip(elevation_deg, 5, 89.5))
    zmid = float(np.percentile(Z, 60))
    target = np.array([0.0, 0.0, max(zmid, 0.0) * 0.3])
    if target_xy is not None:  # v6: look at a point (metres east / north of the map centre), at that point's own height
        tx, ty = float(target_xy[0]), float(target_xy[1])
        ci = int(np.clip(round((tx + ext / 2) / cell), 0, n - 1))
        ri = int(np.clip(round((ext / 2 - ty) / cell), 0, n - 1))
        target = np.array([tx, ty, max(float(Z[ri, ci]), 0.0)])
    D = max(0.02 if target_xy is not None else 0.15, distance) * ext * 1.55
    cam = target + D * np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
    fwd = target - cam
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    upv = np.cross(right, fwd)
    rx, ry, rz = X - cam[0], Y - cam[1], Z - cam[2]
    zc = rx * fwd[0] + ry * fwd[1] + rz * fwd[2]
    xc = rx * right[0] + ry * right[1] + rz * right[2]
    yc = rx * upv[0] + ry * upv[1] + rz * upv[2]
    f = 0.5 * size / np.tan(np.radians(18.0))
    ok = zc > ext * 0.02
    zsafe = np.where(ok, zc, 1.0)
    u = size / 2 + f * xc / zsafe
    v = size / 2 - f * yc / zsafe + size * 0.04

    # sky, then the mesh on top of it (z-buffered triangles, Gouraud colour)
    yy = np.linspace(0, 1, size)[:, None, None]
    img = ((1 - yy) * np.array([150, 190, 240]) + yy * np.array([225, 235, 245])) * np.ones((size, size, 3))
    zbuf = np.full((size, size), np.inf)
    _raster_grid(
        np.ascontiguousarray(u),
        np.ascontiguousarray(v),
        np.ascontiguousarray(zc),
        np.ascontiguousarray(ok),
        np.ascontiguousarray(col),
        size,
        zbuf,
        img,
    )

    # distance haze on drawn pixels only
    hit = np.isfinite(zbuf)
    fog = np.clip((np.where(hit, zbuf, 0.0) - D * 0.8) / (D * 1.4), 0, 1)[..., None] * 0.35
    img = np.where(hit[..., None], img * (1 - fog) + np.array([200, 215, 235]) * fog, img)

    out = np.clip(img, 0, 255).astype(np.uint8)
    if overlay is not None:
        def proj(x, y, z):
            rx_, ry_, rz_ = np.asarray(x) - cam[0], np.asarray(y) - cam[1], np.asarray(z) - cam[2]
            zc_ = rx_ * fwd[0] + ry_ * fwd[1] + rz_ * fwd[2]
            xc_ = rx_ * right[0] + ry_ * right[1] + rz_ * right[2]
            yc_ = rx_ * upv[0] + ry_ * upv[1] + rz_ * upv[2]
            zs_ = np.where(zc_ > 1e-6, zc_, 1.0)
            return size / 2 + f * xc_ / zs_, size / 2 - f * yc_ / zs_ + size * 0.04, zc_

        out = overlay(out, zbuf, proj)
    dt = __import__("time").perf_counter() - t0
    info = {"azimuth_deg": azimuth_deg, "elevation_deg": elevation_deg, "distance": distance, "vert_exag": vert_exag,
            "colour": colour, "decimated_to": f"{n}x{n} (every {step} cell, {cell:.0f} m)", "cell_m": round(float(cell), 3), "seconds": round(dt, 2),
            "note": "azimuth is the compass direction the camera looks FROM (180 = south looking north)"}
    return png_bytes(out), info


def compose_tiles(tiles: list[tuple[bytes, str]], cols: int | None = None) -> bytes:
    """Labelled side-by-side composite of PNG tiles (variants)."""
    ims = [Image.open(io.BytesIO(b)).convert("RGB") for b, _ in tiles]
    n = len(ims)
    cols = cols or (n if n <= 3 else 2)
    rows = (n + cols - 1) // cols
    tw, th = ims[0].size
    pad, head = 6, 30
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + head) + (rows + 1) * pad), (24, 24, 28))
    d = ImageDraw.Draw(sheet)
    font = _font(15)
    for i, (im, (_, label)) in enumerate(zip(ims, tiles)):
        r, c = divmod(i, cols)
        x, y = pad + c * (tw + pad), pad + r * (th + head + pad)
        d.text((x + 4, y + 6), label[:int(tw / 8.2)], fill=(255, 255, 255), font=font)
        sheet.paste(im, (x, y + head))
    return png_bytes(np.asarray(sheet))
