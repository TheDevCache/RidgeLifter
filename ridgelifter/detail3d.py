"""v8 D1, D2: what the agent's 3D render adds close up: a window of the ground on a finer grid (D2) and the markup draped on the terrain (D1).

The fine ground is the same whole-map evaluation on a finer grid that `render(region, resolution)` uses (preview.py); the 3D picture is then made from a cut-out of it
around the camera's target, so the mesh is drawn at the fine cell size instead of the whole map decimated to about 1000 cells.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from core.context import GenContext
from ridgelifter.model import Project
from ridgelifter.preview import grid_for_cell
from ridgelifter.toolkit import _pts

CELL_BUDGET = 2_000_000  # cells in the window: about 1414 m on a side at 1 m
TARGET_CELL_M = 1.0
_STATUS_ALPHA = {"open": 255, "acknowledged": 190, "done": 110}


@dataclass
class Plan:
    n: int  # cells along the side of the whole-map fine grid
    cell_m: float  # the size of one cell on it
    window: tuple[float, float, float, float]  # x0, y0, x1, y1 in map metres: what the picture is cut to
    asked_m: float = 0.0  # the cell size wanted before the memory budget held it back


def frame_window_m(project: Project, distance: float, elevation_deg: float) -> float:
    """About how much ground the camera sees around its target: the framed width (distance x extent), stretched along the view when the camera is low."""
    s = max(math.sin(math.radians(min(max(elevation_deg, 5.0), 89.5))), 0.4)
    return float(min(project.extent_m, distance * project.extent_m * 1.6 / s))


def plan(project: Project, target_m, distance: float, elevation_deg: float, cell_m: float | None = None) -> Plan | None:
    """The fine grid and window for a close look, or None when the editing grid is already as fine as would be used (or nothing frames a small area)."""
    mpp = float(project.world["metres_per_pixel"])
    ext = project.extent_m
    if cell_m is not None and cell_m <= 0:
        return None
    if target_m is None and cell_m is None:
        return None
    win = frame_window_m(project, distance, elevation_deg)
    want = float(cell_m) if cell_m else max(TARGET_CELL_M, win / math.sqrt(CELL_BUDGET))
    if want >= mpp * 0.99:
        return None
    n = grid_for_cell(project, want)  # held to the memory budget: on a big map the finest grid that fits
    if n is None:
        return None
    cx, cy = (ext / 2, ext / 2) if target_m is None else (float(target_m[0]), float(target_m[1]))
    half = min(win, ext) / 2
    x0, y0 = min(max(cx - half, 0.0), ext - 2 * half), min(max(cy - half, 0.0), ext - 2 * half)
    return Plan(n, ext / (n - 1), (x0, y0, x0 + 2 * half, y0 + 2 * half), want)


def cut_context(ctx: GenContext, project: Project, window: tuple[float, float, float, float]) -> tuple[GenContext, tuple[float, float]]:
    """The 3D renderer's context cut to the window: (the cut context, the window's centre in map metres). Rows run south, so the window's north edge is its first row."""
    h = ctx.height
    res = h.shape[0]
    ext = project.extent_m
    cell = ext / (res - 1)
    x0, y0, x1, y1 = window
    c0, c1 = int(round(x0 / cell)), int(round(x1 / cell)) + 1
    r0, r1 = int(round((ext - y1) / cell)), int(round((ext - y0) / cell)) + 1
    c0, r0 = max(c0, 0), max(r0, 0)
    c1, r1 = min(c1, res), min(r1, res)
    side = min(c1 - c0, r1 - r0)  # the renderer wants a square
    c1, r1 = c0 + side, r0 + side

    def crop(a):
        return None if a is None else a[r0:r1, c0:c1]

    cfg = copy.deepcopy(ctx.cfg)  # the cached finished context is shared: never change its own settings
    cfg.world.resolution = side
    out = GenContext(cfg=cfg, height=crop(h), land_mask=crop(ctx.land_mask), masks={k: crop(v) for k, v in ctx.masks.items()}, water_mask=crop(ctx.water_mask),
                     layers={k: crop(v) for k, v in (ctx.layers or {}).items()})
    return out, ((c0 + (side - 1) / 2) * cell, ext - (r0 + (side - 1) / 2) * cell)


def _hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def markup_overlay(project: Project, ctx: GenContext, centre_m: tuple[float, float], vert_exag: float, mode: str = "follow"):
    """The callback `core.views.render_3d` calls with the finished picture, its depth buffer and a projection: it draws the markup layers draped on the ground (lines, areas, pins, text labels), hiding the parts the terrain hides. Same colours and rules as the 2D render."""
    h = ctx.height.astype(np.float64)
    n = h.shape[0]
    cell = ctx.cfg.world.metres_per_pixel * 1.0
    sea = ctx.cfg.world.sea_level
    half = (n - 1) * cell / 2

    def ground(x: np.ndarray, y: np.ndarray) -> np.ndarray:  # x, y relative to the window centre; the height above sea times the exaggeration, as the renderer has it
        fx = np.clip((x + half) / cell, 0, n - 1)
        fy = np.clip((half - y) / cell, 0, n - 1)
        j0, i0 = np.minimum(fx.astype(int), n - 2), np.minimum(fy.astype(int), n - 2)
        tx, ty = fx - j0, fy - i0
        v = h[i0, j0] * (1 - tx) * (1 - ty) + h[i0, j0 + 1] * tx * (1 - ty) + h[i0 + 1, j0] * (1 - tx) * ty + h[i0 + 1, j0 + 1] * tx * ty
        return (np.maximum(v, sea) - sea) * vert_exag

    def drape(pts, closed: bool, step: float) -> np.ndarray:
        """The polyline cut every `step` metres, relative to the window centre: an (m, 2) array."""
        p = np.asarray(pts, dtype=float) - np.asarray(centre_m)
        if closed and len(p) > 2:
            p = np.vstack([p, p[:1]])
        out = [p[:1]]
        for a, b in zip(p[:-1], p[1:]):
            k = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
            out.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
        return np.vstack(out)

    def overlay(img: np.ndarray, zbuf: np.ndarray, proj) -> np.ndarray:
        size = img.shape[0]
        im = Image.fromarray(img)
        draw = ImageDraw.Draw(im, "RGBA")
        lift = max(0.5, cell * 0.6)

        def screen(xy: np.ndarray):
            z = ground(xy[:, 0], xy[:, 1]) + lift
            u, v, zc = proj(xy[:, 0], xy[:, 1], z)
            vis = np.zeros(len(u), dtype=bool)
            ok = (zc > 0) & (u >= 0) & (u < size) & (v >= 0) & (v < size)
            ui, vi = np.clip(u.astype(int), 0, size - 1), np.clip(v.astype(int), 0, size - 1)
            vis[ok] = zc[ok] <= zbuf[vi[ok], ui[ok]] * 1.002 + lift * 2  # not behind the terrain
            return u, v, vis

        def line(xy, rgb, a, width):
            u, v, vis = screen(xy)
            run: list[tuple[float, float]] = []
            for k in range(len(u)):
                if vis[k]:
                    run.append((float(u[k]), float(v[k])))
                    continue
                if len(run) > 1:
                    draw.line(run, fill=rgb + (a,), width=width, joint="curve")
                run = []
            if len(run) > 1:
                draw.line(run, fill=rgb + (a,), width=width, joint="curve")

        def text(at, label, rgb, a):
            u, v, vis = screen(np.asarray([at], dtype=float) - np.asarray(centre_m))
            if vis[0] and label:
                draw.text((u[0] + 8, v[0] - 14), label[:60], fill=(255, 255, 255, a), stroke_width=2, stroke_fill=rgb + (255,))

        step = max(cell * 2.0, half / 150)
        for layer in project.layers:
            if layer["type"] != "markup":
                continue
            if mode == "follow" and (not layer["visible"] or not layer.get("in_renders", True)):
                continue
            layer_a = float(layer.get("opacity", 1.0)) if mode == "follow" else 1.0
            for k, it in enumerate(layer["items"], 1):
                if (mode == "open" and it["status"] != "open") or (mode == "follow" and layer.get("hide_done") and it["status"] == "done"):
                    continue
                rgb = _hex_rgb(it.get("colour") or layer["colour"])
                a = int(_STATUS_ALPHA.get(it["status"], 255) * layer_a)
                pts, kind = it["points"], it["kind"]
                if kind in ("pen", "line", "arrow") and len(pts) >= 2:
                    line(drape(pts, False, step), rgb, a, 3)
                elif kind == "polygon" and len(pts) >= 3:
                    line(drape(pts, True, step), rgb, a, 3)
                elif kind == "pin":
                    u, v, vis = screen(np.asarray([pts[0]], dtype=float) - np.asarray(centre_m))
                    if vis[0]:
                        draw.ellipse([u[0] - 7, v[0] - 7, u[0] + 7, v[0] + 7], fill=rgb + (a,), outline=(0, 0, 0, 255), width=2)
                        draw.text((u[0] + 10, v[0] - 8), str(k), fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
                label = it["text"] or it["label"]
                if label and (kind != "pin" or True):
                    text(pts[0], label, rgb, a)
        return np.asarray(im)

    return overlay


def plan_for_call(project: Project, args: dict) -> Plan | None:
    """The plan a `render(view='3d')` call will use (dispatch asks, to tell whether it is a long read), or None when it will not look closer. Bad arguments give None: the tool refuses them itself."""
    a = args.get("args") if isinstance(args.get("args"), dict) else {}
    tgt = a.get("target")
    try:
        tm = None if tgt is None else _pts(project, [tgt], a.get("space", args.get("space", "norm")))[0]
        return plan(project, tm, float(a.get("distance", 1.0)), float(a.get("elevation_deg", 35.0)), a.get("cell_m"))
    except Exception:  # noqa: BLE001 - the tool says what is wrong with its arguments
        return None
