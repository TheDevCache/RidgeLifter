"""The finishing pass: detail noise, erosion, the network re-carve, water as its own layer, masks and surface.

The composition (compose.py) is the PREVIEW: fast, exact, metric. This pass turns it into the EXPORT: it reuses the v2
stages (noise, erosion, masks) through an adapter, so the look and the tuned numbers carry over, with the v3 additions:
  * per-zone / per-hill / per-paint `noise_scale`, `erosion_scale`; `crisp` layers and sea cliffs are protected;
  * the network bed is carved again AFTER erosion (and made monotone), so erosion cannot dam a river;
  * water is a separate surface: the ground height is never raised (TEMP 41); lakes, rivers and the sea get a level;
  * paint layers (polygon / strokes / altitude-slope-aspect rules) set the surface ids, soft edges blend in the colour map.
Everything is metric, so the same project finished at 1009 and at 4033 gives the same island (export parity, the design notes).
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy import ndimage

import ridgelifter.layers.network as NET
import ridgelifter.layers.paint as PNT
from ridgelifter.compose import Evaluation
from ridgelifter.layers.lake import outlet_mask
from ridgelifter.geom import Grid
from ridgelifter.model import SURFACE_ID, Project
from core.settings import RootConfig
from ridgelifter import border as BD, gullies as GU, heightfix as HF
from core.context import GenContext
from core import erosion as v2_erosion, masks as v2_masks, noise as v2_noise
from ridgelifter.fills import _fbm

DEFAULT_SNOW_SLOPE = 55.0


@dataclass
class Finished:
    height: np.ndarray  # ground only (float32, metres)
    water_surface: np.ndarray  # float32, NaN where dry: sea level, lake level or river level
    water_mask: np.ndarray  # bool
    masks: dict  # name -> array (the v2 masks; "surface" holds uint8 ids)
    ctx: object  # the v2 GenContext (for export)
    timings: dict
    meta: dict
    paint_stack: list = field(default_factory=list)  # [(surface id, weight float16 array)] in stack order, for the blended colour map
    key: str = ""
    seconds: float = 0.0


def v2_config(project: Project):
    w = project.world
    cfg = RootConfig()
    cfg.seed = int(w["seed"])
    cfg.world.resolution = w["resolution"]
    cfg.world.metres_per_pixel = w["metres_per_pixel"]
    cfg.world.sea_level = w["sea_level_m"]
    cfg.world.sea = w["sea"]
    cfg.world.max_elevation = w["max_elevation_m"]
    if not w["sea"]:
        cfg.noise.keep_land_above_sea = False  # v7.1 B1: no sea clamp
    det = w.get("detail") or {}
    for sec in ("noise", "erosion", "water", "masks"):
        for k, v in (det.get(sec) or {}).items():
            if k == "surface":
                for kk, vv in v.items():
                    setattr(cfg.masks.surface, kk, vv)
            else:
                setattr(getattr(cfg, sec), k, v)
    return cfg


def finish_key(project: Project, ev: Evaluation) -> str:
    h = hashlib.sha1()
    h.update((ev.keys[-1] if ev.keys else "none").encode())
    # v6 B18: the whole world (not only the detail settings), and every layer's visibility and type: anything the finishing pass could read
    h.update(json.dumps(project.world, sort_keys=True, default=str).encode())
    h.update(json.dumps([[lay["id"], lay["type"], lay["visible"]] for lay in project.layers]).encode())
    h.update(json.dumps(project.meta.get("locked_areas", []), sort_keys=True, default=str).encode())  # v6 X2: gullies leave locked areas alone
    h.update(b"finish-v2")
    return h.hexdigest()


class FinishCache:
    def __init__(self, capacity: int = 2):
        self.capacity = capacity
        self._d: dict[str, Finished] = {}
        self.verify_failures: list[dict] = []  # v6 2.2: filled when RIDGELIFTER_VERIFY_CACHE is on

    def get(self, key: str) -> Finished | None:
        f = self._d.get(key)
        if f is not None:
            self._d[key] = self._d.pop(key)  # most recent last
        return f

    def put(self, key: str, f: Finished) -> None:
        self._d[key] = f
        while len(self._d) > self.capacity:
            self._d.pop(next(iter(self._d)))


# ---------------------------------------------------------------------------
# Assembling the v2 "layers" from the layer results
# ---------------------------------------------------------------------------


def _paste(dst: np.ndarray, crop, src: np.ndarray, how: str) -> None:
    r0, r1, c0, c1 = crop
    sub = dst[r0:r1, c0:c1]
    s = src.astype(np.float32)
    if how == "max":
        np.maximum(sub, s, out=sub)
    elif how == "mul":
        sub *= s
    else:
        sub[...] = s


def assemble(project: Project, ev: Evaluation) -> dict:
    res = project.world["resolution"]
    L = {k: np.zeros((res, res), dtype=np.float32) for k in ("protect", "cliff_weight", "cliff_face", "beach_strip")}
    ns = np.ones((res, res), dtype=np.float32)
    es = np.ones((res, res), dtype=np.float32)
    rough = np.zeros((res, res), dtype=np.float32)
    sand = np.zeros((res, res), dtype=np.float32)
    for layer, r in zip(project.layers, ev.results):
        if not layer["visible"] or r.crop is None:
            continue
        for key, arr in r.extras.items():
            if key in L:
                _paste(L[key], r.crop, arr, "max")
        t = layer["type"]
        if t in ("zone", "hill") and r.alpha is not None:
            a = np.clip(r.alpha, 0.0, 1.0)
            if layer["noise_scale"] != 1.0:
                _paste(ns, r.crop, 1.0 + (layer["noise_scale"] - 1.0) * a, "mul")
            if layer["erosion_scale"] != 1.0:
                _paste(es, r.crop, 1.0 + (layer["erosion_scale"] - 1.0) * a, "mul")
        elif t == "relief" and r.alpha is not None:  # v6 X3: the mesh's relief keeps its own noise and erosion scales
            a = np.clip(r.alpha, 0.0, 1.0)
            if layer["noise_scale"] != 1.0:
                _paste(ns, r.crop, 1.0 + (layer["noise_scale"] - 1.0) * a, "mul")
            if layer["erosion_scale"] != 1.0:
                _paste(es, r.crop, 1.0 + (layer["erosion_scale"] - 1.0) * a, "mul")
        elif t == "dunes" and r.alpha is not None:  # v6 X1: a dune field is sand; its noise and erosion follow the layer's own scales
            a = np.clip(r.alpha, 0.0, 1.0)
            if layer["noise_scale"] != 1.0:
                _paste(ns, r.crop, 1.0 + (layer["noise_scale"] - 1.0) * a, "mul")
            if layer["erosion_scale"] != 1.0:
                _paste(es, r.crop, 1.0 + (layer["erosion_scale"] - 1.0) * a, "mul")
            if "sand" in r.extras:
                _paste(sand, r.crop, r.extras["sand"], "max")
        elif t == "paint" and "weight" in r.extras:
            wgt = np.clip(r.extras["weight"] * layer["opacity"], 0.0, 1.0)
            if layer["noise_scale"] != 1.0:
                _paste(ns, r.crop, 1.0 + (layer["noise_scale"] - 1.0) * wgt, "mul")
            if layer["erosion_scale"] != 1.0:
                _paste(es, r.crop, 1.0 + (layer["erosion_scale"] - 1.0) * wgt, "mul")
            if layer["roughness_m"] > 0:
                _paste(rough, r.crop, layer["roughness_m"] * wgt, "max")
        elif t == "network" and "cut" in r.extras:
            blur = ndimage.gaussian_filter(r.extras["cut"].astype(np.float32), 1.0)
            _paste(L["protect"], r.crop, np.clip(blur * 2.0, 0.0, 1.0), "max")
        if t == "hill" and layer["roughness_m"] > 0 and r.alpha is not None:
            _paste(rough, r.crop, layer["roughness_m"] * r.alpha, "max")
    return {"layers": L, "noise_scale": ns, "erosion_scale": es, "roughness": rough, "sand": sand}


# ---------------------------------------------------------------------------
# Surface: implicit surfaces, paint stack
# ---------------------------------------------------------------------------


def paint_surface(project: Project, ev: Evaluation, ground: np.ndarray, water: np.ndarray, recarved: dict) -> tuple[np.ndarray, list]:
    """(region_surface uint8, 255 = nothing painted; the stack of (surface id, weight) for the blended colour map)."""
    res = project.world["resolution"]
    sea, mpp = project.world["sea_level_m"], project.world["metres_per_pixel"]
    out = np.full((res, res), 255, dtype=np.uint8)
    stack: list = []
    slope, aspect = PNT.slope_aspect(ground, mpp)

    def put(sid: int, w: np.ndarray, opacity: float = 1.0) -> None:
        w = np.clip(w * opacity, 0.0, 1.0).astype(np.float32)
        out[w >= 0.5] = sid
        if w.any():
            stack.append((sid, w.astype(np.float16)))

    for layer, r in zip(project.layers, ev.results):
        if not layer["visible"]:
            continue
        t = layer["type"]
        if t == "zone" and r.crop is not None:
            r0, r1, c0, c1 = r.crop
            f = layer["fill"]
            if f["type"] == "mountain" and f["snowline_m"] is not None:
                rule = {"above_m": f["snowline_m"], "below_m": None, "slope_min_deg": None, "slope_max_deg": DEFAULT_SNOW_SLOPE, "aspect_from_deg": None, "aspect_to_deg": None, "soft_m": 15.0, "soft_deg": 6.0}
                w = np.zeros((res, res), dtype=np.float32)
                w[r0:r1, c0:c1] = np.clip(r.alpha, 0, 1) * r.inside
                put(SURFACE_ID["snow"], w * PNT.rule_weight(rule, ground, sea, mpp, slope, aspect))
        elif t == "dunes" and r.crop is not None and "sand" in r.extras and r.extras["sand"].any():
            r0, r1, c0, c1 = r.crop
            w = np.zeros((res, res), dtype=np.float32)
            w[r0:r1, c0:c1] = r.extras["sand"]
            put(SURFACE_ID["sand"], w)
        elif t == "network" and layer["surface"] is not None and layer["id"] in recarved:
            w = recarved[layer["id"]]["footprint"]
            put(layer["surface"] if isinstance(layer["surface"], int) else SURFACE_ID[layer["surface"]], w)
        elif t == "paint":
            sid = PNT.surface_id(layer)
            w = np.ones((res, res), dtype=np.float32)
            if "weight" in r.extras and r.crop is not None:
                w = np.zeros((res, res), dtype=np.float32)
                r0, r1, c0, c1 = r.crop
                w[r0:r1, c0:c1] = r.extras["weight"]
            elif r.info.get("footprint", "").startswith("none"):
                continue
            if layer["rule"] is not None:
                w = w * PNT.rule_weight(layer["rule"], ground, sea, mpp, slope, aspect)
            put(sid, w, layer["opacity"])
    out[water] = 255  # water is decided by the water mask, never painted over
    return out, stack


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------


def _outlet_level(project, ev, outlet: dict):
    """Water level at an outlet node {layer, node}: the river's water surface there (its pinned water_m, if any); None when the node cannot be found."""
    for layer, r in zip(project.layers, ev.results):
        if layer["type"] != "network" or layer["name"] != outlet["layer"] and layer["id"] != outlet["layer"]:
            continue
        nd = r.data.get("net") if r.data else None
        if nd is None or outlet["node"] not in nd.node_water:
            return None
        return float(nd.node_water[outlet["node"]])
    return None


def lake_cells(project: Project, ev: Evaluation, ground: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """(lake mask, lake level (NaN dry), one record per lake) over `ground`: the water a zone flagged as a lake stands in, at its level.
    The level was fixed when the lake was cut (layers/lake.py); the water is the part of the outline whose ground lies below it.
    Used by the finishing pass (on the finished ground) and by the preview (on the composition), so a lake shows in both."""
    w = project.world
    res, mpp = w["resolution"], w["metres_per_pixel"]
    grid = Grid(res, mpp)
    lake_mask = np.zeros((res, res), dtype=bool)
    lake_level = np.full((res, res), np.nan, dtype=np.float32)
    info: list[dict] = []
    for layer, r in zip(project.layers, ev.results):
        spec = layer.get("water") if layer["type"] == "zone" else None
        level = r.info.get("lake_level_m")
        if not spec or not layer["visible"] or r.crop is None or r.inside is None or level is None:
            continue
        r0, r1, c0, c1 = r.crop
        inside = np.zeros((res, res), dtype=bool)
        inside[r0:r1, c0:c1] = r.inside
        cells = inside & (ground < level)
        lake_mask |= cells
        lake_level[cells] = np.where(np.isnan(lake_level[cells]), level, np.maximum(lake_level[cells], level))
        rim = ndimage.binary_dilation(inside, iterations=2) & ~inside  # the ground just outside: if it lies below the water, the lake spills there
        low = rim & (ground < level - 0.3)
        if low.any() and spec.get("outlets"):  # an outlet is not a spill (v7.3 C1)
            ly, lx = np.nonzero(low)
            off = outlet_mask(project, ev.results, len(project.layers), spec["outlets"], None, grid, grid.xs(0, res)[lx], grid.ys(0, res)[ly])
            low[ly[off], lx[off]] = False
        rec = {"layer": layer["name"], "level": spec["level"], "level_m": round(level, 2), "area_m2": round(float(cells.sum()) * mpp * mpp, 1)}
        if low.any():
            j = int(np.argmax(low))
            rec["spills_at"] = [round(float(grid.xs(0, res)[j % res]), 1), round(float(grid.ys(0, res)[j // res]), 1)]
        if r.info.get("outlet_problem"):
            rec["outlet_problem"] = r.info["outlet_problem"]
        info.append(rec)
    return lake_mask, lake_level, info


def _locked_mask(project: Project, grid: Grid) -> np.ndarray:
    """The cells inside any locked area (the gully stage leaves them alone)."""
    res = grid.resolution
    out = np.zeros((res, res), dtype=bool)
    for a in project.meta.get("locked_areas", []) or []:
        pts = a.get("points") or []
        if len(pts) < 3:
            continue
        poly = shapely.Polygon([(float(x), float(y)) for x, y in pts])
        x0, y0, x1, y1 = poly.bounds
        c0, c1 = max(int(np.floor(x0 / grid.mpp)), 0), min(int(np.ceil(x1 / grid.mpp)) + 1, res)
        r0, r1 = max(int(np.floor((grid.extent - y1) / grid.mpp)), 0), min(int(np.ceil((grid.extent - y0) / grid.mpp)) + 1, res)
        if r1 <= r0 or c1 <= c0:
            continue
        X = grid.xs(c0, c1)[None, :]
        Y = grid.ys(r0, r1)[:, None]
        Xg, Yg = np.broadcast_arrays(X, Y)
        out[r0:r1, c0:c1] |= shapely.contains_xy(poly, Xg, Yg)
    return out


def gully_inputs(project: Project, ev: Evaluation, grid: Grid):
    """(density map, depth map, settings) for the gully stage, or None when no gullies are asked for anywhere (so the stage costs nothing and an
    old project finishes exactly as before). The world default (world.detail.gullies) holds everywhere; a ridge's, zone's or hill's own
    {density, depth_m} replaces it inside that layer's footprint, weighted by how much the layer shapes the ground there."""

    eff = GU.world_settings(project)
    res = grid.resolution
    dens = np.full((res, res), eff["density"], dtype=np.float32)
    depth = np.full((res, res), eff["depth_m"], dtype=np.float32)
    any_on = eff["density"] > 0
    for layer, r in zip(project.layers, ev.results):
        g = layer.get("gullies") or {}
        if not g or not layer["visible"]:
            continue
        w = None
        if layer["type"] == "ridge":
            gw = r.extras.get("gully_w")
            w = None if gw is None else np.clip(gw, 0.0, 1.0).astype(np.float32)
        elif layer["type"] in ("zone", "hill") and r.alpha is not None and r.crop is not None:
            w = np.zeros((res, res), dtype=np.float32)
            _paste(w, r.crop, np.clip(r.alpha, 0.0, 1.0), "set")
        if w is None:
            continue
        if "density" in g:
            dens = dens * (1.0 - w) + float(g["density"]) * w
            any_on = any_on or g["density"] > 0
        if "depth_m" in g:
            depth = depth * (1.0 - w) + float(g["depth_m"]) * w
    return (dens, depth, eff) if any_on else None


def _heightfix(project: Project, grid: Grid, ctx, ground: np.ndarray, sea: float) -> np.ndarray:
    """v7 D3: despike and cap the steps of the whole ground (what a heightfield can draw); locked areas stay as they are. Records the report and the capped faces on ctx."""

    ecfg = ctx.cfg.erosion
    frz = _locked_mask(project, grid)
    frz = frz if frz.any() else None
    if ecfg.strata_step_m > 0:
        ground = HF.strata(ground, sea, ecfg.strata_step_m, ecfg.strata_strength, ecfg.strata_sharpness, frz)
        ctx.meta["strata"] = {"step_m": ecfg.strata_step_m, "strength": ecfg.strata_strength, "sharpness": ecfg.strata_sharpness}
    g, n_sp = HF.despike(ground, ecfg.spike_fix_m, frz)
    g, capped, rep = HF.limit_slope(g, grid.mpp, ecfg.cliff_cap_deg, sea if project.world["sea"] else -1.0e9, frz)
    rep["spikes_fixed"] = n_sp
    g = g.astype(np.float32)
    ctx.height = g
    if capped.any():
        ctx.layers["cliff_capped"] = capped.astype(np.float32)
    ctx.meta["heightfix"] = rep
    return g


def _border(ground: np.ndarray, mpp: float, border: dict) -> np.ndarray:
    """v7.1 B4: the map-edge strip, last of all the ground changes (see ridgelifter/border.py)."""
    out, _ = BD.apply(ground, mpp, border)
    return out


def finish(project: Project, ev: Evaluation, progress=None) -> Finished:
    t_all = time.perf_counter()
    cfg = v2_config(project)
    w = project.world
    res, mpp, sea = w["resolution"], w["metres_per_pixel"], w["sea_level_m"]
    grid = Grid(res, mpp)
    timings: dict = {}

    def stage(name: str, fn):
        t0 = time.perf_counter()
        out = fn()
        timings[name] = round(time.perf_counter() - t0, 3)
        if progress:
            progress(name, 1.0)
        return out

    comp = ev.height.astype(np.float32)
    asm = stage("assemble", lambda: assemble(project, ev))
    ctx = GenContext(cfg=cfg, height=comp.copy(), land_mask=(comp > sea) if w["sea"] else np.ones(comp.shape, dtype=bool))
    L = asm["layers"]
    ctx.layers["protect"] = L["protect"]
    ctx.layers["noise_scale"] = asm["noise_scale"]
    ctx.layers["erosion_scale"] = asm["erosion_scale"]
    if L["cliff_weight"].any():
        ctx.layers["cliff_weight"] = L["cliff_weight"]
        ctx.layers["cliff_face"] = L["cliff_face"]
        ctx.layers["beach_strip"] = L["beach_strip"]
    ctx.sand_mask = asm["sand"]

    ctx = stage("noise", lambda: v2_noise.run(ctx, None))
    if asm["roughness"].any():  # paint / hill `roughness_m`: extra fine noise inside the footprint

        X = grid.xs(0, res)[None, :]
        Y = grid.ys(0, res)[:, None]
        Xg, Yg = np.broadcast_arrays(X, Y)
        nz = _fbm(Xg, Yg, 60.0, int(w["seed"]) + 4242, 4)
        amp = asm["roughness"] * (1.0 - L["protect"])
        ctx.height = np.where(ctx.land_mask, ctx.height + amp * nz, ctx.height).astype(np.float32)
    gul = gully_inputs(project, ev, grid)
    if gul is not None:  # v6 X2: gullies on the noised ground, before droplet erosion

        def gullies() -> None:
            dens, depth, eff = gul
            lakes, _, _ = lake_cells(project, ev, ctx.height)
            excl = (L["protect"] > 0.3) | (L["cliff_weight"] > 0.05) | (asm["sand"] > 0.05) | lakes | _locked_mask(project, grid)
            new, info = GU.apply(ctx.height, sea if w["sea"] else -1.0e9, dens, depth, excl, mpp, eff)
            ctx.height = new
            ctx.meta["gullies"] = info

        stage("gullies", gullies)
    if cfg.erosion.enabled:
        ctx = stage("erosion", lambda: v2_erosion.run(ctx, None))
    else:
        ctx.flow = np.zeros_like(ctx.height)

    ground = ctx.height.astype(np.float32)

    ground = stage("heightfix", lambda: _heightfix(project, grid, ctx, ground, sea))


    # the network bed again, after erosion
    recarved: dict = {}

    def recarve() -> None:
        g = ground
        for layer, r in zip(project.layers, ev.results):
            if layer["type"] != "network" or not layer["visible"]:
                continue
            nd = r.data.get("net") if r.data else None
            if nd is None or nd.n == 0:
                continue
            r0, r1, c0, c1 = r.crop
            X = grid.xs(c0, c1)[None, :]
            Y = grid.ys(r0, r1)[:, None]
            Xg, Yg = np.broadcast_arrays(X, Y)
            new, level, cut, core = NET.apply(nd, Xg, Yg, g[r0:r1, c0:c1], grid, exact_core=True)
            if nd.pools:
                NET.apply_pools(nd, Xg, Yg, new, level)
            if nd.kind != "path":
                _monotone_thalweg(nd, new, grid, c0, r0)
            g[r0:r1, c0:c1] = new
            fp = np.zeros((res, res), dtype=np.float32)
            fp[r0:r1, c0:c1] = core
            lv = np.full((res, res), np.nan, dtype=np.float32)
            lv[r0:r1, c0:c1] = level
            recarved[layer["id"]] = {"level": lv, "footprint": fp, "kind": nd.kind}

    stage("network_recarve", recarve)
    ground = stage("border", lambda: _border(ground, mpp, w["border"]))
    ctx.height = ground

    # water as its own layer
    lakes_info: list[dict] = []

    def water():
        land = (ground > sea) if w["sea"] else np.ones(ground.shape, dtype=bool)
        sea_mask = ~land
        #: NO automatic lakes. Hollows left by noise and erosion stay dry ground. A lake exists only where a zone flags it.
        lake_mask, lake_level, found = lake_cells(project, ev, ground)
        lakes_info.extend(found)
        ws = np.full((res, res), np.nan, dtype=np.float32)
        ws[sea_mask] = sea
        ws[lake_mask] = lake_level[lake_mask]
        river_wet = np.zeros_like(land)
        for rec in recarved.values():
            if rec["kind"] == "path":
                continue
            lv = rec["level"]
            wet = np.isfinite(lv) & (ground < lv + 0.02)
            river_wet |= wet
            cur = np.where(np.isnan(ws), -1e9, ws)
            ws = np.where(wet, np.maximum(cur, lv), ws).astype(np.float32)
        return ws, (sea_mask | lake_mask | river_wet), lake_mask, river_wet

    ws, water_mask, lake_mask, river_wet = stage("water", water)
    ctx.water_mask = water_mask
    ctx.layers["water_surface"] = ws
    ctx.layers["lake"] = lake_mask.astype(np.uint8)
    ctx.layers["river"] = river_wet.astype(np.float32)

    def surf():
        return paint_surface(project, ev, ground, water_mask, recarved)

    region, stack = stage("surface", surf)
    ctx.layers["region_surface"] = region
    ctx = stage("masks", lambda: v2_masks.run(ctx, None))
    ctx.meta["water"] = {"lake_pixels": int(lake_mask.sum()), "river_pixels": int(river_wet.sum()), "sea_pixels": int((~(ground > sea)).sum()) if w["sea"] else 0, "lakes": lakes_info}
    fin = Finished(ground, ws, water_mask, ctx.masks, ctx, timings, dict(ctx.meta), stack, key=finish_key(project, ev), seconds=round(time.perf_counter() - t_all, 3))
    return fin


def _monotone_thalweg(nd: NET.NetData, new: np.ndarray, grid: Grid, c0: int, r0: int) -> None:
    """The bed never rises on its way to the mouth, whatever the grid did: running minimum along each link's own cells."""
    H, W = new.shape
    for li, (a, b, s0, s1) in enumerate(nd.links):
        idx = np.nonzero(nd.link == li)[0]
        idx = idx[np.argsort(nd.along[idx], kind="stable")]
        cc = np.clip(np.round(nd.X[idx] / grid.mpp).astype(int) - c0, 0, W - 1)
        rr = np.clip(np.round((grid.extent - nd.Y[idx]) / grid.mpp).astype(int) - r0, 0, H - 1)
        vals = new[rr, cc].astype(np.float64)
        new[rr, cc] = np.minimum(vals, np.minimum.accumulate(vals)).astype(np.float32)
