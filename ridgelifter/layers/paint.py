"""Paint layers: a surface type over a footprint (polygon, brush strokes) and/or an altitude/slope/aspect rule.

Two stages, because a rule needs the FINAL ground:
  1. here, at composition: the geometric footprint (polygon feathered by `feather_m` + brush strokes) as a weight 0..1;
     it also carries the layer's noise / erosion multipliers, which the detail pass needs before there is any final ground;
  2. in the finishing pass: `rule_weight` on the finished height, multiplied in, then the surface ids.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from ridgelifter import profiles as P
from ridgelifter.kernel import LayerResult
from ridgelifter.geom import Grid, rasterise, resolve_shape
from ridgelifter.model import SURFACE_ID, Project


def surface_id(layer: dict) -> int:
    s = layer["surface"]
    return int(s) if isinstance(s, int) else SURFACE_ID[s]


def _stroke_window(grid: Grid, pts: np.ndarray, radius: float):
    c0 = max(int(np.floor((pts[:, 0].min() - radius) / grid.mpp)), 0)
    c1 = min(int(np.ceil((pts[:, 0].max() + radius) / grid.mpp)) + 2, grid.resolution)
    r0 = max(int(np.floor((grid.extent - (pts[:, 1].max() + radius)) / grid.mpp)), 0)
    r1 = min(int(np.ceil((grid.extent - (pts[:, 1].min() - radius)) / grid.mpp)) + 2, grid.resolution)
    return r0, r1, c0, c1


def _dist_to_polyline(pts: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    if len(pts) == 1:
        return np.hypot(X - pts[0, 0], Y - pts[0, 1])
    best = np.full(X.shape, np.inf)
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        denom = max(float(ab @ ab), 1e-9)
        t = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1]) / denom, 0.0, 1.0)
        best = np.minimum(best, np.hypot(X - (a[0] + t * ab[0]), Y - (a[1] + t * ab[1])))
    return best


def footprint_weight(project: Project, layer: dict, grid: Grid) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None, dict]:
    """(weight over a window, window, info). (None, None, info) means no geometric footprint: the layer covers the whole map."""
    res = grid.resolution
    info: dict = {}
    has_shape = layer["shape"]["kind"] == "derived" or len(layer["shape"].get("points", [])) >= 3
    has_strokes = bool(layer["strokes"])
    if not has_shape and not has_strokes:
        return None, None, info
    parts: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
    if has_shape:
        rs = resolve_shape(project, layer)
        if rs.empty:
            info["problem"] = rs.problem or "no shape"
        else:
            win = rasterise(rs, grid, layer["feather_m"] + 2 * grid.mpp)
            if win is not None:
                rsl, csl, wsl = win.world_slice(res)
                if rsl.stop > rsl.start and csl.stop > csl.start:
                    signed = (win.d_in - win.d_out)[wsl]
                    f = layer["feather_m"]
                    w = P.smoothstep((signed + f / 2.0) / f) if f > 0 else (win.inside[wsl]).astype(np.float32)
                    parts.append((w.astype(np.float32), (rsl.start, rsl.stop, csl.start, csl.stop)))
            info["area_km2"] = round(rs.geom.area / 1e6, 3)
    for st in layer["strokes"]:
        pts = np.asarray(st["points"], dtype=np.float64)
        R = st["radius_m"]
        r0, r1, c0, c1 = _stroke_window(grid, pts, R)
        if r1 <= r0 or c1 <= c0:
            continue
        X = grid.xs(c0, c1)[None, :]
        Y = grid.ys(r0, r1)[:, None]
        Xg, Yg = np.broadcast_arrays(X, Y)
        d = _dist_to_polyline(pts, Xg, Yg)
        core = R * st["hardness"]
        w = np.where(d <= core, 1.0, 1.0 - P.smoothstep((d - core) / max(R - core, 1e-6)))
        parts.append((w.astype(np.float32), (r0, r1, c0, c1)))
    if not parts:
        return np.zeros((1, 1), np.float32), (0, 1, 0, 1), info
    r0 = min(p[1][0] for p in parts)
    r1 = max(p[1][1] for p in parts)
    c0 = min(p[1][2] for p in parts)
    c1 = max(p[1][3] for p in parts)
    out = np.zeros((r1 - r0, c1 - c0), dtype=np.float32)
    for w, (a0, a1, b0, b1) in parts:
        sub = out[a0 - r0:a1 - r0, b0 - c0:b1 - c0]
        np.maximum(sub, w, out=sub)
    return out, (r0, r1, c0, c1), info


def eval_paint(project: Project, layer: dict, H_before: np.ndarray, grid: Grid, seed: int) -> LayerResult:
    info: dict = {"rule": "paint", "surface": layer["surface"], "has_rule": layer["rule"] is not None}
    w, crop, finfo = footprint_weight(project, layer, grid)
    info.update(finfo)
    if w is None:
        info["footprint"] = "the whole map" if layer["rule"] else "none (add a polygon, strokes or a rule)"
        return LayerResult(layer["id"], layer["name"], "paint", H_before, None, info=info)
    info["footprint"] = f"{int((w > 0.5).sum() * grid.mpp**2 / 1e4) / 100} km2 painted (geometry only)"
    return LayerResult(layer["id"], layer["name"], "paint", H_before, None, crop, w > 0.5, w, None, info, extras={"weight": w})


# ---------------------------------------------------------------------------
# Rules (evaluated on the finished ground)
# ---------------------------------------------------------------------------


def slope_aspect(H: np.ndarray, mpp: float) -> tuple[np.ndarray, np.ndarray]:
    gy, gx = np.gradient(H.astype(np.float64), mpp)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = np.degrees(np.arctan2(-gx, gy)) % 360.0  # 0 = faces north, clockwise (the v2 convention)
    return slope, aspect


def _step(x: np.ndarray, soft: float) -> np.ndarray:
    """1 where x > 0, with a smooth edge of half-width `soft` (0 = hard)."""
    if soft <= 0:
        return (x > 0).astype(np.float32)
    return P.smoothstep(x / (2.0 * soft) + 0.5).astype(np.float32)


def rule_weight(rule: dict, H: np.ndarray, sea: float, mpp: float, slope: np.ndarray | None = None, aspect: np.ndarray | None = None) -> np.ndarray:
    """0..1 where the rule holds. Altitudes are metres above sea level."""
    if slope is None or aspect is None:
        slope, aspect = slope_aspect(H, mpp)
    h = H - sea
    w = np.ones(H.shape, dtype=np.float32)
    sm, sd = rule["soft_m"], rule["soft_deg"]
    if rule["above_m"] is not None:
        w *= _step(h - rule["above_m"], sm)
    if rule["below_m"] is not None:
        w *= _step(rule["below_m"] - h, sm)
    if rule["slope_min_deg"] is not None:
        w *= _step(slope - rule["slope_min_deg"], sd)
    if rule["slope_max_deg"] is not None:
        w *= _step(rule["slope_max_deg"] - slope, sd)
    if rule["aspect_from_deg"] is not None:
        a0, a1 = rule["aspect_from_deg"], rule["aspect_to_deg"]
        if a1 - a0 < 360.0:  # v6: a window of 360 degrees or more is the full circle (it used to wrap to 0 and match nothing)
            half = ((a1 - a0) % 360.0) / 2.0
            centre = (a0 + half) % 360.0
            dev = np.abs((aspect - centre + 180.0) % 360.0 - 180.0)
            w *= _step(half - dev, sd * 2.0)
    return w


# --- registration (v6.2 R2) ---

from ridgelifter.registry import LayerType, fld, register  # noqa: E402


def _evaluate(ctx, layer):
    return eval_paint(ctx.project, layer, ctx.H_before, ctx.grid, ctx.seed)


# --- validation and defaults (moved out of model.py in v6.2 R2) ---

from ridgelifter.kernel import ModelError
from ridgelifter.validate import _num
from ridgelifter.model import normalise_points, normalise_shape, normalise_surface


_RULE_KEYS = {"above_m": None, "below_m": None, "slope_min_deg": None, "slope_max_deg": None, "aspect_from_deg": None, "aspect_to_deg": None, "soft_m": 20.0, "soft_deg": 4.0}


def _normalise_paint(d: dict) -> None:
    d["surface"] = normalise_surface(d["surface"])
    d["feather_m"] = _num(d, "feather_m", 0.0, 100000.0)
    d["noise_scale"] = _num(d, "noise_scale", 0.0, 20.0)
    d["erosion_scale"] = _num(d, "erosion_scale", 0.0, 20.0)
    d["roughness_m"] = _num(d, "roughness_m", 0.0, 500.0)
    d["opacity"] = _num(d, "opacity", 0.0, 1.0)
    strokes = []
    if not isinstance(d["strokes"], list):
        raise ModelError("strokes must be a list of {points, radius_m, hardness}")
    for i, st in enumerate(d["strokes"]):
        if not isinstance(st, dict) or "points" not in st:
            raise ModelError(f"strokes[{i}] needs 'points' (world metres)")
        extra = set(st) - {"points", "radius_m", "hardness"}
        if extra:
            raise ModelError(f"strokes[{i}] has unknown field(s) {sorted(extra)}; a stroke has points, radius_m, hardness")
        pts = normalise_points(st["points"], f"strokes[{i}].points")
        if not pts:
            raise ModelError(f"strokes[{i}].points is empty")
        strokes.append({"points": pts, "radius_m": _num({"radius_m": st.get("radius_m", 40.0)}, "radius_m", 1.0, 100000.0, f"strokes[{i}]."),
                        "hardness": _num({"hardness": st.get("hardness", 0.5)}, "hardness", 0.0, 1.0, f"strokes[{i}].")})
    d["strokes"] = strokes
    r = d["rule"]
    if r is not None:
        if not isinstance(r, dict):
            raise ModelError("rule must be null or an object like {above_m: 1400, slope_max_deg: 45}")
        extra = set(r) - set(_RULE_KEYS)
        if extra:
            raise ModelError(f"rule has unknown field(s) {sorted(extra)}; a rule has {sorted(_RULE_KEYS)}")
        out = {}
        for k, dv in _RULE_KEYS.items():
            v = r.get(k, dv)
            if v is None:
                out[k] = None
                continue
            lo, hi = (-100000.0, 100000.0) if k in ("above_m", "below_m") else ((0.0, 360.0) if "aspect" in k else (0.0, 100000.0 if k == "soft_m" else 90.0))
            out[k] = _num({k: v}, k, lo, hi, "rule.")
        if not any(out[k] is not None for k in ("above_m", "below_m", "slope_min_deg", "slope_max_deg", "aspect_from_deg")):
            raise ModelError("a rule needs at least one condition: above_m, below_m, slope_min_deg, slope_max_deg or aspect_from_deg + aspect_to_deg")
        if (out["aspect_from_deg"] is None) != (out["aspect_to_deg"] is None):
            raise ModelError("aspect_from_deg and aspect_to_deg go together (a compass window; it may run through north, e.g. 300 -> 60)")
        d["rule"] = out


def _defaults() -> dict:
    return {
                "surface": "snow",
                "shape": {"kind": "polygon", "points": [], "holes": []},
                "strokes": [],
                "feather_m": 60.0,
                "rule": None,
                "noise_scale": 1.0,
                "erosion_scale": 1.0,
                "roughness_m": 0.0,
                "opacity": 1.0,
            }


FIELDS = {
    "surface": fld("the surface this layer paints: sand, grass, forest, rock, desert, snow (or a custom id 7..250)", values={"sand": "beach and dune sand", "grass": "grass", "forest": "forest floor", "rock": "bare rock", "desert": "desert ground", "snow": "snow"}, related=['rule', 'strokes', 'shape']),
    "shape": fld("optional footprint polygon (empty = none)"),
    "strokes": fld("[{'points': [[x, y]...], 'radius_m': 40, 'hardness': 0.5}]"),
    "feather_m": fld("how far the painted edge blends into its neighbours, metres", units='m', range=(0.0, 100000.0)),
    "rule": fld("{'above_m', 'below_m', 'slope_min_deg', 'slope_max_deg', 'aspect_from_deg', 'aspect_to_deg', 'soft_m', 'soft_deg'}"),
    "noise_scale": fld("multiplies the detail noise on painted ground (0.2 = a calm meadow, 2 = rough scree)", range=(0.0, 20.0)),
    "erosion_scale": fld("multiplies the droplet erosion on painted ground", range=(0.0, 20.0)),
    "roughness_m": fld("extra fine roughness on painted ground, metres", units='m', range=(0.0, 500.0)),
    "opacity": fld("how strongly the surface colour is drawn in renders, 0..1", range=(0.0, 1.0)),
}



def _normalise(d: dict, layer: dict) -> None:
    """Validate and complete `d` in place (`layer` is what the caller passed in, before defaults)."""
    d["shape"] = normalise_shape(d["shape"])
    _normalise_paint(d)


from ridgelifter.layers.paint_items import ITEMS as _STROKES  # noqa: E402
from ridgelifter.layers.shape_items import VERTICES as _VERTICES  # noqa: E402

register(LayerType("paint", _evaluate, defaults=_defaults, local=lambda l: l["shape"]["kind"] not in ("cell", "derived"), fields=FIELDS, normalise=_normalise, items={**_STROKES, "vertices": _VERTICES}, tools=('paint', 'brush', 'ui:surface', 'ui:brushr'), creates=('paint', 'brush'), group='Surface'))
