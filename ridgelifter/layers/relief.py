"""v6 phase X3: the Relief layer. Heights taken from a guide mesh (or heightmap) layer, under a mask, so the mesh's relief reaches the build only where
the person says. The mesh itself is still never scored or fitted; this layer is the one deliberate way its heights enter the ground.

  M      the mesh's top surface on the project grid (absolute metres, NaN where it has no data), from guide.height_grid
  Mb     its low-pass (a Gaussian with sigma = band_m / 2 metres; cells without data do not pull the average toward zero)
  band   broad: Mb | detail: M - Mb | full: M, then  B = band * scale + offset_m
  add    ground + B
  set    full: B | broad: the ground's own detail (ground - its low-pass) + B | detail: the ground's low-pass + B
         (so "set" replaces the chosen band of the ground with the mesh's, and leaves the rest)
  result ground + w * (new - ground),  w = mask (polygon with feather, or a paint layer's weight) x where the mesh has data x coast ramp x island clip

Everything is in metres (sigma, feather, fade), and the window around the mask carries enough margin for the filters, so the result at a cell does not depend on
where the mask's bounding box happens to lie.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
from core.blur import blur

from ridgelifter import guide as G
from ridgelifter.kernel import LayerResult
from ridgelifter.geom import Grid
from ridgelifter.layers.paint import footprint_weight
from ridgelifter.layers.ridge import land_mask
from ridgelifter.layers.relief_items import stamp_grid, normalise_placement
from ridgelifter.compose import layer_signature


def _empty(layer: dict, H_before: np.ndarray, why: str, **extra) -> LayerResult:
    return LayerResult(layer["id"], layer["name"], "relief", H_before, None, info={"rule": "relief", "problem": why, **extra})


def _find(project, key, kind: str):
    if not key:
        return None
    return next((x for x in project.layers if x["type"] == kind and key in (x["id"], x["name"])), None)


def _lowpass(a: np.ndarray, sigma: float, valid: np.ndarray | None = None) -> np.ndarray:
    """Gaussian low-pass; with `valid`, cells without data are left out of the average (normalised convolution)."""
    if valid is None:
        return blur(a.astype(np.float32), sigma, mode="nearest", truncate=3.0)
    num = blur(np.where(valid, a, 0.0).astype(np.float32), sigma, mode="nearest", truncate=3.0)
    den = blur(valid.astype(np.float32), sigma, mode="nearest", truncate=3.0)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), np.nan).astype(np.float32)


def band_of(M: np.ndarray, valid: np.ndarray, band: str, sigma: float, sigma_hi: float | None = None) -> np.ndarray:
    """bandpass (v7 D1): what is coarser than the small scale and finer than the large one, low-pass(sigma) - low-pass(sigma_hi), so a low-poly mesh's facets
    (finer than sigma) and its overall slope (coarser than sigma_hi) are both left out."""
    if band == "full":
        return M
    if band == "bandpass":
        return _lowpass(M, sigma, valid) - _lowpass(M, sigma_hi if sigma_hi is not None else sigma * 4.0, valid)
    Mb = _lowpass(M, sigma, valid)
    return Mb if band == "broad" else (M - Mb)


def combine(G0: np.ndarray, B: np.ndarray, mode: str, band: str, sigma: float, sigma_hi: float | None = None) -> np.ndarray:
    """The ground this layer asks for (before the mask weight)."""
    if mode == "add":
        return G0 + B
    if band == "full":
        return B
    if band == "bandpass":  # replace the ground's own band of the same width
        return G0 - (_lowpass(G0, sigma) - _lowpass(G0, sigma_hi if sigma_hi is not None else sigma * 4.0)) + B
    Gb = _lowpass(G0, sigma)
    return (G0 - Gb) + B if band == "broad" else Gb + B


def eval_relief(project, layer: dict, H_before: np.ndarray, grid: Grid, seed: int, results: list) -> LayerResult:
    res, mpp = grid.resolution, grid.mpp
    mesh = _find(project, layer["mesh"], "mesh")
    if layer["mesh"] is None:
        return _empty(layer, H_before, "no mesh: set `mesh` to the name of a guide mesh layer")
    if mesh is None:
        return _empty(layer, H_before, f"there is no mesh layer named {layer['mesh']!r}")
    root = G.current_root()
    if root is None:
        return _empty(layer, H_before, "the generator folder is not known here, so the mesh file cannot be read")
    try:
        Z = G.height_grid(SimpleNamespace(project=project, root=root, access=G.current_access()), mesh)
    except Exception as e:  # noqa: BLE001: a missing file or an unplaced mesh is a problem to show, not a crash of the whole stack
        return _empty(layer, H_before, str(e))

    if layer.get("placements"):  # v7 E8: the source placed (and turned, enlarged) once per placement

        Z = stamp_grid(Z, layer["placements"], mpp)

    # --- the mask -------------------------------------------------------------------------------------
    info: dict = {"rule": "relief", "mesh": mesh["name"], "band": layer["band"], "mode": layer["mode"]}
    mask_layer = layer.get("mask_layer")
    if mask_layer:
        pl = _find(project, mask_layer, "paint")
        if pl is None:
            return _empty(layer, H_before, f"there is no paint layer named {mask_layer!r}")
        rr = next((results[i] for i, x in enumerate(project.layers) if x["id"] == pl["id"] and i < len(results)), None)
        if rr is None or rr.crop is None or "weight" not in rr.extras:
            return _empty(layer, H_before, f"the paint layer {mask_layer!r} must lie BELOW this layer in the stack (and have something painted)")
        r0, r1, c0, c1 = rr.crop
        w0 = np.clip(rr.extras["weight"] * float(pl["opacity"]), 0.0, 1.0).astype(np.float32)
        crop = rr.crop
    else:
        shim = {"id": layer["id"], "shape": layer["shape"], "strokes": [], "feather_m": layer["feather_m"]}
        w0, crop, finfo = footprint_weight(project, shim, grid)
        info.update(finfo)
        if w0 is None or crop is None:
            return _empty(layer, H_before, "no mask: draw the area the mesh's relief should reach (or set mask_layer)")
        r0, r1, c0, c1 = crop

    # --- the window with margin for the filters and the coast ramp -----------------------------------------
    if layer["band"] == "bandpass":  # [small scale, large scale] in metres
        sigma = max(layer["bandpass_m"][0] / 2.0 / mpp, 0.5)
        sigma_hi = max(layer["bandpass_m"][1] / 2.0 / mpp, sigma * 1.5)
    else:
        sigma = max(layer["band_m"] / 2.0 / mpp, 0.5)
        sigma_hi = None
    radius = int(3.0 * (sigma_hi or sigma) + 0.5) + 2
    fade = layer["coast_fade_m"]
    margin = max(radius, int(math.ceil(fade / mpp)) + 2 if fade > 0 else 0) + 1
    R0, R1, C0, C1 = max(r0 - margin, 0), min(r1 + margin, res), max(c0 - margin, 0), min(c1 + margin, res)
    Zw = Z[R0:R1, C0:C1].astype(np.float32)
    valid = np.isfinite(Zw)
    if not valid[r0 - R0:r1 - R0, c0 - C0:c1 - C0][w0 > 0.0].any():
        return _empty(layer, H_before, "the mesh has no data under the mask (is it placed over this part of the map? align_mesh)", **{k: v for k, v in info.items() if k != "rule"})
    Mz = np.where(valid, Zw, 0.0)
    B = band_of(Mz, valid, layer["band"], sigma, sigma_hi)
    B = np.where(np.isfinite(B), B, 0.0) * float(layer["scale"]) + float(layer["offset_m"])
    Gw = H_before[R0:R1, C0:C1]
    new = combine(Gw, B.astype(np.float32), layer["mode"], layer["band"], sigma, sigma_hi)

    w = np.zeros(Gw.shape, dtype=np.float32)
    w[r0 - R0:r1 - R0, c0 - C0:c1 - C0] = w0
    w *= valid
    land = land_mask(results, grid)[R0:R1, C0:C1] if (layer["clip_to_island"] or fade > 0) else None
    if layer["clip_to_island"] and land is not None:
        w *= land
    if fade > 0 and land is not None:
        d = ndimage.distance_transform_edt(land > 0.5) * mpp
        t = np.clip(d / fade, 0.0, 1.0)
        w *= (t * t * (3.0 - 2.0 * t)).astype(np.float32)

    H = H_before.copy()
    sub = (r0 - R0, r1 - R0, c0 - C0, c1 - C0)
    wc = w[sub[0]:sub[1], sub[2]:sub[3]]
    Gc = Gw[sub[0]:sub[1], sub[2]:sub[3]]
    Nc = new[sub[0]:sub[1], sub[2]:sub[3]]
    H[r0:r1, c0:c1] = (Gc + wc * (Nc - Gc)).astype(np.float32)
    changed = np.abs(H[r0:r1, c0:c1] - H_before[r0:r1, c0:c1])
    info.update({"covered_km2": round(float((wc > 0.01).sum()) * mpp * mpp / 1e6, 3), "max_change_m": round(float(changed.max()), 2) if changed.size else 0.0,
                 "mesh_nodata_fraction": round(float((~valid[sub[0]:sub[1], sub[2]:sub[3]][w0 > 0.0]).mean()), 4)})
    extras: dict = {}
    if layer["crisp"]:
        extras["protect"] = wc.astype(np.float32)
    return LayerResult(layer["id"], layer["name"], "relief", H, None, crop, (wc > 0.5), wc.astype(np.float32), None, info, extras=extras)


# --- registration (v6.2 R2) ---

from ridgelifter import inert as INERT
from ridgelifter.registry import LayerType, fld, register  # noqa: E402


def _evaluate(ctx, layer):
    return eval_relief(ctx.project, layer, ctx.H_before, ctx.grid, ctx.seed, ctx.results)


def _reads(project, layer):  # v6 X3: the mesh (file, axes, units, placement) and the paint layer used as the mask

    out = []
    for x in project.layers:
        if x["type"] == "mesh" and layer.get("mesh") in (x["id"], x["name"]):
            out.append(["mesh", x["source"], x["axis"], x["units_m"], x["place"], G.file_stamp(x["source"])])
        if x["type"] == "paint" and layer.get("mask_layer") in (x["id"], x["name"]):
            out.append(["paint", layer_signature(project, x)])
    return out


# --- validation and defaults (moved out of model.py in v6.2 R2) ---

from ridgelifter.kernel import ModelError
from ridgelifter.validate import _num
from ridgelifter.model import normalise_shape


def _normalise_relief(d: dict) -> None:
    for k in ("mesh", "mask_layer"):
        if d[k] is not None and (not isinstance(d[k], str) or not d[k].strip()):
            raise ModelError(f"{k} must be null or the name (or id) of a layer")
    if d["band"] not in ("broad", "detail", "bandpass", "full"):
        raise ModelError("band must be 'broad', 'detail', 'bandpass' or 'full'")
    bp = d["bandpass_m"]
    if not (isinstance(bp, (list, tuple)) and len(bp) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v == v for v in bp)):
        raise ModelError("bandpass_m must be [small scale, large scale] in metres")
    if not (5.0 <= bp[0] < bp[1] <= 100000.0):
        raise ModelError("bandpass_m must be [small, large] with 5 <= small < large <= 100000")
    d["bandpass_m"] = [float(bp[0]), float(bp[1])]
    if d["mode"] not in ("set", "add"):
        raise ModelError("mode must be 'set' or 'add'")
    d["feather_m"] = _num(d, "feather_m", 0.0, 100000.0)
    d["band_m"] = _num(d, "band_m", 5.0, 100000.0)
    d["scale"] = _num(d, "scale", -100.0, 100.0)
    d["offset_m"] = _num(d, "offset_m", -10000.0, 10000.0)
    d["coast_fade_m"] = _num(d, "coast_fade_m", 0.0, 100000.0)
    d["noise_scale"] = _num(d, "noise_scale", 0.0, 20.0)
    d["erosion_scale"] = _num(d, "erosion_scale", 0.0, 20.0)
    for k in ("clip_to_island", "crisp"):
        if not isinstance(d[k], bool):
            raise ModelError(f"{k} must be true or false")

    if not isinstance(d["placements"], list):
        raise ModelError("placements must be a list of {id, x, y, rotation_deg, scale}")
    d["placements"] = [normalise_placement(p, i) for i, p in enumerate(d["placements"])]
    if len({p["id"] for p in d["placements"]}) != len(d["placements"]):
        raise ModelError("placement ids must be unique")


def _defaults() -> dict:
    return {
                "mesh": None,
                "shape": {"kind": "polygon", "points": [], "holes": []},
                "mask_layer": None,
                "feather_m": 100.0,
                "band": "detail",
                "band_m": 200.0,
                "bandpass_m": [60.0, 600.0],
                "scale": 1.0,
                "offset_m": 0.0,
                "mode": "add",
                "coast_fade_m": 0.0,
                "clip_to_island": True,
                "placements": [],
                "crisp": False,
                "noise_scale": 1.0,
                "erosion_scale": 1.0,
                "props": {},
            }


FIELDS = {
    "mesh": fld("the id or name of the guide mesh (or heightmap) layer the heights come from"),
    "shape": fld("the mask: nothing outside it is touched"),
    "mask_layer": fld("or the name of a paint layer (below this one) whose painted 0..1 weight is the mask instead of the polygon"),
    "feather_m": fld("the mask's edge fades over this", units='m', range=(0.0, 100000.0)),
    "band": fld("which part of the mesh's heights is used", values={"broad": "the mesh's low-pass: only the large shapes (scale band_m)", "detail": "what is finer than band_m", "bandpass": "between the two scales in bandpass_m: drops a low-poly mesh's facets and its overall slope", "full": "the mesh's heights as they are"}, related=['band_m', 'bandpass_m']),
    "band_m": fld("the scale that splits broad from detail, metres", units='m', range=(5.0, 100000.0)),
    "bandpass_m": fld("for band bandpass: features smaller than the first are dropped (a low-poly mesh's facets), larger than the second too", units='m'),
    "scale": fld("multiplies the sampled band", range=(-100.0, 100.0)),
    "offset_m": fld("metres added to the heights after scaling (the final height = source * scale + offset_m)", units='m', range=(-10000.0, 10000.0)),
    "mode": fld("how the heights meet the ground", values={"add": "the band is added to the ground", "set": "the ground's own band is replaced by the mesh's (with band full: the ground is replaced)"}, related=['band']),
    "coast_fade_m": fld("> 0: the effect ramps in from nothing at the coast to full this far inland, so the mesh's coast errors do not leak in", units='m', range=(0.0, 100000.0)),
    "clip_to_island": fld("true: nothing is built over the sea"),
    "placements": fld("[{'id', 'x', 'y' (world m), 'rotation_deg', 'scale'}]: put the source here, turned and enlarged; several = a stamp used more than once"),
    "crisp": fld("protect the result from detail noise and droplet erosion"),
    "noise_scale": fld("multiplies the detail noise on the relief area (0 = none, 1 = the world setting)", range=(0.0, 20.0)),
    "erosion_scale": fld("multiplies the droplet erosion on the relief area", range=(0.0, 20.0)),
    "props": fld("free-form extras; unused by the engine"),
}



def _normalise(d: dict, layer: dict) -> None:
    """Validate and complete `d` in place (`layer` is what the caller passed in, before defaults)."""
    d["shape"] = normalise_shape(d["shape"])
    _normalise_relief(d)


from ridgelifter.layers.shape_items import VERTICES as _VERTICES  # noqa: E402
from ridgelifter.layers.relief_items import ITEMS as _PLACEMENT_ITEMS  # noqa: E402

register(LayerType("relief", _evaluate, _reads, defaults=_defaults, local=lambda l: l["shape"]["kind"] not in ("cell", "derived"), fields=FIELDS, inert=INERT.relief, normalise=_normalise, items={"vertices": _VERTICES, **_PLACEMENT_ITEMS}, tools=('relief',), creates=('relief',), group='Terrain'))
