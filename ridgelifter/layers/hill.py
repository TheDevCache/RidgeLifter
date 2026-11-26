"""Layer type `hill`: one hill with its profile. Moved out of compose.py in v6.2 R2."""

from __future__ import annotations

import numpy as np

from ridgelifter import fills as F
from ridgelifter import profiles as P
from ridgelifter.geom import Grid
from ridgelifter.kernel import LayerResult
from ridgelifter.model import Project
from ridgelifter.compose import _noise
from ridgelifter.registry import LayerType, fld, register


def _eval_hill(project: Project, layer: dict, H_before: np.ndarray, grid: Grid, seed: int) -> LayerResult:
    res = grid.resolution
    sea = project.world["sea_level_m"]
    cx, cy = layer["center"]
    el, _asy = F.hill_effective(layer)
    reach = layer["radius_m"] * float(np.sqrt(max(el, 1.0 / el))) + 2.0 * grid.mpp
    info: dict = {}
    c0 = int(np.floor((cx - reach) / grid.mpp))
    c1 = int(np.ceil((cx + reach) / grid.mpp)) + 1
    r0 = int(np.floor((grid.extent - (cy + reach)) / grid.mpp))
    r1 = int(np.ceil((grid.extent - (cy - reach)) / grid.mpp)) + 1
    c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, res), min(r1, res)
    if c1 <= c0 or r1 <= r0:
        info["problem"] = "the hill is outside the map"
        return LayerResult(layer["id"], layer["name"], "hill", H_before, None, info=info)
    X = grid.xs(c0, c1)[None, :]
    Y = grid.ys(r0, r1)[:, None]
    Xg, Yg = np.broadcast_arrays(X, Y)
    Hb = H_before[r0:r1, c0:c1]
    ccol = int(np.clip(round(cx / grid.mpp), 0, res - 1))
    crow = int(np.clip(round((grid.extent - cy) / grid.mpp), 0, res - 1))
    h_centre = float(H_before[crow, ccol])
    height = layer["height_m"] if layer["height_mode"] == "relative" else (sea + layer["height_m"] - h_centre)
    delta, r = F.hill_delta(layer, Xg, Yg, height)
    if layer["roughness_m"] > 0:
        nz = _noise(Xg, Yg, layer["wavelength_m"], seed)
        delta = delta + (layer["roughness_m"] * nz * (1.0 - P.smoothstep(r))).astype(np.float32)
    inside = r < 1.0
    delta = np.where(inside, delta, 0.0).astype(np.float32)
    rule = layer["combine"] or ("max" if height >= 0 else "min")
    target = (Hb + delta).astype(np.float32)
    if rule == "max":
        new = np.maximum(Hb, target)
    elif rule == "min":
        new = np.minimum(Hb, target)
    else:  # over / add
        new = target
    H = H_before.copy()
    H[r0:r1, c0:c1] = new
    alpha = inside.astype(np.float32)
    info.update({"rule": rule, "effective_height_m": round(float(height), 2), "ground_at_centre_m": round(h_centre, 2), "peak_m": round(float(new.max()), 2)})
    extras = {"protect": alpha.copy()} if layer["crisp"] else {}
    return LayerResult(layer["id"], layer["name"], "hill", H, None, (r0, r1, c0, c1), inside.copy(), alpha, target, info, extras=extras)


def _evaluate(ctx, layer):
    return _eval_hill(ctx.project, layer, ctx.H_before, ctx.grid, ctx.seed)


# --- validation and defaults (moved out of model.py in v6.2 R2) ---

from ridgelifter.kernel import ModelError
from ridgelifter.validate import _num
from ridgelifter.validate import normalise_hill_profile
import ridgelifter.gullies as _gullies
from ridgelifter.model import COMBINES


def _normalise_hill(d: dict) -> None:
    c = d["center"]
    if not (isinstance(c, (list, tuple)) and len(c) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf") for v in c)):
        raise ModelError("center must be [x, y] in world metres")
    d["center"] = [float(c[0]), float(c[1])]
    d["radius_m"] = _num(d, "radius_m", 5.0, 100000.0)
    d["elongation"] = _num(d, "elongation", 1.0, 20.0)
    d["rotation_deg"] = _num(d, "rotation_deg") % 360.0
    d["asymmetry"] = _num(d, "asymmetry", -1.0, 1.0)
    d["height_m"] = _num(d, "height_m", -10000.0, 10000.0)
    if d["height_mode"] not in ("relative", "absolute"):
        raise ModelError(f"height_mode must be 'relative' or 'absolute' for a hill, got {d['height_mode']!r}")
    d["profile"] = normalise_hill_profile(d["profile"], "profile.")
    if d["combine"] is not None and d["combine"] not in COMBINES:
        raise ModelError(f"combine must be null or one of {list(COMBINES)}, got {d['combine']!r}")
    if not isinstance(d["crisp"], bool):
        raise ModelError("crisp must be true or false")
    d["noise_scale"] = _num(d, "noise_scale", 0.0, 20.0)
    d["erosion_scale"] = _num(d, "erosion_scale", 0.0, 20.0)
    d["roughness_m"] = _num(d, "roughness_m", 0.0, 500.0)
    d["wavelength_m"] = _num(d, "wavelength_m", 5.0, 100000.0)


def _defaults() -> dict:
    return {
                "center": [0.0, 0.0],
                "radius_m": 400.0,
                "elongation": 1.0,
                "rotation_deg": 0.0,
                "asymmetry": 0.0,
                "height_m": 80.0,
                "height_mode": "relative",
                "profile": {"type": "dome"},
                "combine": None,
                "crisp": False,
                "gullies": {},
                "noise_scale": 1.0,
                "erosion_scale": 1.0,
                "roughness_m": 0.0,
                "wavelength_m": 120.0,
            }


FIELDS = {
    "center": fld("the hill's centre in world metres [x east, y north]; set it with add_layer points + space, or update_layer changes {center, space}"),
    "radius_m": fld("radius of the hill's footprint (the long half-axis is radius_m x sqrt(elongation))", units='m', range=(5.0, 100000.0)),
    "elongation": fld(">1 stretches along rotation_deg; the area stays that of a circle of radius_m (long half-axis = radius_m*sqrt(e), short = radius_m/sqrt(e))", range=(1.0, 20.0)),
    "rotation_deg": fld("compass bearing of the long axis (0 = N, clockwise)", units='degrees'),
    "asymmetry": fld("-1..1: shifts the peak toward the long axis end (gentle side long, steep side short)", range=(-1.0, 1.0)),
    "height_m": fld("height of the hill's top: above the ground at its centre (height_mode relative) or above sea level (absolute)", units='m', range=(-10000.0, 10000.0)),
    "height_mode": fld("what height_m is measured from", values={"relative": "height_m is above the ground at the hill's centre", "absolute": "height_m is metres above sea level"}, related=['height_m']),
    "profile": fld("the cross-section shape: {type, ...its own parameters}; the types are in schema()['hill_profiles']"),
    "combine": fld("how the hill meets the ground: null = the larger of the two (max); 'add' lays the relief on top of the slope; also over, min", values={"max": "the higher of the hill and the ground (the default when null)", "add": "the hill is laid on top of the ground's slope", "over": "the hill replaces the ground", "min": "the lower of the two"}),
    "crisp": fld("true: protect the hill from the detail noise and droplet erosion"),
    "gullies": fld("{density, depth_m} gullies inside this hill (overrides world.detail.gullies); {} = the world default"),
    "noise_scale": fld("multiplies the detail noise inside the hill (0 = none, 1 = the world setting)", range=(0.0, 20.0)),
    "erosion_scale": fld("multiplies the droplet erosion inside the hill (0 = none, 1 = the world setting)", range=(0.0, 20.0)),
    "roughness_m": fld("extra fine roughness added over the hill, metres", units='m', range=(0.0, 500.0)),
    "wavelength_m": fld("the size of that roughness", units='m', range=(5.0, 100000.0)),
}



def _normalise(d: dict, layer: dict) -> None:
    """Validate and complete `d` in place (`layer` is what the caller passed in, before defaults)."""
    d["gullies"] = _gullies.normalise_layer(d.get("gullies"))
    _normalise_hill(d)


register(LayerType("hill", _evaluate, defaults=_defaults, local=lambda l: True, fields=FIELDS, positions=("center",), normalise=_normalise, tools=(), creates=('hill',), group='Terrain'))
