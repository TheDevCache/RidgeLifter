"""Edge profiles, fills, and coast profiles, as vectorised numpy functions.

A zone profile is expressed as a blend weight alpha(d) in [0, 1]: 1 at the boundary, 0 at the
profile's horizontal run `width_m`, where d is the distance OUTSIDE the footprint. The engine
then writes H = lerp(H_below, target, alpha), so a profile is "how the zone's top meets what
is outside it" and cannot overshoot the terrain it blends into.
"""

from __future__ import annotations

import numpy as np


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def drop_curve(profile: dict, s: np.ndarray) -> np.ndarray:
    """Fraction of the vertical drop achieved at normalised run s in [0, 1] (0 at the top, 1 at the foot)
    for the D-independent profiles."""
    s = np.clip(s, 0.0, 1.0)
    t = profile["type"]
    if t == "smooth":
        return smoothstep(s)
    if t == "linear":
        return s
    if t == "concave":  # steep at the top, flaring out at the bottom (glacial, wave-cut)
        return 1.0 - (1.0 - s) ** profile["exponent"]
    if t == "convex":  # rounded shoulder, steep at the bottom
        return s ** profile["exponent"]
    if t == "terraced":
        n = profile["steps"]
        k = np.floor(s * n)
        frac = s * n - k
        return np.minimum((k + smoothstep((frac - 0.6) / 0.4)) / n, 1.0)
    if t == "custom":
        c = np.asarray(profile["curve"], dtype=np.float64)
        return np.interp(s, c[:, 0], c[:, 1])
    raise ValueError(f"not a D-independent profile: {t!r}")


def cliff_drop(profile: dict, d_m: np.ndarray, D: np.ndarray, width_m: float) -> np.ndarray:
    """Drop fraction for a cliff: a near-vertical face over `face_fraction` of the drop, then a scree apron.

    The face run follows from the face slope and the local drop D (so the angle is real, not a
    function of the width); the apron takes the rest of the run, at its own average slope."""
    f = profile["face_fraction"]
    D = np.maximum(D, 1e-3)
    tan_f = np.tan(np.radians(profile["face_slope_deg"]))
    tan_a = np.tan(np.radians(profile["apron_slope_deg"]))
    r_f = np.minimum(f * D / tan_f, 0.6 * width_m)
    r_a = np.clip(np.minimum((1.0 - f) * D / tan_a, width_m - r_f), 1e-6, None)
    face = f * np.clip(d_m / np.maximum(r_f, 1e-6), 0.0, 1.0)
    s2 = np.clip((d_m - r_f) / r_a, 0.0, 1.0)
    apron = (1.0 - f) * (1.0 - (1.0 - s2) ** 2)
    return np.where(d_m < r_f, face, np.clip(f + apron, 0.0, 1.0))


def zone_alpha(profile: dict, d_out_m: np.ndarray, D_abs: np.ndarray, default_width_m: float) -> np.ndarray:
    """alpha(d) outside the footprint for one profile."""
    width = float(profile.get("width_m") or default_width_m)
    pos = d_out_m > 0
    if profile["type"] == "cliff" and not profile.get("width_m") and D_abs is not None and np.size(D_abs) and pos.any():
        # v5 G11: a cliff with no width of its own takes the run its face and apron actually need for the drop here, so no shelf or wall is left
        # at the foot. width_m, when set, stays an override.
        f = profile["face_fraction"]
        near = pos & (d_out_m <= np.percentile(d_out_m[pos], 5))  # the drop right at the edge, not far across the window
        D_e = D_abs[near] if near.any() else D_abs[pos]
        need = f * D_e / np.tan(np.radians(profile["face_slope_deg"])) + (1.0 - f) * D_e / np.tan(np.radians(profile["apron_slope_deg"]))
        width = float(np.clip(np.max(need) * 1.02, 1.0, 20000.0))
    if width <= 0:
        return np.zeros_like(d_out_m, dtype=np.float32)
    if profile["type"] == "cliff":
        u = cliff_drop(profile, d_out_m, D_abs, width)
        u = np.where(d_out_m >= width, 1.0, u)
    else:
        u = drop_curve(profile, d_out_m / width)
    return (1.0 - u).astype(np.float32)


def profile_width(profile: dict, default_width_m: float) -> float:
    return float(profile.get("width_m") or default_width_m)


# ---------------------------------------------------------------------------
# Fills
# ---------------------------------------------------------------------------


def fill_offset(fill: dict, d_in_m: np.ndarray, d_in_max: float, noise: np.ndarray | None) -> np.ndarray:
    """Height added to the zone's top plane by its fill (metres), inside the footprint."""
    t = fill["type"]
    zero = np.zeros_like(d_in_m, dtype=np.float32)
    if t == "flat":
        return zero if noise is None else (fill["roughness_m"] * noise).astype(np.float32)
    if t == "dome":
        r = np.clip(d_in_m / max(d_in_max, 1e-6), 0.0, 1.0)
        prof = fill["profile"]
        shape = drop_curve({"type": prof, "exponent": 2.0}, r) if prof != "cliff" else smoothstep(r)
        out = fill["rise_m"] * shape
        if noise is not None and fill.get("roughness_m", 0.0) > 0:
            out = out + fill["roughness_m"] * noise
        return out.astype(np.float32)
    if t == "terraces":
        n, step, tread = fill["count"], fill["step_m"], fill["tread_m"]
        k_f = d_in_m / tread
        k = np.floor(k_f)
        frac = k_f - k
        level = np.minimum(k + smoothstep((frac - 0.75) / 0.25), n - 1)
        return (-step * (n - 1 - level)).astype(np.float32)
    raise ValueError(t)


# ---------------------------------------------------------------------------
# Island coast profiles (land height as a function of signed distance to the coast)
# ---------------------------------------------------------------------------


def seabed(d_out_m: np.ndarray, shelf_w: float, shelf_depth: float, deep_extra: float = 200.0) -> np.ndarray:
    """Metres BELOW the coast datum at distance d seaward: a shelf, then a slope down to the deep."""
    shelf_w = max(shelf_w, 1.0)
    return shelf_depth * smoothstep(d_out_m / shelf_w) + deep_extra * smoothstep((d_out_m - shelf_w) / (3.0 * shelf_w))


def coast_height(
    profile: dict,
    s_in: np.ndarray,
    d_out: np.ndarray,
    top: np.ndarray,
    sea: float,
    noise: np.ndarray | None,
) -> np.ndarray:
    """Absolute height for one coast profile. s_in: metres inland (0 outside), d_out: metres seaward
    (0 inside), top: the island's interior height field (base + fill)."""
    t = profile["type"]
    inside = s_in > 0
    out = np.empty_like(top, dtype=np.float64)
    if t in ("beach", "rocky"):
        bh = float(profile.get("beach_height_m", 0.6))
        ramp = max(float(profile["shore_ramp_m"]), 1.0)
        sw, sd = float(profile["shelf_width_m"]), float(profile["shelf_depth_m"])
        land = sea + bh + (top - sea - bh) * smoothstep(s_in / ramp)
        sea_h = sea + bh - bh * smoothstep(d_out / max(sw * 0.1, 1.0)) - seabed(d_out, sw, sd)
        out = np.where(inside, land, sea_h)
        if t == "rocky" and noise is not None:
            fade = 1.0 - smoothstep((s_in + d_out) / (ramp * 1.5))
            out = out + float(profile["roughness_m"]) * noise * fade
    elif t == "cliff_plunge":
        foot = float(profile["foot_depth_m"])
        tan_f = np.tan(np.radians(profile["face_slope_deg"]))
        sw, sd = float(profile["shelf_width_m"]), float(profile["shelf_depth_m"])
        delta = np.maximum(top - (sea - foot), 1.0)
        r_f = delta / tan_f
        face = top - delta * np.clip(d_out / r_f, 0.0, 1.0)
        below = sea - foot - seabed(np.maximum(d_out - r_f, 0.0), sw, sd)
        out = np.where(inside, top, np.where(d_out < r_f, face, below))
    elif t == "cliff_beach":
        bh = float(profile["beach_height_m"])
        bw = float(profile["beach_width_m"])
        tan_f = np.tan(np.radians(profile["face_slope_deg"]))
        sw, sd = float(profile["shelf_width_m"]), float(profile["shelf_depth_m"])
        rise = np.maximum(top - (sea + bh), 0.0)
        r_w = np.maximum(rise / tan_f, 1.0)
        wall = sea + bh + rise * np.clip((s_in - bw) / r_w, 0.0, 1.0)
        land = np.where(s_in < bw, sea + bh, wall)
        sea_h = sea + bh - bh * smoothstep(d_out / max(sw * 0.1, 1.0)) - seabed(d_out, sw, sd)
        out = np.where(inside, land, sea_h)
    else:
        raise ValueError(t)
    return out.astype(np.float32)


def coast_extent_m(profile: dict) -> float:
    """How far from the coast (either side) this profile reaches, for the raster margin."""
    t = profile["type"]
    sw = float(profile.get("shelf_width_m", 800.0))
    seaward = 4.0 * sw + 400.0
    inland = float(profile.get("shore_ramp_m", 0.0))
    if t == "cliff_beach":
        inland = float(profile["beach_width_m"]) + 200.0
    return max(seaward, inland)
