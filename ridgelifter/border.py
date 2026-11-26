"""The border of the map (v7.1 B4): a strip along the map edge made flat, or faded to a height, after erosion, so a game level can end the playable ground in a clean edge.

world.border = {width_m, mode: flatten | fade, height_m, feather_m}. width_m 0 (the default) is off. `flatten`: the strip `width_m` wide is level at height_m (null = the mean height of the strip), and
the ground joins it over `feather_m` further in. `fade`: the ground slopes (smoothstep) from itself at `width_m` in to height_m at the very edge; feather_m is not used. Applied to the finished ground after the droplets, gullies
and the slope cap, so nothing carves it again.
"""

from __future__ import annotations

import numpy as np

from ridgelifter.kernel import ModelError

BORDER_DEFAULTS = {"width_m": 0.0, "mode": "flatten", "height_m": None, "feather_m": 0.0}
MODES = ("flatten", "fade")


def normalise_border(b) -> dict:
    if b is None:
        return dict(BORDER_DEFAULTS)
    if not isinstance(b, dict):
        raise ModelError("world.border must be an object like {\"width_m\": 100, \"mode\": \"flatten\", \"height_m\": null, \"feather_m\": 200}")
    unknown = set(b) - set(BORDER_DEFAULTS)
    if unknown:
        raise ModelError(f"unknown world.border field(s) {sorted(unknown)}; the border has {sorted(BORDER_DEFAULTS)}")
    out = {**BORDER_DEFAULTS, **b}
    for k, lo, hi in (("width_m", 0.0, 1.0e6), ("feather_m", 0.0, 1.0e6)):
        v = out[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise ModelError(f"world.border.{k} must be a number from {lo} to {hi}, got {v!r}")
        out[k] = float(v)
    if out["mode"] not in MODES:
        raise ModelError(f"world.border.mode must be one of {list(MODES)} (flatten: a level strip; fade: the ground slopes to a height at the edge), got {out['mode']!r}")
    h = out["height_m"]
    if h is not None and (isinstance(h, bool) or not isinstance(h, (int, float))):
        raise ModelError(f"world.border.height_m must be a number (the strip's height in world metres) or null (the mean height of the strip), got {h!r}")
    out["height_m"] = None if h is None else float(h)
    return out


def edge_distance_m(res: int, mpp: float) -> np.ndarray:
    """Distance of each sample to the nearest map edge, metres (0 on the edge samples)."""
    i = np.arange(res, dtype=np.float64)
    e = np.minimum(i, res - 1 - i) * mpp
    return np.minimum(e[:, None], e[None, :])


def _smooth(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def apply(ground: np.ndarray, mpp: float, border: dict) -> tuple[np.ndarray, dict]:
    """The ground with the border applied, and what it did."""
    width = float(border["width_m"])
    if width <= 0.0:
        return ground, {"border": "off"}
    d = edge_distance_m(ground.shape[0], mpp)
    strip = d <= width
    target = float(ground[strip].mean()) if border["height_m"] is None else float(border["height_m"])
    if border["mode"] == "flatten":
        feather = max(float(border["feather_m"]), 0.0)
        w = np.where(strip, 1.0, 1.0 - _smooth((d - width) / feather) if feather > 0 else 0.0)
    else:
        w = 1.0 - _smooth(d / width)
    out = (ground.astype(np.float64) * (1.0 - w) + target * w).astype(np.float32)
    if border["mode"] == "flatten":
        out[strip] = np.float32(target)  # exactly level, whatever the float blend left
    return out, {"border": border["mode"], "width_m": width, "height_m": round(target, 3), "strip_cells": int(strip.sum())}
