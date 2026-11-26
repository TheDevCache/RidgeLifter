"""Small validation helpers shared by model.py and fills.py (moved out of model.py in v6.2 R2 so those two no longer import each other)."""

from __future__ import annotations

from typing import Any

from ridgelifter.kernel import ModelError

HILL_PROFILES = ("cone", "dome", "gaussian", "mesa", "volcanic", "drumlin", "custom")


def _num(d: dict, key: str, lo: float | None = None, hi: float | None = None, where: str = "") -> float:
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ModelError(f"{where}{key} must be a number, got {v!r}")
    if v != v or v in (float("inf"), float("-inf")):
        raise ModelError(f"{where}{key} must be finite")
    if lo is not None and v < lo:
        raise ModelError(f"{where}{key} must be >= {lo}, got {v}")
    if hi is not None and v > hi:
        raise ModelError(f"{where}{key} must be <= {hi}, got {v}")
    return float(v)


def normalise_hill_profile(p: Any, where: str) -> dict:
    if isinstance(p, str):
        p = {"type": p}
    if not isinstance(p, dict) or p.get("type") not in HILL_PROFILES:
        raise ModelError(f"{where} must be one of {list(HILL_PROFILES)} (a name or {{'type': ..., params}}), got {p!r}")
    t = p["type"]
    params = {"mesa": {"flat_fraction": 0.55}, "volcanic": {"crater_radius_m": 80.0, "crater_depth_m": 40.0}, "custom": {"curve": [[0.0, 1.0], [1.0, 0.0]]}}.get(t, {})
    extra = set(p) - {"type"} - set(params)
    if extra:
        raise ModelError(f"{where}{sorted(extra)} {'is' if len(extra) == 1 else 'are'} not parameter(s) of hill profile {t!r}; it has {sorted(params) or 'none'}")
    out = {"type": t, **{k: p.get(k, v) for k, v in params.items()}}
    if t == "mesa":
        out["flat_fraction"] = _num(out, "flat_fraction", 0.0, 0.95, where)
    if t == "volcanic":
        out["crater_radius_m"] = _num(out, "crater_radius_m", 0.0, 100000.0, where)
        out["crater_depth_m"] = _num(out, "crater_depth_m", 0.0, 10000.0, where)
    if t == "custom":
        c = out["curve"]
        if not (isinstance(c, list) and len(c) >= 2):
            raise ModelError(f"{where}curve must be a list of at least two [r, height] points (r from the centre 0 to the foot 1; height 0..1)")
        pts = sorted([[float(a), float(b)] for a, b in c])
        if pts[0][0] > 1e-9 or pts[-1][0] < 1.0 - 1e-9:
            raise ModelError(f"{where}curve must run from r = 0 to r = 1")
        out["curve"] = pts
    return out
