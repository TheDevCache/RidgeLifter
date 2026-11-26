"""Normalising a fill (the design notes: split out of model.py)."""

from __future__ import annotations

from typing import Any
from ridgelifter.validate import HILL_PROFILES, _num
from ridgelifter.kernel import ModelError
from ridgelifter.model_consts import FILL_TYPES_NOW, normalise_points
from ridgelifter import fills as F


def _fnum(f: dict, key: str, default: float, lo: float, hi: float, where: str) -> float:
    return _num({key: f.get(key, default)}, key, lo, hi, where)


def normalise_fill(f: Any, where: str = "fill.") -> dict:
    if isinstance(f, str):
        f = {"type": f}
    if not isinstance(f, dict):
        raise ModelError(f"{where[:-1]} must be an object")
    t = f.get("type", "flat")
    if t not in FILL_TYPES_NOW:
        raise ModelError(f"{where}type must be one of {list(FILL_TYPES_NOW)}, got {t!r}")
    allowed = {"type"} | set(_fill_defaults(t)) | ({"size_range_m"} if t == "hills" else set())
    extra = set(f) - allowed
    if extra:
        raise ModelError(f"{where}{sorted(extra)} {'is' if len(extra) == 1 else 'are'} not parameter(s) of fill {t!r}; it has {sorted(allowed - {'type'})}")
    out: dict[str, Any] = {"type": t}
    if t == "flat":
        out["roughness_m"] = _fnum(f, "roughness_m", 0.0, 0.0, 500.0, where)
        out["wavelength_m"] = _fnum(f, "wavelength_m", 300.0, 5.0, 100000.0, where)
    elif t == "dome":
        out["rise_m"] = _fnum(f, "rise_m", 50.0, -5000.0, 5000.0, where)
        prof = f.get("profile", "smooth")
        prof = prof.get("type") if isinstance(prof, dict) else prof
        if prof not in ("smooth", "linear", "concave", "convex"):
            raise ModelError(f"{where}profile must be one of smooth, linear, concave, convex, got {prof!r}")
        out["profile"] = prof
        out["roughness_m"] = _fnum(f, "roughness_m", 0.0, 0.0, 500.0, where)
        out["wavelength_m"] = _fnum(f, "wavelength_m", 300.0, 5.0, 100000.0, where)
    elif t == "terraces":
        out["count"] = int(f.get("count", 4))
        out["step_m"] = _fnum(f, "step_m", 15.0, 0.0, 1000.0, where)
        out["tread_m"] = _fnum(f, "tread_m", 120.0, 1.0, 100000.0, where)
        if not 1 <= out["count"] <= 40:
            raise ModelError(f"{where}count must be 1..40")
    elif t == "mountain":
        out["rise_m"] = _fnum(f, "rise_m", 300.0, -5000.0, 8000.0, where)
        out["peak_count"] = int(f.get("peak_count", 3))
        if not 1 <= out["peak_count"] <= 24:
            raise ModelError(f"{where}peak_count must be 1..24")
        out["peak_jitter"] = _fnum(f, "peak_jitter", 0.5, 0.0, 1.0, where)
        out["jaggedness"] = _fnum(f, "jaggedness", 0.5, 0.0, 1.0, where)
        sp = f.get("spine")
        out["spine"] = None if sp is None else normalise_points(sp, where + "spine")
        if out["spine"] is not None and len(out["spine"]) < 2:
            raise ModelError(f"{where}spine needs at least 2 points (world metres) or null for the shape's long axis")
        sr = dict(_fill_defaults("mountain")["side_ridges"])
        sr.update(f.get("side_ridges") or {})
        bad = set(sr) - {"density", "length_m", "angle_spread_deg"}
        if bad:
            raise ModelError(f"{where}side_ridges has {{density, length_m, angle_spread_deg}}, not {sorted(bad)}")
        out["side_ridges"] = {"density": _fnum(sr, "density", 0.5, 0.0, 5.0, where + "side_ridges."), "length_m": _fnum(sr, "length_m", 700.0, 20.0, 50000.0, where + "side_ridges."),
                              "angle_spread_deg": _fnum(sr, "angle_spread_deg", 25.0, 0.0, 80.0, where + "side_ridges.")}
        sl = f.get("snowline_m")
        out["snowline_m"] = None if sl is None else _fnum(f, "snowline_m", 0.0, -1000.0, 20000.0, where)
        out["wavelength_m"] = _fnum(f, "wavelength_m", 350.0, 20.0, 100000.0, where)
    elif t == "hills":
        out["density"] = _fnum(f, "density", 3.0, 0.0, 200.0, where)
        sr = f.get("radius_range_m", [150.0, 450.0])
        if not (isinstance(sr, (list, tuple)) and len(sr) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in sr)) or not 5 <= sr[0] <= sr[1] <= 20000:
            raise ModelError(f"{where}radius_range_m must be [min_radius, max_radius] in metres, 5 <= min <= max <= 20000")
        out["radius_range_m"] = [float(sr[0]), float(sr[1])]
        hr = f.get("height_ratio", [0.1, 0.28])
        if not (isinstance(hr, (list, tuple)) and len(hr) == 2 and 0 < hr[0] <= hr[1] <= 2):
            raise ModelError(f"{where}height_ratio must be [min, max] hill height / radius, 0 < min <= max <= 2")
        out["height_ratio"] = [float(hr[0]), float(hr[1])]
        mix = f.get("profile_mix", {"dome": 1.0})
        if not isinstance(mix, dict) or not mix or any(k not in HILL_PROFILES or k == "custom" for k in mix) or any(not isinstance(v, (int, float)) or v < 0 for v in mix.values()) or sum(mix.values()) <= 0:
            raise ModelError(f"{where}profile_mix must be like {{'dome': 0.6, 'cone': 0.2, 'gaussian': 0.2}} (weights) over {[x for x in HILL_PROFILES if x != 'custom']}")
        out["profile_mix"] = {k: float(v) for k, v in mix.items()}
        _smoke_test_profiles(out["profile_mix"], where)
        out["elongation_max"] = _fnum(f, "elongation_max", 1.6, 1.0, 10.0, where)
        out["margin_m"] = _fnum(f, "margin_m", 0.0, 0.0, 100000.0, where)
    return out


def _smoke_test_profiles(mix: dict, where: str) -> None:
    """Evaluate every preset of a hills fill once on a tiny array before accepting it (a profile that is
    valid by name but crashes when evaluated used to be accepted and then broke every evaluation)."""
    import numpy as np

    cache: dict = {}
    for name in mix:
        try:
            F.hill_profile(F._hill_profile_dict(name, cache), np.linspace(0.0, 1.0, 5), 100.0, 20.0)
        except Exception as e:  # noqa: BLE001 - report whatever the evaluator says
            raise ModelError(f"{where}profile_mix entry {name!r} does not evaluate: {e}") from e


def _fill_defaults(t: str) -> dict:
    return {
        "flat": {"roughness_m": 0.0, "wavelength_m": 300.0},
        "dome": {"rise_m": 50.0, "profile": "smooth", "roughness_m": 0.0, "wavelength_m": 300.0},
        "terraces": {"count": 4, "step_m": 15.0, "tread_m": 120.0},
        "mountain": {"rise_m": 300.0, "peak_count": 3, "peak_jitter": 0.5, "jaggedness": 0.5, "spine": None,
                     "side_ridges": {"density": 0.5, "length_m": 700.0, "angle_spread_deg": 25.0}, "snowline_m": None, "wavelength_m": 350.0},
        "hills": {"density": 3.0, "radius_range_m": [150.0, 450.0], "height_ratio": [0.1, 0.28], "profile_mix": {"dome": 1.0}, "elongation_max": 1.6, "margin_m": 0.0},
    }[t]
