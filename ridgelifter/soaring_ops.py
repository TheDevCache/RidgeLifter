"""The flying check tools: soaring_check, set_soaring_config, soaring_overlay. See soaring.py for the rules and the config."""

from __future__ import annotations

import io

from PIL import Image, ImageDraw

from ridgelifter import render as R
from ridgelifter import soaring as SO
from ridgelifter.engine import Engine
from ridgelifter.model import ModelError, Project
from ridgelifter.toolkit import ImageResult, _ok


def _dir_name(direction: str | float | int) -> str:
    """'W', 'west', '270' or 270 -> 'W' (the nearest of the eight)."""
    names = {"NORTH": "N", "NORTHEAST": "NE", "EAST": "E", "SOUTHEAST": "SE", "SOUTH": "S", "SOUTHWEST": "SW", "WEST": "W", "NORTHWEST": "NW"}
    if isinstance(direction, str):
        d = direction.strip().upper().replace(" ", "").replace("-", "")
        if d in dict(SO.DIRECTIONS):
            return d
        if d in names:
            return names[d]
        try:
            direction = float(d)
        except ValueError:
            raise ModelError(f"direction {direction!r}: use N, NE, E, SE, S, SW, W, NW or a bearing in degrees (the bearing the wind blows FROM)") from None
    b = int(round(float(direction) / 45.0)) % 8
    return SO.DIRECTIONS[b][0]


def _height(eng: Engine, final: bool):
    ev = eng.evaluation()
    if final:
        return eng.finished().height
    return ev.height


def soaring_check(eng: Engine, direction: str | None = None, config: dict | None = None, final: bool = False) -> dict:
    """The flying check. The island has no prevailing wind, so for each of 8 wind directions (the bearing the wind blows FROM) it reports (1) soarable faces: continuous slopes facing the wind within a tolerance, 15-45 degrees, rising at least 80 m and at least 400 m long: their count, total length and the best one; (2) launches: layers or markup items tagged 'launch' that face that wind within 45 degrees; (3) landing fields: places tagged 'landing', or flat areas (under 6 degrees, at least 150 x 60 m) that are not in that wind's lee (upwind terrain subtending more than lee_angle_deg within lee_range_m). A direction missing any of the three fails (W_SOARING when the check is enabled with set_soaring_config {"enabled": true}). Tag a place by putting its layer in a group named 'launch' / 'landing' (or starting the layer name with it); for a markup item set props.tag and, for a launch, props.facing_deg (the bearing it looks out toward); otherwise a launch faces the way the slope round it faces. direction: only that one ('W', 'SE' or a bearing). config: thresholds for this call only (every one is tunable; set_soaring_config makes them stick). This catches layout mistakes while drawing; it does not replace the wind bake."""
    a = SO.analyse(eng.project, _height(eng, final), config, [_dir_name(direction)] if direction is not None else None)
    return a.result


def set_soaring_config(eng: Engine, changes: dict, reason: str | None = None) -> dict:
    """Tune the flying check (stored in the document, undoable). changes: any of enabled (true = W_SOARING joins the warnings after every evaluation), face_aspect_tol_deg, slope_min_deg, slope_max_deg, min_rise_m, min_length_m, launch_tol_deg, landing_slope_max_deg, landing_min_length_m, landing_min_width_m, lee_angle_deg, lee_range_m, lee_min_dist_m, analysis_cell_m. A value of null puts a setting back to its default."""
    resets = [k for k, v in changes.items() if v is None]
    for k in resets:
        if k not in SO.DEFAULTS:
            raise ModelError(f"unknown soaring setting {k!r}; settings: {sorted(SO.DEFAULTS)}")
    new = SO.validate_config({k: v for k, v in changes.items() if v is not None})

    def fn(p: Project) -> dict:
        cur = dict(p.meta.get("soaring") or {})
        for k in resets:
            cur.pop(k, None)
        cur.update(new)
        if cur:
            p.meta["soaring"] = cur
        else:
            p.meta.pop("soaring", None)
        cfg = SO.get_config(p)
        if cfg["slope_min_deg"] >= cfg["slope_max_deg"]:
            raise ModelError("slope_min_deg must be below slope_max_deg")
        return {"config": cfg, "docs": SO.CONFIG_DOC}

    return _ok(eng.edit("set_soaring_config", reason, fn))


def overlay_png(eng: Engine, direction: str, size: int, config: dict | None, final: bool = False, region=None) -> tuple[bytes, list[float], dict]:
    a = SO.analyse(eng.project, _height(eng, final), config, [direction])
    rgba, reg = SO.overlay_rgba(a, direction, size, tuple(region) if region else None)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG", compress_level=1)
    return buf.getvalue(), reg, a.result


def soaring_overlay(eng: Engine, direction: str = "W", size: int = 1024, view: str = "hillshade", config: dict | None = None, final: bool = False):
    """The flying check for ONE wind direction drawn on the map: green = soarable face, blue = the wind's lee (sheltered), yellow = flat landing area that is not in the lee, orange outline = launch places, white outline = landing places, plus the numbers. direction: N, NE, E, SE, S, SW, W, NW or a bearing (where the wind blows FROM). Use it to see WHY a direction fails."""
    name = _dir_name(direction)
    p = eng.project
    ev = eng.evaluation()
    fin = eng.finished() if final else None
    a = SO.analyse(p, fin.height if fin is not None else ev.height, config, [name])
    png, info = R.render_view(p, ev, view, None, size, False, False, True, None, 2.0, None, None, fin, False)
    base = Image.open(io.BytesIO(png)).convert("RGBA")
    rgba, _ = SO.overlay_rgba(a, name, max(base.size))
    ov = Image.fromarray(rgba, "RGBA").resize(base.size, Image.NEAREST)
    im = Image.alpha_composite(base, ov).convert("RGB")
    d = [x for x in a.result["directions"] if x["direction"] == name][0]
    dr = ImageDraw.Draw(im, "RGBA")
    f = R._font(max(12, im.size[0] // 60))
    best = d["faces"]["best"]
    lines = [
        f"wind from {name} ({d['wind_from_deg']:.0f} deg): {'OK' if d['ok'] else 'FAILS: no ' + ', no '.join(d['missing'])}",
        f"faces {d['faces']['count']} ({d['faces']['total_length_m']} m total" + (f", best {best['length_m']} m long, {best['rise_m']} m rise)" if best else ")"),
        f"launches {d['launches']['count']}   landings {d['landings']['count']}   lee {d['lee_percent_of_land']}% of land",
        "green face  blue lee  yellow landing area  orange launch  white landing place",
    ]
    y = 6
    for ln in lines:
        dr.text((8, y), ln, fill=(255, 255, 255, 255), font=f, stroke_width=2, stroke_fill=(0, 0, 0, 255))
        y += f.size + 5 if hasattr(f, "size") else 18
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return ImageResult({**info, "direction": d}, buf.getvalue(), "soaring_overlay")
