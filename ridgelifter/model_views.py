"""Normalising markup items, saved views and the detail settings (the design notes: split out of model.py)."""

from __future__ import annotations

import copy
from typing import Any
from ridgelifter.validate import _num
from ridgelifter.kernel import ModelError, new_id
from ridgelifter.model_consts import MARKUP_KINDS, MARKUP_STATUS, VIEW_IMAGES, VIEW_KINDS, normalise_points
from core.settings import ErosionConfig, MaskConfig, NoiseConfig, SurfaceConfig, WaterConfig
from ridgelifter import gullies as GU


# The one palette for notes colours (v6 2.4): the editor shows these as swatches, the agent's colour argument snaps to the nearest one.
MARKUP_PALETTE: list[dict] = [
    {"name": "red", "hex": "#ff3b6b"}, {"name": "orange", "hex": "#ff9f1c"}, {"name": "yellow", "hex": "#ffd23f"}, {"name": "lime", "hex": "#a8e05f"},
    {"name": "green", "hex": "#35c47a"}, {"name": "teal", "hex": "#2ec4b6"}, {"name": "cyan", "hex": "#4fd8f0"}, {"name": "blue", "hex": "#35a7ff"},
    {"name": "indigo", "hex": "#5b6bff"}, {"name": "purple", "hex": "#9b6bff"}, {"name": "magenta", "hex": "#e255d8"}, {"name": "pink", "hex": "#ff8fb8"},
    {"name": "brown", "hex": "#a9744f"}, {"name": "white", "hex": "#ffffff"}, {"name": "grey", "hex": "#8a8f98"}, {"name": "black", "hex": "#1b1d22"},
]


def _hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def resolve_colour(value: str | None, exact: bool = False) -> str:
    """A preset name ('red') or a hex colour -> a hex colour. A hex that is not a preset goes to the nearest preset unless exact. Empty -> '' (the layer's colour)."""
    if not value:
        return ""
    v = str(value).strip().lower()
    for c in MARKUP_PALETTE:
        if v == c["name"]:
            return c["hex"]
    if not v.startswith("#") or len(v) not in (4, 7) or any(ch not in "0123456789abcdef" for ch in v[1:]):
        raise ModelError(f"colour {value!r} is neither a preset name ({', '.join(c['name'] for c in MARKUP_PALETTE)}) nor a hex colour like '#ff3b6b'")
    if exact:
        return "#" + "".join(c * 2 for c in v[1:]) if len(v) == 4 else v
    r, g, b = _hex_rgb(v)
    best = min(MARKUP_PALETTE, key=lambda c: sum((x - y) ** 2 for x, y in zip(_hex_rgb(c["hex"]), (r, g, b))))
    return best["hex"]


_MARKUP_ITEM_KEYS = {"id", "kind", "points", "text", "label", "status", "author", "reply", "thread", "props", "created", "colour", "drawn_on"}


def normalise_markup_item(it: Any, where: str = "item") -> dict:
    import time as _time

    if not isinstance(it, dict):
        raise ModelError(f"{where} must be an object like {{kind: 'arrow', points: [[x, y], ...], label: '...'}}")
    extra = set(it) - _MARKUP_ITEM_KEYS
    if extra:
        raise ModelError(f"{where} has unknown field(s) {sorted(extra)}; a markup item has {sorted(_MARKUP_ITEM_KEYS)}")
    kind = it.get("kind", "pen")
    if kind not in MARKUP_KINDS:
        raise ModelError(f"{where}.kind must be one of {list(MARKUP_KINDS)}, got {kind!r}")
    pts = normalise_points(it.get("points", []), f"{where}.points")
    need = {"pen": 2, "line": 2, "arrow": 2, "polygon": 3, "text": 1, "pin": 1}[kind]
    if len(pts) < need:
        raise ModelError(f"{where}: a {kind} needs at least {need} point(s), got {len(pts)}")
    status = it.get("status", "open")
    if status not in MARKUP_STATUS:
        raise ModelError(f"{where}.status must be one of {list(MARKUP_STATUS)}, got {status!r}")
    for k in ("text", "label", "reply", "author"):
        if not isinstance(it.get(k, ""), str):
            raise ModelError(f"{where}.{k} must be text")
    thread = it.get("thread", [])
    if not isinstance(thread, list) or any(not isinstance(m, dict) or "text" not in m for m in thread):
        raise ModelError(f"{where}.thread must be a list of {{who, text, time}}")
    props = it.get("props", {})
    if not isinstance(props, dict):
        raise ModelError(f"{where}.props must be an object (e.g. {{height_m: 220, surface: 'rock'}}: what the stroke means)")
    colour = it.get("colour") or ""
    if colour and (not isinstance(colour, str) or not colour.startswith("#") or len(colour) not in (4, 7)):
        raise ModelError(f"{where}.colour must be a hex colour like '#ff3b6b' (or empty: the layer's colour)")
    drawn_on = it.get("drawn_on")
    if drawn_on is not None and not isinstance(drawn_on, dict):
        raise ModelError(f"{where}.drawn_on must be an object {{reference, basis}} or null")
    return {
        "id": it.get("id") or new_id(),
        "colour": colour,
        "drawn_on": copy.deepcopy(drawn_on),
        "kind": kind,
        "points": pts,
        "text": it.get("text", ""),
        "label": it.get("label", ""),
        "status": status,
        "author": it.get("author", "") or "user",
        "reply": it.get("reply", ""),
        "thread": [{"who": str(m.get("who", "")), "text": str(m["text"]), "time": float(m.get("time", 0.0))} for m in thread],
        "props": copy.deepcopy(props),
        "created": float(it.get("created") or _time.time()),
    }


_VIEW_KEYS = {"id", "name", "kind", "view", "final", "region_m", "camera", "layers", "overlays", "colour", "notes", "author", "created"}


_OVERLAY_DEFAULTS = {"outlines": True, "edge_numbers": False, "grid": True, "warnings": False, "markup": True, "highlight": None, "contours_m": None, "ghost": "build"}  # ghost (v5 W2): which of the build and the guide mesh the 3D view shows


_CAMERA_DEFAULTS = {"azimuth_deg": 180.0, "elevation_deg": 35.0, "distance": 1.0, "vert_exag": 1.5}


def normalise_view(v: Any, where: str = "view") -> dict:
    """A saved view: a named 2D extent or 3D camera, the visible layers and the overlays."""
    import time as _time

    if not isinstance(v, dict):
        raise ModelError(f"{where} must be an object")
    extra = set(v) - _VIEW_KEYS
    if extra:
        raise ModelError(f"{where} has unknown field(s) {sorted(extra)}; a view has {sorted(_VIEW_KEYS)}")
    name = v.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ModelError(f"{where} needs a non-empty name")
    kind = v.get("kind", "2d")
    if kind not in VIEW_KINDS:
        raise ModelError(f"{where}.kind must be '2d' or '3d', got {kind!r}")
    image = v.get("view", "hillshade")
    if image not in VIEW_IMAGES:
        raise ModelError(f"{where}.view must be one of {list(VIEW_IMAGES)}, got {image!r}")
    region = v.get("region_m")
    if region is not None:
        if not (isinstance(region, (list, tuple)) and len(region) == 4 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in region)):
            raise ModelError(f"{where}.region_m must be null (the whole map) or [x0, y0, x1, y1] in world metres")
        region = [float(x) for x in region]
        if region[2] <= region[0] or region[3] <= region[1]:
            raise ModelError(f"{where}.region_m must have x1 > x0 and y1 > y0")
    cam = {**_CAMERA_DEFAULTS, **(v.get("camera") or {})}
    bad = set(cam) - set(_CAMERA_DEFAULTS)
    if bad:
        raise ModelError(f"{where}.camera has unknown field(s) {sorted(bad)}; a camera has {sorted(_CAMERA_DEFAULTS)}")
    cam = {k: _num(cam, k, *{"azimuth_deg": (-720.0, 720.0), "elevation_deg": (5.0, 89.5), "distance": (0.1, 5.0), "vert_exag": (0.2, 10.0)}[k], where=f"{where}.camera.") for k in _CAMERA_DEFAULTS}
    ov = {**_OVERLAY_DEFAULTS, **(v.get("overlays") or {})}
    bad = set(ov) - set(_OVERLAY_DEFAULTS)
    if bad:
        raise ModelError(f"{where}.overlays has unknown field(s) {sorted(bad)}; overlays has {sorted(_OVERLAY_DEFAULTS)}")
    for k in ("outlines", "edge_numbers", "grid", "warnings", "markup"):
        if not isinstance(ov[k], bool):
            raise ModelError(f"{where}.overlays.{k} must be true or false")
    if ov["ghost"] not in ("build", "mesh", "both"):
        raise ModelError(f"{where}.overlays.ghost must be 'build', 'mesh' or 'both'")
    layers = v.get("layers")
    if layers is not None and not (isinstance(layers, list) and all(isinstance(x, str) for x in layers)):
        raise ModelError(f"{where}.layers must be null (as the document has them) or a list of layer ids that are visible in this view")
    colour = v.get("colour", "surface")
    if colour not in ("surface", "height"):
        raise ModelError(f"{where}.colour must be 'surface' or 'height'")
    return {
        "id": v.get("id") or new_id(),
        "name": name.strip(),
        "kind": kind,
        "view": image,
        "final": bool(v.get("final", False)),
        "region_m": region,
        "camera": cam,
        "layers": layers,
        "overlays": ov,
        "colour": colour,
        "notes": str(v.get("notes", "")),
        "author": str(v.get("author", "") or "user"),
        "created": float(v.get("created") or _time.time()),
    }


# the automatic-lake settings of the v2 water stage: lakes are a zone flag now, so these are dropped on load
REMOVED_WATER_SETTINGS = ("enabled", "min_lake_depth", "min_lake_area", "max_fill_depth")


def detail_sections() -> dict:
    """{section: dataclass} of the v2 stage configs the finishing pipeline reuses."""

    return {"noise": NoiseConfig, "erosion": ErosionConfig, "water": WaterConfig, "masks": MaskConfig, "masks.surface": SurfaceConfig}


def normalise_detail(d: Any) -> dict:
    """Validate overrides of the finishing settings: {"noise": {...}, "erosion": {...}, "water": {...}, "masks": {..., "surface": {...}}}."""
    import dataclasses

    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ModelError("world.detail must be an object like {\"noise\": {\"base_amplitude\": 12}, \"erosion\": {\"enabled\": false}}")
    secs = detail_sections()

    def check(path: str, cls, vals: Any) -> dict:
        if not isinstance(vals, dict):
            raise ModelError(f"world.detail.{path} must be an object")
        fields = {f.name: f for f in dataclasses.fields(cls)}
        out: dict = {}
        for k, v in vals.items():
            if k == "surface" and path == "masks":
                out["surface"] = check("masks.surface", secs["masks.surface"], v)
                continue
            if k not in fields:
                names = sorted(n for n in fields if n != "surface" or path != "masks")
                raise ModelError(f"world.detail.{path}.{k} is not a setting; {path} has {names}")
            f = fields[k]
            dflt = f.default if f.default is not dataclasses.MISSING else None
            if isinstance(dflt, bool):
                if not isinstance(v, bool):
                    raise ModelError(f"world.detail.{path}.{k} must be true or false")
            else:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ModelError(f"world.detail.{path}.{k} must be a number, got {v!r}")
                lo, hi = f.metadata.get("min"), f.metadata.get("max")
                if (lo is not None and v < lo) or (hi is not None and v > hi):
                    raise ModelError(f"world.detail.{path}.{k} must be {lo}..{hi}, got {v}")
                if isinstance(dflt, int):
                    v = int(v)
            out[k] = v
        return out

    out = {}
    for sec, vals in d.items():
        if sec == "gullies":  # v6 X2: the gully stage's settings (not a v2 dataclass), see ridgelifter.gullies

            out[sec] = GU.normalise(vals, "world.detail.gullies")
            continue
        if sec not in ("noise", "erosion", "water", "masks"):
            raise ModelError(f"world.detail has noise, erosion, water, masks, gullies; not {sec!r}")
        out[sec] = check(sec, secs[sec], vals)
    return out
