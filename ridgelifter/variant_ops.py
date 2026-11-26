"""Variants (alternatives tried without touching the document) and comparing two states."""

from __future__ import annotations

from ridgelifter.saved_view_ops import render_state

import tempfile
import time
import uuid
import numpy as np
from ridgelifter import render as R
from ridgelifter.compose import evaluate
from ridgelifter.engine import Engine
from ridgelifter.model import (
    ModelError,
    Project,
)
from ridgelifter.dispatch import call_tool
from ridgelifter.toolkit import TOOLS, ImageResult, _region, _resolve_path
from core.views import compose_tiles


def _scratch(eng: Engine) -> Engine:
    s = Engine(tempfile.mkdtemp(prefix="ridgelifter_variant_"), Project.from_dict(eng.project.to_dict()))
    s.cache = eng.cache  # shared: unchanged layers are cache hits
    return s


def _run_ops(scratch: Engine, ops: list[dict]) -> None:
    with scratch.batch("variant"):
        for i, o in enumerate(ops):
            name = o.get("tool")
            spec = TOOLS.get(name)
            if spec is None or spec.kind_for(o.get("args")) != "edit":
                raise ModelError(f"op {i}: {name!r} is not an edit tool; a variant is a list of edit-tool ops")
            call_tool(scratch, name, o.get("args", {}))


def _tile(eng: Engine, p: Project, view: str, camera, size: int, final: bool, region_m=None) -> tuple[bytes, dict]:
    kind = "3d" if camera else "2d"
    cam = {"azimuth_deg": 180.0, "elevation_deg": 35.0, "distance": 1.0, "vert_exag": 1.5, **(camera or {})}
    ov = {"outlines": False, "edge_numbers": False, "grid": False, "warnings": False, "markup": False, "highlight": None, "contours_m": None}
    return render_state(eng, p, kind, view, region_m, size, cam, ov, "surface", final, True)


def _tile_stats(eng: Engine, p: Project) -> dict:
    with eng.lock:
        ev = evaluate(p, eng.cache)
    sea = p.world["sea_level_m"]
    return {"peak_m": round(float(ev.height.max()), 1), "land_percent": round(float((ev.height > sea).mean()) * 100, 2) if p.world["sea"] else 100.0}


def variants(eng: Engine, variants: list[dict], view: str = "hillshade", size: int = 512, camera: dict | None = None, region: list[float] | None = None, space: str = "norm", include_current: bool = True, final: bool = False):
    """Try several alternatives side by side WITHOUT touching the document. variants: [{"name": "taller", "ops": [{"tool": "update_layer", "args": {"layer": "mesa", "changes": {"height_m": 220}}}, ...]}, ...]: each variant is a list of edit-tool ops applied to a scratch copy (they share the layer cache, so a change to the top layer is cheap). Returns ONE labelled contact sheet (current first when include_current) plus each variant's id; apply_variant(id) then applies the winner to the real document as one undoable step. camera: {azimuth_deg, elevation_deg, distance, vert_exag} makes the tiles 3D; region [x0,y0,x1,y1] in `space` zooms the 2D tiles. The sheet is also shown in the editor's Variants tab."""
    if not variants or len(variants) > 12:
        raise ModelError("give 1 to 12 variants")
    set_id = uuid.uuid4().hex[:6]
    p0 = eng.project
    reg = list(_region(p0, region, space)) if region else None
    tiles: list[tuple[bytes, str]] = []
    rec = []
    if include_current:
        png, _ = _tile(eng, p0, view, camera, size, final, reg)
        tiles.append((png, "current"))
    for n, v in enumerate(variants, 1):
        name = str(v.get("name") or f"variant {n}")
        ops = v.get("ops") or []
        entry = {"id": f"{set_id}.{n}", "name": name, "ops": ops}
        try:
            s = _scratch(eng)
            _run_ops(s, ops)
            png, _ = _tile(eng, s.project, view, camera, size, final, reg)
            entry.update(_tile_stats(eng, s.project))
            entry["warnings"] = sorted({w["code"] for w in __import__("ridgelifter.diagnostics", fromlist=["diagnose"]).diagnose(s.project, evaluate(s.project, eng.cache)) if w["severity"] != "info"})
            entry["summary"] = [e["summary"] for e in s.history[-1:]] if s.history else []
            tiles.append((png, f"{n}. {name}"))
        except ModelError as e:
            entry["error"] = str(e)
            blank = np.full((size, size, 3), 40, dtype=np.uint8)
            tiles.append((R.png_of(blank), f"{n}. {name}: FAILED"))
        rec.append(entry)

    sheet = compose_tiles(tiles)
    store = getattr(eng, "variant_sets", None)
    if store is None:
        store = eng.variant_sets = {}
    store[set_id] = {"id": set_id, "created": time.time(), "base_version": eng.version, "view": view, "variants": rec, "sheet": sheet}
    while len(store) > 8:
        store.pop(next(iter(store)))
    eng._emit({"type": "variants", "set": set_id, "version": eng.version})
    return ImageResult({"set": set_id, "base_version": eng.version, "variants": rec, "apply": "apply_variant(id) with one of the variant ids above"}, sheet, "variants")


def find_variant(eng: Engine, ref: str) -> dict:
    store = getattr(eng, "variant_sets", {}) or {}
    for sid, st in reversed(list(store.items())):
        for v in st["variants"]:
            if v["id"] == ref or (v["name"] == ref):
                if "error" in v:
                    raise ModelError(f"variant {ref!r} failed when it was built ({v['error']}); it cannot be applied")
                return v
    raise ModelError(f"no variant {ref!r}; run variants(...) first (ids look like 'a1b2c3.2')")


def apply_variant(eng: Engine, id: str, reason: str | None = None) -> dict:
    """Apply one variant (its id from variants(), e.g. 'a1b2c3.2', or its name) to the real document as ONE undoable step. If the document changed since the variants were made, its ops are applied to the current state and can fail if the layers they name are gone."""
    v = find_variant(eng, id)
    r = TOOLS["batch"].fn(eng, ops=v["ops"], reason=reason or f"applied variant {v['name']!r}")
    return {**r, "variant": v["name"]}


def list_variants(eng: Engine) -> list[dict]:
    """The recent variant sets (newest last): id, base version, and each variant's id, name, peak, land percent and warnings. Use apply_variant with an id."""
    store = getattr(eng, "variant_sets", {}) or {}
    return [{"id": s["id"], "created": s["created"], "base_version": s["base_version"], "stale": s["base_version"] != eng.version, "view": s["view"], "variants": s["variants"]} for s in store.values()]


def _state(eng: Engine, ref: str) -> Project:
    if ref == "current":
        return Project.from_dict(eng.project.to_dict())
    if ref.startswith("history:"):
        return Engine.project_from_history(eng.history_path, eng.epoch, ref.split(":", 1)[1])[0]
    if ref.startswith("variant:"):
        v = find_variant(eng, ref.split(":", 1)[1])
        s = _scratch(eng)
        _run_ops(s, v["ops"])
        return s.project
    return Project.load(_resolve_path(eng, ref))


def compare(eng: Engine, a: str = "history:previous", b: str = "current", view: str = "hillshade", size: int = 640, camera: dict | None = None):
    """Before and after: a labelled sheet of state A, state B and a difference picture (red where B is higher, blue where lower, grey unchanged), with the numbers (largest rise and drop, area changed, peak, land). a and b: 'current', 'history:<entry id>' (the state right after that edit), 'history:previous' (the state before the latest edit), 'variant:<id>' or a path to a .rl.json. camera makes the A and B tiles 3D."""

    def resolve(ref: str) -> Project:
        if ref == "history:previous":
            entries = [e for e in eng.history if e.get("type") == "edit"]
            if not entries:
                raise ModelError("there is no edit history to compare against")
            if len(entries) < 2:
                return _epoch_start(eng)
            return Engine.project_from_history(eng.history_path, eng.epoch, entries[-2]["id"])[0]
        return _state(eng, ref)

    pa, pb = resolve(a), resolve(b)
    if pa.world["resolution"] != pb.world["resolution"]:
        raise ModelError("the two states have different grid resolutions; compare needs the same grid")
    ta, _ = _tile(eng, pa, view, camera, size, False)
    tb, _ = _tile(eng, pb, view, camera, size, False)
    with eng.lock:
        ea, eb = evaluate(pa, eng.cache), evaluate(pb, eng.cache)
    d = (eb.height - ea.height).astype(np.float32)
    mpp = pa.world["metres_per_pixel"]
    scale = max(float(np.abs(d).max()), 1.0)
    img = np.full(d.shape + (3,), 70, dtype=np.uint8)
    up, dn = np.clip(d / scale, 0, 1)[..., None], np.clip(-d / scale, 0, 1)[..., None]
    img = (img * (1 - up - dn) + np.array([235, 60, 50]) * up + np.array([50, 110, 235]) * dn).astype(np.uint8)
    from PIL import Image

    im = Image.fromarray(img).resize((size, size), Image.BILINEAR)
    import io

    buf = io.BytesIO()
    im.save(buf, "PNG")

    sheet = compose_tiles([(ta, f"A: {a}"), (tb, f"B: {b}"), (buf.getvalue(), f"difference (full scale {scale:.0f} m)")], cols=3)
    changed = np.abs(d) > 0.5
    info = {
        "a": a, "b": b,
        "max_rise_m": round(float(d.max()), 2), "max_drop_m": round(float(-d.min()), 2),
        "changed_km2": round(float(changed.sum()) * mpp * mpp / 1e6, 3),
        "peak_m": [round(float(ea.height.max()), 1), round(float(eb.height.max()), 1)],
        "land_percent": [round(float((ea.height > pa.world["sea_level_m"]).mean()) * 100, 2), round(float((eb.height > pb.world["sea_level_m"]).mean()) * 100, 2)],
    }
    return ImageResult(info, sheet, "compare")


def _epoch_start(eng: Engine) -> Project:
    recs = Engine.read_history(eng.history_path)
    start = [r for r in recs if r.get("type") == "epoch" and r["epoch"] == eng.epoch]
    if not start:
        raise ModelError("no epoch start found in the history file")
    return Project.from_dict(start[-1]["project"])
