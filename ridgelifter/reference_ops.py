"""Reference pictures (5p-terrain-v3 §8, phase P5): a photograph, a painting or a concept sketch is tied to the map by pairs of points
(a spot in the picture + the same spot on the map). The solver (refcam.py) finds a homography (top-down pictures, flat maps) or a full
pinhole camera (position, orientation, field of view); the picture can then be draped on the map, the terrain rendered from the same
camera and the two compared, picture points can be used as coordinates anywhere (space "img"), and a few assist tools read the picture:
they only ever PROPOSE (markup in 'Proposals (agent)'), the person decides.
"""

from __future__ import annotations

import hashlib
import io
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ridgelifter.log import swallowed
from ridgelifter import refcam as RC
from ridgelifter.engine import Engine
from ridgelifter.model import ModelError, Project, default_layer, normalise_layer, to_world_points
from ridgelifter.layers.reference import REFERENCE_MODELS
from ridgelifter.toolkit import _ok, _locked, _resolve_path, register_img_points
from ridgelifter.reference_base import MAX_SIDE, _IMG_CACHE, _capture_basis, _ground, _need_image, _need_solve, _overlay_terrain, _ref, _ref_layers, _sig, load_image, reference_file  # noqa: F401  (moved there to keep this file short; re-exported)
from ridgelifter.reference_assist_ops import _edge_shift, _label, _pair_markers, _png, _proposal_layer, compare_reference, measure_reference, reference_warp, snap_to_reference_edge, warp_rgba  # noqa: F401  (moved there to keep this file short; re-exported)
from ridgelifter.model import from_world_points
from ridgelifter.engine import acting_as
from ridgelifter.toolkit import engine_scope


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _do_solve(eng: Engine, lay: dict, model: str | None = None) -> dict:
    im = _need_image(lay)
    use = model or lay["model"]
    if use not in REFERENCE_MODELS:
        raise ModelError(f"model must be one of {list(REFERENCE_MODELS)}")
    _, _, _, terrain = _ground(eng)
    try:
        res = RC.solve(lay["pairs"], im["width"], im["height"], terrain, use, eng.project.extent_m)
    except RC.RefError as e:
        raise ModelError(str(e)) from None
    res["model_requested"] = use
    res["terrain_sig"] = _sig(terrain, lay)
    if (lay.get("overlay_basis") or {}).get("mode") != "live":
        _capture_basis(eng, lay)  #: a solve freezes the overlay on the terrain as it is now
    return res


def _try_solve(eng: Engine, lay: dict) -> str | None:
    """Re-solve after a pair edit when there are enough pairs; returns the reason it could not (or None)."""
    n = sum(1 for q in lay["pairs"] if q["enabled"])
    if n < 4:
        lay["solve"] = None
        return f"{n} of the 4 pairs a solve needs"
    try:
        lay["solve"] = _do_solve(eng, lay)
        return None
    except ModelError as e:
        lay["solve"] = None
        return str(e)


def img_points(eng: Engine, p: Project, points: list, space: str) -> list[list[float]]:
    """space 'img' (or 'img:<reference>'): picture pixels -> world metres through the solved reference. A point may carry a third
    value, a height in metres: it is then placed on that height plane instead of where its ray meets the terrain."""
    ref = space.partition(":")[2] or None
    lay = _ref(p, ref) if ref or _ref_layers(p) else None
    if lay is None:
        raise ModelError("space 'img' needs a reference layer: set_reference(path), add pairs, solve_camera")
    sol = _need_solve(lay)
    arr = np.array([[float(q[0]), float(q[1])] for q in points], dtype=np.float64).reshape(-1, 2)
    hts = np.array([float(q[2]) if len(q) > 2 and q[2] is not None else np.nan for q in points])
    _, _, _, terrain = _ground(eng)
    try:
        out = RC.img_to_world_strict(sol, arr, terrain, hts, "picture point")
    except RC.RefError as e:
        raise ModelError(f"{e}: move it or give a height") from None
    return [[float(a), float(b)] for a, b in out[:, :2]]


def _info(eng: Engine, lay: dict) -> dict:
    sol = lay["solve"]
    d = {"id": lay["id"], "name": lay["name"], "image": lay["image"], "model": lay["model"], "opacity": lay["opacity"], "n_pairs": len(lay["pairs"]), "solved": sol is not None}
    d["pairs"] = []
    errs = (sol or {}).get("pair_errors_px")
    ids = (sol or {}).get("pair_ids") or []
    for i, q in enumerate(lay["pairs"]):
        row = dict(q)
        row["n"] = i + 1
        if errs and q["id"] in ids:
            k = ids.index(q["id"])
            row["error_px"] = errs[k]
            row["error_m"] = ((sol.get("pair_errors_m") or [None] * len(ids))[k])
            row["inlier"] = sol["inliers"][k]
        d["pairs"].append(row)
    if sol:
        d["solve"] = {k: v for k, v in sol.items() if k not in ("pair_ids", "pair_errors_px", "pair_errors_m", "inliers", "height_source")}
        try:
            _, _, _, terrain = _ground(eng)
            d["stale"] = abs(_sig(terrain, lay) - sol.get("terrain_sig", 0.0)) > 0.5
            if d["stale"]:
                d["solve"]["hints"] = list(d["solve"].get("hints", [])) + ["the terrain under the pairs has changed since the solve: run solve_camera again"]
        except Exception:  # noqa: BLE001 - the staleness check is a hint; without it the solve is reported as current
            swallowed("reference_info", "could not compare the terrain signature")
            d["stale"] = False
    return d


# ---------------------------------------------------------------------------
# the reference layer and its pairs
# ---------------------------------------------------------------------------


def _import_picture(eng: Engine, src: Path, name: str) -> dict:
    try:
        im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise ModelError(f"{src.name} could not be read as a picture ({type(e).__name__}); png, jpg, webp, bmp and tif work") from None
    if max(im.size) > MAX_SIDE:
        s = MAX_SIDE / max(im.size)
        im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.LANCZOS)
    buf = io.BytesIO()
    big = im.size[0] * im.size[1] > 12_000_000
    if big:
        im.save(buf, format="JPEG", quality=92)
    else:
        im.save(buf, format="PNG", optimize=False)
    data = buf.getvalue()
    sha = hashlib.sha1(data).hexdigest()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem)[:40] or "reference"
    rel = f"references/{sha[:8]}_{stem}.{'jpg' if big else 'png'}"
    dst = eng.root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.write_bytes(data)
    return {"path": rel, "width": im.size[0], "height": im.size[1], "sha1": sha}


def set_reference(eng: Engine, path: str, name: str | None = None, layer: str | None = None, reason: str | None = None) -> dict:
    """Add a reference picture (a photo, a painting, a sketch) as a new reference layer, or give an existing reference layer a new picture (layer=...). `path` is a file under the generator folder (the editor's '+ Reference' button uploads into references/ and calls this). The picture is copied into references/ (orientation applied, very large ones scaled to 6000 px) and the layer stores its pixel size; pixel coordinates everywhere are x right, y down from the top-left corner. A new picture on an existing layer keeps its pairs but clears the solve. Next: add_item list_name 'pairs' (4 or more; 6+ with a few real heights for a perspective photo) and solve_camera."""
    src = _resolve_path(eng, path, project_file=False)
    if not src.is_file():
        raise ModelError(f"path {path!r} must be a file under the data folder ({eng.root}), e.g. references/photo.png: no file is at {src}")
    image = _import_picture(eng, src, name or src.name)

    def fn(p: Project) -> dict:
        if layer is not None:
            lay = _ref(p, layer)
            _locked(lay)
            lay["image"], lay["solve"] = image, None
        else:
            d = default_layer("reference")
            d["name"] = name or Path(src.name).stem
            d["image"] = image
            lay = normalise_layer(d)
            p.layers.append(lay)
        return {"layer": lay["name"], "layer_id": lay["id"], "image": image}

    return _ok(eng.edit("set_reference", reason, fn))


def clear_pairs(eng: Engine, layer: str | None = None, reason: str | None = None) -> dict:
    """Delete all pairs of a reference and its solve (start the matching again)."""

    def fn(p: Project) -> dict:
        lay = _ref(p, layer)
        _locked(lay)
        n = len(lay["pairs"])
        lay["pairs"], lay["solve"] = [], None
        return {"layer": lay["name"], "removed": n}

    return _ok(eng.edit("clear_pairs", reason, fn))


def solve_camera(eng: Engine, layer: str | None = None, model: str | None = None, reason: str | None = None) -> dict:
    """Solve a reference from its pairs. model: 'auto' (default: the full camera when 6+ pairs with varied heights fit better, else the homography), 'homography' (a flat top-down mapping: 4+ pairs; heights ignored), 'pinhole' (a perspective camera: position, heading, pitch, roll, field of view; 6+ pairs, they must not all lie on one flat plane, so give a few real heights). Returns the model used and why, each pair's error in pixels and metres (outliers are dropped when there are 8+ pairs), the camera, and hints. Run it again after the terrain under the pairs changes (reference_info says so)."""

    def fn(p: Project) -> dict:
        lay = _ref(p, layer)
        _locked(lay)
        if model:
            lay["model"] = model
        lay["solve"] = _do_solve(eng, lay, model)
        s = lay["solve"]
        out = {"layer": lay["name"], "model": s["model"], "why": s["why"], "mean_error_px": s["mean_error_px"], "max_error_px": s["max_error_px"], "error_percent_of_image": s["error_percent_of_image"], "pair_errors_px": s["pair_errors_px"], "pair_errors_m": s["pair_errors_m"], "inliers": s["inliers"], "hints": s["hints"]}
        if s.get("camera"):
            out["camera"] = s["camera"]
        return out

    return _ok(eng.edit("solve_camera", reason, fn))


def reference_info(eng: Engine, layer: str | None = None) -> dict:
    """A reference layer in full: its picture, every pair with its solve error, the solved model/camera, and whether the terrain changed under the pairs since (stale). With no layer: the topmost reference. camera.azimuth_from_deg / position are in the same convention as the 3D view."""
    return _info(eng, _ref(eng.project, layer))


def picture_to_map(eng: Engine, points: list[list[float]], layer: str | None = None, space: str = "norm") -> dict:
    """Where picture pixels land on the map: points [[px, py] or [px, py, height_m], ...] -> positions in `space` ('norm' or 'm') plus the ground height there. A point that does not land (outside the picture, above the horizon, off the map) is reported with ok=false and the reason."""
    lay = _ref(eng.project, layer)
    sol = _need_solve(lay)
    _, _, _, terrain = _ground(eng)
    arr = np.array([[float(q[0]), float(q[1])] for q in points]).reshape(-1, 2)
    hts = np.array([float(q[2]) if len(q) > 2 and q[2] is not None else np.nan for q in points])
    try:
        out, ok = RC.img_to_world(sol, arr, terrain, hts)
    except RC.RefError as e:
        raise ModelError(str(e)) from None

    res = []
    for i in range(len(arr)):
        if not ok[i]:
            res.append({"ok": False, "img": arr[i].tolist(), "reason": RC.why_missed(sol, arr[i], terrain, None if np.isnan(hts[i]) else float(hts[i]))})
            continue
        res.append({"ok": True, "img": arr[i].tolist(), "at": from_world_points([[out[i, 0], out[i, 1]]], space, eng.project.extent_m)[0], "ground_m": round(float(out[i, 2]), 2)})
    return {"layer": lay["name"], "space": space, "points": res}


def map_to_picture(eng: Engine, points: list[list[float]], layer: str | None = None, space: str = "norm") -> dict:
    """Where map points land in the reference picture: points [[x, y], ...] in `space` -> pixels, with in_picture and in_front flags (a point behind the camera, or outside the frame, is flagged)."""
    lay = _ref(eng.project, layer)
    sol = _need_solve(lay)
    im = _need_image(lay)
    _, _, _, terrain = _ground(eng)
    w = np.array(to_world_points(points, space, eng.project.extent_m))
    uv, front = RC.world_to_img(sol, w, terrain)
    return {"layer": lay["name"], "points": [{"img": [round(float(u), 1), round(float(v), 1)], "in_front": bool(f), "in_picture": bool(f and 0 <= u < im["width"] and 0 <= v < im["height"])} for (u, v), f in zip(uv, front)]}


# ---------------------------------------------------------------------------
# seeing the match
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# assist: read the picture, propose, never apply
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# for the HTTP server: the picture file, the draped picture as RGBA, an upload
# ---------------------------------------------------------------------------


def store_upload(eng: Engine, data: bytes, name: str, layer: str | None = None) -> dict:
    """Save an uploaded picture under references/_incoming/ and register it with set_reference (as the person)."""

    if not data:
        raise ModelError("the upload is empty")
    if len(data) > 80_000_000:
        raise ModelError("the picture is larger than 80 MB")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name)[:80] or "reference.png"
    inc = eng.root / "references" / "_incoming"
    inc.mkdir(parents=True, exist_ok=True)
    f = inc / f"{int(time.time() * 1000)}_{safe}"
    f.write_bytes(data)
    try:
        with acting_as("user"), engine_scope(eng):
            return set_reference(eng, path=f.relative_to(eng.root).as_posix(), name=Path(safe).stem, layer=layer)
    finally:
        try:
            f.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# The overlay basis
# ---------------------------------------------------------------------------


def _stale_markup(p: Project, lay: dict, new_hash: str) -> int:
    n = 0
    for ml in p.layers:
        if ml["type"] != "markup":
            continue
        for it in ml["items"]:
            d = it.get("drawn_on")
            if d and d.get("reference") == lay["id"] and d.get("basis") != new_hash:
                n += 1
    return n


def refresh_overlay(eng: Engine, layer: str | None = None, confirm: bool = False, reason: str | None = None) -> dict:
    """Re-warp a reference's 2D overlay on the CURRENT terrain and freeze it there (the overlay otherwise holds still while you edit the terrain). Markup drawn against the old basis (each stroke records drawn_on = {reference, basis}) would now sit on a different picture: when there is any, nothing is changed unless confirm=true, and the answer says how many strokes. Requires a solved reference."""

    def fn(p: Project) -> dict:
        lay = _ref(p, layer)
        _need_solve(lay)
        new_hash = eng.evaluation().keys[-1][:12]
        stale = _stale_markup(p, lay, new_hash)
        if stale and not confirm:
            return {"needs_confirm": True, "stale_markup": stale, "message": f"{stale} markup stroke(s) were drawn on the old overlay and will no longer line up with the picture; call again with confirm=true to refresh anyway"}
        _capture_basis(eng, lay)
        return {"refreshed": True, "stale_markup": stale, "basis": lay["overlay_basis"]["terrain_hash"]}

    return _ok(eng.edit("refresh_overlay", reason or "refreshed the reference overlay", fn))


def set_overlay_basis(eng: Engine, mode: str, layer: str | None = None, reason: str | None = None) -> dict:
    """mode 'frozen' (the default after a solve): the 2D overlay is warped on the terrain as it was at the last solve / refresh, so terrain edits do not move the picture. 'live': it follows the terrain, which is what you want only to check whether the terrain now agrees with the picture. (compare_reference from the solved camera stays the main check.) A top-down (homography) picture has nothing to freeze."""
    if mode not in ("frozen", "live"):
        raise ModelError("mode must be 'frozen' or 'live'")

    def fn(p: Project) -> dict:
        lay = _ref(p, layer)
        if mode == "live":
            lay["overlay_basis"] = {"mode": "live"}
        else:
            _need_solve(lay)
            _capture_basis(eng, lay)
        return {"mode": mode}

    return _ok(eng.edit("set_overlay_basis", reason or f"overlay basis: {mode}", fn))


register_img_points(img_points)
