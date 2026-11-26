"""What every reference tool needs: finding the reference layer, loading its picture, the ground it is solved on, the solve basis (the design notes: split out of reference_ops.py)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from ridgelifter import refcam as RC
from ridgelifter.cache import BoundedCache
from ridgelifter import outside_files as OF
from ridgelifter.engine import Engine
from ridgelifter.model import ModelError, Project


MAX_SIDE = 6000  # larger pictures are scaled down when they are imported


_IMG_CACHE = BoundedCache(max_items=7)  # decoded reference pictures, keyed by file, size and modification time
OF.register_cache(_IMG_CACHE)


def _ref_layers(p: Project, visible_only: bool = False) -> list[dict]:
    return [x for x in p.layers if x["type"] == "reference" and (x["visible"] or not visible_only)]


def _ref(p: Project, layer: str | None) -> dict:
    if layer is not None:
        lay = p.layer(layer)
        if lay["type"] != "reference":
            raise ModelError(f"layer {lay['name']!r} is a {lay['type']} layer, not a reference layer")
        return lay
    refs = _ref_layers(p)
    if not refs:
        raise ModelError("there is no reference layer yet: set_reference(path) adds one")
    solved = [r for r in refs if r["visible"] and r["solve"]]
    return (solved or [r for r in refs if r["visible"]] or refs)[-1]  # the topmost


def _need_image(lay: dict) -> dict:
    if not lay["image"]:
        raise ModelError(f"reference {lay['name']!r} has no picture yet: set_reference(path, layer='{lay['name']}')")
    return lay["image"]


def _need_solve(lay: dict) -> dict:
    if not lay["solve"]:
        raise ModelError(f"reference {lay['name']!r} is not solved yet: add at least 4 pairs (add_item 'pairs'), then solve_camera")
    return lay["solve"]


def load_image(eng: Engine, lay: dict) -> np.ndarray:
    """The reference picture as an H x W x 3 uint8 array (cached)."""
    im = _need_image(lay)
    path = (eng.root / im["path"]).resolve()
    if not eng.access.ok(path):
        raise ModelError(f"the reference path {im['path']!r} is outside the generator folder")
    if not path.is_file():
        raise ModelError(f"the reference picture {im['path']!r} is missing from the generator folder: set_reference(path, layer=...) to point the layer at it again")
    key = f"{path}|{path.stat().st_size}|{path.stat().st_mtime_ns}"
    arr = _IMG_CACHE.get(key)
    if arr is None:
        arr = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
        _IMG_CACHE.put(key, arr, int(arr.nbytes))
    if arr.shape[1] != im["width"] or arr.shape[0] != im["height"]:
        raise ModelError(f"the picture on disk is {arr.shape[1]} x {arr.shape[0]}, the layer says {im['width']} x {im['height']}: set_reference again")
    return arr


def reference_file(eng: Engine, ref_id: str) -> Path:
    lay = _ref(eng.project, ref_id)
    return (eng.root / _need_image(lay)["path"]).resolve()


def _ground(eng: Engine, final: bool = False):
    """(project, evaluation, finished or None, Terrain)."""
    p = eng.project
    ev = eng.evaluation()
    fin = eng.finished() if final else None
    w = p.world
    h = fin.height if fin is not None else ev.height
    return p, ev, fin, RC.Terrain(h, w["metres_per_pixel"], w["sea_level_m"])


def _capture_basis(eng: Engine, lay: dict) -> dict:
    """: store the terrain the overlay is warped on, as it is NOW, so later terrain edits do not move the picture. The heights go to
    references/_basis/<layer>_<hash>.npz (the project holds only the pointer, so undo restores the previous basis)."""
    ev = eng.evaluation()
    th = ev.keys[-1][:12]
    rel = f"references/_basis/{lay['id']}_{th}.npz"
    path = (eng.root / rel).resolve()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, height=ev.height.astype(np.float32))
        tmp.replace(path)
    prev = lay.get("overlay_basis") or {}
    lay["overlay_basis"] = {"mode": "frozen", "terrain_hash": th, "file": rel, "serial": int(prev.get("serial", 0)) + 1}
    return lay["overlay_basis"]


def _overlay_terrain(eng: Engine, lay: dict, terrain: RC.Terrain) -> tuple[RC.Terrain, str]:
    """The terrain to warp the overlay on: the frozen basis when there is one (and its file), else the live ground."""
    ob = lay.get("overlay_basis") or {}
    if ob.get("mode") == "frozen":
        path = (eng.root / ob["file"]).resolve()
        if path.exists():
            try:
                h = np.load(path)["height"]
                w = eng.project.world
                return RC.Terrain(h, w["metres_per_pixel"], w["sea_level_m"]), "frozen"
            except Exception:  # noqa: BLE001 - a damaged basis file falls back to the live terrain, said so by the label
                return terrain, "live (basis file unreadable)"
        return terrain, "live (basis file missing)"
    return terrain, "live"


def _sig(terrain: RC.Terrain, lay: dict) -> float:
    z = [float(terrain.z(q["map"][0], q["map"][1])) for q in lay["pairs"] if q["enabled"] and q["height_m"] is None]
    return round(float(sum(z)), 1)
