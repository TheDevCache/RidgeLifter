"""The project file and its world: new, open, save, list, the world settings, the finishing statistics."""

from __future__ import annotations

import copy
from ridgelifter import __version__
from ridgelifter.toolkit import _ok, _resolve_path
from ridgelifter.engine import Engine
from ridgelifter.model import (
    ModelError,
    Project,
)
from ridgelifter import gullies as GU, layer_ops as LO
from ridgelifter.model_consts import PROJECT_EXT, LEGACY_EXT, project_stem


def project_info(eng: Engine) -> dict:
    """The loaded project at a glance: world settings, file, layer count, history epoch, the activity status line and the coordinate convention. Call this first in a session."""
    p = eng.project
    ev = eng._ev
    secs = ev.seconds if ev is not None else None
    hint = None
    if p.world["resolution"] > 1025 and eng.eval_estimate_s > 10.0:
        hint = f"a full evaluation takes about {eng.eval_estimate_s:.0f} s at {p.world['resolution']}: edit at 1025 (project world changes resolution: 1025 keeps the same map) and export with export(resolution={p.world['resolution']})"
    return {
        "name": p.meta.get("name"),
        "file": str(eng.path) if eng.path else None,
        "world": p.world,
        "sea": p.world["sea"],
        "extent_m": p.extent_m,
        "layers": len(p.layers),
        "version": eng.version,
        "ridgelifter_version": __version__,
        "history_epoch": eng.epoch,
        "history_entries": len(eng.history),
        "status": eng.status_text,
        "last_evaluation_s": secs,
        "full_evaluation_estimate_s": round(eng.eval_estimate_s, 1),
        **({"suggestion": hint} if hint else {}),
        "coordinates": "x east, y NORTH, origin at the south-west corner, in every space: 'm' is metres, 'norm' is 0..1 of the map; every call that gives a position must say which space it is in. 'img' is picture pixels (y down). Edge e<i> runs from vertex i to vertex i+1.",
    }


PRESETS = ("island", "inland")


def new_project(eng: Engine, resolution: int = 1009, metres_per_pixel: float = 12.0, name: str = "untitled", preset: str = "island") -> dict:
    """Start a project. resolution: grid size (65..8193, usually 2^n+1: 513, 1009, 2017, 4033); metres_per_pixel: grid spacing. The map spans (resolution-1) x metres_per_pixel metres. preset: 'island' (the default: an empty project with a sea; add an Island layer first, add_layer type='island') or 'inland' (no sea: world.sea false, max_elevation_m 400, and one Land layer over the whole map; the ground is land everywhere and has no coast)."""
    if preset not in PRESETS:
        raise ModelError(f"preset must be one of {list(PRESETS)}, got {preset!r}")
    out = eng.new(resolution, metres_per_pixel, name)
    if preset == "inland":
        with eng.batch("new inland project", None):
            set_world(eng, {"sea": False, "max_elevation_m": 400.0})
            LO.layer_create(eng, "land", "Land")
        out = {**out, "preset": "inland", "layers": [x["name"] for x in eng.project.layers]}
    return out


def open_project(eng: Engine, path: str) -> dict:
    """Open a *.rl.json project (a *.island.json one, from before the rename, opens too and is saved as *.rl.json). Its history file (next to it) is continued if it still matches the file, otherwise a new epoch starts from it."""
    return eng.open(_resolve_path(eng, path))


def save_project(eng: Engine, path: str | None = None, overwrite: bool = True) -> dict:
    """Save the project. With no path it saves over the file it was loaded from (or last saved to). A path that is a bare name is saved under the projects/ folder."""
    return eng.save(_resolve_path(eng, path) if path else None, overwrite)


def set_world(eng: Engine, changes: dict, reason: str | None = None) -> dict:
    """Change world settings: any of resolution, metres_per_pixel, sea_level_m, sea (false = no sea: an inland map), max_elevation_m, seed, border, detail. Changing `resolution` alone keeps the map's size: metres_per_pixel is set to match, so the same map comes out coarser or finer (layer geometry is stored in metres and does not move). Give metres_per_pixel too to change the size instead. Edit coarse (1025), export fine: export(resolution=4033). `detail` holds the finishing-pass settings (noise, erosion, water, masks, gullies; see schema; gullies is off until its density is above 0) and is MERGED into what is there: {"detail": {"noise": {"base_amplitude": 8}}} changes that one setting; a setting given as null goes back to its default; "detail": null clears them all."""

    def fn(p: Project) -> None:
        ch = dict(changes)
        if "resolution" in ch and "metres_per_pixel" not in ch and int(ch["resolution"]) > 1:  # v7.2 B4: the same map at another grid
            ch["metres_per_pixel"] = p.extent_m / (int(ch["resolution"]) - 1)
        if "detail" in ch:
            d = ch.pop("detail")
            if d is None:
                merged = {}
            else:
                merged = copy.deepcopy(p.world.get("detail") or {})

                def mg(dst: dict, src: dict) -> None:
                    for k, v in src.items():
                        if v is None:
                            dst.pop(k, None)
                        elif isinstance(v, dict) and isinstance(dst.get(k), dict):
                            mg(dst[k], v)
                        elif isinstance(v, dict):
                            dst[k] = {kk: vv for kk, vv in v.items() if vv is not None}
                        else:
                            dst[k] = v

                if not isinstance(d, dict):
                    raise ModelError("world.detail must be an object (or null to clear)")
                mg(merged, d)
            ch["detail"] = merged
        if isinstance(ch.get("border"), dict):  # merged like detail: {"border": {"width_m": 50}} changes that one setting
            ch["border"] = {**p.world.get("border", {}), **ch["border"]}
        p.world = Project.normalise_world({**p.world, **ch})

    return _ok(eng.edit("set_world", reason, fn))


def list_projects(eng: Engine) -> list[dict]:
    """The *.rl.json project files under the generator folder's projects/ directory (name, path, size, modified time)."""
    d = eng.root / "projects"
    out = []
    if d.exists():
        files = {p.name: p for p in d.glob("*" + PROJECT_EXT)}
        for p in d.glob("*" + LEGACY_EXT):  # before the rename; hidden once the same name exists under the new extension
            if project_stem(p.name) + PROJECT_EXT not in files:
                files[p.name] = p
        for _, p in sorted(files.items()):
            st = p.stat()
            out.append({"name": project_stem(p.name), "path": str(p), "bytes": st.st_size, "modified": st.st_mtime})
    return out


def gully_info(eng: Engine) -> dict:
    """v6 X2: what the gully stage did on the last finish: the settings in force (world.detail.gullies: density, depth_m, max_depth_m, wall_deg, min_slope_deg, cell_m, rounds, branching), the channel cells and total channel length, the highest Strahler order and the number of channel cells of each order, the deepest cut in metres, and the time. {"gullies": "off"} when nothing asks for gullies (the world default has density 0 and no ridge, zone or hill sets its own). Runs the finishing pass when it is not already done."""

    fin = eng.finished()
    info = fin.meta.get("gullies")
    if info is None:
        return {"gullies": "off", "settings": GU.world_settings(eng.project)}
    return {"gullies": "on", "settings": GU.world_settings(eng.project), **info}
