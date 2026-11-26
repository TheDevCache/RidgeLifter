"""Tools for the finished result: bake, export (with masks, the water surface, parity), v2 import. Registered into TOOLS."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from core.export import encode_heightmap_16bit
from ridgelifter import render as R
from ridgelifter.compose import LayerCache, evaluate
from ridgelifter.engine import Engine
from ridgelifter.finish import Finished, finish
from ridgelifter import __version__
from ridgelifter.model import ModelError, Project
from ridgelifter.preview import at_resolution
from ridgelifter.dispatch import start_background
from ridgelifter.toolkit import _resolve_path
from core.views import SURFACE_PALETTE, SURFACE_IDS
from core.export import export_all
from ridgelifter import export_extras as EXT, export_formats as XF, heightfix as HF
from ridgelifter.diagnostics import diagnose

PARITY_LIMITS = {"peak_percent": 2.0, "land_percent": 1.0, "median_dh_m": 5.0}


def _stats(fin: Finished, project: Project) -> dict:
    w = project.world
    sea = w["sea_level_m"]
    g = fin.height
    land = (g > sea) if w["sea"] else np.ones(g.shape, dtype=bool)
    out = {
        "resolution": w["resolution"],
        "peak_m": round(float(g.max()), 2),
        "land_percent": round(float(land.mean()) * 100, 3),
        "land_km2": round(float(land.sum()) * w["metres_per_pixel"] ** 2 / 1e6, 3),
        "lowest_m": round(float(g.min()), 2),
        "water": fin.meta.get("water"),
        "seconds": fin.seconds,
        "stage_seconds": fin.timings,
    }
    return out


def bake(eng: Engine, background: bool = False) -> dict:
    """Run the finishing pass on the current project (detail noise, erosion, the river re-carve, lakes, masks, surface): the result export writes, and what render(final=True) shows. Cached: it recomputes only when the composition or world.detail changed. Returns peak height, land area, water counts and the time each stage took. Use it to see what the finished island will be before exporting. background: run it as a job (v6): the call returns a job id at once and job(action='status') follows it (an agent's default, so a long bake never hits the 60 s limit)."""
    if background:
        return start_background(eng, "bake", {})
    fin = eng.finished()
    return {"ok": True, **_stats(fin, eng.project)}


def _surface_colour(fin: Finished) -> np.ndarray:
    """The surface map in colour with soft paint edges blended (the ids stay hard, one per cell, for the thermal model)."""

    ids = fin.masks["surface"]
    col = SURFACE_PALETTE[ids].astype(np.float32)
    for sid, w in fin.paint_stack:
        wf = w.astype(np.float32)[..., None]
        tgt = SURFACE_PALETTE[min(sid, len(SURFACE_PALETTE) - 1)].astype(np.float32)
        col = col * (1.0 - wf) + tgt * wf
    col[ids == 0] = SURFACE_PALETTE[0]
    return np.clip(col, 0, 255).astype(np.uint8)


def _release_layer_heights(ev) -> None:
    """v7.3 A: every layer's result keeps the whole running height after it (65 MB each at 4033: 3.5 GB for 54 layers). The finishing pass and the export read only the final height and the layers' masks and
    data, never an intermediate height, so once nothing else needs them each one is pointed at the final array and the memory is freed."""
    last = ev.results[-1].H_after if ev.results else None
    if last is None:
        return
    for r in ev.results:
        r.H_after = last


def _finish_at(project: Project, resolution: int | None, with_eval: bool = False):
    """(project, finished, evaluation, warnings) for with_eval, else (project, finished). The warnings are read BEFORE the layers' intermediate heights are dropped (some of them compare a layer with the ground it sits on)."""
    p = project if resolution in (None, project.world["resolution"]) else at_resolution(project, resolution)
    ev = evaluate(p, LayerCache(budget_bytes=1_200_000_000))
    warns = diagnose(p, ev) if with_eval else None
    _release_layer_heights(ev)
    fin = finish(p, ev)
    return (p, fin, ev, warns) if with_eval else (p, fin)


def _export_dir(eng: Engine, out_dir: str | None) -> Path:
    """Where an export goes: the generator folder's export/ by default; out_dir under the generator folder, a folder picked in the editor, or one listed in export_dirs.txt."""
    if not out_dir:
        return eng.workdir / "export"
    p = Path(out_dir)
    p = (p if p.is_absolute() else eng.root / p).resolve()
    if not eng.access.export_ok(p):
        raise ModelError(f"export folder {str(out_dir)!r} is outside the generator folder ({eng.root}) and is not listed in {eng.access.export_dirs_file}. Only the person edits that file (one absolute folder per line, read when the engine starts): ask them to add the folder, then restart the engine")
    return p


def _snapshot(folder: Path) -> dict[str, int]:
    return {str(f.relative_to(folder)): f.stat().st_mtime_ns for f in folder.rglob("*") if f.is_file()} if folder.is_dir() else {}


def _written(folder: Path, before: dict[str, int]) -> list[str]:
    """What THIS export wrote (new or rewritten files, tiles included): files an earlier export left in the same folder are not listed. A folder with many files (tiles/) is one entry with a count."""
    now = _snapshot(folder)
    new = sorted(k.replace("\\", "/") for k, t in now.items() if before.get(k) != t)
    top: dict[str, int] = {}
    out = []
    for k in new:
        if "/" in k:
            top[k.split("/", 1)[0] + "/"] = top.get(k.split("/", 1)[0] + "/", 0) + 1
        else:
            out.append(k)
    return out + [f"{d} ({n} files)" for d, n in sorted(top.items())]


def export_island(eng: Engine, out_dir: str | None = None, resolution: int | None = None, include_project: bool = True, background: bool = False, formats: list[str] | None = None, tile_size: int | None = None, mesh_step: int = 4, maps: list[str] | None = None, datum: str | float = "sea", lines: bool | list[str] | None = None, crs: str = "m") -> dict:
    """Write the finished island for the game engine to out_dir (default out/export): heightmap.png (16-bit, GROUND only: water is never in it), water_surface.png (same encoding: sea, lake and river levels, dry cells = the ground), mask_*.png (slope, aspect, altitude, flow, coast, water, sand, cliff; mask_surface.png holds plain surface ids), surface_color.png (the surface map with soft paint edges blended), preview_hillshade.png, project.rl.json and metadata.json (scale, sea level, the engine import numbers, warnings, what the pass did). resolution: export on a finer or coarser grid than the editing one (4033 for the final bake); the extent in metres is kept, so the same island comes out (parity_check measures how closely). Takes seconds at 1009 and about a minute at 4033. formats: extra heightmap formats besides the PNG set, any of r16 (raw little-endian 16-bit, same encoding as the PNG), tiff32 (float32 metres) and obj (a mesh, every mesh_step-th sample, x east, y up, z north); tile_size: also cut the heightmap (in every chosen format) and the masks into tiles of that many samples with shared edge samples, written to tiles/ with tiles/tiles.json (an error lists the sizes that fit). maps: extra maps for a texturing tool, any of splat (one 8-bit weight image per surface, adding up to 255, plus splat.json), curvature (mask_curvature.png), wetness (mask_wetness.png; near water and flow, less on steep ground). datum: what heights are measured from in tiff32, r16, obj and the metadata: 'sea' (the default: sea level), 'lowest' (the lowest point of the map is 0) or a number (that world height is 0); metadata.json records the datum and the offset (the 16-bit PNG values do not change: they map the height range). lines: true, or a list of kinds (river, canyon, path, valley, cliff, ridge): also write lines.json, lines.csv and lines.geojson (a GeoJSON FeatureCollection, the same lines and properties; crs 'lonlat' writes longitude and latitude from world.geo_origin instead of the map's metres), one polyline per chain of every network and line layer with [x, y, z] on the finished surface at no more than the cell size, width_m per point, and for a path its cut or graded surface height (same frame as metadata.json, so a game editor can turn each into a road or river spline). crs: 'm' (default) or 'lonlat' for lines.geojson. Each line carries its route name (a named route of the network, else chain-<first node>). out_dir: under the generator folder, a folder you picked in the editor, or one the person listed in export_dirs.txt (only they edit that file). background: run it as a job (v6): returns a job id at once, job(action='status') gives progress and, when done, this result (an agent's default)."""
    if background:
        return start_background(eng, "export", {"out_dir": out_dir, "resolution": resolution, "include_project": include_project, "formats": formats, "tile_size": tile_size, "mesh_step": mesh_step, "maps": maps, "datum": datum, "lines": lines, "crs": crs})

    XF.check_maps(maps)
    line_kinds = EXT.check_line_kinds(lines)
    out = _export_dir(eng, out_dir)  # refuse an unlisted folder before the slow part
    XF.check_args(formats, tile_size, eng.project.world["resolution"] if resolution is None else resolution, mesh_step)  # refuse before the slow part
    t0 = time.perf_counter()
    if resolution in (None, eng.project.world["resolution"]):
        proj, fin = eng.project, eng.finished()
        ev = eng.evaluation()
        warns = eng.warnings()
    else:
        proj, fin, ev, warns = _finish_at(eng.project, resolution, True)  # the warnings come from the same evaluation the finish used: a second one at 4033 cost seconds and ~1 GB
    out.mkdir(parents=True, exist_ok=True)
    before = _snapshot(out)
    mode, offset = EXT.datum_offset(datum, proj.world["sea_level_m"], fin.ctx.height)
    ctx = EXT.shifted(fin.ctx, offset)  # every exported height is measured from the datum
    meta = export_all(ctx, out)
    meta["datum"] = {"mode": mode, "offset_m": round(offset, 6), "meaning": "exported heights (tiff32, r16, obj, z_min_m, z_max_m, sea_level_m) = world height - offset_m; the PNG pixel values map z_min_m..z_max_m whatever the datum"}
    if line_kinds is not None:
        extra_lines = EXT.write_lines(out, EXT.lines_document(proj, ev, ctx.height, offset, mode, line_kinds), proj.world.get("geo_origin"), crs)
    del ev
    fm = XF.check_args(formats, tile_size, proj.world["resolution"], mesh_step)
    z0, z1 = meta["z_min_m"], meta["z_max_m"]
    img16 = encode_heightmap_16bit(ctx.height, z0, z1)
    mpp = proj.world["metres_per_pixel"]
    extra: dict = {}
    if "r16" in fm:
        XF.write_r16(out / "heightmap.r16", img16)
    if "tiff32" in fm:
        XF.write_tiff32(out / "heightmap.tif", ctx.height)
    if "obj" in fm:
        extra["mesh"] = XF.write_obj(out / "terrain.obj", ctx.height, mpp, int(mesh_step))
    if maps:
        extra["maps"] = XF.write_texture_maps(out, fin, mpp, XF.check_maps(maps), SURFACE_IDS)
    if tile_size:
        extra["tiles"] = XF.write_tiles(out, img16, ctx.height, ctx.masks, mpp, int(tile_size), fm, z0, z1)
    if line_kinds is not None:
        extra["lines"] = extra_lines
    meta["export_formats"] = {"formats": fm, "r16": "heightmap.r16: raw little-endian uint16, row 0 north, the same values as heightmap.png" if "r16" in fm else None, **extra}
    Image.fromarray(_surface_colour(fin)).save(out / "surface_color.png")
    hs = R.hillshade(fin.height, proj.world["metres_per_pixel"], z_factor=2.0, sea_level=proj.world["sea_level_m"]).copy()
    hs[fin.water_mask] = R.WATER
    Image.fromarray(hs).save(out / "preview_hillshade.png")
    meta["generator"] = "ridgelifter"
    meta["generator_version"] = __version__
    meta["project"] = proj.meta.get("name")
    meta["height_sha1"] = hashlib.sha1(np.ascontiguousarray(fin.height).tobytes()).hexdigest()
    meta["layers"] = [{"name": x["name"], "type": x["type"], "visible": x["visible"]} for x in proj.layers]
    meta["warnings"] = [{k: w[k] for k in ("code", "severity", "layer", "message", "x_m", "y_m")} for w in warns]
    meta["finish"] = {"stage_seconds": fin.timings, "seconds": fin.seconds, "water": fin.meta.get("water"), "detail": proj.world.get("detail", {})}

    meta["heightfield"] = {**HF.measure(fin.height, proj.world["metres_per_pixel"], proj.extent_m, 3), "finish_pass": fin.meta.get("heightfix", {})}  # v7 D3: printed with every export
    meta["surface_color_image"] = "surface_color.png"
    meta.pop("config", None)  # the v2 stage config dump is noise here; world.detail above holds what was changed
    if include_project:
        proj.save(out / "project.rl.json")
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    files = _written(out, before)
    return {"ok": True, "exported_to": str(out), "files": files, "resolution": proj.world["resolution"], "z_range_m": [round(meta["z_min_m"], 2), round(meta["z_max_m"], 2)],
            "height_sha1": meta["height_sha1"], "heightfield": {k: meta["heightfield"][k] for k in ("max_step_deg", "steeper_than", "spikes", "notches")}, "warnings": [w["code"] for w in warns if w["severity"] != "info"], "seconds": round(time.perf_counter() - t0, 2),
            "ue_note": "the UE import numbers are in metadata.json (ue_landscape_import); how UE reads them is not verified here"}


def parity(a_proj: Project, a: Finished, b_proj: Project, b: Finished) -> dict:
    """Compare two finishes of the same island on different grids: peak, land area, median height difference on land."""
    sa, sb = a_proj.world["sea_level_m"], b_proj.world["sea_level_m"]
    ra, rb = a_proj.world["resolution"], b_proj.world["resolution"]
    ga, gb = a.height, b.height
    peak = abs(float(ga.max()) - float(gb.max())) / max(abs(float(gb.max()) - sb), 1e-6) * 100.0
    la, lb = float((ga > sa).mean()), float((gb > sb).mean())
    land = abs(la - lb) / max(lb, 1e-9) * 100.0
    if (rb - 1) % (ra - 1) == 0:
        st = (rb - 1) // (ra - 1)
        gb_s = gb[::st, ::st]
    else:  # resample b onto a's sample positions
        f = (rb - 1) / (ra - 1)
        rr, cc = np.mgrid[0:ra, 0:ra] * f
        gb_s = ndimage.map_coordinates(gb, [rr, cc], order=1)
    both = (ga > sa) & (gb_s > sb)
    dh = np.abs(ga - gb_s)[both]
    med = float(np.median(dh)) if dh.size else 0.0
    out = {"preview_resolution": ra, "export_resolution": rb,
           "peak_percent": round(peak, 3), "land_percent": round(land, 3), "median_dh_m": round(med, 3),
           "p95_dh_m": round(float(np.percentile(dh, 95)), 3) if dh.size else 0.0,
           "preview_peak_m": round(float(ga.max()), 2), "export_peak_m": round(float(gb.max()), 2)}
    out["limits"] = PARITY_LIMITS
    out["pass"] = bool(peak <= PARITY_LIMITS["peak_percent"] and land <= PARITY_LIMITS["land_percent"] and med <= PARITY_LIMITS["median_dh_m"])
    return out


def parity_check(eng: Engine, export_resolution: int = 2017) -> dict:
    """Does the preview predict the export? Finishes the project at its editing resolution AND at export_resolution (the extent in metres is kept) and compares: the highest point (limit 2%), the land area (limit 1%), the median height difference on land (limit 5 m). Use 4033 for the real export grid (needs several GB of memory and a minute or two); 2017 is a good proxy. Reports pass / fail against the limits."""
    a_proj, a = eng.project, eng.finished()
    b_proj, b = _finish_at(a_proj, export_resolution)
    return {"ok": True, **parity(a_proj, a, b_proj, b), "preview_seconds": a.seconds, "export_seconds": b.seconds}
