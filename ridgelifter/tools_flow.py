"""The flow of work: `batch`, `variants`, `status`, `lock`, `export`, `job`."""

from __future__ import annotations

from ridgelifter.toolkit import _one_of, invoke

import re
from ridgelifter.engine import Engine
from ridgelifter.kernel import ModelError
from ridgelifter.dispatch import call_tool, start_background
from ridgelifter.toolkit import TOOLS, _load_ops, job_manager, tool
from ridgelifter.guard_ops import dry_run_ops
import ridgelifter.export_ops as EX
import ridgelifter.guard_ops as GO
import ridgelifter.variant_ops as VA


BATCH_BIG_OPS = 50  # a batch longer than this runs as a job (5.3.1f A4)


BATCH_BIG_SECONDS = 20.0


_OP_SECONDS = {"generate": 10.0, "align": 6.0, "derive_shape": 1.0, "adjust_heights": 1.0}  # a rough cost per op; anything else counts 0.2 s


def _estimate_s(ops: list[dict]) -> float:
    return sum(_OP_SECONDS.get(o.get("tool"), 0.2) for o in ops)


def _op_line(i: int, name: str, r: dict) -> str:
    what = ", ".join(f"{k} {r[k]}" for k in ("layer", "layer_id", "node_id", "id", "item") if k in r and not isinstance(r[k], (dict, list)))
    return f"{i} {name}: " + (what or ("changed" if r.get("changed", True) else "no change"))


@tool("edit")
def batch(eng: Engine, ops: list[dict] | None = None, reason: str | None = None, ops_file: str | None = None, dry_run: bool = False, detail: str = "summary", background: bool | None = None):
    """Run several edits as ONE atomic step: one history entry, one re-evaluation, and if any op fails nothing changes and the error names the op's index. ops: [{"tool": "update_layer", "args": {...}}, ...] (public tools only, edit actions only), or ops_file. dry_run=true reports what the batch would change (layers, area, ripple) without committing. The reply is a summary (ops by tool, layers changed); detail='ops' adds one line per op, 'full' the raw result of each. background: a batch of more than 50 ops, or one estimated at over 20 s, runs as a job and the reply is its id (job(action='status', id)); true/false forces it."""
    _one_of(detail, ("summary", "ops", "full"), "detail")
    ops = _load_ops(eng, ops, ops_file)
    if dry_run:
        return dry_run_ops(eng, ops)
    if background is None:
        background = len(ops) > BATCH_BIG_OPS or _estimate_s(ops) > BATCH_BIG_SECONDS
    if background:
        return start_background(eng, "batch", {"ops": ops, "reason": reason, "detail": detail})
    results, n0 = [], len(eng.history)
    with eng.batch("batch", reason):
        for i, o in enumerate(ops):
            name = o.get("tool")
            spec = TOOLS.get(name)
            if spec is None or spec.kind_for(o.get("args")) != "edit":
                raise ModelError(f"op {i}: {name!r} with these arguments is not an edit; batch takes edits only ({sorted(k for k, v in TOOLS.items() if v.public and 'edit' in (v.kind, *(v.kinds or {}).values()))})")
            try:
                results.append((name, call_tool(eng, name, o.get("args", {}))))
            except ModelError as e:
                raise ModelError(f"op {i} ({name}) failed, nothing was changed: {e}") from e
    last = eng.history[-1] if len(eng.history) > n0 else None
    done = last is not None
    by_tool: dict[str, int] = {}
    for name, _ in results:
        by_tool[name] = by_tool.get(name, 0) + 1
    out = {"ok": True, "ops": len(ops), "history_id": last["id"] if done else None, "ops_by_tool": by_tool, "layers_changed": last.get("layers", []) if done else []}
    if detail == "ops":
        out["lines"] = [_op_line(i, n, r) for i, (n, r) in enumerate(results)]
    elif detail == "full":
        out["results"] = [{"tool": n, **r} for n, r in results]
    return out


@tool("image", kinds={"run": "image", "list": "read", "apply": "edit", "reject": "edit"}, arg="action", default="run")
def variants(eng: Engine, variants: list[dict] | None = None, view: str = "hillshade", size: int = 512, camera: dict | None = None, region: list[float] | None = None,
             space: str = "norm", include_current: bool = True, final: bool = False, action: str = "run", id: str | None = None, reason: str | None = None):
    """Try alternatives without touching the document, and handle the agent's pending proposals. action: run (variants: [{name, ops}] -> one contact sheet), list (variants and proposals), apply (id of a variant, or of a proposal: the person only), reject (a proposal id)."""
    _one_of(action, ("run", "list", "apply", "reject"), "action")
    if action == "run":
        return VA.variants(eng, variants=variants or [], view=view, size=size, camera=camera, region=region, space=space, include_current=include_current, final=final)
    if action == "list":
        return {"variants": VA.list_variants(eng), "proposals": GO.list_proposals(eng)}
    is_proposal = bool(id and re.match(r"^p\d+$", id))
    if action == "apply":
        return invoke(GO.apply_proposal if is_proposal else VA.apply_variant, eng, id=id, reason=reason)
    return invoke(GO.reject_proposal, eng, id=id, reason=reason)


@tool("read")
def status(eng: Engine, text: str):
    """Post a line to the activity feed the person sees in the editor (what you are doing now)."""
    eng.say(text)
    return {"ok": True}


@tool("edit", kinds={"add": "edit", "remove": "edit", "list": "read"}, arg="action", default="list")
def lock(eng: Engine, action: str = "list", points: list | None = None, space: str = "norm", name: str | None = None, tolerance_m: float = 1.0, area: str | None = None, reason: str | None = None):
    """Areas the agent must not change. action: list, add (points: a polygon in `space`, name, tolerance_m), remove (area: its id; the agent cannot remove the person's locks)."""
    _one_of(action, ("list", "add", "remove"), "action")
    if action == "list":
        return list(eng.project.meta.get("locked_areas", []))
    if action == "add":
        return invoke(GO.lock_area, eng, points=points, space=space, name=name, tolerance_m=tolerance_m, reason=reason)
    return invoke(GO.unlock_area, eng, area=area, reason=reason)


@tool("file")
def export(eng: Engine, out_dir: str | None = None, resolution: int | None = None, include_project: bool = True, background: bool = False, bake: bool = False, formats: list[str] | None = None, tile_size: int | None = None, mesh_step: int = 4, maps: list[str] | None = None, datum: str | float = "sea", lines: bool | list[str] | None = None, crs: str = "m"):
    """Export the terrain for Unreal or Unity (heightmap, masks, metadata). background=true runs it as a job (see `job`). bake=true bakes the finished terrain only (no files). formats: besides the PNG set, any of r16 (raw little-endian 16-bit, the PNG's values), tiff32 (float32 metres), obj (a mesh, every mesh_step-th sample). tile_size: also write tiles of that many samples with shared edges to tiles/ (an error lists the sizes that fit the map). maps: extra maps for a texturing tool: splat (per-surface weights that add up to 255, plus splat.json), curvature, wetness. datum: what heights are measured from in tiff32, r16, obj and the metadata: "sea" (default), "lowest" (the lowest point is 0) or a number (that height is 0); metadata.json records the offset. lines: true or a list of kinds (river, canyon, path, valley, cliff, ridge) also writes lines.json, lines.csv and lines.geojson: one polyline per named route (else per chain) with [x, y, z] on the finished surface, width_m per point and a path's graded surface height. crs: 'm' (default) or 'lonlat': lines.geojson in longitude and latitude from world.geo_origin. out_dir: the generator folder, a folder picked in the editor, or one the person listed in export_dirs.txt. This is not a texturing tool: no materials or textures are made."""
    if bake:
        return invoke(EX.bake, eng, background=background)
    return EX.export_island(eng, out_dir=out_dir, resolution=resolution, include_project=include_project, background=background, formats=formats, tile_size=tile_size, mesh_step=mesh_step, maps=maps, datum=datum, lines=lines, crs=crs)


@tool("read", kinds={"status": "read", "list": "read", "cancel": "edit"}, arg="action", default="list")
def job(eng: Engine, action: str = "list", id: str | None = None, with_result: bool = True, timeout_s: float = 20.0):
    """Background jobs (an export, a bake, a long batch). action: list (id, tool, state, progress, stage), status (id, with_result: state queued / running / done / failed / cancelled, progress 0..1, the stage, seconds running and since the last heartbeat; a heartbeat that stops moving for a minute or two means it is stuck; when done, `result` is what the call would have returned), wait (id, timeout_s up to 25: returns as soon as the job has finished, or after timeout_s with its progress; ask again to keep waiting; a render, check or sample that would take over 15 s starts as a job and returns its id and estimate_s), cancel (id: stops at the next checkpoint; a queued job is dropped; nothing it was producing is kept)."""
    _one_of(action, ("list", "status", "wait", "cancel"), "action")
    mgr = job_manager(eng)
    if action == "list":
        return [j.view(False) for j in mgr.list()]
    if id is None:
        raise ModelError(f"action {action!r} needs id; action 'list' shows the recent jobs")
    try:
        j = mgr.get(id)
    except KeyError:
        raise ModelError(f"no job {id!r}; action 'list' shows the recent ones") from None
    if action == "status":
        return j.view(with_result)
    if action == "wait":
        import time as _t

        t_end = _t.time() + max(0.0, min(float(timeout_s), 25.0))
        while j.state in ("queued", "running") and _t.time() < t_end:
            _t.sleep(0.2)
        return j.view(with_result)
    if j.state in ("done", "failed", "cancelled"):
        return {"ok": True, "job": id, "state": j.state, "note": "it had already finished"}
    j.cancel.set()
    return {"ok": True, "job": id, "state": j.state, "note": "cancel requested: it stops at the next checkpoint; action 'status' shows when"}
