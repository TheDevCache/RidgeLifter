"""What keeps the agent inside the person's limits: locked areas, the agent's edit limits, pending proposals, the guard that runs an agent's edit on a scratch copy first, and the batch dry run."""

from __future__ import annotations

import numpy as np
from ridgelifter.dispatch import _proposals, _scratch_engine, call_tool, lock_areas, measure
from ridgelifter.engine import Engine, current_who
from ridgelifter.model import ModelError, Project
from ridgelifter.toolkit import TOOLS, _ok, _pts, tool
from ridgelifter.geom import Grid, resolve_shape
from ridgelifter import seams
from ridgelifter import edit_report as ER


def lock_area(eng: Engine, points: list, space: str = "norm", name: str | None = None, tolerance_m: float = 1.0, reason: str | None = None) -> dict:
    """Lock an AREA: a polygon (>= 3 points). From then on an edit by the agent that would change the evaluated ground inside it by more than tolerance_m (default 1 m), from ANY layer, is refused with where and by how much. The person's own edits are not blocked. An area locked by the person can only be unlocked by the person (from the editor)."""

    def fn(p: Project) -> dict:
        pts = _pts(p, points, space)
        if len(pts) < 3:
            raise ModelError("a locked area needs at least 3 points")
        areas = p.meta.setdefault("locked_areas", [])
        aid = f"a{max([int(a['id'][1:]) for a in areas if a['id'][1:].isdigit()] or [0]) + 1}"
        areas.append({"id": aid, "name": name or f"Locked {aid}", "points": pts, "tolerance_m": float(tolerance_m), "by": current_who()})
        return {"area": aid}

    return _ok(eng.edit("lock_area", reason, fn))


def unlock_area(eng: Engine, area: str, reason: str | None = None) -> dict:
    """Remove a locked area (by id or name). An area the person locked can only be unlocked by the person, from the editor."""

    def fn(p: Project) -> dict:
        areas = lock_areas(p)
        a = next((x for x in areas if x["id"] == area or x["name"] == area), None)
        if a is None:
            raise ModelError(f"no locked area {area!r}; ids: {[x['id'] for x in areas]}")
        if a["by"] == "user" and current_who() != "user":
            raise ModelError(f"the area {a['name']!r} was locked by the person; only they can unlock it (from the editor)")
        areas.remove(a)
        if not areas:
            p.meta.pop("locked_areas", None)
        return {"unlocked": a["id"]}

    return _ok(eng.edit("unlock_area", reason, fn))


@tool("edit")
def set_agent_limits(eng: Engine, max_layers: int | None = 3, max_area_km2: float | None = 2.0, off: bool = False, reason: str | None = None) -> dict:
    """The person's guardrail for the agent: an agent edit or batch that changes more than max_layers layers (default 3) or more than max_area_km2 of ground (default 2 km2, measured by evaluating it) is NOT applied: it is stored as a pending proposal and the person is asked to apply, reject or compare it. Limits are off until this is called; off=true turns them off. Only the person can change them."""

    def fn(p: Project) -> dict:
        if current_who() != "user":
            raise ModelError("only the person can change the agent's limits (from the editor)")
        if off:
            p.meta.pop("agent_limits", None)
            return {"limits": None}
        p.meta["agent_limits"] = {"max_layers": max_layers, "max_area_km2": max_area_km2}
        return {"limits": p.meta["agent_limits"]}

    return _ok(eng.edit("set_agent_limits", reason, fn))


def list_proposals(eng: Engine) -> list[dict]:
    """Edits the agent proposed that went over the person's limits and wait for approval: id, tool, layers, area, state."""
    return [{k: v for k, v in x.items() if k != "args"} | {"stale": x["base_version"] != eng.version} for x in _proposals(eng).values()]


def apply_proposal(eng: Engine, id: str, reason: str | None = None) -> dict:
    """Apply a pending proposal as one undoable step. Only the person can do this (from the editor); the agent cannot approve its own edit."""
    if current_who() != "user":
        raise ModelError("only the person can apply a proposal (the editor's Apply button)")
    st = _proposals(eng)
    pr = st.get(id)
    if pr is None or pr["state"] != "pending":
        raise ModelError(f"no pending proposal {id!r}")
    pr["state"] = "applied"
    res = call_tool(eng, pr["tool"], {**pr["args"], "_who": "user"})
    eng._emit({"type": "proposal", "id": id, "version": eng.version})
    return {"ok": True, "applied": id, "result": res if isinstance(res, dict) else None}


def reject_proposal(eng: Engine, id: str, reason: str | None = None) -> dict:
    """Reject a pending proposal (the person only)."""
    if current_who() != "user":
        raise ModelError("only the person can reject a proposal")
    st = _proposals(eng)
    if id not in st or st[id]["state"] != "pending":
        raise ModelError(f"no pending proposal {id!r}")
    st[id]["state"] = "rejected"
    eng._emit({"type": "proposal", "id": id, "version": eng.version})
    return {"ok": True, "rejected": id}


def _zone_reach(lay: dict) -> float:
    e = lay.get("edges") or lay.get("coast") or {}
    w = (e.get("default") or {}).get("width_m") or 200.0
    for ov in e.get("overrides", []):
        w = max(w, (ov["profile"].get("width_m") or 0.0))
    return float(w) + 50.0


DRY_RUN_THRESHOLD_M = 0.1  # v8 A1: the area a dry run reports counts only cells whose height changes by more than this


def dry_run_ops(eng: Engine, ops: list[dict]) -> dict:
    """Evaluate a batch of (already loaded) edit ops WITHOUT committing it: the layers it would change, the area of ground it changes (km2, where the ground moves by more than 0.5 m), the largest change (m), the change OUTSIDE the edited layers' own footprints (the ripple you did not mean), and the walls / slots it would add along cell borders. No fit score: the guide mesh is never a target."""
    scratch = _scratch_engine(eng)
    snap = ER.before(eng)
    with scratch.batch("dry_run"):
        for i, o in enumerate(ops):
            name = o.get("tool")
            spec = TOOLS.get(name)
            if spec is None or spec.kind_for(o.get("args")) != "edit":
                raise ModelError(f"op {i}: {name!r} is not an edit tool")
            try:
                call_tool(scratch, name, o.get("args", {}))
            except ModelError as e:
                raise ModelError(f"op {i} ({name}) would fail: {e}") from e
    m = measure(eng, scratch, DRY_RUN_THRESHOLD_M)
    mpp = eng.project.world["metres_per_pixel"]
    out = {"compared": "composition", "threshold_m": DRY_RUN_THRESHOLD_M, "layers": m["layers"], "changed_area_km2": m["area_km2"], "max_change_m": m["max_change_m"]}
    out.update(ER.after(scratch, snap, set(m["layers"])))  # v7.2 C4: the same report a real edit gives
    # change outside the edited layers' own footprints
    try:
        import shapely

        grid = Grid(eng.project.world["resolution"], mpp)
        foot = []
        for nm in m["layers"]:
            try:
                lay = scratch.project.layer(nm)
            except ValueError:
                continue
            if lay["type"] in ("zone", "island", "paint"):
                rs = resolve_shape(scratch.project, lay)
                if not rs.empty:
                    foot.append(rs.geom.buffer(_zone_reach(lay)))
            elif lay["type"] == "hill":
                from shapely.geometry import Point

                foot.append(Point(lay["center"]).buffer(lay["radius_m"] * 1.2))
        if foot:
            u = shapely.union_all(foot)
            X = grid.xs(0, grid.resolution)[None, :]
            Y = grid.ys(0, grid.resolution)[:, None]
            Xg, Yg = np.broadcast_arrays(X, Y)
            ys, xs = np.nonzero(m["mask"])
            inside = shapely.contains_xy(u, xs * mpp, grid.extent - ys * mpp)
            out["changed_outside_footprints_km2"] = round(float((~inside).sum()) * mpp * mpp / 1e6, 4)
            if (~inside).any():
                k = int(np.argmax(~inside))
                out["first_outside_m"] = [round(float(xs[k] * mpp), 1), round(float(grid.extent - ys[k] * mpp), 1)]
    except Exception as ex:  # noqa: BLE001
        out["outside_note"] = f"could not measure the ripple: {ex}"
    try:
        g = Grid(eng.project.world["resolution"], mpp)
        before = seams.check(eng.project, eng.evaluation(), g)
        after = seams.check(scratch.project, scratch.evaluation(), g)
        out["new_walls"] = max(after["n_walls"] - before["n_walls"], 0)
        out["new_slots"] = max(after["n_slots"] - before["n_slots"], 0)
    except Exception as ex:  # noqa: BLE001
        out["seams_note"] = f"seam check skipped: {ex}"
    return out
