"""Running a tool by name (`call_tool`) and what stands between an agent and the document: the guard that tries an agent's edit on a scratch copy first, refuses one that would
change a locked area, and stores one over the person's limits as a pending proposal. Background jobs start here too."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import numpy as np

from ridgelifter.engine import Engine
from ridgelifter.model import ModelError, Project
from ridgelifter.toolkit import TOOLS, ImageResult, job_manager, _NOTES
from ridgelifter.engine import acting_as, labelled, current_who, current_label
from ridgelifter import arg_rules, reply_cap
from ridgelifter import jobs as _jobs
from ridgelifter.preview import resolve
import ridgelifter.detail3d as D3
from ridgelifter import edit_report as ER
from ridgelifter import guide as _guide
from ridgelifter.geom import Grid

def call_tool(eng: Engine, name: str, args: dict | None = None):
    """Run tool `name`. Warnings about the call's own input (W_TINY_METRES) come back in the reply's `warnings`."""

    notes: list = []
    page = None
    if args and "page" in args and name in TOOLS and "page" not in TOOLS[name].signature.parameters:
        args = dict(args)
        page = args.pop("page")
        if page is not None and (isinstance(page, bool) or not isinstance(page, int) or page < 0):
            raise ModelError(f"page is a whole number from 0 (page 0 is the first page of a big reply), got {page!r}")
    dry = False
    if args and "dry_run" in args and name in TOOLS and "dry_run" not in TOOLS[name].signature.parameters:  # v7.2 C4: any edit can be asked what it would break, without applying it
        args = dict(args)
        dry = bool(args.pop("dry_run"))
        if dry:
            spec = TOOLS[name]
            if spec.kind_for(args) != "edit":
                raise ModelError(f"{name}: dry_run is for an edit; this call reads")
            who_ = args.pop("_who", None)
            return call_tool(eng, "batch", {"ops": [{"tool": name, "args": args}], "dry_run": True, **({"_who": who_} if who_ else {})})
    tok = _NOTES.set(notes)
    try:
        out = _call_tool(eng, name, args)
    finally:
        _NOTES.reset(tok)
    if notes and isinstance(out, dict):
        out = {**out, "warnings": [*(out.get("warnings") or []), *notes]}
    elif notes and isinstance(out, ImageResult):  # a picture's reply: the notes go beside its grouped warnings {code: count}
        grouped = dict(out.info.get("warnings") or {}) if isinstance(out.info.get("warnings"), dict) else {}
        for n in notes:
            grouped[n["code"]] = grouped.get(n["code"], 0) + 1
        out.info = {**out.info, "warnings": grouped, "notes": [n["message"] for n in notes]}
    if (args or {}).get("_who") != "user" and current_who() != "user":
        out = reply_cap.cap(out, page, name)  # v7.2 A4: a reply over 64 KB comes back as a summary and pages
    elif page is not None:
        raise ModelError("page is for agent calls; the editor gets whole replies")
    return out


def _call_tool(eng: Engine, name: str, args: dict | None = None):
    if name not in TOOLS:
        raise ModelError(f"unknown tool {name!r}; tools: {sorted(TOOLS)}")
    spec = TOOLS[name]

    _guide.set_root(eng.root)  # v6 X3: a Relief layer reads its mesh while the stack is evaluated, from this engine's folder
    _guide.set_access(eng.access)
    args = dict(args or {})
    who = args.pop("_who", None)
    label = None if "label" in spec.signature.parameters else args.pop("label", None)  # any edit may carry a group label (5.3.1f A5); `history` has its own `label` (the group to undo)
    if label is not None and spec.kind_for(args) != "edit":
        raise ModelError(f"{name}: `label` only goes on a call that edits (it names a group of edits for undo)")
    if label is not None:
        with labelled(str(label)):
            return _call_tool(eng, name, {**args, **({"_who": who} if who else {})})
    arg_rules.check_call(eng, name, args, who or current_who())  # v7.2 A1, A3: a position needs its `space`; an argument the action does not use is refused
    try:
        bound = spec.signature.bind(**args)
    except TypeError as e:
        raise ModelError(f"{name}: {e}; signature: {name}{spec.signature}") from e
    bound.apply_defaults()
    if name in LONG_READS and (who or current_who()) != "user" and _jobs.CURRENT.get() is None:  # v7.2 B3: a read estimated over 15 s runs as a job (its id and the estimate come back at once)
        want_final = bool(args.get("final") or (args.get("args") or {}).get("final")) if isinstance(args.get("args") or {}, dict) else bool(args.get("final"))
        has_region = args.get("region") is not None or isinstance(args.get("args"), dict) and args["args"].get("region") is not None
        n = None
        if args.get("resolution") is not None and has_region:  # a fine-grid call with no region is refused by the tool itself, not run
            try:
                n = resolve(eng, args["resolution"])
            except ModelError:
                n = None  # the read refuses it with its own message
        if n is None and name == "render" and args.get("view") == "3d":  # v8 D2: a close 3D look is a whole-map evaluation on the finer grid
            fine = D3.plan_for_call(eng.project, args)
            n = fine.n if fine is not None else None
        est = eng.read_estimate_s(want_final, n) if n is not None else eng.read_estimate_s(want_final)
        if est > READ_JOB_SECONDS:
            return start_background(eng, name, args, estimate_s=est)
    if spec.kind_for(args) == "edit" and eng._batch is None:
        #: an agent edit may be refused (locked area) or turned into a pending proposal (over the person's limits) before it touches the document

        who_now = who or current_who()
        held = guard_call(eng, name, dict(args), who_now)
        if held is not None:
            return held
    snap = None
    if spec.kind_for(args) == "edit" and not (name == "batch" and args.get("dry_run")) and eng._batch is None and (who or current_who()) != "user":
        try:
            snap = ER.before(eng)  # v7.2 C1: the state the edit starts from
        except Exception:  # noqa: BLE001 - the edit report is a courtesy: without its starting state the edit still runs, just without the report
            snap = None
    if who:
        with acting_as(who):
            out = spec.fn(eng, **bound.arguments)
    else:
        out = spec.fn(eng, **bound.arguments)
    made_a_change = isinstance(out, dict) and (out.get("changed") or (name == "batch" and out.get("history_id") and out.get("ok")))  # a batch reply has `ok` and `history_id`, not `changed`
    if snap is not None and made_a_change and "job" not in out:
        layers = set(out.get("layers_changed") or []) if name == "batch" else _edited_layers(eng, out)
        out = {**out, **ER.after(eng, snap, layers)}
    return out


LONG_READS = ("render", "check", "sample")
READ_JOB_SECONDS = 15.0


def _edited_layers(eng: Engine, out: dict) -> set[str]:
    """The names of the layers the edit just made touched (from its history entry)."""
    hid = out.get("history_id")
    for e in reversed(eng.history[-5:]):
        if e.get("id") == hid:
            return set(e.get("layers") or [])
    return set()


def start_background(eng: Engine, name: str, args: dict, estimate_s: float | None = None) -> dict:
    """Run tool `name` as a background job (v6 2.3) and return its id at once; job(action='status') follows it, job(action='cancel') stops it.
    The job runs in its own thread, so who is acting and the edit-group label are handed over explicitly."""

    a = dict(args)
    if name not in LONG_READS:
        a["background"] = False
    who, label = current_who(), current_label()
    if label:
        a["label"] = label
    job = job_manager(eng).start(name, a, lambda: call_tool(eng, name, {**a, "_who": who}))
    out = {"ok": True, "job": job.id, "state": job.state, "note": f"{name} is running in the background: job(action='wait', id='{job.id}', timeout_s=25) waits for it, job(action='status', id='{job.id}') shows progress, job(action='cancel', id='{job.id}') stops it"}
    if estimate_s is not None:
        out["estimate_s"] = round(estimate_s, 1)
    return out


def lock_areas(p: Project) -> list[dict]:
    return p.meta.get("locked_areas", [])


def _proposals(eng: Engine) -> dict:
    st = getattr(eng, "proposals", None)
    if st is None:
        st = eng.proposals = {}
    return st


def _scratch_engine(eng: Engine) -> Engine:
    s = Engine(Path(tempfile.gettempdir()) / "ridgelifter_scratch", Project.from_dict(eng.project.to_dict()), root=eng.root, ephemeral=True)  # v8 A1: reads the REAL data folder (a Relief layer's guide file, a reference picture), writes nothing
    s.access = eng.access
    s.cache = eng.cache
    s._no_guard = True  # type: ignore[attr-defined]
    return s


def _changed(eng: Engine, scratch: Engine, threshold_m: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    a = eng.evaluation().height
    _guide.set_root(eng.root)  # the copy shares the real folder; the evaluation below must not leave another one set
    b = scratch.evaluation().height
    d = np.abs(b - a)
    return d > threshold_m, d


def measure(eng: Engine, scratch: Engine, threshold_m: float = 0.5) -> dict:
    mask, d = _changed(eng, scratch, threshold_m)
    mpp = eng.project.world["metres_per_pixel"]
    changed_layers = {n for h in scratch.history for n in h.get("layers", [])} if scratch.history else set()
    return {"area_km2": round(float(mask.sum()) * mpp * mpp / 1e6, 4), "max_change_m": round(float(d.max()), 2), "mask": mask, "diff": d, "layers": sorted(changed_layers)}


def _locked_area_violation(eng: Engine, mask: np.ndarray, d: np.ndarray) -> str | None:
    import shapely

    areas = lock_areas(eng.project)
    if not areas:
        return None

    w = eng.project.world
    grid = Grid(w["resolution"], w["metres_per_pixel"])
    for a in areas:
        poly = shapely.Polygon(a["points"])
        x0, y0, x1, y1 = poly.bounds
        c0, c1 = max(int(x0 / grid.mpp) - 1, 0), min(int(x1 / grid.mpp) + 2, grid.resolution)
        r0, r1 = max(int((grid.extent - y1) / grid.mpp) - 1, 0), min(int((grid.extent - y0) / grid.mpp) + 2, grid.resolution)
        if r1 <= r0 or c1 <= c0:
            continue
        X = grid.xs(c0, c1)[None, :]
        Y = grid.ys(r0, r1)[:, None]
        Xg, Yg = np.broadcast_arrays(X, Y)
        inside = shapely.contains_xy(poly, Xg, Yg)
        sub = d[r0:r1, c0:c1] * inside
        worst = float(sub.max()) if sub.size else 0.0
        if worst > a.get("tolerance_m", 1.0):
            k = np.unravel_index(int(sub.argmax()), sub.shape)
            x, y = float(Xg[k]), float(Yg[k])
            return f"the locked area {a['name']!r} would change by {worst:.1f} m (more than its {a.get('tolerance_m', 1.0):g} m tolerance), worst at x={x:.0f} m, y={y:.0f} m. Edit outside it, or ask the person to unlock it"
    return None


def guard_call(eng: Engine, name: str, args: dict, who: str):
    """Called by call_tool for an edit tool run by the AGENT when the document has locked areas or agent limits. Runs the call on a scratch copy
    first; a locked-area violation is refused; an edit above the limits is stored as a pending proposal and NOT applied. Returns None to go
    ahead, or the reply to give instead."""
    if who == "user" or getattr(eng, "_no_guard", False):
        return None
    meta = eng.project.meta
    if not (meta.get("locked_areas") or meta.get("agent_limits")):
        return None
    act = args.get("action")
    if name in ("apply_proposal", "reject_proposal", "lock_area", "unlock_area", "set_agent_limits", "undo", "lock"):
        return None
    if (name == "history" and act in ("undo", "redo")) or (name == "variants" and act in ("apply", "reject") and re.match(r"^p\d+$", str(args.get("id", "")))):
        return None
    scratch = _scratch_engine(eng)
    try:
        call_tool(scratch, name, {k: v for k, v in args.items() if k != "_who"} | {"_who": who})
    except ModelError:
        return None  # it will fail the same way for real, with the tool's own message
    if not scratch.history and scratch.project.to_dict() == eng.project.to_dict():
        return None
    m = measure(eng, scratch)
    why = _locked_area_violation(eng, m["mask"], m["diff"])
    if why:
        raise ModelError(why)
    lim = meta.get("agent_limits")
    if lim:
        over = []
        if lim.get("max_layers") is not None and len(m["layers"]) > lim["max_layers"]:
            over.append(f"{len(m['layers'])} layers (limit {lim['max_layers']})")
        if lim.get("max_area_km2") is not None and m["area_km2"] > lim["max_area_km2"]:
            over.append(f"{m['area_km2']:.2f} km2 of ground (limit {lim['max_area_km2']:g})")
        if over:
            st = _proposals(eng)
            pid = f"p{len(st) + 1}"
            st[pid] = {"id": pid, "tool": name, "args": {k: v for k, v in args.items() if k != "_who"}, "who": who, "layers": m["layers"], "area_km2": m["area_km2"], "base_version": eng.version, "state": "pending"}
            eng._emit({"type": "proposal", "id": pid, "version": eng.version})
            return {"ok": False, "pending": True, "proposal": pid, "message": f"NOT applied: this edit changes {' and '.join(over)}. It is stored as proposal {pid} and waits for the person to apply, reject or compare it in the editor. Carry on with something smaller, or wait."}
    return None

