"""The tool registry and the helpers every tool module shares (split out of tools.py in v6.2 R4 so the tool modules no longer import each other through `tools`)."""

from __future__ import annotations

from dataclasses import dataclass
from ridgelifter.engine import Engine
from ridgelifter.model import ModelError
from ridgelifter.model import Project
from ridgelifter.model import to_world_points
from ridgelifter.vertices import _edges_cfg, _remap_edge_ids  # noqa: F401  (they live with the vertex code now; re-exported for the tools)
from pathlib import Path
from typing import Callable
import contextlib
import contextvars
import copy
import functools
import inspect
from ridgelifter import jobs
from ridgelifter.model_consts import LEGACY_EXT, PROJECT_EXT, project_stem
from ridgelifter.model import canon_space, normalise_layer
from ridgelifter.registry import ItemCtx


@dataclass
class ImageResult:
    info: dict
    png: bytes
    name: str


@dataclass
class ToolSpec:
    name: str
    fn: Callable
    kind: str  # "edit" | "read" | "image" | "file"
    doc: str
    signature: inspect.Signature
    public: bool = True  # listed in the MCP server; False: an internal name the editor, the tests and the new tools still call (v6.2 R4)
    kinds: dict | None = None  # for a tool whose actions differ: kind per value of the argument `kind_arg`
    kind_arg: str | None = None
    kind_default: str | None = None  # the value of `kind_arg` when the caller leaves it out

    def kind_for(self, args: dict | None) -> str:
        """The kind of THIS call: a tool such as `history` reads for action 'list' and edits for 'undo'."""
        if self.kinds and self.kind_arg:
            return self.kinds.get((args or {}).get(self.kind_arg, self.kind_default), self.kind)
        return self.kind


TOOLS: dict[str, ToolSpec] = {}


_ENGINE: contextvars.ContextVar = contextvars.ContextVar("ridgelifter_engine", default=None)  # the engine of the running tool (space "img" needs its terrain)


def tool(kind: str = "read", kinds: dict | None = None, arg: str | None = None, default: str | None = None):
    def deco(fn):
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())[1:]  # drop `eng`

        @functools.wraps(fn)
        def run(eng, *a, **k):
            tok = _ENGINE.set(eng)
            try:
                return fn(eng, *a, **k)
            finally:
                _ENGINE.reset(tok)

        TOOLS[fn.__name__] = ToolSpec(fn.__name__, run, kind, inspect.getdoc(fn) or "", sig.replace(parameters=params), True, kinds, arg, default)
        return run

    return deco


@contextlib.contextmanager
def engine_scope(eng):
    """Make `eng` the engine of the running operation (space "img" needs its terrain) outside a tool call, e.g. in an HTTP upload route."""
    tok = _ENGINE.set(eng)
    try:
        yield
    finally:
        _ENGINE.reset(tok)


def invoke(fn, eng, /, **kw):
    """Call an operation with only the arguments that are given: None means "not given", so the operation's own default applies, and `reason` is left out of an operation that has none."""
    sig = inspect.signature(fn)
    kw = {k: v for k, v in kw.items() if v is not None}
    if "reason" in kw and "reason" not in sig.parameters:
        del kw["reason"]
    try:
        bound = sig.bind(eng, **kw)
    except TypeError as e:
        raise ModelError(f"{fn.__name__}: {e}; it takes ({', '.join(list(sig.parameters)[1:])})") from e
    bound.apply_defaults()
    return fn(*bound.args, **bound.kwargs)


def job_manager(eng: Engine):
    mgr = getattr(eng, "jobs", None)
    if mgr is None:
        mgr = eng.jobs = jobs.JobManager()
    return mgr


_IMG_POINTS: list = []  # reference_ops registers how picture pixels become world metres when it is imported (it needs this module, so this module cannot import it)


def register_img_points(fn) -> None:
    _IMG_POINTS[:] = [fn]


_NOTES: contextvars.ContextVar = contextvars.ContextVar("ridgelifter_call_notes", default=None)  # warnings about THIS call's input, attached to its reply by call_tool


def call_note(w: dict) -> None:
    """Add a warning about the running call (not about the document) to its reply; ignored outside a tool call."""
    notes = _NOTES.get()
    if notes is not None and w not in notes:
        notes.append(w)


def _tiny_metres(p: Project, points) -> None:
    """v7.1 A2 guard: [0.55, 0.45] given as metres on a kilometre-wide map is almost certainly a norm position. The edit goes in; the reply says so."""
    flat = [abs(float(c)) for q in points for c in q[:2]]
    if flat and max(flat) < 2.0 and p.extent_m > 100.0:
        call_note({"code": "W_TINY_METRES", "severity": "warning", "message": f"position {[list(map(float, q[:2])) for q in points][:3]} was read as METRES (space 'm'), which is within 2 m of the map's south-west corner on a map {p.extent_m:.0f} m wide: did you mean space: \"norm\" (0..1 of the map)? The edit was made as given."})


def _pts(p: Project, points, space: str) -> list[list[float]]:
    space = canon_space(space)
    if space == "m":
        _tiny_metres(p, points)
    if isinstance(space, str) and space.startswith("img"):
        eng = _ENGINE.get()
        if eng is None:
            raise ModelError("space 'img' can only be used through a tool call (it needs the engine's terrain)")
        if not _IMG_POINTS:
            raise ModelError("space 'img' needs the reference module: import ridgelifter.reference_ops first")
        return _IMG_POINTS[0](eng, p, points, space)
    return to_world_points(points, space, p.extent_m)


def item_ctx(p: Project, solve=None):
    """What an item handler gets besides its layer dict (registry.ItemCtx): the project, point conversion, re-validation of a layer in place, and the picture solver."""

    def renormalise(lay: dict) -> None:
        p.layers[p.index_of(lay["id"])] = normalise_layer(lay)

    return ItemCtx(p, lambda points, space: _pts(p, points, space), renormalise, solve)


def _ok(r: dict, **extra) -> dict:
    out = {"ok": True, "changed": r["changed"]}
    if r["changed"]:
        out["summary"] = r["entry"]["summary"]
        out["history_id"] = r["entry"]["id"]
    out.update(extra)
    if isinstance(r.get("result"), dict):
        out.update(r["result"])
    return out


def _one_of(value, options, what: str):
    if value not in options:
        raise ModelError(f"{what} must be one of {sorted(options)}, got {value!r}; `schema` lists the options")
    return value


def _type_of(eng: Engine, layer: str) -> str:
    return eng.project.layer(layer)["type"]


def _stamp(eng: Engine, n0: int) -> dict:
    """What a single original edit reports about its history entry (changed, summary, history_id), for a public tool that ran several of them as one batch."""
    if len(eng.history) <= n0:
        return {"changed": False}
    e = eng.history[-1]
    return {"changed": True, "summary": e.get("summary"), "history_id": e["id"]}


def _need(args: dict | None, *keys: str) -> dict:
    a = dict(args or {})
    missing = [k for k in keys if k not in a]
    if missing:
        raise ModelError(f"this call needs {missing} in args")
    return a


def _locked(layer: dict, changes: dict | None = None) -> None:
    if layer["locked"] and not (changes is not None and set(changes) <= {"locked"}):
        raise ModelError(f"layer {layer['name']!r} is locked; unlock it first (update_layer(layer, {{'locked': false}}))")


def _deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("shape", "profile_mix", "detail"):
            if "type" in v and "type" in out[k] and v["type"] != out[k]["type"]:
                out[k] = copy.deepcopy(v)  # a different fill / profile type: its parameters replace the old ones
            else:
                out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve_path(eng: Engine, path: str, project_file: bool = True) -> Path:
    """Resolve a tool's path argument and refuse anything outside the generator folder (eng.root).
    A bare name goes to <root>/projects/ (project files) ; a relative path is relative to <root>."""
    p = Path(path)
    if not p.is_absolute():
        p = (eng.root / "projects" / p) if (project_file and len(p.parts) == 1) else (eng.root / p)
    if project_file and not p.name.endswith((PROJECT_EXT, LEGACY_EXT)):
        p = p.with_name(p.name + PROJECT_EXT) if p.suffix != ".json" else p
    if project_file and p.name.endswith(PROJECT_EXT) and not p.exists() and p.with_name(project_stem(p.name) + LEGACY_EXT).exists():
        p = p.with_name(project_stem(p.name) + LEGACY_EXT)  # a project from before the rename: it opens, and the next save writes the new extension
    p = p.resolve()
    if not eng.access.ok(p):
        raise ModelError(f"path {str(path)!r} is outside the generator folder ({eng.root}); only files under it, or ones picked in the editor's file dialog, are allowed")
    return p


def _region(p: Project, region, space: str):
    if region is None:
        return None
    if len(region) != 4:
        raise ModelError("region is [x0, y0, x1, y1] in `space`")
    (a, b), (c, d) = _pts(p, [[region[0], region[1]], [region[2], region[3]]], space)
    return (a, b, c, d)


def _load_ops(eng: Engine, ops, ops_file) -> list[dict]:
    """: the ops of a batch / dry_run: inline, or read from a JSON file under the generator folder. An `update_layer` op may give its fields
    flat next to `layer` instead of inside `changes`."""
    import json as _json

    if ops is None and ops_file is None:
        raise ModelError(f"give ops (a list) or ops_file (a JSON file under the data folder, {eng.root}, e.g. ops/my_batch.json)")
    if ops_file is not None:
        src = _resolve_path(eng, ops_file, project_file=False)
        if not src.is_file():
            raise ModelError(f"ops_file {ops_file!r} must be a file under the data folder ({eng.root}), e.g. ops/my_batch.json: no file is at {src}")
        ops = _json.loads(src.read_text(encoding="utf-8"))
        if isinstance(ops, dict):
            ops = ops.get("ops", [])
    out = []
    for o in ops:
        o = dict(o)
        args = dict(o.get("args", {}))
        if o.get("tool") == "update_layer" and "changes" not in args:
            flat = {k: v for k, v in args.items() if k not in ("layer", "reason")}
            args = {k: v for k, v in args.items() if k in ("layer", "reason")}
            args["changes"] = flat
        o["args"] = args
        out.append(o)
    return out

