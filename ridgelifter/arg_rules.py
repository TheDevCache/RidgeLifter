"""v7.2 A1 and A3: what a call must hold before it runs.

A1: an argument that holds a position or a region needs an explicit `space` ('m', 'norm' or 'img:<reference layer>'); there is no default.
A3: an argument the chosen action does not use is an error, not ignored. The error lists what that action accepts. A key that holds the tool's own default is not counted as
used (fix 2026-10-29: callers such as the MCP proxy fill every default in; see ridgelifter/mcp_args.py).

Both checks run at the tool-call layer (`dispatch._call_tool`) on the raw arguments, before anything is bound or applied. The editor passes `who: "user"` and always gives its own `space`, so
only agent calls are checked. `STRICT` is switched off by the test suite's conftest (most older tests give positions without a space); `tests/tools/test_arg_rules.py` switches it on.
"""

from __future__ import annotations

import inspect

from ridgelifter import dunes_ops as DO
from ridgelifter import markup_ops as MK
from ridgelifter import mesh_ops
from ridgelifter import registry
from ridgelifter.kernel import ModelError
from ridgelifter.toolkit import TOOLS, call_note
from ridgelifter.mcp_args import without_defaults

STRICT = True  # the test suite's conftest turns this off; tests of these rules turn it on

SPACE_HELP = "space is required: 'm' (metres from the south-west corner, y north), 'norm' (0..1 of the map, y north) or 'img:<reference layer>' (picture pixels, y down)"

_REG: dict = {}  # filled by tools_view at import: the sample functions by `at`, and the function behind a render view (this module cannot import tools_view: dispatch imports this module)


def register(**kw) -> None:
    _REG.update(kw)


POSITION = ("points", "x", "y", "p0", "p1", "region", "known_at", "offset", "pairs", "shapes", "target", "position", "center", "at")
_POS_IN_ITEM = ("points", "x", "y", "position", "center", "at", "region")


def _held(d: dict | None, names) -> list[str]:
    return [k for k in names if isinstance(d, dict) and d.get(k) is not None]


def _need(d: dict | None, names, where: str, space_in: dict | None = None) -> None:
    """Refuse `where` when one of `names` is given in `d` and the `space` (in `d`, or in `space_in`) is not."""
    held = _held(d, names)
    sp = d if space_in is None else space_in
    if held and not (isinstance(sp, dict) and sp.get("space")):
        raise ModelError(f"{where}: {held} {'is a position' if len(held) == 1 else 'are positions'}, so the call must say what it is in. {SPACE_HELP}")


def _fn_need(fn, d: dict | None, where: str) -> None:
    if fn is None or not isinstance(d, dict):
        return
    ps = inspect.signature(fn).parameters
    if "space" in ps:
        _need(d, [k for k in POSITION if k in ps], where)


# -- A1 ----------------------------------------------------------------------------------------------------------------------------


def _s_add_layer(eng, a):
    _need(a, ["points"], "add_layer")
    props = a.get("props") or {}
    if props and a.get("type"):
        try:
            pos = registry.get(a["type"]).positions
        except ModelError:
            pos = ()
        _need(props, list(pos), "add_layer props", a)


def _s_update_layer(eng, a):
    ch = a.get("changes")
    if not isinstance(ch, dict):
        return
    try:
        pos = registry.get(eng.project.layer(a["layer"])["type"]).positions
    except (ModelError, KeyError):
        pos = ()
    _need(ch, list(pos), "update_layer changes")
    if ch.get("shape_points") is not None and not (ch.get("shape_space") or ch.get("space")):
        raise ModelError(f"update_layer changes: shape_points are positions, so the call must say what they are in (shape_space, or space). {SPACE_HELP}")
    if isinstance(ch.get("set_foot"), dict):
        _need(ch["set_foot"], ["points"], "update_layer changes.set_foot")


def _s_update_item(eng, a):
    v, path = a.get("value"), str(a.get("path", ""))
    if isinstance(v, dict):
        if _held(v, _POS_IN_ITEM) and not (v.get("space") or a.get("space")):
            raise ModelError(f"update_item value: {_held(v, _POS_IN_ITEM)} are positions, so the call must say what they are in (space, in value or beside it). {SPACE_HELP}")
    elif path.rsplit(".", 1)[-1] in ("position", "x", "y", "points", "at", "center") and not a.get("space"):
        raise ModelError(f"update_item: {path!r} holds a position, so the call must say what it is in. {SPACE_HELP}")


def _s_add_item(eng, a):
    it = a.get("item")
    if isinstance(it, dict) and _held(it, _POS_IN_ITEM) and not it.get("space"):
        raise ModelError(f"add_item item: {_held(it, _POS_IN_ITEM)} are positions, so the item must say what they are in (item.space). {SPACE_HELP}")


def _s_edit_graph(eng, a):
    _need(a, ["x", "y"], "edit_graph")


def _s_lock(eng, a):
    _need(a, ["points"], "lock")


def _s_render(eng, a):
    _need(a, ["region"], "render")
    _need(a.get("args"), ["target", "region"], "render args", a)


def _s_variants(eng, a):
    _need(a, ["region"], "variants")


def _s_sample(eng, a):
    args = a.get("args") or {}
    at = a.get("at", "points")
    if at == "line" and "layer" in args:
        return
    _fn_need(_REG["sample"].get(at), args, f"sample at={at} args")


def _s_generate(eng, a):
    if a.get("kind") == "traced_edges":
        _fn_need(mesh_ops.trace_edges, a.get("args"), "generate traced_edges args")


def _s_align(eng, a):
    if a.get("op", "mesh") == "mesh":
        _fn_need(mesh_ops.align_mesh, a.get("args"), "align args")


def _s_markup(eng, a):
    act, args = a.get("action", "list"), a.get("args") or {}
    fn = {"add": MK.add_markup, "erase": MK.erase_markup, "pins": MK.pins}.get(act)
    if act == "pins" and args.get("action", "list") not in ("add",):
        return
    _fn_need(fn, args, f"markup {act} args")
    if act == "update":
        ch = args.get("changes", args)
        if isinstance(ch, dict) and ch.get("points") is not None and not (args.get("space") or ch.get("space")):
            raise ModelError(f"markup update args: points are positions, so the call must say what they are in (space). {SPACE_HELP}")


def _s_views(eng, a):
    if a.get("action") == "save":
        _need(a.get("args"), ["region"], "views save args")


_SPACE = {
    "add_layer": _s_add_layer, "update_layer": _s_update_layer, "update_item": _s_update_item, "add_item": _s_add_item, "edit_graph": _s_edit_graph, "lock": _s_lock, "render": _s_render,
    "variants": _s_variants, "sample": _s_sample, "generate": _s_generate, "align": _s_align, "markup": _s_markup, "views": _s_views,
}


# -- A3 ----------------------------------------------------------------------------------------------------------------------------

_ALWAYS = ("reason",)
_MAKE = ("layer", "parents", "distance_m", "factor")

# tool -> (the argument that picks the action, its default, {action: top-level arguments it uses}). A tool not listed uses every argument it has.
_USED: dict = {
    "project": ("action", "info", {"info": (), "list": (), "snapshots": (), "reload": (), "new": ("args",), "open": ("args",), "save": ("args",), "world": ("args",), "snapshot": ("args",), "restore": ("args",), "compare": ("args",), "import": ("args",)}),
    "history": ("action", "list", {"list": ("limit", "full", "layer"), "undo": ("id", "layer", "force", "label"), "redo": ("id",), "replay": ("path", "epoch", "upto"), "diff": ("a", "b")}),
    "job": ("action", "list", {"list": (), "status": ("id", "with_result"), "wait": ("id", "with_result", "timeout_s"), "cancel": ("id",)}),
    "lock": ("action", "list", {"list": (), "add": ("points", "space", "name", "tolerance_m"), "remove": ("area",)}),
    "markup": ("action", "list", {"list": ("args",), "add": ("args",), "update": ("item", "args"), "status": ("item", "args"), "erase": ("args",), "remove": ("item", "args"), "build": ("item", "args"), "pins": ("args",)}),
    "views": ("action", "list", {"list": (), "save": ("name", "args"), "delete": ("name",)}),
    "weld": ("action", "list", {"list": (), "merge": ("vertices",), "unmerge": ("weld_id", "vertex"), "zip": ("layer_a", "edges_a", "layer_b", "edges_b")}),
    "variants": ("action", "run", {"run": ("variants", "view", "size", "camera", "region", "space", "include_current", "final"), "list": (), "apply": ("id",), "reject": ("id",)}),
    "derive_shape": ("op", "inset", {"simplify": ("layer", "tolerance_m"), "from_cell": ("partition", "cell", "name"), "inset": _MAKE, "offset": _MAKE, "scale": _MAKE, "union": _MAKE, "subtract": _MAKE, "intersect": _MAKE}),
    "edit_graph": ("op", None, {"connect": ("layer", "from_node", "to_node"), "disconnect": ("layer", "from_node", "to_node"), "split": ("layer", "from_node", "to_node", "x", "y", "space", "node_id"),
                                "reverse": ("layer", "item"), "snap": ("layer", "node", "to", "tolerance_m"), "extend_to_sea": ("layer", "node")}),
}

# keys that may stand in a tool's `args` for an action, where the operation behind it does not check them itself by signature
_ARGS_KEYS: dict = {
    ("project", "info"): (), ("project", "list"): (), ("project", "snapshots"): (), ("project", "reload"): (), ("project", "open"): ("path",), ("project", "world"): ("changes", "soaring"),
    ("project", "snapshot"): ("label",), ("project", "restore"): ("label",), ("project", "compare"): ("label", "other"),
}


def _refuse(what: str, extra, accepted) -> None:
    raise ModelError(f"{what}: {sorted(extra)} {'is' if len(extra) == 1 else 'are'} not used here; it accepts {sorted(accepted) if accepted else 'no arguments'}")


def check_used(eng, name: str, a: dict) -> None:
    spec = TOOLS[name]
    if name == "batch":
        for i, o in enumerate(a.get("ops") or []):
            if isinstance(o, dict) and (extra := set(o) - {"tool", "args"}):
                raise ModelError(f"batch op {i}: {sorted(extra)} not used; an op is {{'tool': ..., 'args': {{...}}}}")
        return
    if name == "export":
        if a.get("bake"):
            if extra := set(a) - {"bake", "background", "reason"}:
                _refuse("export with bake", extra, ("bake", "background"))
        return
    if name == "render":
        _check_render(a)
        return
    if name == "check":
        ks = a.get("kinds") or ["warnings"]
        if isinstance(a.get("args"), dict) and (extra := set(a["args"]) - set(ks)):
            raise ModelError(f"check: args are keyed by kind; {sorted(extra)} is not among the kinds asked for {ks}")
        return
    if name == "sample":
        _check_sample(a)
        return
    rule = _USED.get(name)
    if rule is None:
        return
    disc, default, table = rule
    act = a.get(disc, default)
    if act not in table:
        return  # the tool's own check names the allowed values
    used = set(table[act]) | set(_ALWAYS) | {disc}
    if extra := set(a) - used:
        _refuse(f"{name} {disc}={act}", extra, set(table[act]) | {disc})
    if (name, act) in _ARGS_KEYS and isinstance(a.get("args"), dict) and (extra := set(a["args"]) - set(_ARGS_KEYS[(name, act)])):
        _refuse(f"{name} {act} args", extra, _ARGS_KEYS[(name, act)])
    _ = spec


_TWO_D = ("view", "region", "space", "size", "outlines", "edge_numbers", "grid", "warnings", "contours_m", "z_factor", "highlight", "final", "markup", "resolution")


# v7.3 D3: arguments that only change how a picture is drawn. A view that does not use one accepts it and the reply's warnings say so; arguments that pick data or change a result stay strict.
DISPLAY_ONLY = ("outlines", "edge_numbers", "grid", "warnings", "contours_m", "z_factor", "highlight", "markup", "size")


def _drop_display(what: str, extra, display=DISPLAY_ONLY) -> set:
    """`extra` without the display-only arguments, each of which is accepted with a note ("ignored here") on the reply."""
    for k in sorted(k for k in extra if k in display):
        call_note({"code": "W_ARG_IGNORED", "severity": "info", "message": f"{k} is ignored here: {what}"})
    return {k for k in extra if k not in display}


def _check_render(a: dict) -> None:
    view = str(a.get("view", "hillshade"))
    common = {"size", "final", "space", "region"} | ({"grid"} if view == "picture" else set())
    if view.startswith("saved:"):
        if extra := _drop_display("a saved view is drawn as it was saved", set(a) - {"view", "size", "resolution", "reason"}):
            _refuse("render of a saved view", extra, ("view", "size"))
        return
    fn = _REG["render_fn"](view)
    if fn is False:
        if a.get("args"):
            raise ModelError(f"render view={view}: args are not used by a plain map view; it accepts {sorted(_TWO_D)}")
        return
    if view == "compare":
        return
    ps = set(inspect.signature(fn).parameters) - {"eng"}
    allowed_top = {"view", "args", "resolution", "reason"} | (common & ps if view != "mesh_contours" else set())
    if extra := _drop_display(f"view {view} does not draw it (it only changes how a map picture is drawn)", set(a) - allowed_top):
        _refuse(f"render view={view}", extra, sorted(allowed_top - {"reason"}))
    ps = ps | ({"data"} if view == "mesh_contours" else set())
    if isinstance(a.get("args"), dict) and (extra := _drop_display(f"view {view} does not draw it (it only changes how a map picture is drawn)", set(a["args"]) - ps)):
        _refuse(f"render view={view} args", extra, sorted(ps))


def _check_sample(a: dict) -> None:
    at, args = a.get("at", "points"), a.get("args")
    if not isinstance(args, dict):
        return
    if at == "river_profile":
        if extra := set(args) - {"layer", "link"}:
            _refuse("sample at=river_profile args", extra, ("layer", "link"))
    elif at == "line" and "layer" in args:
        if extra := _drop_display("a river cross-section is always data", set(args), ("output",)) - {"layer", "node", "link", "along_m", "half_width_m"}:
            _refuse("sample at=line (a river) args", extra, ("layer", "node", "link", "along_m", "half_width_m"))
    elif at == "crest_profile":
        ps = set(inspect.signature(DO.crest_profile).parameters) - {"eng"}
        if extra := set(args) - ps:
            _refuse("sample at=crest_profile args", extra, ps)


def check_call(eng, name: str, args: dict, who: str) -> None:
    """Called by dispatch before a call is bound: refuse a position without a `space`, and an argument the action does not use."""
    if who == "user":
        return
    if STRICT and name in _SPACE:
        _SPACE[name](eng, args)
    check_used(eng, name, without_defaults(TOOLS[name], args) if name in TOOLS else args)  # a key holding the tool's own default was not chosen by the caller (fix 2026-10-29)
