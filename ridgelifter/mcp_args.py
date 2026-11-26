"""What the MCP proxy shows an agent and what it sends to the engine (fix 2026-10-29).

FastMCP calls a tool with EVERY parameter of its signature, the ones the agent left out filled with their defaults. Sent on unchanged, `project(action="info")` reached the
engine as {"action": "info", "args": None, "reason": None}, and the v7.2 A3 check (an argument the action does not use is refused) refused the tool's own defaults.

So the proxy sends only what the agent gave:
- a value equal to the engine function's own default is left out (the engine binds the same default, so nothing changes);
- the proxy-only arguments (`label`, `dry_run`, `page`) are left out when None;
- `space` is the exception: it is sent whenever it is given, even when it equals the engine's default, because v7.2 A1 has to see an explicit space.

And the proxy shows `space` with no default (null): v7.2 decision 1.2, no default space for positions. An agent that leaves it out with a position gets A1's refusal;
one that leaves it out with no position is unaffected (the engine's own default applies).

Pure: imports no MCP package, so the tests can build the proxy's parameters and run its filter without it.
"""

from __future__ import annotations

import inspect
import typing

MCP_ONLY = ("label", "dry_run", "page")  # arguments the proxy adds to tools whose engine function does not take them (dispatch pops them)
KEEP = ("space",)  # sent whenever given: v7.2 A1 checks that the caller said which space its positions are in
_EMPTY = inspect.Parameter.empty


def _is_edit(spec) -> bool:
    return "edit" in (spec.kind, *(spec.kinds or {}).values())


def proxy_params(spec) -> tuple[list[inspect.Parameter], str]:
    """The parameters and description the MCP tool shows for `spec`."""
    hints = typing.get_type_hints(spec.fn)
    params = []
    for p in spec.signature.parameters.values():
        p = p.replace(annotation=hints.get(p.name, typing.Any))
        if p.name in KEEP:  # no default space (v7.2 1.2): left out, it is not sent
            p = p.replace(default=None, annotation=typing.Optional[str])
        if spec.name in ("bake", "export") and p.name == "background":  # v6 2.3: the agent's long calls run as jobs by default
            p = p.replace(default=True)
        params.append(p)
    doc = spec.doc
    if _is_edit(spec) and "label" not in spec.signature.parameters:  # any edit may carry a group label (5.3.1f A5)
        params.append(inspect.Parameter("label", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None, annotation=typing.Optional[str]))
        doc += " `label`: optional name of a group of edits; history(action='undo', label=...) undoes the group together."
    if _is_edit(spec) and spec.name != "batch" and "dry_run" not in spec.signature.parameters:  # v7.2 C4
        params.append(inspect.Parameter("dry_run", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None, annotation=typing.Optional[bool]))
        doc += " `dry_run`: true reports what this edit would change and break (layers, area, new_warnings, reached) and applies nothing."
    if "page" not in spec.signature.parameters:  # v7.2 A4
        params.append(inspect.Parameter("page", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None, annotation=typing.Optional[int]))
        doc += " `page`: only for a reply that came back as a summary (truncated): 0, 1, ... gives the biggest list in it a page at a time."
    if any(p.name in KEEP for p in params):
        doc += " `space` has no default: give it ('m', 'norm' or 'img:<reference layer>') with any position or region."
    return params, doc


def same(v, d) -> bool:
    """v equals the default d (True is not taken for 1, nor 0 for False)."""
    if d is _EMPTY or isinstance(v, bool) != isinstance(d, bool):
        return False
    try:
        return bool(v == d)
    except Exception:  # noqa: BLE001 - a value that cannot be compared is sent
        return False


def to_send(spec, kwargs: dict) -> dict:
    """The arguments the proxy posts to the engine: only what the agent gave (see the module docstring)."""
    defaults = {p.name: p.default for p in spec.signature.parameters.values()}
    out = {}
    for k, v in kwargs.items():
        if k in KEEP:
            if v is not None:
                out[k] = v
            continue
        if k not in defaults:
            if k in MCP_ONLY and v is None:
                continue
            out[k] = v
            continue
        if same(v, defaults[k]):
            continue
        out[k] = v
    return out


def without_defaults(spec, args: dict) -> dict:
    """`args` less the keys that hold the tool's own default: the arguments a caller actually chose. For arg_rules' A3 check only (an unused argument is refused), so
    another client that fills in defaults (a hand-written HTTP caller) is not refused for them either. A1 (a position needs its space) reads the raw arguments."""
    ps = spec.signature.parameters
    return {k: v for k, v in args.items() if k not in ps or not (same(v, ps[k].default) or (v is None and k in KEEP))}
