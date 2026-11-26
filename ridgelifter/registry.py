"""The layer-type registry (v6.2 R2.2, 5.3d section 5.2): one lookup instead of an `if` chain per place that needs to know a layer type.

A type registers a `LayerType` from its module in `ridgelifter/layers/`. `compose` and the other callers call `get(name)`; they never import a layer module by name. The first lookup
loads the `layers` package (by name, so the import graph shows no edge from here to the layers).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Callable

from ridgelifter.kernel import EvalContext, LayerResult, ModelError


def no_reads(project: Any, layer: dict) -> None:
    return None


@dataclass(frozen=True)
class ItemCtx:
    """What an item handler may use besides the layer dict it edits (5.3d section 13): the project, the conversion of points to world metres, a re-validation of the layer, the picture solve.
    A handler never touches the engine or the history and never calls a tool; the caller runs it inside one `eng.edit`."""

    project: Any
    pts: Callable[[list, str], list]  # (points, space) -> [[x_m, y_m], ...]
    renormalise: Callable[[dict], None]  # validate the layer dict in place (what the engine would do at the end of the edit)
    solve: Callable[[dict], str | None] | None = None  # re-solve a reference layer; returns why it could not, or None


@dataclass(frozen=True)
class ItemList:
    """One list of elements inside a layer type (nodes, crests, spots, pairs, strokes...). `fields` maps each field of an element to a short text with its range (for `schema` and for errors)."""

    prefix: str  # the id prefix of a new element ("n", "c", "s"...); "" when elements have no id of their own
    fields: dict[str, str]
    add: Callable[[dict, dict, ItemCtx], dict]  # (layer, item, ctx) -> {the new id under its key, ...}
    update: Callable[[dict, str, dict, ItemCtx], dict] | None = None  # (layer, id, changes, ctx); `changes` may carry "space"
    remove: Callable[..., dict] | None = None  # (layer, id, ctx, bridge=False)


@dataclass(frozen=True)
class GraphOps:
    """What `edit_graph` does on a layer type with nodes and links; built on graph.py."""

    connect: Callable[[dict, str, str, ItemCtx], dict]
    disconnect: Callable[[dict, str, str, ItemCtx], dict]
    split: Callable[[dict, str, str, "list[float] | None", ItemCtx, "str | None"], dict]  # (layer, a, b, point_m or None for the midpoint, ctx, node_id)


def take(item: Any, what: str, required: tuple = (), optional: tuple = ()) -> dict:
    """The keys of an item dict, checked: a missing required key or an unknown one is refused naming what the element takes. Keys whose value is None are left out, so a default applies."""
    if not isinstance(item, dict):
        raise ModelError(f"{what}: give an object {{{', '.join(required + optional)}}}, got {item!r}")
    missing = [k for k in required if item.get(k) is None]
    if missing:
        raise ModelError(f"{what}: missing {missing}; it takes ({', '.join(required + optional)})")
    extra = [k for k in item if k not in required and k not in optional]
    if extra:
        raise ModelError(f"{what}: unexpected {extra}; it takes ({', '.join(required + optional)})")
    return {k: v for k, v in item.items() if v is not None}


def pick(seq: list, key: str, what: str):
    """An element of a list by id (dicts with an 'id') or by index."""
    if key.lstrip("-").isdigit():
        i = int(key)
        if not -len(seq) <= i < len(seq):
            raise ModelError(f"{what}[{key}] is out of range (0..{len(seq) - 1})")
        return seq[i]
    for el in seq:
        if isinstance(el, dict) and el.get("id") == key:
            return el
    ids = [el.get("id") for el in seq if isinstance(el, dict) and el.get("id")]
    raise ModelError(f"no {what} with id {key!r}; ids: {ids}")


def fld(desc: str, units: str | None = None, range: tuple | None = None, values: dict | None = None, related: list | None = None) -> dict:  # noqa: A002
    """One field's declared documentation (v7.1 A1): what it is, its units, its range, the allowed values each with a one-line meaning, and the fields to read with it.
    The default and the type come from the layer's `defaults()`, so they are not written twice."""
    out: dict = {"desc": desc}
    if units:
        out["units"] = units
    if range:
        out["range"] = list(range)
    if values:
        out["values"] = dict(values)
    if related:
        out["related"] = list(related)
    return out


@dataclass(frozen=True)
class LayerType:
    name: str
    evaluate: Callable[[EvalContext, dict], LayerResult] | None  # None: stored, never evaluated (markup, reference, mesh, partition)
    reads: Callable[[Any, dict], Any] = no_reads  # declared outside inputs folded into the cache key (None: it has none)
    defaults: Callable[[], dict] | None = None  # the fields of a new layer of this type (the common fields are added by model.default_layer)
    normalise: Callable[[dict, dict], None] | None = None  # validate and complete a layer dict in place: (d, the layer as passed in)
    items: dict[str, ItemList] = field(default_factory=dict)  # the lists add_item / update_item / remove_item reach, by name
    graph: GraphOps | None = None  # connect / disconnect / split for a type with nodes
    # the editor's toolbar (v7 E15), served by `schema` as layer_tools: tool ids that act on a SELECTED layer of this type, tool ids that CREATE one (the Add menu,
    # under `group`), where an id "ui:<control>" is a control (surface picker, brush radius, colour palette) and "act:<name>" a creation that is not a drawing tool
    tools: tuple[str, ...] = ()
    creates: tuple[str, ...] = ()
    group: str = ""
    positions: tuple[str, ...] = ()  # top-level fields that hold one [x, y] position: update_layer / add_layer convert them from the call's `space` (v7.1 A2); the lists' own positions are converted by their items
    local: Callable[[dict], bool] | None = None  # v7.2 B1: True when this layer's output depends only on the ground inside its own crop (+ a few cells) and its settings, so an edit below that does not reach the crop leaves its result valid. None: global (recomputed whenever anything below it changes)
    inputs: Callable[[Any, dict, list, Any], str] | None = None  # v7.2 B2: (project, layer, results below, grid) -> a hash of everything the layer reads from the layers below besides the running height (the island's coast, a paint weight...). With `local`, a result is carried over only while this is unchanged
    margin_px: Callable[[Any, dict, Any], int] | None = None  # v7.2 B2: how many cells beyond its crop the layer reads the running height (filters, pads), on top of REUSE_MARGIN_PX
    inert: Callable[[dict], dict] | None = None  # v7.3 B2: (layer) -> {field path: why nothing reads it} for the settings this layer's other settings make idle; a non-default value there gives W_FIELD_IGNORED
    fields: dict[str, dict] = field(default_factory=dict)  # every field of defaults() documented with `fld(...)` (v7.1 A1); served by schema(type) and schema(type, field)


TYPES: dict[str, LayerType] = {}


def register(t: LayerType) -> LayerType:
    if t.name in TYPES:
        raise ModelError(f"layer type {t.name!r} is registered twice")
    TYPES[t.name] = t
    return t


def load() -> None:
    importlib.import_module("ridgelifter.layers")  # a no-op after the first call (the import system keeps the module)


def get(name: str) -> LayerType:
    load()
    try:
        return TYPES[name]
    except KeyError:
        raise ModelError(f"unknown layer type {name!r}; one of {sorted(TYPES)}") from None
