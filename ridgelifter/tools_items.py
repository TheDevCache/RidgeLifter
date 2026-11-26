"""Items inside layers and their links: `add_item`, `update_item`, `remove_item`, `edit_graph`, `weld`."""

from __future__ import annotations

from ridgelifter.toolkit import _one_of, _type_of, invoke

import re
from typing import Any
from ridgelifter import network_ops as NO
from ridgelifter.engine import Engine
from ridgelifter.kernel import ModelError
from ridgelifter import registry
from ridgelifter.toolkit import _locked, _ok, _pts, item_ctx, tool
from ridgelifter.weld_ops import apply_path
import ridgelifter.weld_ops as WO
from ridgelifter.reference_ops import _try_solve


_ITEM_PATH = re.compile(r"^(\w+)\[([^\]]+)\](?:\.(\w+))?$")


def _lists(eng: Engine, layer: str, name: str, op: str):
    """The registered item list `name` of this layer's type, which must support `op` (add / update / remove)."""
    t = registry.get(_type_of(eng, layer))
    il = t.items.get(name)
    if il is None:
        have = sorted(t.items)
        raise ModelError(f"{t.name} layers have {'the item lists ' + str(have) if have else 'no item lists'}, not {name!r}; other fields change with update_layer")
    if getattr(il, op) is None:
        raise ModelError(f"the {name} of {t.name} layers cannot be {op}d; change them with update_layer")
    return il


def _canon_point(il, d, adding: bool):
    """v7.2 A2, one point model: `position` [x, y] and the pair `x`, `y` mean the same on every list that holds a position. A vertex is stored and edited by `position`, every other list by x and y."""
    if not isinstance(d, dict):
        return d
    f = il.fields
    if "position" in d:
        if "x" in d or "y" in d:
            raise ModelError("give position [x, y] or x and y, not both")
        pos = d["position"]
        if not (isinstance(pos, (list, tuple)) and len(pos) == 2):
            raise ModelError(f"position is [x, y], got {pos!r}")
        if "x" in f and ("position" not in f or adding):
            d = {k: v for k, v in d.items() if k != "position"}
            d["x"], d["y"] = pos
    elif not adding and "position" in f and "x" in f and "x" in d and "y" in d:
        x, y = d["x"], d["y"]
        d = {k: v for k, v in d.items() if k not in ("x", "y")}
        d["position"] = [x, y]
    return d


def _ctx(eng: Engine, p):
    return item_ctx(p, lambda lay: _try_solve(eng, lay))


@tool("edit")
def add_item(eng: Engine, layer: str, list_name: str, item: dict, reason: str | None = None):
    """Add one element to a list of a layer: vertices {after, x, y, space, top_m} (island / zone / paint outlines), nodes {x, y, ...} (network nodes link with flows_from / flows_to, NOT from_node; ridge, line and dune-crest nodes link with from_node), crests {points} (dunes), spots {x, y, height_m, radius_m, mode}, segments {from_t, to_t, kind...} (shore), lines {points} and cell_labels {label, x, y} (partition), pairs {img, at} (reference), strokes {points, radius_m} (paint), items (markup). `schema(type)` lists a type's lists and their fields. Returns the new id."""
    il = _lists(eng, layer, list_name, "add")
    item = _canon_point(il, item, True)

    def fn(p):
        lay = p.layer(layer)
        _locked(lay)
        return il.add(lay, item, _ctx(eng, p))

    return _ok(eng.edit("add_item", reason, fn))


@tool("edit")
def update_item(eng: Engine, layer: str, path: str, value: Any, space: str | None = None, reason: str | None = None):
    """Change one field by id path, e.g. 'height_m', 'fill.rise_m', 'nodes[n12].width_m', 'vertices[v7].position'. With a path that ends at an element ('nodes[n12]', 'spots[s1]', 'lines[l1]', 'pairs[p1]') and a dict value, the element's fields are changed together. `space` ('m', 'norm') converts the positions in the value."""
    m = _ITEM_PATH.match(path)
    t = registry.get(_type_of(eng, layer))
    il = t.items.get(m.group(1)) if m else None
    if il is not None and il.update is not None:
        _, ref, field = m.groups()
        if field is None and not isinstance(value, dict):
            raise ModelError(f"{path} is an element: give a dict of the fields to change (or a path to one field, like {path}.<field>)")
        changes = _canon_point(il, dict(value) if field is None else {field: value}, False)
        if field in ("x", "y"):  # one coordinate of a node: the other one stays (both are world metres)
            el = next((e for e in (eng.project.layer(layer).get(m.group(1)) or []) if isinstance(e, dict) and e.get("id") == ref), None)
            if el is not None and ("x" in el and "y" in el):
                if space not in (None, "m"):
                    raise ModelError(f"give x and y together to move {ref!r} in space {space!r}")
                changes = {"x": el["x"], "y": el["y"], field: value}
                space = "m"
        if space and "space" not in changes:
            changes["space"] = space

        def fn_item(p):
            lay = p.layer(layer)
            _locked(lay)
            return il.update(lay, ref, changes, _ctx(eng, p))

        return _ok(eng.edit("update_item", reason, fn_item))

    def fn(p):  # a plain field path
        lay = p.layer(layer)
        _locked(lay)
        val = value
        if space and path.endswith("position") and isinstance(val, (list, tuple)):
            val = _pts(p, [list(val)], space)[0]
        apply_path(p, lay, path, val)

    return _ok(eng.edit("update_item", reason, fn))


@tool("edit")
def remove_item(eng: Engine, layer: str, path: str, bridge: bool = False, reason: str | None = None):
    """Remove one element by id path ('vertices[v7]', 'nodes[n12]', 'spots[s1]', 'items[<id>]', 'strokes[0]'). bridge=true on a node joins its neighbours."""
    m = _ITEM_PATH.match(path)
    if not m or m.group(3):
        raise ModelError("a removal path is 'list[<id or index>]', e.g. 'vertices[v7]' or 'nodes[n12]'")
    il = _lists(eng, layer, m.group(1), "remove")

    def fn(p):
        lay = p.layer(layer)
        _locked(lay)
        return il.remove(lay, m.group(2), _ctx(eng, p), bridge=bridge)

    return _ok(eng.edit("remove_item", reason, fn))


@tool("edit")
def edit_graph(eng: Engine, layer: str, op: str, from_node: str | None = None, to_node: str | None = None, node: str | None = None, x: float | None = None, y: float | None = None,
               space: str = "norm", to: str | None = None, tolerance_m: float | None = None, node_id: str | None = None, item: str | None = None, reason: str | None = None):
    """Edit a node network (river / canyon / path, ridge, line, dune crests). op: connect and disconnect (from_node, to_node), split (from_node, to_node, x, y: a new node on that link; without x, y the midpoint where the type allows), reverse (flow direction; item = a markup line id), snap (node, to: auto|sea|zone|river, tolerance_m), extend_to_sea (node?)."""
    _one_of(op, ("connect", "disconnect", "split", "reverse", "snap", "extend_to_sea"), "op")
    if op in ("connect", "disconnect", "split"):
        t = registry.get(_type_of(eng, layer))
        if t.graph is None:
            raise ModelError(f"{t.name} layers have no node graph; {op} works on {sorted(n for n, v in registry.TYPES.items() if v.graph)}")
        if from_node is None or to_node is None:
            raise ModelError(f"{op} needs from_node and to_node")
        if (x is None) != (y is None):
            raise ModelError("give both x and y, or neither")

        def fn(p):
            lay = p.layer(layer)
            _locked(lay)
            ctx = _ctx(eng, p)
            if op == "split":
                return t.graph.split(lay, from_node, to_node, None if x is None else ctx.pts([[x, y]], space)[0], ctx, node_id)
            return getattr(t.graph, op)(lay, from_node, to_node, ctx)

        return _ok(eng.edit("edit_graph", reason, fn))
    if op == "reverse":
        return NO.reverse(eng, layer, item, reason)
    if op == "snap":
        if node is None:
            raise ModelError("snap needs node")
        return NO.snap(eng, layer, node, to or "auto", tolerance_m, reason)
    return NO.extend_to_sea(eng, layer, node, reason)


@tool("edit", kinds={"merge": "edit", "unmerge": "edit", "zip": "edit", "list": "read"}, arg="action", default="list")
def weld(eng: Engine, action: str = "list", vertices: list | None = None, weld_id: str | None = None, vertex: Any = None, layer_a: str | None = None, edges_a: list[int] | None = None,
         layer_b: str | None = None, edges_b: list[int] | None = None, reason: str | None = None):
    """Weld vertices of different layers so they move together. action: merge (vertices: [[layer, vertex id], ...]), unmerge (weld_id or vertex), zip (layer_a, edges_a, layer_b, edges_b: weld two borders vertex by vertex), list."""
    _one_of(action, ("merge", "unmerge", "zip", "list"), "action")
    if action == "list":
        return WO.list_welds(eng)
    if action == "merge":
        return invoke(WO.merge_vertices, eng, vertices=vertices, reason=reason)
    if action == "unmerge":
        return invoke(WO.unmerge_vertices, eng, weld=weld_id, vertex=vertex, reason=reason)
    return invoke(WO.zip_edges, eng, layer_a=layer_a, edges_a=edges_a, layer_b=layer_b, edges_b=edges_b, reason=reason)
