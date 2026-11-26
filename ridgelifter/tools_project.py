"""The project, its vocabulary and its edit history: `project`, `schema`, `history`."""

from __future__ import annotations

from ridgelifter.toolkit import _need, _one_of, _stamp, invoke

from ridgelifter import outside_files as OF
from ridgelifter import session
from ridgelifter.engine import Engine
from ridgelifter.kernel import ModelError
from ridgelifter import registry
from ridgelifter.toolkit import _ok, _resolve_path, tool
import ridgelifter.project_ops as PO
from ridgelifter import geojson_import as GI
import ridgelifter.schema_ops as SCH
import ridgelifter.guides as GD
import ridgelifter.field_docs as FD
import ridgelifter.soaring_ops as SR
from ridgelifter.model import default_layer, normalise_layer


@tool("read", kinds={"info": "read", "list": "read", "new": "file", "open": "file", "save": "file", "world": "edit", "snapshot": "file", "snapshots": "read", "restore": "edit", "compare": "read", "reload": "read", "import": "edit"}, arg="action", default="info")
def project(eng: Engine, action: str = "info", args: dict | None = None, reason: str | None = None):
    """The project file and its world. action: info (world, layers, finishing stats, unsaved_changes), list, new (args: name, resolution, metres_per_pixel, preset: "island" | "inland"), open (args: path), save (args: path?, overwrite?), world (args: changes {...world fields}, soaring {...soaring config}), snapshot (args: label: a named copy beside the project, never overwritten), snapshots (list them), restore (args: label: back to a snapshot as one undoable step), compare (args: label, other?: what differs from a snapshot, or between two), import (args: path to a .geojson under the data folder, as: network | zones | paint | markup, kind: path | river | canyon for a network, name, name_from: the attribute that names each feature, map: {attribute: field}, props: settings for every feature, frame: m | norm | lonlat with origin [lon, lat] of the map's south-west corner (stored as world.geo_origin), snap_tolerance_m: the END of a line, or a crossing, this close to another line joins into a junction (neighbouring vertices of one line never merge); simplify_m: thin each line (Douglas-Peucker), keeping ends and junctions, default 0; one undoable edit: the reply lists the layers made, the features skipped and why, and the attributes nothing used), reload (read every guide mesh, heightmap and reference picture again from disk; a file overwritten since is read again by the next evaluation without this too)."""
    a = dict(args or {})
    _one_of(action, ("info", "list", "new", "open", "save", "world", "snapshot", "snapshots", "restore", "compare", "reload", "import"), "action")
    if action in ("snapshot", "restore", "compare"):
        _need(a, "label")
    if action == "snapshot":
        return {"ok": True, **session.take(eng, a["label"])}
    if action == "reload":
        eng.reload_files()
        return {"ok": True, "reloaded": OF.paths_of(eng.project)}
    if action == "import":
        _need(a, "path")
        return invoke(GI.import_geojson, eng, reason=reason, **a)
    if action == "snapshots":
        return {"snapshots": session.listing(eng), "folder": str(session.snapshot_dir(eng))}
    if action == "restore":
        return _ok(session.restore(eng, a["label"], reason), restored=a["label"])
    if action == "compare":
        return session.compare(eng, a["label"], a.get("other"))
    if action == "info":
        return {**PO.project_info(eng), "finishing": PO.gully_info(eng), "unsaved_changes": eng.unsaved}
    if action == "list":
        return PO.list_projects(eng)
    if action == "new":
        return invoke(PO.new_project, eng, **a)
    if action == "open":
        _need(a, "path")
        return invoke(PO.open_project, eng, path=a["path"])
    if action == "save":
        return invoke(PO.save_project, eng, **a)
    if not ({"changes", "soaring"} & set(a)):
        raise ModelError("action 'world' needs args.changes (world fields) and/or args.soaring (soaring config)")
    n0 = len(eng.history)
    with eng.batch("project", reason):
        out = {}
        if "changes" in a:
            out["world"] = invoke(PO.set_world, eng, changes=a["changes"], reason=reason)
        if "soaring" in a:
            out["soaring"] = invoke(SR.set_soaring_config, eng, changes=a["soaring"], reason=reason)
    return {"ok": True, **out, **_stamp(eng, n0)}


@tool("read")
def schema(eng: Engine, type: str | None = None, field: str | None = None, guide: str | bool | None = None):
    """The vocabulary of the document. No arguments: everything (the editor builds its forms from it). type: a layer type, or world, world.detail, fills, profiles. For a layer type: a compact table of every field (type, default, units, range, allowed values, one line of meaning) plus its item lists and the tools that act on it. field: one field in full (meaning, units, range, every allowed value with its meaning, related fields). Names inside world.detail, fills and profiles are dotted: noise.octaves, mountain.rise_m. guide: true (or an empty string) lists the guides, one line each; a name returns that guide: short prose with exact, tested tool calls."""
    if guide is not None and guide is not False:
        if type is not None or field is not None:
            raise ModelError("guide is asked for on its own: schema(guide=true) lists the guides, schema(guide='<name>') returns one")
        return GD.guide_text(None if guide in (True, "", "index") else str(guide))
    full = SCH.schema_document(eng)
    if type is None:
        return full
    if type in SCH.DOC_TOPICS:
        return SCH.topic_table(type) if field is None else SCH.topic_field(type, field)

    t = registry.get(type)
    d = default_layer(type)
    d["name"] = d["name"] or f"new {type}"
    try:
        d = normalise_layer(d)
    except ModelError as e:
        d = {**d, "_note": f"defaults do not validate on their own: {e}"}
    docs = SCH.layer_field_docs(type, d)
    nested = SCH.nested_fields(type, d)
    if field is not None and "." in field:
        if field not in nested:
            raise ModelError(f"a {type} layer has no setting {field!r}; settings inside its object fields: {sorted(nested)}")
        dflt, meta = nested[field]
        return {"type": type, **SCH._entry(field, dflt, meta)}
    if field is not None:
        if field not in docs:
            raise ModelError(f"a {type} layer has no field {field!r}; fields: {sorted(docs)}")
        return {"type": type, **docs[field]}
    items = {name: {"id_prefix": il.prefix, "fields": il.fields, "can": [op for op in ("add", "update", "remove") if getattr(il, op) is not None]} for name, il in t.items.items()}
    acts = [f"{op} {name}" for name, il in t.items.items() for op in ("add_item", "update_item", "remove_item") if getattr(il, op.split("_")[0]) is not None] + _ACTS.get(type, [])
    if t.graph is not None:
        acts.append("edit_graph connect / disconnect / split")
    extra = {"examples": FD.EXAMPLES[type]} if type in FD.EXAMPLES else {}
    return {"type": type, "summary": FD.SUMMARIES.get(type, ""), **extra, "evaluated": t.evaluate is not None, "fields": {k: SCH._row(e) for k, e in docs.items()}, "nested": {k: SCH._row(SCH._entry(k, dd, m)) for k, (dd, m) in nested.items() if not isinstance(dd, dict)}, "defaults": d, "lists": [k for k, v in d.items() if isinstance(v, list)], "items": items, "acts_through": acts,
            "more": f"schema('{type}', '<field>') gives one field in full"}


_ACTS = {  # what acts on a type besides its registered item lists and node graph (those come from the registry)
    "network": ["edit_graph reverse / snap / extend_to_sea", "sample at=river_profile"],
    "ridge": ["generate kind=ridge_spurs", "sample at=ridge_profile"],
    "line": ["sample at=layer_profile"],
    "dunes": ["generate kind=dune_crests", "sample at=crest_profile"],
    "zone": ["update_layer (edges, anchors, foot, blend, outlet)", "derive_shape", "weld"],
    "island": ["update_layer (coast edges)"],
    "paint": ["update_layer rule"],
    "partition": ["derive_shape op=from_cell"],
    "mesh": ["align", "generate kind=traced_edges", "sample at=mesh_heights|mesh_profile"],
    "reference": ["align op=solve_camera", "generate kind=rectify|reference_edge_snap", "derive_shape op=from_picture", "render view=camera|picture"],
}


@tool("read", kinds={"list": "read", "diff": "read", "undo": "edit", "redo": "edit", "replay": "edit"}, arg="action", default="list")
def history(eng: Engine, limit: int = 20, full: bool = False, layer: str | None = None, action: str = "list", id: str | None = None, a: str | None = None, b: str | None = None,
            path: str | None = None, epoch: int | None = None, upto: str | None = None, force: bool = False, reason: str | None = None, label: str | None = None):
    """The edit history. action: list (limit, full, layer: only edits that touched that layer), undo (id: one past edit; with layer, only that layer's part of it, the rest stays and is reported; or label: every edit that carries that label, together; force), redo (id of the undo to take back), replay (path, epoch, upto: rebuild from a history file), diff (a, b: 'current', a project path or 'history:<id>'). An undo is refused, naming the later edits in the way, when they touched the same fields."""
    _one_of(action, ("list", "undo", "redo", "replay", "diff"), "action")
    if action == "list":
        return eng.history_view(limit, full, layer)
    if action == "undo" and label is not None:
        if id is not None:
            raise ModelError("give id (one edit) or label (a group), not both")
        return session.undo_label(eng, label, force, reason)
    if action in ("undo", "redo"):
        if id is None:
            raise ModelError(f"action {action!r} needs id" + (" (the history id of the undo entry to take back)" if action == "redo" else " (or label, for a group)"))
        return {"ok": True, **eng.undo(id, reason, force, layer=layer if action == "undo" else None)}
    if action == "replay":
        return _ok(eng.replay(_resolve_path(eng, path, False) if path else eng.history_path, epoch, upto, reason))
    return session.diff_states(eng, a if a is not None else "current", b, lambda ref: _resolve_path(eng, ref))
