# Working safely
> Labels and undo by group, snapshots, batches (atomic, dry runs, jobs), variants, and what to ask the person before doing.

Every edit is one history entry, and replay rebuilds a project from them. Four habits keep a long session recoverable:

1. Label edits that belong together.
2. Take a snapshot before a risky change.
3. Put edits that must land together in one batch.
4. Try alternatives as variants before committing.

```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8, "name": "guide_scratch", "preset": "inland"}}}
```

## Snapshots

A snapshot is a named copy of the project. It is never overwritten, so pick a new label each time. `restore` brings it back as one undoable step, and `compare` lists what differs.

```json runnable
{"tool": "project", "args": {"action": "snapshot", "args": {"label": "before_hills"}}}
```
```expect
{"ok": true, "snapshot": "before_hills"}
```

## Batches and labels

`batch` runs several edits as **one** step: one history entry, one re-evaluation, and if any op fails nothing changes (the error names the op's index). The reply is a summary; `detail: "ops"` adds a line per op. A batch of over 50 ops, or one estimated at over 20 s, runs as a job (guide `export` shows how to follow one).

`label` can go on any edit or batch. `history(action="undo", label=...)` takes back every edit with that label together, newest first. It refuses as a whole if a later edit outside the group changed the same fields.

```json runnable
{"tool": "batch", "args": {"label": "hills", "ops": [{"tool": "add_layer", "args": {"type": "hill", "name": "Hill A", "points": [[400, 700]], "space": "m", "props": {"radius_m": 120, "height_m": 30}}}, {"tool": "add_layer", "args": {"type": "hill", "name": "Hill B", "points": [[650, 250]], "space": "m", "props": {"radius_m": 100, "height_m": 25}}}]}}
```
```expect
{"ok": true, "ops": 2, "layers_changed": ["Hill A", "Hill B"]}
```
```json runnable
{"tool": "update_layer", "args": {"layer": "Hill A", "changes": {"height_m": 45}, "label": "hills"}}
```

**Ask before you commit:** `batch(dry_run=true)` reports what a batch would change without applying it:

- `changed_area_km2`, `max_change_m`;
- `changed_outside_footprints_km2`: ground changed outside the layers you touched, a sign of interference;
- `new_walls`, `new_slots`.

```json runnable
{"tool": "batch", "args": {"dry_run": true, "ops": [{"tool": "update_layer", "args": {"layer": "Hill B", "changes": {"radius_m": 300}}}]}}
```
```expect
{"layers": ["Hill B"], "changed_outside_footprints_km2": {"type": "number"}, "new_walls": {"type": "number"}}
```

**Any single edit** takes `dry_run: true` as well and gives the same report (what it compares, the area, `new_warnings`, `reached`) without applying it:

```json runnable
{"tool": "update_layer", "args": {"layer": "Hill A", "changes": {"height_m": 80}, "dry_run": true}}
```
```expect
{"compared": "composition", "layers": ["Hill A"], "@layers.1.height_m": 45}
```

Take the whole group back, and check against the snapshot:

```json runnable
{"tool": "history", "args": {"action": "undo", "label": "hills"}}
```
```expect
{"ok": true, "undone": {"len": 2}}
```
```json runnable
{"tool": "project", "args": {"action": "compare", "args": {"label": "before_hills"}}}
```
```expect
{"added": [], "removed": [], "changed": []}
```

`history(action="undo", id=..., layer=...)` takes back only one layer's part of an edit, and says what it left in place.

## Variants

`variants(action="run", variants=[{"name": ..., "ops": [...]}, ...])` renders alternatives side by side on one contact sheet **without changing the document**. Use it to choose between two or three settings, then make the chosen edit for real.

## Ask the person first

- Before deleting a layer, or replacing a generated network or crest set the person has edited.
- Before exporting into a folder that already holds an export.
- When a layer or area is locked (`lock(action="list")`): say so, don't unlock it. The agent can't remove the person's locks.
- Post what you are doing with `status(text=...)`: the person sees it in the editor's activity feed.
