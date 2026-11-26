# Roads and paths
> A path network cut and graded into the ground: width and grade, named routes, pinned and capped heights, GeoJSON in, and lines out for road splines in a game editor.

A road or track is a **network** layer with `kind: "path"`. Its points go in walking order. The engine cuts and fills the ground to a road surface no steeper than `max_grade` (rise per metre). A path's settings differ from a river's; `props.defaults` takes:

- `width_m`: the road's width;
- `bank_width_m`: the cut or fill slope either side;
- `max_grade`: 0.08 means 8 %;
- `mode`: `cut_fill`, `cut`, `fill` or `none`.

`surface` paints the road (for example `rock` or `sand`).

**Name every road.** `routes` lists the roads of a network, each with a `name` and its `nodes` in order (a route may run through junctions). The name appears in warnings, in `sample(at="layer_profile")` and in the exported lines, so the person can map each one back to their plan. A chain with no route is called `chain-<first node>`.

```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8, "name": "guide_scratch", "preset": "inland"}}}
```
```json runnable
{"tool": "update_layer", "args": {"layer": "Land", "changes": {"base_m": 60, "amplitude_m": 2}}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "network", "name": "Town roads", "space": "m", "points": [[100, 300], [500, 300], [900, 300]], "props": {"kind": "path", "defaults": {"width_m": 8, "max_grade": 0.08}, "routes": [{"name": "Main Street", "nodes": ["n1", "n2", "n3"]}]}}}
```
```expect
{"ok": true, "@layers.1.kind": "path", "@layers.1.routes.0.name": "Main Street"}
```

More roads join the same network:
- add a node with `add_item(list_name="nodes", item={"x": ..., "y": ..., "space": "m", "flows_from": "n3"})`, which links it after `n3`;
- name the road with `add_item(list_name="routes", item={"name": ..., "nodes": [...]})`.

A node can also override the defaults, for example `update_item(path="nodes[n2]", value={"props": {"width_m": 12}})`.

## Pinned and capped heights

A path node's `props` can fix or bound the road surface there:

- `surface_m`: the surface is exactly this height (a road that must meet a quay, a gate or a plaza);
- `min_m` / `max_m`: the surface stays at or above, or at or below, this height;
- `meets: {deck}` and `under: {deck, clearance_m}`: tie the road to a deck's top, or keep it clear below one (guide `decks`).

The road is graded between pins within `max_grade`. Main Street ends at a 75 m terrace:

```json runnable
{"tool": "update_item", "args": {"layer": "Town roads", "path": "nodes[n3]", "value": {"props": {"surface_m": 75}}}}
```
```json runnable
{"tool": "sample", "args": {"at": "points", "args": {"points": [[900, 300]], "space": "m"}}}
```
```expect
{"0.height_m": {"approx": 75, "tol": 1}}
```

When pins can't be joined within the grade, the pins are kept and the reply says how steep the road would have to be (`W_PATH_PIN_UNREACHABLE`, with the route and the nodes). Here the middle of the street is capped at 40 m, 35 m below the terrace only 400 m away (a grade of 0.087):

```json runnable
{"tool": "update_item", "args": {"layer": "Town roads", "path": "nodes[n2]", "value": {"props": {"max_m": 40}}}}
```
```expect
{"new_warnings.0.code": "W_PATH_PIN_UNREACHABLE", "new_warnings.0.message": {"contains": "Main Street"}}
```

The fixes are: move a pin, raise `max_grade`, or lengthen the road. `unset` takes a pin back off:

```json runnable
{"tool": "update_item", "args": {"layer": "Town roads", "path": "nodes[n2]", "value": {"unset": ["max_m"]}}}
```
```expect
{"resolved_warnings.0.code": "W_PATH_PIN_UNREACHABLE"}
```

Where the ground is steeper than `max_grade`, the road is held to it by deep cuts and fills. That raises `W_PATH_STEEP` with the route and a place, at **info** level, which `check()` leaves out unless asked: `check(args={"warnings": {"severity": "info"}})`. It also appears in the edit's `new_warnings`.

## As lines for a game editor

`export(lines=...)` also writes the course as polylines, so the game editor can make road splines that sit exactly on the exported ground:

- `lines=true` exports every network and line layer;
- a list of kinds exports only those (`path`, `river`, `canyon`, `valley`, `cliff`, `ridge`).

```json runnable
{"tool": "export", "args": {"out_dir": "out/guide_town", "background": false, "lines": ["path"]}}
```
```expect
{"ok": true, "files": {"contains": "lines.geojson"}}
```

Each file has one line per route (or per chain without a route):

- **`lines.json`:** gives `route`, `kind`, `layer` and `points` as `[x, y, z]`. The z is the finished surface in the export datum, and points are no further apart than one grid cell. It also gives `width_m` per point and, for a path, `surface_m` (the graded road height).
- **`lines.csv`:** the same, one row per point.
- **`lines.geojson`:** the same as GeoJSON. `crs: "lonlat"` writes longitude and latitude from `world.geo_origin`.

All three use the frame of `metadata.json` (guide `export`).

## GeoJSON in

`project(action="import")` turns a GeoJSON file under the data folder (or one the person picked) into layers in one undoable edit. Its arguments:

- **`as`:** `network` (LineStrings, each feature a route), `zones` (one zone per Polygon), `paint` or `markup`;
- **`kind`:** for a network, `path`, `river` or `canyon`;
- **`name_from`:** the attribute that names each feature;
- **`map`:** `{attribute: field}`, per feature;
- **`props`:** settings for every feature;
- **`frame`:** the coordinates: `m` (metres from the south-west corner), `norm`, or `lonlat` with `origin: [lon, lat]` of the map's south-west corner (stored as `world.geo_origin`).

The reply lists the layers made, any features skipped and why, and the attributes nothing used.

The roads exported above come back in as one network with their names:

```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8, "name": "guide_scratch", "preset": "inland"}}}
```
```json runnable
{"tool": "project", "args": {"action": "import", "args": {"path": "out/guide_town/lines.geojson", "as": "network", "kind": "path", "name": "Imported roads", "name_from": "route", "frame": "m", "simplify_m": 1}}}
```
```expect
{"ok": true, "made.0.routes": ["Main Street"], "made.0.nodes": {"lt": 20}, "skipped": []}
```

How the lines become a network:

- **Junctions:** only line ends and places where lines cross or touch are joined. `snap_tolerance_m` (default 5) is how close an end or a crossing must be to count. An end that stops at the side of another road within that distance makes a T-junction. Vertices along one line are never merged.
- **`simplify_m`:** every vertex of a line is a node unless `simplify_m` thins it. Vertices closer than this to the straight line are dropped, but never an end or a junction. The exported Main Street has a point every grid cell (299 nodes); it is straight, so with `simplify_m: 1` it comes back as its two ends. Use about a tenth of the road's width for real roads.
- **Shared nodes:** where two imported roads meet, the node keeps the first road's values.
- **Short lines:** a line shorter than the tolerance is skipped, and the reply says why.
