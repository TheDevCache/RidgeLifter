# Water: rivers and lakes
> A river from source to sea (nodes, width, depth, the river profile, mouths), and a lake (a zone flagged as water, its level, why it spills).

There is no automatic water: a river is a **network** layer you draw, and a lake is a **zone** flagged with `water`. Both are measured from the waterline: the channel is cut below the water, the bank rises above it, and the approach blends the bank into the ground.

Start with a small island (guide `start_a_map` explains the shore ramp):

```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8, "name": "guide_scratch"}}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "island", "name": "Isle", "space": "norm", "shape_kind": "spline", "points": [[0.15, 0.5], [0.3, 0.2], [0.65, 0.15], [0.85, 0.45], [0.75, 0.8], [0.45, 0.88], [0.2, 0.75]], "props": {"base_height_m": 20, "fill": {"type": "dome", "rise_m": 60}, "coast": {"default": {"shore_ramp_m": 150}}}}}
```

## A river to the sea

Give the points **in flow order, source first**. The last point should sit on the coast or in the sea; `edit_graph(op="extend_to_sea", node=...)` carries a river end to the nearest sea if it stops short. The points become nodes `n1`, `n2`, ... joined in order. `props.defaults` holds the settings every node inherits:

- `channel_width_m`, `depth_m`: the channel below the water;
- `bank_width_m`, `bank_height_m`: the bank above the water;
- `approach_width_m`: the blend into the ground.

```json runnable
{"tool": "add_layer", "args": {"type": "network", "name": "River", "space": "norm", "points": [[0.5, 0.42], [0.55, 0.34], [0.5, 0.25], [0.48, 0.1]], "props": {"kind": "river", "defaults": {"channel_width_m": 16, "depth_m": 3, "bank_width_m": 10}}}}
```
```expect
{"ok": true, "@layers.1.links": [["n1", "n2"], ["n2", "n3"], ["n3", "n4"]]}
```

**Check the river with its profile, not only a picture.** `sample(at="river_profile")` lists per link the water, the bed and the ground along the course (`columns` names them). It also lists:

- the waterfalls;
- the forced cuts (where the water had to be cut deep into rising ground);
- the mouths, with what each one ends in.

`monotone: false` on a link means the water runs uphill there.

```json runnable
{"tool": "sample", "args": {"at": "river_profile", "args": {"layer": "River"}}}
```
```expect
{"mouths.0.ends_in": "sea", "links.0.monotone": true, "forced_cuts": []}
```

Change one node with its id path; the other nodes keep the defaults. A wider, deeper lower course:

```json runnable
{"tool": "update_item", "args": {"layer": "River", "path": "nodes[n3]", "value": {"props": {"channel_width_m": 24, "depth_m": 4}}}}
```
```expect
{"ok": true, "@layers.1.nodes.2.channel_width_m": 24}
```

`update_item(path="nodes[n3]", value={"unset": ["channel_width_m"]})` puts a node back on the layer default. `schema("network")` lists every per-node setting under `items.nodes.fields.props`. Two of them:

- `water_m` pins the water height at a node;
- `drop_m` makes a waterfall there.

**After any waterfall or pinned level, re-read the profile** (`sample(at="river_profile", args={"layer": ..., "link": 2})` reads one link). The edit's reply already lists the fall as `W_WATERFALL` in `new_warnings`.

## A lake

A lake is a zone with `water` set (a hollow without it stays dry). The outline is the waterline, and the basin is cut from the water level down (`shelf_depth_m`, `max_depth_m`...); the zone's own `op`, `height_m`, `height_mode` and `edges` are not used (setting one gives `W_FIELD_IGNORED`). `water.level` is one of:

- `fill`: the water stands at the lowest ground around the outline, so it never spills;
- `absolute`: at `level_m` metres;
- `outlet`: at the lowest water among the river nodes in `outlets: [{layer, node}, ...]` (`outlet: {layer, node}` is the one-item shorthand), so the lake drains into that river. The river may sit above or below the lake in the stack. With level `fill`, the channel and banks of a river listed in `outlets` are not counted as the lowest ground, so an outlet is not mistaken for a spill.

```json runnable
{"tool": "add_layer", "args": {"type": "zone", "name": "Lake", "space": "norm", "shape_kind": "spline", "points": [[0.43, 0.60], [0.57, 0.60], [0.57, 0.72], [0.43, 0.72]], "props": {"water": {"kind": "lake", "level": "outlet", "outlet": {"layer": "River", "node": "n1"}}}}}
```

Read the warnings after adding water. Here the river's source is near the top of the dome, and the ground falls away north of the lake, so a lake held at the river's level would spill. The warning says where:

```json runnable
{"tool": "check", "args": {}}
```
```expect
{"0.code": "W_LAKE_SPILLS", "0.layer": "Lake"}
```

There are three fixes: lower the level; raise the rim where it spills (a zone or Base operation there); or let the lake find its own level with `fill`:

```json runnable
{"tool": "update_layer", "args": {"layer": "Lake", "changes": {"water": {"kind": "lake", "level": "fill"}}}}
```
```json runnable
{"tool": "check", "args": {}}
```
```expect
{"0": {"absent": true}}
```

**The lake's surface is flat, so draw its outline along a contour.** `render(contours_m=2)` shows contours. An outline that crosses steep ground leaves a high wall on the uphill side, where the basin is cut down to the water.

A lake that should feed a river needs a basin whose rim is above the river's water at that node: draw it in a hollow (an `inset` zone or a Base `lower` operation first), then use `level: "outlet"`.

Where water and ground disagree, `sample(at="stack", args={"x": ..., "y": ..., "space": "m"})` lists which layers made the ground there.
