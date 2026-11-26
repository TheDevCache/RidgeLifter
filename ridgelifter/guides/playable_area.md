# The playable area: border and map edge
> Flatten or fade a strip round the map edge (outside the playable area), on any map; or the Land layer's own edge.

## A border on any map

`world.border` runs in the finishing pass, **after** erosion, so erosion can't carve it again. It has four fields:

- `width_m`: the strip's width (0 = off);
- `mode`: `flatten` holds the strip at one height; `fade` blends the ground down to it;
- `height_m`: the strip's height (null = the strip's mean);
- `feather_m`: the blend into the map inside.

```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8, "name": "guide_scratch", "preset": "inland"}}}
```
```json runnable
{"tool": "project", "args": {"action": "world", "args": {"changes": {"border": {"width_m": 64, "mode": "flatten", "feather_m": 32}}}}}
```
```expect
{"ok": true, "@world.border.width_m": 64}
```

The border is part of the **finished** ground, so look at it with `final: true` (the composition without the finishing pass doesn't show it):

```json runnable
{"tool": "sample", "args": {"at": "points", "args": {"points": [[10, 500], [500, 10]], "space": "m", "final": true}}}
```
```expect
{"0.slope_deg": {"lt": 0.5}, "1.slope_deg": {"lt": 0.5}}
```

## The Land layer's edge

A Land layer has its own `edge`, applied to the noise ground only:

- `open`: noise runs off the map;
- `fade`: falls to `edge_height_m` over `edge_m`;
- `sea`: drops to `edge_depth_m` below the sea.

Use it to shape the ground toward the edge, and `world.border` for a strip that must be flat whatever lies on top.

```json runnable
{"tool": "update_layer", "args": {"layer": "Land", "changes": {"edge": "fade", "edge_m": 200, "edge_height_m": 20}}}
```
```expect
{"ok": true, "@layers.0.edge": "fade"}
```
