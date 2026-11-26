# A dune field
> A Dunes layer: footprint, wind and size, generated crests, your own crests with heights per point, keeping them when you regenerate, and the warnings that matter.

A **Dunes** layer lays a sand body over its footprint and builds crest lines on it: a gentle windward back (`windward_deg`) and a slip face at the angle of repose (`slip_deg`). The crests are a node network you can edit. Dunes grow from their smallest to their full size over `grow_distance_m`, measured from the shore by default. They take these settings:

- **`height_m`:** `[height at the start, height at full size]`;
- **`generator.spacing_start_m` / `spacing_full_m`:** the crest spacing;
- **`depth_start_m` / `depth_full_m`:** the sand's thickness;
- **`wind_from`:** `onshore` (per stretch of coast) or a bearing in degrees;
- **`form`:** `crescent`, `linear` or `mixed`;
- **`datum: "centred"`:** the field rises above and falls below the ground instead of only adding sand (see `generate(kind="compensate")` for other layers).

`schema("dunes")` has every field.

```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8, "name": "guide_scratch"}}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "island", "name": "Isle", "space": "norm", "shape_kind": "spline", "points": [[0.15, 0.5], [0.3, 0.2], [0.65, 0.15], [0.85, 0.45], [0.75, 0.8], [0.45, 0.88], [0.2, 0.75]], "props": {"base_height_m": 6, "fill": {"type": "flat"}, "coast": {"default": {"shore_ramp_m": 100}}}}}
```

A small field near the south shore, scaled to this 1 km map. Real fields are kilometres across with crests 10 to 100 m tall.

```json runnable
{"tool": "add_layer", "args": {"type": "dunes", "name": "Dunes", "space": "norm", "points": [[0.2, 0.3], [0.6, 0.2], [0.75, 0.45], [0.45, 0.6], [0.2, 0.55]], "props": {"height_m": [2, 6], "grow_distance_m": 350, "depth_full_m": 8, "generator": {"spacing_start_m": 70, "spacing_full_m": 140}}}}
```
```json runnable
{"tool": "generate", "args": {"kind": "dune_crests", "layer": "Dunes"}}
```
```expect
{"ok": true, "generated.crests": {"gt": 0}}
```

## Your own crests

Trace a crest from a picture or by eye with `add_item` on the `crests` list. `heights` gives one height per point; null uses the size-gradient height. Hand-made nodes are marked as edited.

```json runnable
{"tool": "add_item", "args": {"layer": "Dunes", "list_name": "crests", "item": {"points": [[400, 520], [480, 500], [560, 520]], "space": "m", "heights": [3, 4, 3]}}}
```
```expect
{"ok": true, "nodes": ["c1", "c2", "c3"]}
```

The new crest was drawn across the generated ones, so two crests now stand too close for their height. This is an **info**-level warning, so ask for info:

```json runnable
{"tool": "check", "args": {"args": {"warnings": {"severity": "info"}}}}
```
```expect
{"0.code": "W_DUNE_TOO_TALL"}
```

Regenerate with `keep_edited: true`. Your crests stay and the generated ones are laid out around them. Use `mode: "gaps"` instead to add crests only where there are none.

```json runnable
{"tool": "generate", "args": {"kind": "dune_crests", "layer": "Dunes", "args": {"keep_edited": true}}}
```
```expect
{"ok": true, "kept_nodes": 3}
```
```json runnable
{"tool": "get_layer", "args": {"layer": "Dunes", "detail": "stats"}}
```
```expect
{"warnings": [], "steepest_slope_deg": {"lt": 33.5}}
```

`get_layer(detail="stats")` is the field's report: crest count and length, spacing, heights, sand depth, the steepest slope, the wind, and the field's own warnings. Change one crest node with `update_item(path="nodes[c2]", value={"height_m": 5})`. `absolute_m` pins a crest to an elevation.

## Things to watch

- **Footprints:** dunes need room. Crests near a footprint edge fade over `edge_fade_m`. Ground standing higher than `thin_over_m` above its surroundings stays bare (`W_DUNE_ERASED` says so).
- **The editing grid:** 7 m dunes don't show on a 12 m grid. Look at a window on a finer grid (guide `checking_quality`).
- **The other warnings:** `W_DUNE_TOO_TALL` means a crest is taller than `max_height_ratio` times its spacing; `steepest_slope_deg` above `slip_deg` means the slope limit didn't hold.
