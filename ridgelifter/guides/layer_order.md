# Layer order and how layers combine
> The stack runs bottom to top and each layer reads the ground below it; why a change doesn't show, how to find the layer that won, and how ops and combine rules meet the ground.

Layers evaluate **bottom to top**. Each one reads the ground the layers below it made, then writes its own result over it: Land or Island first, then the big forms, then water and detail. When a change doesn't show, a layer above it is usually overwriting it.

```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8, "name": "guide_scratch", "preset": "inland"}}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "hill", "name": "Knoll", "points": [[512, 512]], "space": "m", "props": {"radius_m": 100, "height_m": 30}}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "zone", "name": "Plain", "space": "m", "points": [[300, 300], [724, 300], [724, 724], [300, 724]], "props": {"op": "set", "height_mode": "absolute", "height_m": 110, "edges": {"default": {"type": "smooth", "width_m": 60}}}}}
```

The Plain sets the ground to 110 m across its footprint, so the Knoll beneath it is gone. `check(kinds=["stack"])` explains order problems:

```json runnable
{"tool": "check", "args": {"kinds": ["stack"]}}
```
```expect
{"0.code": "W_STACK_COVERED", "0.layer": "Knoll"}
```

`sample(at="stack")` shows what happened at one point. For every layer that acted there it gives `before_m`, `after_m`, `change_m`, `rule` (how it combined), `target_m` and `alpha` (how strongly it applied), and the `winner`. Add `"all": true` to list every layer.

```json runnable
{"tool": "sample", "args": {"at": "stack", "args": {"x": 512, "y": 512, "space": "m"}}}
```
```expect
{"winner": "Plain", "height_m": {"approx": 110, "tol": 0.01}}
```

Move a layer with `update_layer` changes `above`, `below` or `to_index`. With the Plain below the Knoll, the hill stands 30 m above the plain:

```json runnable
{"tool": "update_layer", "args": {"layer": "Plain", "changes": {"below": "Knoll"}}}
```
```json runnable
{"tool": "sample", "args": {"at": "points", "args": {"points": [[512, 512], [650, 650]], "space": "m"}}}
```
```expect
{"0.height_m": {"approx": 140, "tol": 0.5}, "1.height_m": {"approx": 110, "tol": 0.5}}
```

To see which layer won everywhere, use `render(view="winner")`. To see how many footprints overlap, use `render(view="overlap")`.

## How a zone meets the ground

**`op`** is what the zone does (`schema("zone", "op")` has the exact meanings):

- `extrude`: raise;
- `inset`: lower;
- `set`: replace with a height;
- `flatten`: settle the ground toward its own smoothed shape;
- `mask_only`: a footprint other layers use.

**`height_mode`** is what `height_m` is measured from:

- `relative`: above the parent's ground (`relative_to`: `base` or `surface`);
- `under`: below it;
- `absolute`: metres above sea level.

**`combine`** is how the result meets the ground below:

- `over`: replace;
- `max`: keep the higher;
- `min`: keep the lower;
- `add`.

null uses the op's default: `max` for extrude, `min` for inset, `over` for set and flatten.

**`set` replaces everything inside the outline, detail included.** It is the blunt tool. For a gentler change:

- **`pull`** moves the ground toward `height_m` by `strength` (0..1) and keeps everything finer than `keep_detail_m` as it was: a plateau that keeps its rocks, a half-flattened basin;
- `flatten` with `strength` below 1 settles the ground part of the way toward its own smoothed shape (`smooth_radius_m`); it has no height of its own, so a `height_m` on it is ignored (`W_FIELD_IGNORED`);
- `extrude` or `inset` with `combine: "max"` or `"min"` only cuts what sticks out;
- a Base layer's area operations (`raise`, `lower`, `flatten`, `smooth`, each with a feather) work on a coarse grid and keep the finer detail of the layers below.

Here the Plain pulls halfway toward 110 m and keeps detail finer than 80 m:

```json runnable
{"tool": "update_layer", "args": {"layer": "Plain", "changes": {"op": "pull", "strength": 0.5, "keep_detail_m": 80}}}
```
```json runnable
{"tool": "sample", "args": {"at": "stack", "args": {"x": 650, "y": 650, "space": "m"}}}
```
```expect
{"layers.1.layer": "Plain", "layers.1.alpha": {"approx": 0.5, "tol": 0.01}, "height_m": {"gt": 112, "lt": 128}}
```

Hills use the same idea: a hill's `height_m` is relative to the ground under its centre by default, and it combines with `max`.
