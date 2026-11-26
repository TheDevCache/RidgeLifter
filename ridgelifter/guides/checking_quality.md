# Checking quality
> The warnings, the heightfield report for game terrain (steps, spikes, notches), finding which layer made a bad spot, and looking at detail the editing grid can't show.

## Warnings

**Every edit's reply says what it changed in the warnings:**

- `new_warnings`: warnings this edit caused;
- `resolved_warnings`: warnings it cleared;
- `reached`: other layers whose own result changed because of it, with how much and where.

Read them before the next edit; they point at the cause while it is still the last thing you did.


`check()` lists the current warnings. Each has a `code`, a `severity`, the `layer` and a place (`x_m`, `y_m`). **It leaves out info-level codes** such as `W_PATH_STEEP`, `W_WATERFALL` and `W_ZONE_PAST_COAST`. Ask for them with `check(args={"warnings": {"severity": "info"}})`, or filter by `layer` or `code`. Read the warnings after every group of edits: they name the place and usually the fix.

## The heightfield report

Game terrain breaks on single bad cells: a spike or a wall can break pathing and collision. `check(kinds=["heightfield"])` measures the **finished** ground (after erosion and the finishing pass) as the game engine will draw it:

- `max_step_m` and `max_step_deg`: the largest step between neighbouring samples;
- `steeper_than`: the number of cells steeper than 80° and 85°;
- `spikes` and `notches`: one-cell bumps and pits, counted over 10, 20 and 40 m;
- the worst places of each, with `x_m`, `y_m`;
- `finish_pass`: what the finishing pass's step cap already moved.

Below, a road runs to the map edge on an inland map whose ground fades down toward the edge:

```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8, "name": "guide_scratch", "preset": "inland"}}}
```
```json runnable
{"tool": "update_layer", "args": {"layer": "Land", "changes": {"amplitude_m": 40, "edge": "fade", "edge_m": 200, "edge_height_m": 20}}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "network", "name": "Road", "space": "m", "points": [[100, 150], [400, 420], [700, 450], [930, 800]], "props": {"kind": "path", "defaults": {"width_m": 8, "max_grade": 0.08}}}}
```
```json runnable
{"tool": "check", "args": {"kinds": ["heightfield"], "args": {"heightfield": {"worst": 2}}}}
```
```expect
{"max_step_m": {"gt": 30}, "worst_steps.0.x_m": {"approx": 940, "tol": 16}, "worst_steps.0.y_m": {"approx": 800, "tol": 16}}
```

A step of about 40 m sits at the road's last node. **Find out which layer made it:** `sample(at="stack")` lists every layer that changed the ground at a point, with the height before and after each one and the `winner` (the last layer to change it). The stack is the composition, before the finishing pass.

```json runnable
{"tool": "sample", "args": {"at": "stack", "args": {"x": 944, "y": 800, "space": "m"}}}
```
```expect
{"winner": "Road"}
```

The road is graded (`cut_fill`, at most 8 %), so near the edge it stays on an embankment while the ground beside it fades away, leaving a wall. Fix the cause: move both road ends out of the 200 m fade, then measure again.

```json runnable
{"tool": "update_item", "args": {"layer": "Road", "path": "nodes[n4]", "space": "m", "value": {"x": 800, "y": 680}}}
```
```json runnable
{"tool": "update_item", "args": {"layer": "Road", "path": "nodes[n1]", "space": "m", "value": {"x": 260, "y": 260}}}
```
```json runnable
{"tool": "check", "args": {"kinds": ["heightfield"]}}
```
```expect
{"max_step_m": {"lt": 15}}
```

Other fixes for the same kind of wall are a steeper `max_grade`, `mode: "cut"` (the road only cuts, never builds up), or a wider `bank_width_m`.

## Detail the editing grid can't show

The editing grid hides features smaller than a few cells (7 m dunes, narrow gullies, a one-cell spike on a 4 m grid). Look at a window on a finer grid instead of changing the whole map:

- `render(region=[x0, y0, x1, y1], space="m", resolution=1025)`: `resolution` is a number of samples for the whole map, or `"export"`.
- `sample(at="points", args={..., "final": true}, resolution=...)` does the same for numbers.

The first such look evaluates the map once on that grid; later windows reuse it. `final: true` includes the finishing pass, which is what the export will contain.

```json illustrative
{"tool": "render", "args": {"view": "hillshade", "region": [600, 600, 1000, 1000], "space": "m", "resolution": 513, "final": true}}
```
