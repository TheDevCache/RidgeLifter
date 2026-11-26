# Start a map
> An island map or an inland map (no sea), the grid and the scale, and why a small island needs a short shore ramp.

The world has a **grid** (`resolution` samples along each side) and a **scale** (`metres_per_pixel`). The map is `(resolution - 1) * metres_per_pixel` metres square, and everything is stored in metres, so the grid can change later without moving anything. The calls below use a 129-sample grid at 8 m (a 1024 m map) so they run fast. For real work see "Grid and speed" at the end.

## An island map

`project(action="new")` starts an empty map with a sea. The first layer is the **Island**: its outline is the coast, `base_height_m` its plain height, `fill` its own relief (`schema("fills")`).

```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8, "name": "guide_scratch"}}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "island", "name": "Isle", "space": "norm", "shape_kind": "spline", "points": [[0.15, 0.5], [0.3, 0.2], [0.65, 0.15], [0.85, 0.45], [0.75, 0.8], [0.45, 0.88], [0.2, 0.75]], "props": {"base_height_m": 20, "fill": {"type": "dome", "rise_m": 60}}}}
```
```expect
{"ok": true, "summary": "added island 'Isle'"}
```

**A small island needs a short shore ramp.** The coast profile's `shore_ramp_m` (default 1200 m) is how far inland the ground takes to climb from the beach to the island's height. On an island narrower than about twice that, the whole island sits on the ramp and never reaches `base_height_m + rise_m`: this one peaks near 17 m instead of 80 m. The reply to `add_layer` says so (`W_ISLAND_ON_RAMP` in `new_warnings`). Shorten it to suit the island:

```json runnable
{"tool": "update_layer", "args": {"layer": "Isle", "changes": {"coast": {"default": {"shore_ramp_m": 150}}}}}
```
```json runnable
{"tool": "sample", "args": {"at": "points", "args": {"points": [[0.5, 0.5]], "space": "norm"}}}
```
```expect
{"0.height_m": {"approx": 80, "tol": 3}, "0.land": true}
```

Next steps: zones, hills and ridges on top (`schema()` lists every layer type), then water (guide `water`).

## An inland map (no sea)

For a valley, a desert or a tile of a larger world, use the `inland` preset: `world.sea` is false (land everywhere, no sea clamp, no coast mask, no island checks), `max_elevation_m` is 400, and one **Land** layer covers the map with noise ground. There is no Island layer.

```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8, "name": "guide_scratch", "preset": "inland"}}}
```
```expect
{"preset": "inland", "layers": ["Land"], "@world.sea": false, "@world.max_elevation_m": 400}
```

Shape the Land layer with its fields (`schema("land")`: `noise` fbm | ridged | billowy | cellular | warped, `base_m`, `amplitude_m`, `wavelength_m`). A quiet desert floor:

```json runnable
{"tool": "update_layer", "args": {"layer": "Land", "changes": {"base_m": 60, "amplitude_m": 8, "wavelength_m": 800}}}
```
```expect
{"ok": true}
```

Then add the features on top, as on an island. Positions always carry their `space` (guide `coordinates`):

```json runnable
{"tool": "add_layer", "args": {"type": "hill", "name": "Mesa", "points": [[512, 512]], "space": "m", "props": {"radius_m": 150, "height_m": 35, "profile": "mesa"}}}
```
```expect
{"ok": true, "@layers.1.center": {"approx": [512, 512], "tol": 0.01}}
```

## Grid and speed

Every edit re-evaluates the layers on the editing grid, so the grid sets how fast you can work. **Edit on a coarse grid and export on a fine one.**

- Edit at 1025 or less (a 4 km map at 4 m per sample is `resolution` 1025, `metres_per_pixel` 4). Above that, renders and checks slow down enough to time out.
- Look at detail without changing the grid: `render` and `sample` take `region` plus `resolution` (a finer grid for a window, guide `checking_quality`).
- Export at the full size: `export(resolution=4033)` keeps the extent and bakes at that grid (guide `export`).

To change the editing grid **and keep the map's size**, change both numbers together. Changing `resolution` alone changes the extent.

```json runnable
{"tool": "project", "args": {"action": "world", "args": {"changes": {"resolution": 257, "metres_per_pixel": 4}}}}
```
```json runnable
{"tool": "project", "args": {"action": "info"}}
```
```expect
{"extent_m": 1024.0, "world.resolution": 257}
```
