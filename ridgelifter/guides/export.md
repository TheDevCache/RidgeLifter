# Export for a game engine
> What the export writes, how to read the heights (metadata, datum, vertex samples, north-up), extra formats, tiles, a finer grid, and where files may go.

`export` bakes the **finished** ground (the layers plus the finishing pass: noise, erosion, water, the step cap, the border) and writes it to a folder. It runs as a background job by default. Pass `background: false` for a small map. For a big one, keep the default and follow the job:

```json illustrative
{"tool": "export", "args": {"out_dir": "out/my_map", "resolution": 4033}}
```
```json illustrative
{"tool": "job", "args": {"action": "status", "id": "<the job id from the reply>"}}
```

## What it writes

The PNG set:

- `heightmap.png`: 16-bit, the ground only (water is never in it);
- `water_surface.png`: the same encoding;
- the masks: `mask_slope`, `aspect`, `altitude`, `flow`, `coast`, `water`, `sand`, `cliff`;
- `mask_surface.png`: plain surface ids;
- `surface_color.png` and `preview_hillshade.png`;
- `project.rl.json`: the project at the time;
- `metadata.json`.

Extras:

- **`formats`:** `r16` (raw 16-bit, the PNG's values), `tiff32` (float32 metres), `obj` (a mesh of every `mesh_step`-th sample);
- **`maps`:** `splat`, `curvature`, `wetness`, for a texturing tool;
- **`lines`:** see guide `roads_and_paths`;
- **`tile_size`:** cuts tiles with shared edge samples into `tiles/` (an error lists the sizes that fit).

```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8, "name": "guide_scratch", "preset": "inland"}}}
```
```json runnable
{"tool": "export", "args": {"out_dir": "out/guide_scratch_export", "background": false, "formats": ["r16", "tiff32"], "datum": "lowest"}}
```
```expect
{"ok": true, "resolution": 129, "z_range_m.0": {"approx": 0, "tol": 0.001}, "files": {"contains": "heightmap.tif"}}
```

**Export each version to its own folder.** The reply's `files` lists what is in the folder, so files left by an earlier export to the same folder appear there too. The reply doesn't list `tiles/`.

## Reading the heights: metadata.json

Everything another engine needs is in `metadata.json`:

- **`heightmap_encoding.height_m`:** the formula, `z_min_m + value / 65535 * (z_max_m - z_min_m)`. The 16-bit PNG and `r16` are scaled to the map's own height range; `tiff32` holds metres directly.
- **Samples are vertices:** sample k sits at `k * metres_per_pixel`, so the map is `(resolution - 1) * metres_per_pixel` wide. A 1025-sample map at 1 m is 1024 m wide and matches a 1025-vertex terrain with no resampling.
- **Orientation:** row 0 is the **north** edge and columns run east, so the image is north-up. World y runs north from the south-west corner, so row r is at y = `extent - r * metres_per_pixel`.
- **`datum`:** what the heights are measured from:
  - `sea` (default): sea level;
  - `lowest`: the map's lowest point is 0;
  - a number: that height is 0.

  It applies to `tiff32`, `r16`, `obj` and the metadata's z values. `datum.offset_m` is what was subtracted.
- **Engine import numbers:** `ue_landscape_import` and `ue_mesh_terrain_import` for Unreal. `heightfield` gives the quality numbers (guide `checking_quality`).

## A finer grid for the final bake

Edit on a coarse grid; export at the full size with `resolution`. The extent is kept, so the same map comes out with more samples. 4033 takes a minute or more.

```json runnable
{"tool": "export", "args": {"out_dir": "out/guide_scratch_export_fine", "background": false, "resolution": 257, "tile_size": 65}}
```
```expect
{"ok": true, "resolution": 257}
```

## Where files may go

`out_dir` must be one of:

- under the generator's data folder (a relative path such as `out/my_map`);
- a folder the person picked in the editor;
- a folder **the person** listed in `export_dirs.txt`, next to `data_root.txt`.

Only the person edits that file. If an export is refused for its folder, ask the person to add the folder there; don't look for a way round it.
