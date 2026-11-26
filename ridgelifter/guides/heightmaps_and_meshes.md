# Bring in a heightmap, DEM or mesh
> A heightmap or DEM as the whole ground or as a stamp, a 3D model as a guide, the height scale each file needs, and placing and levelling a mesh.

Outside heights come in through a **guide** layer (type `mesh`). A guide is never terrain by itself: it is rasterised from above and read by other layers. To make it ground, put a **Relief** layer on it:

- `band: "full"`, `mode: "set"`: the guide's heights replace the ground under the relief's mask (the whole map as a base);
- `mode: "add"` with `band` `detail`, `broad` or `bandpass`: only part of its shape is added (detail from a mesh, say);
- `placements`: the same source stamped at several places, turned and scaled.

Files must be under the generator's data folder (a relative path such as `references/dem.png`).

## The height scale each file needs

| File | `kind` | Heights |
|---|---|---|
| `.tif` float32 (a DEM, or this tool's own `tiff32` export) | heightmap | already metres: set `z_scale` to 1 with `align(op="mesh", args={"z_scale": 1})` (otherwise it is scaled again) |
| `.png` 16-bit or 8-bit, `.npy` | heightmap | no unit: give `z_min_m` and `z_max_m` (what black and white are in metres; this tool's own `heightmap.png` has them in its `metadata.json`) |
| `.obj`, `.glb` / `.gltf`, `.fbx` (binary 7.x) | inferred | the model's units times `units_m` (FBX is usually centimetres: `units_m` 0.01); `up` names the source's up axis |

For a heightmap, `units_m` is metres per pixel.

## A heightmap as the whole ground

Here a map exports itself as a float TIFF, and a second map takes that file as its ground. Any DEM works the same way.

```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8, "name": "guide_scratch", "preset": "inland"}}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "hill", "name": "Crater rim", "points": [[512, 512]], "space": "m", "props": {"radius_m": 250, "height_m": 50}}}
```
```json runnable
{"tool": "export", "args": {"out_dir": "out/guide_hm_source", "background": false, "formats": ["tiff32"]}}
```
```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8, "name": "guide_scratch", "preset": "inland"}}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "mesh", "name": "dem", "props": {"path": "out/guide_hm_source/heightmap.tif", "units_m": 8}}}
```
```expect
{"ok": true, "kind": "heightmap"}
```
```json runnable
{"tool": "align", "args": {"op": "mesh", "layer": "dem", "args": {"z_scale": 1}}}
```
```expect
{"ok": true, "mesh_peak_m": {"lt": 500}}
```

`mesh_peak_m` is the guide's highest point as the engine reads it. **Check it after every import.** A float TIFF is read as metres (`z_scale` 1) already, so this call changes nothing here; a PNG with the wrong `z_min_m` / `z_max_m`, or a mesh in the wrong `units_m`, shows up as a peak far from what you expect.

The relief's mask runs a little **past** the map edge (-0.02 to 1.02), because a sample on the edge itself is only half inside a polygon that stops there:

```json runnable
{"tool": "add_layer", "args": {"type": "relief", "name": "dem as ground", "space": "norm", "points": [[-0.02, -0.02], [1.02, -0.02], [1.02, 1.02], [-0.02, 1.02]], "props": {"mesh": "dem", "band": "full", "mode": "set", "feather_m": 0, "clip_to_island": false}}}
```
```json runnable
{"tool": "sample", "args": {"at": "points", "args": {"points": [[512, 512], [200, 800]], "space": "m"}}}
```
```expect
{"0.height_m": {"approx": 178.0, "tol": 1.0}, "1.height_m": {"approx": 128.8, "tol": 1.0}}
```

A 16-bit PNG instead (the numbers come from the source's `metadata.json`):

```json illustrative
{"tool": "add_layer", "args": {"type": "mesh", "name": "dem", "props": {"path": "references/dem.png", "units_m": 8, "z_min_m": 110.42, "z_max_m": 178.48}}}
```

## A stamp

Give the relief `placements`: `x`, `y` in metres, `rotation_deg`, `scale`. The source is drawn there, and the mask still limits where it shows. Add more with `add_item(list_name="placements")`. `schema("relief")` has a worked example.

## A 3D model as a guide

Import the model as a mesh guide. Then place it with `align(op="mesh", args={...})`:

- `scale` or `island_length_m`;
- `rotation_deg`;
- `offset`;
- `known_height_m`;
- `z_scale`.

A model that sits tilted can be levelled three ways:

- `align(op="level_base", layer=...)` fits a plane to the model's downward-facing underside and cancels it (the reply says, for example, "levelled 23.1°, residual 0.4°");
- `align(op="level_coast", layer=...)` levels it to where it meets sea level, for a model with no clean base;
- `place.tilt` takes a plane off it by hand (rise per metre east and north).

Read `get_layer(detail="stats")` after each step: it gives the guide's bounds, centre and peak, and `nudge_to_build_m`, the offset to the build's own land. Use the model's broad shape (`band: broad`) or its detail (`detail`, `bandpass` against facets). Don't copy a rough model one to one: treat it as a guide, not a target.
