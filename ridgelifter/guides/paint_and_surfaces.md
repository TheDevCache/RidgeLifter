# Paint and surfaces
> Surfaces (sand, grass, forest, rock, desert, snow), paint by rule (slope, height, aspect) or by area, which paint wins, and how to check a surface with numbers.

Every cell of the finished map has one surface:

- `sand`, `grass`, `forest`, `rock`, `desert` or `snow`;
- `water`, which comes from water and is never painted.

Without paint, the world's own rules decide (`world.detail.masks.surface`: for example `rock_slope_deg` and `sand_below_m`), and most land comes out `grass`. The export writes the surfaces as ids in `mask_surface.png` and as colours in `surface_color.png`; `metadata.json` lists the ids.

A **paint** layer sets a surface in one of two ways:

- **by rule**, over the whole map or inside a polygon, with `rule` taking `above_m`, `below_m`, `slope_min_deg`, `slope_max_deg`, `aspect_from_deg`, `aspect_to_deg`, plus `soft_m` and `soft_deg` for soft edges;
- **by area**, with `points` (a polygon) and `feather_m`, or with brush `strokes`.

**Paint layers stack like everything else: a higher one wins where both apply.**

```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8, "name": "guide_scratch", "preset": "inland"}}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "hill", "name": "Mesa", "points": [[512, 512]], "space": "m", "props": {"radius_m": 200, "height_m": 60, "profile": "mesa"}}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "paint", "name": "Desert floor", "props": {"surface": "desert", "rule": {"slope_max_deg": 25}}}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "paint", "name": "Rock on slopes", "props": {"surface": "rock", "rule": {"slope_min_deg": 25}}}}
```

**Check surfaces with numbers, not only with a picture.** `sample` gives `surface` per point, and `final: true` is what the export will contain. Here the mesa's flat top is desert, its flank is rock, and the plain is desert:

```json runnable
{"tool": "sample", "args": {"at": "points", "args": {"points": [[512, 512], [672, 512], [900, 900]], "space": "m", "final": true}}}
```
```expect
{"0.surface": "desert", "1.surface": "rock", "2.surface": "desert"}
```

Slopes are measured on the finished ground at the editing grid, so a rule's edge moves a little when you export on a finer grid. Use `soft_deg` (degrees) or `soft_m` (metres) for a soft change rather than a hard line.

A painted area, such as a sandy patch with a soft edge:

```json runnable
{"tool": "add_layer", "args": {"type": "paint", "name": "Sand patch", "space": "m", "points": [[750, 200], [950, 200], [950, 350], [750, 350]], "props": {"surface": "sand", "feather_m": 30}}}
```
```json runnable
{"tool": "sample", "args": {"at": "points", "args": {"points": [[850, 275]], "space": "m", "final": true}}}
```
```expect
{"0.surface": "sand"}
```

`render(view="surface")` shows the surface map, and `export(maps=["splat"])` writes one weight image per surface for a texturing tool. A paint layer also takes `noise_scale`, `erosion_scale` and `roughness_m`, which change the ground's finish under it, not only its colour.
