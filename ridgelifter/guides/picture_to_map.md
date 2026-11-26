# A map from a picture
> Lay a picture under the map, match points to solve its camera, trace the coast, and compare the terrain through the picture's camera.

A **reference** layer holds a picture (`png`, `jpg`) under the map as a guide. It never changes the terrain. The picture can be straight down (a map or a satellite view) or an oblique photo. The MCP prompt `recreate_island_from_picture` walks the whole job; this guide gives the calls.

These calls are illustrative: they need a picture in the person's data folder.

## 1. Add the picture and match points

```json illustrative
{"tool": "add_layer", "args": {"type": "reference", "name": "Photo", "props": {"path": "references/island.jpg"}}}
```

A **pair** joins a pixel in the picture (`img`: x right, y down from the top-left) to the same place on the map (`at`, in `space`). Choose places that are easy to point at in both: headlands, river mouths, peaks, road junctions. Give a pair's `height_m` when the spot's real height is known (a summit); without it, the ground there is used.

```json illustrative
{"tool": "add_item", "args": {"layer": "Photo", "list_name": "pairs", "item": {"img": [412, 233], "at": [180, 760], "space": "m", "label": "north cape"}}}
```

Four pairs is the least for a straight-down picture (`model: "homography"`); an oblique photo needs six or more, spread over the picture and at different heights (`model: "pinhole"` solves the camera's position, direction and field of view). `auto` picks one from the pairs.

## 2. Solve the camera and check it

```json illustrative
{"tool": "align", "args": {"op": "solve_camera", "layer": "Photo"}}
```

The reply gives the error per pair in pixels. A pair far off the others is usually a mistake: switch it off with `update_item(path="pairs[p3]", value={"enabled": false})` and solve again.

`render(view="camera", args={"reference": "Photo", "base": "outlines", "overlay": 0.5})` draws the terrain through the solved camera over the picture. It warns when the fit error is over 15 px. Show it to the person: this is the clearest way to agree on what still differs.

## 3. Rectify and trace

`generate(kind="rectify", layer="Photo")` warps the picture into map metres and stores it on the layer. The reply gives the error at the pairs in metres. `render(view="picture", args={"reference": "Photo"})` shows the warped picture with a metre grid.

`derive_shape(op="from_picture", args={...})` traces outlines from the rectified picture:
- `preset: "land"` traces the coast; `water` and `sand` trace those;
- or give `samples` (points on the colour to follow) and a `tolerance`;
- `min_area_m2` drops specks, `smooth_m` rounds the outline.

```json illustrative
{"tool": "derive_shape", "args": {"op": "from_picture", "args": {"reference": "Photo", "preset": "land", "min_area_m2": 20000, "smooth_m": 30}}}
```

The reply proposes polygons with their areas; nothing is put into the terrain. Use the outline for the island (`update_layer(changes={"shape_points": ..., "shape_space": "m"})`) or for zones and paint.

## 4. Build and compare

Add the big forms (ridges, zones, hills), then water, then surface detail. After each group, render the camera view again and say what is still different. The picture guides layout and proportion; heights come from the person, or from the pairs' `height_m`.

**If the terrain moves** after rectifying (a big edit under the picture), `rectify` warns when features have shifted more than 5 m; run it again. Warped pictures from an oblique photo are only reliable where the ground was visible from the camera.
