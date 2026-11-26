# Changelog

What changed in each version, in plain terms. The newest is first. Version numbers are the same everywhere you see one (the editor's About box, `project(action="info")`, each export's `metadata.json` and each project file).

## 0.8.0

**Roads**
- A path can have **named routes**: a route is an ordered list of a path's nodes, with a name. Names show in warnings, in the layer profile and in exported lines.
- A path node can be **pinned or capped in height**: `surface_m` fixes it, `min_m` and `max_m` bound it. The road is graded between pins within its `max_grade`; if two pins cannot be joined, the pins are kept and a warning says how steep the road would have to be.
- Roads can **meet a deck** (the road's end lies on the deck's top) or **pass under** one (keeping a clearance below its underside).
- **GeoJSON in and out**: `project(action="import")` turns a GeoJSON file (real roads, outlines, notes) into path layers, zones or markup, in metres or longitude and latitude (set `world.geo_origin`). An export can write `lines.geojson` in either frame (`crs`).

**Decks**
- A new **deck** layer: a virtual bridge, platform or building, as a slab (an outline with a flat, tilted or per-point top and a thickness) or a model file (OBJ, GLB, FBX). It is never exported. The terrain is checked against it: ground through the deck, too little room under it, and a gap where it should meet the ground. `check(kinds=["decks"])` reports the numbers and `render(highlight="decks")` paints the cells that fail. The editor draws decks hatched in 2D and as a solid shape in 3D, with a Deck tool and a properties panel.

**Close-up views**
- `render(view="3d")` now shows **markup** on the terrain (turn it off with `markup: false`).
- Looking closely at a small area, the 3D render and the editor draw it on a **finer grid** (about 1 m cells, or the finest the memory budget allows) and say the cell size. The editor shows a cell-size badge in both views and has a "fine detail" switch in 3D and a "Detail" switch in 2D. A close look evaluates the whole map on that finer grid, so on a big map it is held to the memory budget (3 GB; `RIDGELIFTER_DETAIL_GB` changes it).
- The 2D view now zooms in far enough for this on any map size.

**Release**
- Your data now lives in `Documents\RidgeLifter` by default (made on first run). `data_root.txt` or `RIDGELIFTER_ROOT` still override it. `export_dirs.txt` is in the data folder (the old one beside the code is still read).
- `setup.bat` makes a private environment, installs the packages and writes `mcp_config.json` for an AI agent. `RidgeLifter.bat` uses that environment when it exists.
- The README is short; the guide for people is the agent itself: ask it to explain RidgeLifter (the `explain_ridgelifter` prompt, from the `overview` guide).
- The editor shows an About box with the version. An internal error now shows "Something went wrong", where the log file is, and a "Copy details" button (no project content in it).
- Tests run on GitHub on every push (Windows): the fast tests and the editor build.

## 0.7.x

See the design notes of each phase (kept outside this repository). From 0.8.0 this file is the record.
