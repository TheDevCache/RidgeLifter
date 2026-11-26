# What RidgeLifter is and what it can do
> Read this when the person asks what RidgeLifter is, what it can do, or how to start: it explains the program, how the person and you share the work, every capability with the guide that covers it, and the limits.

RidgeLifter is a terrain generator for games, made for soaring and flying games but useful for any game terrain. A map is a **stack of layers**: an island or a plain of procedural ground, hills, ridges, zones, rivers and lakes, dunes, roads, painted surfaces, and imported heightmaps or meshes. The finished ground is exported as heightmaps, masks and lines for a game engine (Unreal, Unity or any engine that reads raw heights).

**It is driven by an AI agent (you), not used alone by the person.**
- The person tells you what they want, in words or with a picture, a model or a plan.
- You build it with the tools and explain what you did.
- The editor in their browser (http://127.0.0.1:8765) shows the map in 2D and 3D, live, while you work.
- In the editor, the person can look, make small edits, undo, and leave you notes on the map.
- Every edit, yours or theirs, lands in the same project, can be undone, and shows in the editor within a second.

## How to explain it to the person

Start short, then follow their interest. A good first answer covers:

1. **What it makes:** game terrain as heightmaps, built from layers they can describe in plain words ("a volcanic island with a river down the east side and dunes on the south beach").
2. **How you work together:**
   - they describe the map, or give you a picture, a 3D model, a DEM or a road plan;
   - you build it in steps and show renders;
   - they watch in the editor and correct you;
   - nothing is final until they export.
3. **What they can ask for:** the capabilities below, in their own terms.
4. **Ask for:**
   - their game engine;
   - the map's size in kilometres and the detail they need (metres per sample);
   - what they are starting from: nothing, a picture, a model, a heightmap, or real-world roads.

Offer a short tour if they're new: make a small map with them (guide `start_a_map`), show a 3D render, and export it.

## Capabilities, and where each is explained

Read the named guide (`schema(guide="<name>")`) before using a capability for the first time. `schema(type="<layer type>")` gives every field of a layer type, with ranges and worked examples.

| The person wants… | What you use | Guide |
|---|---|---|
| A new map: an island, or inland ground with no sea | `project(action="new", args={preset: "island" \| "inland"})`, Island or Land layer | `start_a_map` |
| Mountains, plateaus, basins, valleys, cliffs | `zone` (raise, cut, set, pull toward a height, flatten), `ridge` (crest lines with spurs), `hill` (cone, dome, mesa…), `line` (valley and cliff lines), `spots` (pin a height) | `layer_order` |
| Rivers, canyons and lakes | `network` (kind river or canyon), a `zone` with `water` (a lake); waterfalls, outlets | `water` |
| Roads and paths, with names, graded to a maximum slope, pinned to heights | `network` (kind path), `routes`, node `surface_m` / `min_m` / `max_m` / `meets` / `under` | `roads_and_paths` |
| Real roads or outlines from a GIS file | `project(action="import")` with GeoJSON, in metres or longitude and latitude | `roads_and_paths` |
| Bridges, platforms or buildings to check the ground against | `deck` (a virtual slab or placed model, never exported), `check(kinds=["decks"])` | `decks` |
| Dune fields | `dunes`, `generate(kind="dune_crests")` | `dunes` |
| Rock, sand, grass, snow… where they belong | `paint` (by area, by slope, height and aspect) | `paint_and_surfaces` |
| A map from a picture | `reference` layer, camera solve, `generate(kind="rectify")`, `derive_shape(op="from_picture")`, `render(view="camera")` | `picture_to_map`; the MCP prompt `recreate_island_from_picture` |
| A map from a heightmap, DEM or 3D model | `mesh` guide layer + `relief` (as the whole ground, as detail, or stamped) | `heightmaps_and_meshes` |
| Flat border strips outside the playable area | `world.border`, the Land layer's `edge` | `playable_area` |
| To know the map works in game | `check` (warnings, heightfield steps and spikes, stack order, decks, soaring lift in 8 wind directions), `sample` (numbers at points, along lines, layer by layer) | `checking_quality` |
| Files for the game engine | `export` (16-bit PNG, raw `.r16`, float TIFF, OBJ, tiles, masks, splat/curvature/wetness maps, lines as JSON/CSV/GeoJSON), a height datum, a finer export grid | `export` |
| To try things safely | labels and undo by group, snapshots, `batch` with `dry_run` (what an edit would change and break), `variants` (side-by-side alternatives) | `working_safely` |
| You to act on notes they left in the editor | `markup` (their pins and drawings); the MCP prompt `act_on_my_markup` | (this guide) |

Positions always carry their `space` (`m` or `norm`); read `coordinates` once.

## What the person does in the editor

Tell them this when they first open it.

**The views:**
- **2D, 3D and Split** in the top bar;
- **right-drag** (or middle-drag) pans, the **wheel** zooms, **F** fits the map;
- **left-drag** in 3D orbits, and left-drag with the Select tool moves a vertex or node;
- **Alt + hover** shows which layers made the ground at that point;
- the **?** button lists every control.

**Editing:**
- the layer list (left), the properties panel (right) and the **Add** menu;
- `Ctrl+Z` / `Ctrl+Shift+Z` undo and redo, including your edits.

**Notes for you:** pins, lines and areas drawn on a notes layer. Ask them to draw where they mean ("the river should bend here") and you read them with `markup(action="list")`.

**Following your work:**
- what you post with `status(text=...)` appears in their activity feed;
- the **Warnings** tab lists problems, and clicking one goes there.

**Saving and exporting:** the **File** menu (Save, Save as, Open recent, Export). Projects live in `Documents\RidgeLifter\projects`.

## Limits: say these plainly when they matter

- **It makes terrain, not textures:** surface maps and splat weights for a texturing tool, no materials.
- **No overhangs:** a heightmap can't hold an arch or a cave. Bridges and buildings are added in the game engine; decks only check the ground around them.
- **Size and detail cost memory and time.** Edit on a grid of about 1,025 samples and export at full size (up to 4,033 or more) at the end. A close-up look evaluates the whole map on the finer grid, within a memory budget.
- **The game-engine import numbers** in `metadata.json` are worked out, not tested in every engine version. Tell the person to check the scale in their engine once.
- **Windows only, for now.**
