"""v7 phase E3: what the MCP server tells an agent about how to work (its instructions and two prompts). Plain strings, so tests can read them without the MCP package."""

from __future__ import annotations

TOOLS_LINE = (
    "RidgeLifter terrain editor, 28 tools. Start with `project` (open/new/save/info) and `schema` (layer types, fields, options). "
    "Layers: list_layers, get_layer, add_layer, update_layer, remove_layer; their elements: add_item, update_item, remove_item (id paths such as nodes[n1]); "
    "graph edits: edit_graph, weld; shapes and heights: derive_shape, adjust_heights; generate (kinds, including dune crests and compensate), align. "
    "Looking: render, sample (both take resolution + region for a window on a finer grid), views, check, markup. "
    "Safety: history (undo/redo, by edit, layer or label), project snapshots (snapshot / restore / compare), variants, lock, batch (a summary; big ones run as jobs), status. "
    "Output: export (PNG, raw 16-bit, float TIFF, OBJ, tiles); long jobs: job."
)

METHOD = """
When the person asks what RidgeLifter is or can do, or is new to it, read `schema(guide="overview")` and explain from it in their terms (what they can ask for), not as a list of tools.
How to work
1. Look before you change. `project(action="info")`, `list_layers`, then `render` (hillshade, a region at a finer `resolution` for detail) and `sample` for numbers. Never guess a field name: `schema` lists every layer type with its fields and ranges, and an unknown field is refused with the list of valid ones.
2. Layers stack from the bottom up; each reads the ground the layers below it made. Order matters (a river above the ridges is read by them; a Base layer that corrects a layer lies below it). `check(kinds=["stack"])` explains an order problem.
3. A new capability is data, not a tool: a layer type, a field, an item list or a `generate` kind. Edit through add_item / update_item / remove_item with id paths, not by rewriting a layer.
4. Work in small labelled steps. Pass `label` on edits that belong together so `history(action="undo", label=...)` can take the group back, take a `project(action="snapshot")` before a risky change, and use `batch` for several edits that must land together (one history entry; if one fails nothing changes).
5. After an edit read the warnings: `check()` (default kind warnings), and for the finished ground `check(kinds=["heightfield"])`. A warning names the layer and a place in world metres. Fix the cause; do not silence it.
6. The finished result (noise, erosion, water, the step cap) is not the composition. Use `render(final=true)` or `sample(at="points", args={"final": true})` when the question is about what the export will contain.
7. Units are metres. Every position is x east, y north from the south-west corner, in metres (`m`) or as 0..1 of the map (`norm`); give `space` with every position, there is no default. Positions in replies come in both. Heights are metres above sea level unless a field says otherwise.
8. Markup is for notes to the person: a handful of items, not a copy of the data (more than 200 in one layer is warned about). Locked layers and areas refuse edits; say so rather than unlocking them. Ask before deleting a layer, replacing a generated network that the person has edited, or exporting over an existing folder.
9. Long work (an export at full resolution, a big batch) returns a job id; poll `job(action="status", id=...)` and report progress instead of waiting silently.
""".strip()

from ridgelifter.guides import index_line as _guide_index

INSTRUCTIONS = TOOLS_LINE + "\n\n" + METHOD + (("\n\n" + _guide_index()) if _guide_index() else "")

RECREATE_FROM_PICTURE = """
Recreate an island from a picture.
1. Ask which image (a `reference` layer) and the real-world scale of the map if it is not already in `project(action="info")`.
2. Add the reference image as a layer, pick at least four matching pairs between the picture and the map (add_item list "pairs"), and let the camera solve run (generate kind "rectify" warps the picture into map metres, then derive_shape op "from_picture" with preset "land" gives the coast outline).
3. Build the island layer from the outline (`add_layer type="island"`), then render the hillshade next to the picture and compare shape, not detail.
4. Add the big forms first (ridges, zones, hills), then water (rivers, lakes), then surface detail (dunes, paint). After each group, render, compare with the picture, and say what is still different.
5. Do not copy the picture's style; the picture is a guide to layout and proportion. Keep every step undoable with a label.
""".strip()

EXPLAIN = """
Explain RidgeLifter to me.
1. Read `schema(guide="overview")`. It says what the program is, how we share the work, what it can do and where its limits are.
2. Explain it in a few short paragraphs in my terms: what I can ask you for, not a list of tools. Say plainly what it cannot do (the overview's limits). Then ask what game engine I use, how big the map should be, and what I am starting from (nothing, a picture, a 3D model, a heightmap, real roads).
3. Offer a short tour: a small map made together (`schema(guide="start_a_map")`), a 3D look at it, and an export.
""".strip()

ACT_ON_MARKUP = """
Act on my markup.
1. `markup(action="list", args={"status": "open"})` lists the notes and drawings the person left on the map. Read each one: its text, its place, and which layer it sits on.
2. For each open note, decide whether it is a request you can carry out with the tools, a question, or unclear. Do the first kind; answer the second with `markup(action="status", item=..., args={"status": "answered", "reply": ...})`; ask about the third instead of guessing.
3. A drawing can become a layer (`markup(action="build", item=..., args={"type": ...})`): say which type you chose and why.
4. Do the edits with a shared `label`, check the warnings afterwards, and mark each note done only when the change is in and rendered. Tell the person which notes you did not act on, and why.
""".strip()
