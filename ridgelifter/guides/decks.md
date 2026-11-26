# Decks
> Bridges, platforms and buildings as decks: check the ground under them, and tie roads to their tops or under them.

A **deck** stands for something the game will place on the map:
- `form: "slab"` is a flat top from `points` at `top_m`, `thickness_m` thick;
- `form: "mesh"` is a placed model.

A deck never changes the ground and is never exported. It is there so the ground can be checked against the thing the game will build: a bridge needs clearance below and solid ground at its ends, and a platform must not be buried. `kind` says what it is (`bridge`, `platform`, `building`); `contact` says where it should touch the ground:
- `ends`: a bridge;
- `all`: a building on its plot;
- `none`: a floating platform.

A gully with a bridge across it:

```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8, "name": "guide_scratch", "preset": "inland"}}}
```
```json runnable
{"tool": "update_layer", "args": {"layer": "Land", "changes": {"base_m": 60, "amplitude_m": 2}}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "zone", "name": "Gully", "space": "m", "points": [[452, -20], [572, -20], [572, 1044], [452, 1044]], "props": {"op": "inset", "height_m": 20, "edges": {"default": {"type": "smooth", "width_m": 40}}}}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "deck", "name": "Bridge", "space": "m", "points": [[392, 500], [632, 500], [632, 520], [392, 520]], "props": {"form": "slab", "kind": "bridge", "top_m": 62.8, "thickness_m": 1, "clearance_min_m": 2, "contact": "ends"}}}
```

## Checking a deck

`check(kinds=["decks"])` measures each deck against the **finished** ground (after every layer and the Base). It gives:
- `clearance_min_m`, `clearance_mean_m` and `clearance_max_m`: from the underside down to the ground;
- `through`: where the ground pokes up through the deck;
- `low`: where clearance is below `clearance_min_m`;
- `contact`: how well the contact ends meet the ground, with `contact_error_*` in metres.

```json runnable
{"tool": "check", "args": {"kinds": ["decks"]}}
```
```expect
{"ground": "the finished ground", "decks.0.layer": "Bridge", "decks.0.clearance_max_m": {"gt": 15}}
```

The warnings are:

- **`W_DECK_GROUND_THROUGH`:** the ground passes through the deck;
- **`W_DECK_LOW_CLEARANCE`:** too little room under it;
- **`W_DECK_CONTACT`:** a contact end floats or is buried.

`render(highlight="decks")` draws the decks over the map, to show the person where they are.

**Read decks with `check`, not from an edit's `new_warnings`.**

- An edit's reply measures the composition: the ground before the Base and the finishing steps. Its deck warnings say so ("measured on the composition"), and they can disagree with `check` by a metre or two.
- Contact is measured at the deck's underside, except where a road `meets` the deck: under the road it is measured at the top, where the road arrives. On the road's banks (`bank_width_m` either side) the ground slopes away from the road, so there only ground above the top counts.
- The two cells just past a contact end, where the ground rises to meet the deck, are not counted as low clearance. They still count if the ground comes up through the deck.

## Roads on and under a deck

A path node can be tied to a deck (guide `roads_and_paths`):
- `meets: {"deck": ...}` sets the road surface at the deck's top there, so the road runs onto the bridge;
- `under: {"deck": ..., "clearance_m": ...}` keeps the road at least that far below the deck's underside.

The road leading to each end of the bridge is its own route, and the gap between them is the bridge:

```json runnable
{"tool": "add_layer", "args": {"type": "network", "name": "Roads", "space": "m", "points": [[150, 510], [392, 510]], "props": {"kind": "path", "defaults": {"width_m": 6, "max_grade": 0.1}}}}
```
```json runnable
{"tool": "add_item", "args": {"layer": "Roads", "list_name": "nodes", "item": {"x": 632, "y": 510, "space": "m"}}}
```
```json runnable
{"tool": "add_item", "args": {"layer": "Roads", "list_name": "nodes", "item": {"x": 900, "y": 510, "space": "m", "flows_from": "n3"}}}
```
```json runnable
{"tool": "update_layer", "args": {"layer": "Roads", "changes": {"routes": [{"name": "West Road", "nodes": ["n1", "n2"]}, {"name": "East Road", "nodes": ["n3", "n4"]}]}}}
```
```json runnable
{"tool": "batch", "args": {"ops": [{"tool": "update_item", "args": {"layer": "Roads", "path": "nodes[n2]", "value": {"props": {"meets": {"deck": "Bridge"}}}}}, {"tool": "update_item", "args": {"layer": "Roads", "path": "nodes[n3]", "value": {"props": {"meets": {"deck": "Bridge"}}}}}]}}
```
```json runnable
{"tool": "sample", "args": {"at": "points", "args": {"points": [[392, 510], [632, 510]], "space": "m"}}}
```
```expect
{"0.height_m": {"approx": 62.8, "tol": 1.5}, "1.height_m": {"approx": 62.8, "tol": 1.5}}
```

With both roads on it, the check is clean: no contact fault where the roads arrive, none at the corners beside them.

```json runnable
{"tool": "check", "args": {"kinds": ["decks"]}}
```
```expect
{"decks.0.contact.cells": 0, "decks.0.low.cells": 0}
```

A track along the gully floor passes under the bridge:

```json runnable
{"tool": "add_layer", "args": {"type": "network", "name": "Gully Track", "space": "m", "points": [[512, 60], [512, 510], [512, 960]], "props": {"kind": "path", "defaults": {"width_m": 4, "max_grade": 0.1}}}}
```
```json runnable
{"tool": "update_item", "args": {"layer": "Gully Track", "path": "nodes[n2]", "value": {"props": {"under": {"deck": "Bridge", "clearance_m": 5}}}}}
```
```json runnable
{"tool": "sample", "args": {"at": "points", "args": {"points": [[512, 510]], "space": "m"}}}
```
```expect
{"0.height_m": {"lt": 56.8}}
```

The bridge itself is built in the game engine; export the roads with `export(lines=["path"])` and the deck's outline from the project file.
