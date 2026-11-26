# Coordinates and units
> x east, y north, in metres (`m`) or 0..1 of the map (`norm`); say which with `space` in the same call.

Every position in this engine is **x east, y north**, measured from the **south-west corner** of the map. That is true in both spaces:

- `m`: metres. Stored positions are always metres.
- `norm`: 0..1 of the whole map. `[0.5, 0.5]` is the middle.
- `img`: picture pixels of a reference layer (x right, y down, as the picture is drawn). Only with a solved reference.

Replies give positions in both spaces. A map `(resolution - 1) * metres_per_pixel` metres wide is 1024 m wide at resolution 129 and 8 m per pixel.

**Give `space` in the same call as every position or region.** There is no default: a call with a position and no `space` is refused, and the error names the three spaces. A hill in the middle of a 1024 m map, both ways:

```json runnable
{"tool": "project", "args": {"action": "new", "args": {"resolution": 129, "metres_per_pixel": 8}}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "hill", "name": "by norm", "points": [[0.5, 0.25]], "space": "norm"}}
```
```json runnable
{"tool": "add_layer", "args": {"type": "hill", "name": "by metres", "points": [[512, 256]], "space": "m"}}
```
```expect
{"ok": true, "@layers.0.center": {"approx": [512, 256], "tol": 0.01}}
```

The same goes for changing a position later: `update_layer` takes `space` inside `changes`.

```json runnable
{"tool": "update_layer", "args": {"layer": "by norm", "changes": {"center": [0.75, 0.5], "space": "norm"}}}
```
```expect
{"ok": true, "@layers.0.center": {"approx": [768, 512], "tol": 0.01}}
```

A common mistake is giving norm numbers as metres. `[0.55, 0.45]` in `m` is a point half a metre from the corner of a 1 km map; the call goes in and the reply carries the warning `W_TINY_METRES` so you can fix it.

```json runnable
{"tool": "add_layer", "args": {"type": "hill", "name": "mistake", "points": [[0.55, 0.45]], "space": "m"}}
```
```expect
{"warnings.0.code": "W_TINY_METRES"}
```

Item positions follow the same rule: `add_item` and `update_item` take `space` beside the item (`update_item(path="nodes[n2]", value={"x": 400, "y": 300}, space="m")`). `sample` and `render` take it inside their `args` or as `space`, and `region` is `[x0, y0, x1, y1]` in that space.
