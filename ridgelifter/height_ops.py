"""v4 authoring tools: scale_heights / offset_heights over a selection of layers."""

from __future__ import annotations

from ridgelifter.engine import Engine
from ridgelifter.model import ModelError, Project, normalise_layer
from ridgelifter.toolkit import _ok

_HEIGHT_TYPES = ("island", "zone", "hill", "network")


def _select(p: Project, layers: list[str] | None, group: str | None, all_except: list[str] | None) -> list[dict]:
    given = [x is not None for x in (layers, group, all_except)]
    if sum(given) != 1:
        raise ModelError("choose exactly one of layers (names or ids), group (a group name) or all_except (names or ids to leave out)")
    if layers is not None:
        sel = [p.layer(x) for x in layers]
    elif group is not None:
        sel = [x for x in p.layers if x["group"] == group]
        if not sel:
            raise ModelError(f"no layers are in the group {group!r}; groups: {sorted({x['group'] for x in p.layers if x['group']})}")
    else:
        out_ids = {p.layer(x)["id"] for x in all_except or []}
        sel = [x for x in p.layers if x["id"] not in out_ids]
    return [x for x in sel if x["type"] in _HEIGHT_TYPES]


def _fields(lay: dict, mode: str, about: str) -> list[tuple[dict, str, bool]]:
    """(container, key, is_relief): the height-like fields of a layer. is_relief = a size of relief (scaled by a factor, never offset)."""
    out: list[tuple[dict, str, bool]] = []
    t = lay["type"]
    absolute = about == "sea"  # about 'sea' also moves heights that are measured from sea level; about 'parent' leaves them alone

    def add(c: dict, k: str, relief: bool, is_abs: bool) -> None:
        if c.get(k) is None:
            return
        if is_abs and not absolute:
            return
        out.append((c, k, relief))

    if t == "island":
        add(lay, "base_height_m", False, True)
    if t == "zone":
        add(lay, "height_m", False, lay["height_mode"] == "absolute")
    if t == "hill":
        add(lay, "height_m", False, lay["height_mode"] == "absolute")
    if t == "network":
        for n in lay["nodes"]:
            if n.get("bed_mode") == "absolute":
                add(n, "bed_m", False, True)
    f = lay.get("fill")
    if f:
        ft = f["type"]
        if ft in ("dome", "mountain"):
            add(f, "rise_m", True, False)
        if ft == "terraces":
            add(f, "step_m", True, False)
        if ft == "mountain":
            add(f, "snowline_m", False, True)
    return out


def _apply(eng: Engine, selector: tuple, mode: str, amount: float, about: str, reason: str | None, tool_name: str) -> dict:
    if about not in ("sea", "parent"):
        raise ModelError("about must be 'sea' (every height-like field, including those measured from sea level) or 'parent' (only heights measured from the layer below)")

    def fn(p: Project) -> dict:
        report = []
        for lay in _select(p, *selector):
            if lay["locked"]:
                report.append({"layer": lay["name"], "skipped": "locked"})
                continue
            n = 0
            for c, k, relief in _fields(lay, mode, about):
                if mode == "scale":
                    c[k] = float(c[k]) * amount
                    n += 1
                elif not relief:
                    c[k] = float(c[k]) + amount
                    n += 1
            if n:
                p.layers[p.index_of(lay["id"])] = normalise_layer(lay)
                report.append({"layer": lay["name"], "fields": n})
        if not report:
            raise ModelError("nothing to change: the selection has no height-like fields (island, zone, hill and network layers do)")
        return {"layers": report}

    return _ok(eng.edit(tool_name, reason, fn))


def scale_heights(eng: Engine, factor: float, layers: list[str] | None = None, group: str | None = None, all_except: list[str] | None = None, about: str = "sea", reason: str | None = None) -> dict:
    """Multiply every height-like field of the chosen layers by `factor`, in ONE history entry: zone and hill height_m (an inset's depth too), the island's base_height_m, dome / mountain rise_m (and each crest's), terrace step_m, dune height_m, the mountain snowline and absolute river beds (bed_m). Widths, radii and positions are untouched. Choose the layers with ONE of: layers (names or ids), group (a group name), all_except (everything but these; 'double everything except the mountains' is all_except=['Mountains'], factor=2). about: 'sea' (default; heights measured from sea level scale too) or 'parent' (only heights measured from the layer below, relief sizes scale, absolute heights stay)."""
    if not factor > 0:
        raise ModelError("factor must be positive")
    return _apply(eng, (layers, group, all_except), "scale", float(factor), about, reason or f"scaled heights x{factor:g}", "scale_heights")


def offset_heights(eng: Engine, delta_m: float, layers: list[str] | None = None, group: str | None = None, all_except: list[str] | None = None, about: str = "sea", reason: str | None = None) -> dict:
    """Add delta_m metres to the base height of the chosen layers, in ONE history entry: zone and hill height_m, the island's base_height_m, absolute river beds and the mountain snowline. Relief sizes (rise_m, step_m) are not offset. Same selection and `about` as scale_heights."""
    return _apply(eng, (layers, group, all_except), "offset", float(delta_m), about, reason or f"raised heights by {delta_m:g} m", "offset_heights")
