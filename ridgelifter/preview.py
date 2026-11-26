"""Look at part of the map on the export grid without exporting (5.3.1f A1).

The editing grid is coarse (12 m); dunes of 7 m and gullies do not show on it, and finding that out used to cost a 5.5-minute export. `render` and `sample` take
`resolution` (a number, or "export" for the usual export grid) and a region: they show the same island on that finer grid, cut to the region, and say it is a window.

What this does and does not do (written down because the spec asks for more): the whole stack is evaluated on the finer grid ONCE and kept, with its own layer cache, so
the next window is a crop and the next edit only recomputes the layers it touched. The first look after a big change costs a full evaluation at that resolution;
the finishing pass (erosion, noise, gullies) runs on the whole grid too, and only when `final` is asked for. Evaluating only the window is not done: it needs every layer
type to work on a sub-grid.
"""

from __future__ import annotations

import os
import threading

from ridgelifter.compose import LayerCache, evaluate
from ridgelifter.diagnostics import diagnose
from ridgelifter.engine import Engine
from ridgelifter.finish import FinishCache, finish, finish_key
from ridgelifter.model import ModelError, Project

EXPORT_RESOLUTION = 4033
_BUDGET = 1_200_000_000


def at_resolution(project: Project, resolution: int) -> Project:
    """The same island on a different grid: the extent in metres is kept, so nothing moves."""
    d = project.to_dict()
    ext = project.extent_m
    d["world"]["resolution"] = int(resolution)
    d["world"]["metres_per_pixel"] = ext / (resolution - 1)
    return Project.from_dict(d)


def resolve(eng: Engine, resolution) -> int | None:
    """The grid size asked for, or None when it is the editing grid (nothing to do)."""
    if resolution is None:
        return None
    if resolution == "export":
        n = EXPORT_RESOLUTION
    else:
        try:
            n = int(resolution)
        except (TypeError, ValueError):
            raise ModelError(f"resolution must be a number of cells or 'export', got {resolution!r}") from None
    if not 65 <= n <= 8193:
        raise ModelError(f"resolution {n} is outside 65 to 8193 cells")
    return None if n == eng.project.world["resolution"] else n


def _state(eng: Engine, n: int, final: bool, progress=None) -> dict:
    """The kept full-resolution state for the current document, built (outside the engine lock: edits are not held up) when missing or out of date."""
    with eng.lock:
        ver, proj, st = eng.version, eng.project, eng.hires
        if st is not None and st["n"] == n and st["version"] == ver and (st["finished"] or not final):
            return st
        keep = st if st is not None and st["n"] == n else None
        cache = keep["cache"] if keep else LayerCache(budget_bytes=_BUDGET)
        fcache = keep["finish_cache"] if keep else FinishCache()
        hp = at_resolution(proj, n)
    if st is not None and st["n"] == n and st["version"] == ver:
        ev, warns = st["ev"], st["warnings"]
    else:
        ev = evaluate(hp, cache, progress)
        warns = diagnose(hp, ev)
    if final:
        key = finish_key(hp, ev)
        if fcache.get(key) is None:
            fcache.put(key, finish(hp, ev, progress))
    new = {"n": n, "version": ver, "project": hp, "cache": cache, "finish_cache": fcache, "ev": ev, "warnings": warns, "finished": final or bool(keep and keep.get("finished") and keep["version"] == ver)}
    with eng.lock:
        eng.hires = new
    return new


def window_note(eng: Engine, n: int, final: bool, region_m=None) -> dict:
    mpp = eng.project.extent_m / (n - 1)
    out = {"resolution": n, "metres_per_pixel": round(mpp, 3), "finished": bool(final), "window": True,
           "note": f"a window of the map on a {n}-cell grid ({mpp:.1f} m per cell), not the whole map and not the editing grid"}
    if region_m is not None:
        out["region_m"] = [round(float(v), 1) for v in region_m]
    return out


def looking_at(eng: Engine, resolution, final: bool = False, progress=None):
    """A context manager: inside it every read tool sees the island on the finer grid. With resolution None (or the editing grid) it changes nothing."""
    import contextlib

    n = resolve(eng, resolution)
    if n is None:
        return contextlib.nullcontext(None)
    return _Looking(eng, n, _state(eng, n, final, progress))


class _Looking:
    def __init__(self, eng: Engine, n: int, view: dict) -> None:
        self.eng, self.n, self.view, self._cm = eng, n, view, None

    def __enter__(self):
        self._cm = self.eng.viewing(self.view)
        self._cm.__enter__()
        return self.n

    def __exit__(self, *exc):
        return self._cm.__exit__(*exc)


FINE_BYTES_PER_CELL = 5000  # measured: evaluating a map on a finer grid holds about 4.5 KB per cell (every layer's maps) at its peak
FINE_BUDGET_GB = float(os.environ.get("RIDGELIFTER_DETAIL_GB", "3"))  # what one close look may use; more memory allows a finer grid


def max_fine_cells() -> int:
    """The cells along the side of the biggest whole-map grid a close look may evaluate within the memory budget (about 775 for 3 GB)."""
    return max(65, min(8193, int((FINE_BUDGET_GB * 1e9 / FINE_BYTES_PER_CELL) ** 0.5)))


def grid_for_cell(project: Project, cell_m: float) -> int | None:
    """The whole-map grid whose cells are about `cell_m` metres, held to what the memory budget allows (so on a big map the finest grid that fits, not the one asked for), or None when that is no finer than the editing grid.
    A close look evaluates the WHOLE map on that grid (v7.2 A1; evaluating only a window needs every layer type to work on a sub-grid), which is why the budget exists."""
    n = min(max(int(round(project.extent_m / max(float(cell_m), 1e-6))) + 1, 65), 8193, max_fine_cells())
    return None if n <= int(project.world["resolution"]) else n


_FINE_LOCK = threading.Lock()  # one close-look evaluation at a time: two at once would each hold gigabytes


def fine_state(eng: Engine, cell_m: float, progress=None) -> dict | None:
    """The kept fine-grid state (ev, project) for cells of about `cell_m` metres; None when the editing grid is as fine (v8 D3: the editor's close views use it).
    A kept state that is already at least as fine and current is reused: moving about does not evaluate the map again."""
    n = grid_for_cell(eng.project, cell_m)
    if n is None:
        return None
    with _FINE_LOCK:
        with eng.lock:
            st = eng.hires
            if st is not None and st["n"] >= n and st["version"] == eng.version:
                return st
        return _state(eng, n, False, progress)
