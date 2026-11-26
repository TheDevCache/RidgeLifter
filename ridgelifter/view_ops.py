"""Pictures of the terrain: the 2D views, the 3D view and the overlap view."""

from __future__ import annotations

from collections import Counter

from ridgelifter import detail3d as D3, render as R
from ridgelifter import preview as PV
from ridgelifter.preview import looking_at, window_note
from ridgelifter.toolkit import ImageResult, _pts, _region
from ridgelifter.engine import Engine
from ridgelifter.model import ModelError


def render_image(
    eng: Engine,
    view: str = "hillshade",
    region: list[float] | None = None,
    space: str = "norm",
    size: int = 1024,
    outlines: bool = True,
    edge_numbers: bool = True,
    grid: bool = True,
    warnings: bool = True,
    contours_m: float | None = None,
    z_factor: float = 2.0,
    highlight: str | None = None,
    final: bool = False,
    markup: str | None = None,
):
    """2D picture of the current result. view: hillshade, height (colour ramp, legend returned), surface, overlap (how many zones cover each cell) or winner (which layer last changed each cell). Layer outlines are drawn with vertex dots and edge numbers (e0, e1, ...), named by layer, so you can refer to what you see. region: [x0,y0,x1,y1] in `space` to zoom; grid labels are world metres. warnings: draw diagnostic markers. highlight: a layer name to draw thicker. final: show the FINISHED result (detail noise, erosion, lakes, masks: what export writes) instead of the fast composition preview; the first call after an edit takes a few seconds, then it is cached. Water is drawn blue: the sea, rivers standing in their channels and (final only) lakes. markup: 'none' | 'open' (only items still open) | 'all'; omitted, it follows what the editor shows (layer visibility, 'in renders', 'hide done'), so you see what the person sees. Also saved as out/v3/images/render_<version>_<n>.png (the path is returned; the last 50 are kept) and as latest_render.png."""
    ev = eng.evaluation()
    p = eng.project
    fin = eng.finished() if final else None
    if markup not in (None, "none", "open", "all"):
        raise ModelError("markup must be 'none', 'open' or 'all' (or omitted: follow the editor)")
    png, info = R.render_view(p, ev, view, _region(p, region, space), size, outlines, edge_numbers, grid, eng.warnings() if warnings else None, z_factor, contours_m, highlight, fin, markup if markup is not None else True)
    if final:
        info["final"] = True
    return ImageResult({**info, "warnings": dict(Counter(w["code"] for w in eng.warnings()))}, png, "render")  # v7.3 D4: {code: count}, as the other replies group them


def render_3d(eng: Engine, azimuth_deg: float = 180.0, elevation_deg: float = 35.0, distance: float = 1.0, vert_exag: float = 1.5, size: int = 1024, colour: str = "surface", final: bool = False, target: list[float] | None = None, space: str = "norm",
              markup: bool | str = True, cell_m: float | None = None):
    """Angled perspective view. azimuth_deg: compass direction the camera looks FROM (180 = from the south looking north, 270 = from the west); elevation_deg: tilt above the horizon (90 = straight down); distance 1.0 frames the whole map, smaller is closer (down to 0.02 when a target is given); target: [x, y] in `space` to look at (the camera orbits that point at its own height: a close look at one valley instead of the whole map); vert_exag: vertical exaggeration; colour: 'surface' or 'height'. final: the finished result (noise, erosion, lakes) instead of the composition preview. Water stands at its own level (rivers and lakes are not flattened to the sea). markup: the markup layers are drawn on the terrain, coloured as in 2D (false or 'none' leaves them off; 'all' and 'open' as in the 2D render). Close up (a target, and a distance that frames a small area) the ground is drawn from a window of the map on a finer grid, about 1 m cells or the finest the budget allows; the reply says the cell size used (cell_m). cell_m: ask for a cell size (smaller needs more time; over about 15 s it runs as a job)."""
    tm = None
    if target is not None:
        if len(target) != 2:
            raise ModelError("target is [x, y] in `space`")
        tm = _pts(eng.project, [target], space)[0]
    mk = None if markup in (False, "none") else ("follow" if markup is True else str(markup))
    plan = D3.plan(eng.project, tm, distance, elevation_deg, cell_m)
    if plan is None:
        fin = eng.finished() if final else None
        png, info = R.render_3d(eng.project, eng.evaluation(), azimuth_deg, elevation_deg, distance, vert_exag, size, colour, fin, tm, None, mk)
        info.setdefault("cell_m", round(float(eng.project.world["metres_per_pixel"]), 3))
        return ImageResult(info, png, "render_3d")
    with looking_at(eng, plan.n, final) as n:
        fin = eng.finished() if final else None
        png, info = R.render_3d(eng.project, eng.evaluation(), azimuth_deg, elevation_deg, distance, vert_exag, size, colour, fin, tm, plan.window, mk)
    info["detail"] = window_note(eng, n if n is not None else plan.n, final, list(plan.window))
    info["cell_m"] = round(plan.cell_m, 3)
    if plan.cell_m > plan.asked_m * 1.05:
        info["detail"]["note"] += f"; {plan.asked_m:.2f} m was wanted but a close look evaluates the whole map on that grid and {plan.cell_m:.2f} m is the finest that fits the memory budget (RIDGELIFTER_DETAIL_GB, now {PV.FINE_BUDGET_GB:g}); a smaller map or more memory goes finer"
    return ImageResult(info, png, "render_3d")



def overlap_view(eng: Engine, size: int = 1024):
    """Footprints shaded by how many zones overlap each cell (blue none, red 6+), with outlines: where several zones fight over the same ground. Use view='winner' in render() to see which layer last changed each cell."""
    ev = eng.evaluation()
    png, info = R.render_view(eng.project, ev, "overlap", None, size, True, False, True, eng.warnings())
    return ImageResult(info, png, "overlap")
