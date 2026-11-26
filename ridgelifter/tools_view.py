"""Looking: `render` (pictures), `sample` (numbers), `views` (saved views)."""

from __future__ import annotations

from ridgelifter import arg_rules
from ridgelifter.toolkit import _need, _one_of, invoke
import ridgelifter.reference_ops as RF
import ridgelifter.ridge_ops as RG
import ridgelifter.sample_ops as SO
import ridgelifter.variant_ops as VA
import inspect
import io

from PIL import Image, ImageDraw

from ridgelifter import dunes_ops as DO
from ridgelifter import network_ops as NO
from ridgelifter.preview import looking_at, window_note
from ridgelifter.engine import Engine, current_who
from ridgelifter.toolkit import ImageResult
from ridgelifter.kernel import ModelError
from ridgelifter.toolkit import _pts, tool
import ridgelifter.mesh_ops as ME
import ridgelifter.picture_ops as PO
import ridgelifter.reference_assist_ops as RA
import ridgelifter.saved_view_ops as SV
import ridgelifter.soaring_ops as SR
import ridgelifter.view_ops as VO


def _render_fn(view: str):
    """The function behind a view (arg_rules asks which arguments it takes): None for compare, False for the plain map views and saved views."""
    if view == "3d":
        return VO.render_3d
    if view.startswith("soaring:"):
        return SR.soaring_overlay
    if view == "overlap":
        return VO.overlap_view
    if view == "reference_warp":
        return RA.reference_warp
    if view == "mesh_contours":
        return ME.mesh_contours
    if view == "camera":
        return PO.camera_view
    if view == "picture":
        return PO.picture_view
    if view == "compare":
        return None
    return False


def _contours_picture(eng: Engine, layer: str, interval_m: float | None = None, max_segments: int = 60000, size: int = 1024) -> ImageResult:
    """v7.2 A4: the guide mesh's contour lines drawn over the hillshade, as a picture (the numbers are `render(view="mesh_contours", args={"layer": ..., "data": true})`, capped)."""
    data = invoke(ME.mesh_contours, eng, layer=layer, interval_m=interval_m, max_segments=max_segments)
    base = VO.render_image(eng, view="hillshade", size=size, outlines=False, edge_numbers=False, grid=True, warnings=False)
    im = Image.open(io.BytesIO(base.png)).convert("RGB")
    draw = ImageDraw.Draw(im, "RGBA")
    x0, y0, x1, y1 = base.info["image_extent_m"]
    w, h = im.size

    def px(seg):
        return [(seg[0] - x0) / (x1 - x0) * w, (y1 - seg[1]) / (y1 - y0) * h, (seg[2] - x0) / (x1 - x0) * w, (y1 - seg[3]) / (y1 - y0) * h]

    for lv in data.get("levels", []):
        for sg in lv["segments"]:
            draw.line(px(sg), fill=(230, 120, 20, 200), width=1)
    for sg in data.get("coast", []):
        draw.line(px(sg), fill=(220, 30, 30, 255), width=2)
    out = io.BytesIO()
    im.save(out, "PNG")
    info = {**base.info, "view": "mesh_contours", "layer": layer, "interval_m": data["interval_m"], "levels_m": [lv["level_m"] for lv in data.get("levels", [])], "segments": data.get("segments"), "peak_m": data.get("peak_m"),
            "legend": "orange: contours every interval_m metres above sea level; red: the mesh's coast. The numbers: args {\"data\": true}"}
    return ImageResult(info, out.getvalue(), "mesh_contours")


def _fit(fn, kw: dict) -> dict:
    """Only the arguments the operation takes (the others belong to a different view)."""
    ok = inspect.signature(fn).parameters
    return {k: v for k, v in kw.items() if k in ok}


@tool("image")
def render(eng: Engine, view: str = "hillshade", region: list[float] | None = None, space: str = "norm", size: int = 1024, outlines: bool = True, edge_numbers: bool = True,
           grid: bool = True, warnings: bool = True, contours_m: float | None = None, z_factor: float = 2.0, highlight: str | None = None, final: bool = False, markup: str | None = None,
           args: dict | None = None, resolution: int | str | None = None):
    """A picture. resolution: a finer grid (a number of cells, or 'export') for a WINDOW: needs region; shows the same island at that detail, for dunes and gullies the editing grid cannot show (the first look evaluates the whole map on that grid and keeps it, so the next window is quick; the result says it is a window). view: hillshade | height | surface | overlap | winner (2D: region, space, size, outlines, contours_m, markup...), 3d (args: azimuth_deg, elevation_deg, distance, vert_exag, colour, target), saved:<name> (a saved view), soaring:<W|NW|...> (lift overlay; args: config), reference_warp (args: layer, opacity, base, pairs), camera (args: reference, base hillshade|contours|outlines, overlay 0..1 or none for side by side: the terrain through the solved camera over the picture, warns when the fit error is over 15 px), picture (args: reference; region, space, grid: a crop of the rectified picture (generate kind=rectify) with a labelled metre grid), compare (args: a, b | layer, mode, alpha), mesh_contours (args: layer, interval_m)."""
    if resolution is not None:
        if region is None:
            raise ModelError("resolution shows a window of the map on a finer grid: give region too")
        with looking_at(eng, resolution, final) as n:
            out = render(eng, view, region, space, size, outlines, edge_numbers, grid, warnings, contours_m, z_factor, highlight, final, markup, args)
        if n is not None:
            (x0, y0), (x1, y1) = _pts(eng.project, [region[:2], region[2:]], space)
            out.info["preview"] = window_note(eng, n, final, [x0, y0, x1, y1])
        return out
    a = dict(args or {})
    common = {"size": size, "final": final, "space": space, "region": region, **({"markup": markup} if markup is not None else {})}
    if view == "3d":
        return invoke(VO.render_3d, eng, **_fit(VO.render_3d, {**common, **a}))
    if view.startswith("saved:"):
        return invoke(SV.render_view, eng, view=view[6:], size=size)
    if view.startswith("soaring:"):
        return invoke(SR.soaring_overlay, eng, direction=view[8:], **_fit(SR.soaring_overlay, {**common, **a}))
    if view == "overlap":
        return invoke(VO.overlap_view, eng, **_fit(VO.overlap_view, {**common, **a}))
    if view == "reference_warp":
        return invoke(RA.reference_warp, eng, **_fit(RA.reference_warp, {**common, **a}))
    if view == "camera":
        return invoke(PO.camera_view, eng, **_fit(PO.camera_view, {**common, **a}))
    if view == "picture":
        return invoke(PO.picture_view, eng, **_fit(PO.picture_view, {"size": size, "space": space, "region": region, "grid": grid, **a}))
    if view == "compare":
        cmp = RA.compare_reference if ("layer" in a or "mode" in a) else VA.compare
        return invoke(cmp, eng, **_fit(cmp, {**common, **a}))
    if view == "mesh_contours":
        want_data = a.pop("data", False)
        if want_data or current_who() == "user":  # the editor draws them itself from the numbers
            return invoke(ME.mesh_contours, eng, **_fit(ME.mesh_contours, a))
        return _contours_picture(eng, size=size, **_fit(ME.mesh_contours, a))
    return invoke(VO.render_image, eng, view=view, region=region, space=space, size=size, outlines=outlines, edge_numbers=edge_numbers, grid=grid, warnings=warnings, contours_m=contours_m,
               z_factor=z_factor, highlight=highlight, final=final, markup=markup)


_SAMPLE = {
    "points": SO.probe, "stack": SO.stack_at, "line": SO.cross_section, "region": SO.height_region, "mesh_heights": ME.mesh_heights, "mesh_profile": ME.mesh_profile,
    "ridge_profile": RG.ridge_profile, "crest_profile": DO.crest_profile, "layer_profile": SO.layer_profile, "picture_to_map": RF.picture_to_map,
    "map_to_picture": RF.map_to_picture, "measure_reference": RA.measure_reference, "edge_profile": SO.profile_curve,
}


arg_rules.register(sample=_SAMPLE, render_fn=_render_fn)


@tool("read")
def sample(eng: Engine, at: str = "points", args: dict | None = None, resolution: int | str | None = None):
    """Numbers, not pictures. resolution: read them from the island on a finer grid (a number of cells, or 'export'); the first call evaluates the whole map on that grid and keeps it, and the reply says it is a window. at: points (args: points, space, final), stack (x, y: every layer's contribution there), line (p0, p1: a cross-section; output image|data; or layer = a river / canyon, with node or link + along_m: the river's cross-section across its centreline and its long profile, as data), region (region, rows / cols: the heights as numbers; file=true writes them as float32 .npy under out/samples/ instead and the reply gives the path, shape, cell size, datum and stats), mesh_heights / mesh_profile, river_profile (layer: the water surface, bed and ground along the river) / ridge_profile / crest_profile / layer_profile (layer), picture_to_map / map_to_picture (points, layer), measure_reference (shapes), edge_profile (profile curve as data)."""
    _one_of(at, (*_SAMPLE, "river_profile"), "at")
    a = dict(args or {})
    if at == "line" and "layer" in a:
        a.pop("output", None)  # a river's cross-section is always data (arg_rules noted that `output` is ignored here)
    with looking_at(eng, resolution, bool(a.get("final"))) as n:
        if at == "river_profile" or (at == "line" and "layer" in a):  # a river: its cross-section and long profile as data
            out = invoke(NO.long_profile, eng, layer=_need(a, "layer")["layer"], link_index=a.get("link")) if at == "river_profile" else invoke(NO.line_data, eng, **a)
        elif at == "crest_profile":
            out = invoke(DO.crest_profile, eng, **a)
        else:
            out = invoke(_SAMPLE[at], eng, **a)
    if n is not None and isinstance(out, dict):
        out = {**out, "preview": window_note(eng, n, False)}
    return out


@tool("edit", kinds={"save": "edit", "delete": "edit", "list": "read"}, arg="action", default="list")
def views(eng: Engine, action: str = "list", name: str | None = None, args: dict | None = None, reason: str | None = None):
    """Saved views. action: list, save (name + args: kind, view, region, azimuth_deg, elevation_deg, distance, vert_exag, layers, overlays...), delete (name)."""
    _one_of(action, ("list", "save", "delete"), "action")
    if action == "list":
        return SV.list_views(eng)
    if action == "delete":
        return invoke(SV.delete_view, eng, view=name, reason=reason)
    return invoke(SV.save_view, eng, name=name, reason=reason, **dict(args or {}))
