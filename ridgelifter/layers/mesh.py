"""Layer type `mesh` (v6.2 R2): its defaults, validation and how it is stored/evaluated."""

from __future__ import annotations

from ridgelifter.registry import LayerType, fld, register


# --- validation and defaults (moved out of model.py in v6.2 R2) ---

from ridgelifter.kernel import ModelError
from ridgelifter.validate import _num
from ridgelifter.model import normalise_points


def _normalise_mesh(d: dict) -> None:
    src = d["source"]
    if src is not None:
        if not isinstance(src, dict) or not isinstance(src.get("path"), str):
            raise ModelError("source must be null or {path, kind, sha1}")
        if src.get("kind") not in ("obj", "glb", "fbx", "heightmap"):
            raise ModelError("source.kind must be 'obj', 'glb', 'fbx' or 'heightmap'")
    ax = {"up": "z", "flip_x": False, "flip_y": False, "flip_up": False, "swap_xy": False}
    ax.update(d["axis"] or {})
    if ax["up"] not in ("x", "y", "z"):
        raise ModelError("axis.up must be 'x', 'y' or 'z'")
    d["axis"] = {k: (ax[k] if k == "up" else bool(ax[k])) for k in ("up", "flip_x", "flip_y", "flip_up", "swap_xy")}
    d["units_m"] = _num(d, "units_m", 1e-6, 1e9)
    pl = {"scale": 1.0, "offset_m": [0.0, 0.0], "rotation_deg": 0.0, "sea_level_m": 0.0, "z_scale": 1.0, "z_min_m": None, "z_max_m": None}
    pl.update(d["place"] or {})
    pl["scale"] = _num(pl, "scale", 1e-6, 1e9, "place.")
    pl["rotation_deg"] = _num(pl, "rotation_deg", -3600.0, 3600.0, "place.")
    pl["sea_level_m"] = _num(pl, "sea_level_m", -100000.0, 100000.0, "place.")
    pl["z_scale"] = _num(pl, "z_scale", 1e-6, 1e6, "place.")
    zr = [pl.get("z_min_m"), pl.get("z_max_m")]  # v7.1 B7: what an 8 / 16-bit PNG's black and white mean, in metres (a float TIFF holds metres already)
    if (zr[0] is None) != (zr[1] is None):
        raise ModelError("place.z_min_m and place.z_max_m go together: the height of the darkest pixel and of the whitest")
    if zr[0] is not None:
        pl["z_min_m"] = _num(pl, "z_min_m", -100000.0, 100000.0, "place.")
        pl["z_max_m"] = _num(pl, "z_max_m", -100000.0, 100000.0, "place.")
        if pl["z_max_m"] <= pl["z_min_m"]:
            raise ModelError("place.z_max_m must be above place.z_min_m")
    else:
        pl["z_min_m"] = pl["z_max_m"] = None
    pl["offset_m"] = normalise_points([pl["offset_m"]], "place.offset_m")[0]
    tl = pl.get("tilt", [0.0, 0.0])  # v6 2.5: a plane (rise per metre east / north) taken off the mesh, about its offset; [0, 0] = none
    if not isinstance(tl, (list, tuple)) or len(tl) != 2:
        raise ModelError("place.tilt must be [rise per metre east, rise per metre north]")
    pl["tilt"] = [float(tl[0]), float(tl[1])]
    d["place"] = pl
    d["contour_m"] = _num(d, "contour_m", 1.0, 5000.0)
    d["opacity"] = _num(d, "opacity", 0.0, 1.0)


def _defaults() -> dict:
    return {
                "source": None,
                "axis": {"up": "z", "flip_x": False, "flip_y": False, "flip_up": False, "swap_xy": False},
                "units_m": 1.0,
                "place": {"scale": 1.0, "offset_m": [0.0, 0.0], "rotation_deg": 0.0, "sea_level_m": 0.0, "z_scale": 1.0, "z_min_m": None, "z_max_m": None},
                "contour_m": 100.0,
                "opacity": 0.5,
                "props": {},
            }


FIELDS = {
    "source": fld("the file: {'path': under the generator folder (or one picked in the editor), 'kind': obj | glb | fbx | heightmap, 'sha1'}; a mesh OR A HEIGHTMAP (.png 8/16-bit, .tif, .npy); add_layer(type='mesh', props={path}) fills it in"),
    "axis": fld("which source axis is up, and flips: {up: 'x' | 'y' | 'z' ('y' for glTF, FBX and many OBJ exports, else 'z'), flip_x, flip_y, flip_up, swap_xy}"),
    "units_m": fld("metres per source unit (a scan in centimetres: 0.01; a heightmap: metres per pixel)", units='m'),
    "place": fld("placement ONLY: the mesh is a guide, never scored: {scale, offset_m [x, y], rotation_deg, sea_level_m (the source's own sea level), z_scale (a PNG's 0..1 times this = metres), z_min_m + z_max_m (a PNG's black and white in metres: used instead of z_scale; not for a float TIFF), tilt [east, north] (rise per metre taken off the mesh; align op=level_base / level_coast fit it)}"),
    "contour_m": fld("spacing of the contour lines drawn over the mesh on the map, metres", units='m', range=(1.0, 5000.0)),
    "opacity": fld("how strongly the mesh is drawn over the map, 0..1", range=(0.0, 1.0)),
    "props": fld("free-form extras; unused by the engine"),
}



def _normalise(d: dict, layer: dict) -> None:
    """Validate and complete `d` in place (`layer` is what the caller passed in, before defaults)."""
    _normalise_mesh(d)


register(LayerType("mesh", None, defaults=_defaults, fields=FIELDS, normalise=_normalise, tools=('relief',), creates=(), group=''))
