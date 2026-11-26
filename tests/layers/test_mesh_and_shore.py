"""v5 W2, second half, engine side: guide mesh, shore field. First run is the first run."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter.model import ModelError  # noqa: E402
from tests.fixtures import C, EXT, MPP, m, mk  # noqa: E402


def _pyramid(eng, name="pyr.obj", half=1000.0, top=500.0):
    """A square pyramid (Z up), base on z = 0, written under the generator folder."""
    v = [(-half, -half, 0), (half, -half, 0), (half, half, 0), (-half, half, 0), (0, 0, top)]
    f = [(1, 2, 5), (2, 3, 5), (3, 4, 5), (4, 1, 5)]
    path = Path(eng.root) / name
    path.write_text("\n".join([f"v {a} {b} {c}" for a, b, c in v] + [f"f {a} {b} {c}" for a, b, c in f]))
    return name


def test_mesh_layer_places_rasterises_and_is_never_terrain(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    before = eng.evaluation().height.copy()
    C(eng, "add_layer", type="mesh", name="Guide", props={"path": _pyramid(eng)})
    lay = eng.project.layer("Guide")
    assert lay["type"] == "mesh"
    assert np.array_equal(before, eng.evaluation().height)  # a guide never changes the build
    prof = C(eng, "sample", at="mesh_profile", args={"layer": "Guide", "p0": [EXT / 2 - 1500, EXT / 2], "p1": [EXT / 2 + 1500, EXT / 2], "space": "m", "samples": 61})
    vals = [v for v in prof["mesh_m"] if v is not None]
    assert max(vals) == pytest.approx(500, abs=40)
    assert prof["mesh_m"][0] is None  # nothing outside the pyramid


def test_align_mesh_scales_and_reports_where_the_coast_lies(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    C(eng, "add_layer", type="mesh", name="Guide", props={"path": _pyramid(eng)})
    r = C(eng, "align", layer="Guide", op="mesh", args={"island_length_m": 4000.0, "offset": [EXT / 2 + 600, EXT / 2], "space": "m"})
    assert eng.project.layer("Guide")["place"]["scale"] == pytest.approx(2.0, rel=1e-6)
    assert "mesh_land_centre_m" in r and "build_land_centre_m" in r and "nudge_to_build_m" in r
    r2 = C(eng, "align", layer="Guide", op="mesh", args={"known_height_m": 800.0, "known_at": [EXT / 2 + 600, EXT / 2], "space": "m"})
    assert r2["mesh_peak_m"] == pytest.approx(800.0, abs=60)


def test_mesh_contours_are_segments_in_world_metres(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    C(eng, "add_layer", type="mesh", name="Guide", props={"path": _pyramid(eng), "contour_m": 100.0})
    pic = C(eng, "render", view="mesh_contours", args={"layer": "Guide"})  # v7.2 A4: an agent gets the picture; the numbers are asked for (the editor gets them without asking)
    assert pic.png[:4] == b"\x89PNG" and pic.info["levels_m"]
    r = C(eng, "render", view="mesh_contours", args={"layer": "Guide", "data": True})
    assert r["levels"] and all(len(s) == 4 for lv in r["levels"] for s in lv["segments"][:3])
    h = C(eng, "sample", at="mesh_heights", args={"layer": "Guide", "size": 65})
    assert len(h["heights"]) == 65


def test_mesh_rejects_files_outside_and_unknown_kinds(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError):
        C(eng, "add_layer", type="mesh", name="G", props={"path": "../nope.obj"})
    (Path(eng.root) / "x.bin").write_bytes(b"0")
    with pytest.raises(ModelError):
        C(eng, "add_layer", type="mesh", name="G", props={"path": "x.bin"})


def test_cross_section_data_carries_the_guide_line(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    C(eng, "add_layer", type="mesh", name="Guide", props={"path": _pyramid(eng)})
    r = C(eng, "sample", at="line", args={"p0": [EXT / 2 - 1500, EXT / 2], "p1": [EXT / 2 + 1500, EXT / 2], "space": "m", "output": "data", "samples": 50})
    assert "guide_mesh" in r and len(r["guide_mesh"]["mesh_m"]) == 50


def test_shore_beach_caps_the_ground_near_the_coast(tmp_path):
    eng = mk(tmp_path, base=120, rise=0)
    before = eng.evaluation().height.copy()
    C(eng, "add_layer", type="shore", name="Shore")
    C(eng, "add_item", layer="Shore", list_name="segments", item={"from_t": 0.0, "to_t": 1.0, "kind": "beach", "beach_width_m": 300.0, "beach_height_m": 5.0})
    after = eng.evaluation().height
    assert np.all(after <= before + 1e-3)
    assert (after < before - 20).sum() > 200  # ground right at the coast is brought down to the beach ramp
    # far inland nothing changes
    mid = (after.shape[0] // 2, after.shape[1] // 2)
    assert after[mid] == pytest.approx(before[mid], abs=1e-3)


def test_shore_segments_split_and_wrap(tmp_path):
    eng = mk(tmp_path, base=120, rise=0)
    C(eng, "add_layer", type="shore", name="Shore")
    C(eng, "add_item", layer="Shore", list_name="segments", item={"from_t": 0.0, "to_t": 1.0, "kind": "beach"})
    C(eng, "add_item", layer="Shore", list_name="segments", item={"from_t": 0.4, "to_t": 0.6, "kind": "cliff", "cliff_height_m": 80.0, "face_deg": 60.0})
    segs = eng.project.layer("Shore")["segments"]
    assert [s["kind"] for s in sorted(segs, key=lambda s: s["from_t"])] == ["beach", "cliff", "beach"]
    C(eng, "add_item", layer="Shore", list_name="segments", item={"from_t": 0.9, "to_t": 0.1, "kind": "dunes"})
    assert any(s["kind"] == "dunes" and s["from_t"] == 0.9 for s in eng.project.layer("Shore")["segments"])
    eng.evaluation()  # evaluates without error


# --- the gaps filled afterwards ----------------------------------------------------------------------------------


def test_align_by_pairs_moves_scales_and_turns_the_mesh(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    C(eng, "add_layer", type="mesh", name="Guide", props={"path": _pyramid(eng)})
    c = EXT / 2
    # two features of the mesh at (c-100, c) and (c+100, c) are wanted at (c-200, c+50) and (c+200, c+50): twice as far apart, same direction
    C(eng, "align", layer="Guide", op="mesh", args={"pairs": [[[c - 100, c], [c - 200, c + 50]], [[c + 100, c], [c + 200, c + 50]]], "space": "m"})
    pl = eng.project.layer("Guide")["place"]
    assert pl["scale"] == pytest.approx(2.0, rel=1e-6)
    assert pl["rotation_deg"] == pytest.approx(0.0, abs=1e-6)
    assert pl["offset_m"][1] == pytest.approx(c + 50, abs=1e-6)
    assert pl["z_scale"] == pytest.approx(0.5, rel=1e-6)  # the vertical is kept
    with pytest.raises(ModelError):
        C(eng, "align", layer="Guide", op="mesh", args={"pairs": [[[0, 0], [1, 1]]], "space": "m"})


def test_gltf_text_and_node_transform(tmp_path):
    import base64
    import json

    from ridgelifter import guide as G

    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    idx = np.array([0, 1, 2], dtype=np.uint16)
    blob = pos.tobytes() + idx.tobytes()
    js = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "translation": [10, 0, 0], "scale": [2, 2, 2]}],
          "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
          "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}, {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}],
          "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 6}],
          "buffers": [{"byteLength": len(blob), "uri": "data:application/octet-stream;base64," + base64.b64encode(blob).decode()}]}
    f = tmp_path / "t.gltf"
    f.write_text(json.dumps(js))
    V, F = G._load_glb(f)
    assert V[1].tolist() == [12.0, 0.0, 0.0] and F.tolist() == [[0, 1, 2]]


def test_shore_stretches_cross_fade(tmp_path):
    eng = mk(tmp_path, base=120, rise=0)
    C(eng, "add_layer", type="shore", name="Shore")
    C(eng, "add_item", layer="Shore", list_name="segments", item={"from_t": 0.0, "to_t": 1.0, "kind": "none"})
    C(eng, "add_item", layer="Shore", list_name="segments", item={"from_t": 0.2, "to_t": 0.5, "kind": "beach", "beach_width_m": 300.0, "beach_height_m": 2.0})
    eng.project.layer("Shore")["blend_t"] = 0.0
    abrupt = eng.evaluation().height.copy()
    C(eng, "update_layer", layer="Shore", changes={"blend_t": 0.05})
    soft = eng.evaluation().height
    assert not np.array_equal(abrupt, soft)  # the ends now fade


def test_ridge_profile_and_split_link(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    a, b = m(0.3, 0.5), m(0.7, 0.5)
    C(eng, "add_layer", type="ridge", name="R", points=[[*a, 400, 900], [*b, 200, 700]], space="m", props={"flank_relief": False})
    r = C(eng, "sample", at="ridge_profile", args={"layer": "R", "samples": 20})
    ch = r["chains"][0]
    assert len(ch["distance_m"]) == 20 and ch["crest_m"][0] == pytest.approx(400) and ch["crest_m"][-1] == pytest.approx(200)
    assert max(ch["after_m"]) >= 190
    s = C(eng, "edit_graph", layer="R", op="split", from_node="n1", to_node="n2")
    lay = eng.project.layer("R")
    assert len(lay["nodes"]) == 3 and len(lay["links"]) == 2
    mid = next(n for n in lay["nodes"] if n["id"] == s["node"])
    assert mid["elevation_m"] == pytest.approx(300.0) and mid["width_m"] == pytest.approx(800.0)


def test_saved_view_remembers_the_ghost_choice(tmp_path):
    eng = mk(tmp_path)
    C(eng, "views", action="save", name="Ghost", args={"kind": "3d", "overlays": {"ghost": "both"}})
    v = [x for x in eng.project.views if x["name"] == "Ghost"][0]
    assert v["overlays"]["ghost"] == "both"
    with pytest.raises(ModelError):
        C(eng, "views", action="save", name="Bad", args={"kind": "3d", "overlays": {"ghost": "nope"}})


def test_a_float_tiff_is_read_as_metres_and_nodata_has_no_height(tmp_path):
    from PIL import Image

    from ridgelifter import guide as GD

    a = np.full((20, 30), 120.5, np.float32)
    a[0, 0] = -9999.0
    a[1, 1] = -3.4e38
    f = tmp_path / "dem.tif"
    Image.fromarray(a, mode="F").save(f)
    z = GD._load_heightmap(f)
    assert z[5, 5] == pytest.approx(120.5) and np.isnan(z[0, 0]) and np.isnan(z[1, 1]) and np.isfinite(z[2, 2])
