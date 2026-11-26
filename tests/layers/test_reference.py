"""v3 phase P5 engine tests: reference pictures, the camera solve, space "img", the warp / compare images and the assist tools that only propose.
A synthetic 'photo' is rendered from a KNOWN camera, so the solve can be checked against the truth. Headless; small grids."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter import refcam as RC
from ridgelifter.engine import Engine
from ridgelifter.model import ModelError, Project, new_project
from ridgelifter.tools import ImageResult, call_tool

ISLAND = [[0.1, 0.3], [0.3, 0.1], [0.7, 0.1], [0.92, 0.35], [0.85, 0.8], [0.5, 0.92], [0.15, 0.75]]
RES, MPP = 257, 48.0
EXT = (RES - 1) * MPP
PW, PH = 960, 600
TRUE = dict(position=[EXT * 0.5, -EXT * 0.45, 2400.0], heading_deg=2.0, pitch_deg=24.0, roll_deg=2.0, fov_v_deg=42.0)


def C(eng, _tool, **a):
    return call_tool(eng, _tool, a)


def mk(tmp_path) -> Engine:
    eng = Engine(tmp_path, new_project(RES, MPP))
    C(eng, "add_layer", type="island", name="Isle", points=ISLAND, shape_kind="spline", props={"base_height_m": 60, "fill": {"type": "dome", "rise_m": 100}})
    C(eng, "add_layer", type="zone", name="mesa", points=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]], props={"op": "extrude", "height_m": 120, "height_mode": "relative"})
    return eng


def terrain_of(eng):
    w = eng.project.world
    return RC.Terrain(eng.evaluation().height, w["metres_per_pixel"], w["sea_level_m"])


def true_cam():
    return RC.Camera.look(TRUE["position"], TRUE["heading_deg"], TRUE["pitch_deg"], TRUE["roll_deg"], TRUE["fov_v_deg"], PW, PH)


def make_photo(eng, name="photo.png"):
    cam = true_cam()
    img, cover = RC.render_from_camera(eng.project, eng.evaluation(), cam, max(PW, PH))
    assert img.shape[:2] == (PH, PW) and cover.mean() > 0.2
    Image.fromarray(img).save(Path(eng.root) / name)
    return cam, img


def good_pairs(eng, cam, n, seed=1, noise=0.4):
    """n (px, py, x, y) pairs on ground points the camera sees, with picture noise."""
    rng = np.random.default_rng(seed)
    T = terrain_of(eng)
    out = []
    while len(out) < n:
        x, y = rng.uniform(0.12, 0.88, 2) * EXT
        z = float(T.z(x, y))
        uv, d = cam.project(np.array([[x, y, z]]))
        if d[0] > 0 and 10 < uv[0, 0] < PW - 10 and 10 < uv[0, 1] < PH - 10:
            u = uv[0] + rng.normal(0, noise, 2)
            out.append((float(u[0]), float(u[1]), float(x), float(y)))
    return out


def png_arr(png: bytes):
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(float)


@pytest.fixture()
def solved(tmp_path):
    eng = mk(tmp_path)
    cam, img = make_photo(eng)
    r = C(eng, "add_layer", type="reference", name="coast photo", props={"path": "photo.png"})
    assert r["ok"]
    for px, py, x, y in good_pairs(eng, cam, 8):
        res = C(eng, "add_item", layer="coast photo", list_name="pairs", item={"img": [px, py], "at": [x, y], "space": "m"})
    return eng, cam, res


# -- the solver itself ---------------------------------------------------------------------------------------


def test_camera_solve_recovers_the_true_camera(solved):
    eng, cam, last = solved
    assert last["solved"] and last["model"] == "pinhole" and last["mean_error_px"] < 1.5
    info = C(eng, "get_layer", layer="coast photo", detail="stats")
    c = info["solve"]["camera"]
    ang = lambda a, b: abs((a - b + 180) % 360 - 180)  # noqa: E731
    assert ang(c["heading_deg"], TRUE["heading_deg"]) < 1.0
    assert abs(c["pitch_deg"] - TRUE["pitch_deg"]) < 1.0
    assert abs(c["roll_deg"] - TRUE["roll_deg"]) < 1.0
    assert abs(c["fov_v_deg"] - TRUE["fov_v_deg"]) / TRUE["fov_v_deg"] < 0.02
    assert np.linalg.norm(np.array(c["position"]) - np.array(TRUE["position"])) < 0.02 * np.linalg.norm(np.array(TRUE["position"]))
    assert not info["stale"]
    assert all(row["inlier"] for row in info["pairs"])


def test_wrong_pair_is_flagged_and_dropped_with_enough_pairs(tmp_path):
    eng = mk(tmp_path)
    cam, _ = make_photo(eng)
    C(eng, "add_layer", type="reference", name="p", props={"path": "photo.png"})
    prs = good_pairs(eng, cam, 10, seed=5)
    for k, (px, py, x, y) in enumerate(prs):
        if k == 3:
            px, py = (px + 300 if px < PW / 2 else px - 300), (py + 120 if py < PH / 2 else py - 120)  # a wrong click, still inside the picture
        C(eng, "add_item", layer="p", list_name="pairs", item={"img": [px, py], "at": [x, y], "space": "m"})
    info = C(eng, "get_layer", layer="p", detail="stats")
    assert info["solve"]["model"] == "pinhole"
    assert [r["inlier"] for r in info["pairs"]].count(False) == 1 and info["pairs"][3]["inlier"] is False
    assert any("pair 4" in h for h in info["solve"]["hints"])
    assert abs(info["solve"]["camera"]["pitch_deg"] - TRUE["pitch_deg"]) < 1.0


def test_homography_exact_on_a_top_down_picture(tmp_path):
    eng = mk(tmp_path)
    png, info = __import__("ridgelifter.render", fromlist=["x"]).render_view(eng.project, eng.evaluation(), "hillshade", None, 800, False, False, False, None)
    Path(eng.root, "top.png").write_bytes(png)
    x0, y0, x1, y1 = info["image_extent_m"]
    W, H = info["image_size"]
    C(eng, "add_layer", type="reference", name="top", props={"path": "top.png"})
    pts = [(0.15, 0.2), (0.85, 0.2), (0.85, 0.8), (0.15, 0.85), (0.5, 0.5)]
    for fx, fy in pts:
        x, y = x0 + fx * (x1 - x0), y0 + (1 - fy) * (y1 - y0)
        r = C(eng, "add_item", layer="top", list_name="pairs", item={"img": [fx * W, fy * H], "at": [x, y], "space": "m"})
    assert r["model"] == "homography" and r["mean_error_px"] < 0.05
    out = C(eng, "sample", at="picture_to_map", args={"points": [[W * 0.3, H * 0.7]], "space": "m"})["points"][0]
    assert out["ok"] and out["at"] == pytest.approx([x0 + 0.3 * (x1 - x0), y0 + 0.3 * (y1 - y0)], abs=1.0)


def test_coplanar_pairs_say_what_to_do(tmp_path):
    eng = Engine(tmp_path, new_project(RES, MPP))
    C(eng, "add_layer", type="island", name="Flat", points=ISLAND, props={"base_height_m": 40, "fill": {"type": "flat"}})
    cam = true_cam()
    img, _ = RC.render_from_camera(eng.project, eng.evaluation(), cam, 960)
    Image.fromarray(img).save(Path(eng.root) / "f.png")
    C(eng, "add_layer", type="reference", name="flat", props={"path": "f.png"})
    T = terrain_of(eng)
    n = 0
    for x, y in [(0.3, 0.4), (0.7, 0.4), (0.7, 0.7), (0.3, 0.7), (0.5, 0.55), (0.4, 0.3), (0.6, 0.65)]:
        X, Y = x * EXT, y * EXT
        uv, d = cam.project(np.array([[X, Y, float(T.z(X, Y))]]))
        if d[0] > 0 and 0 < uv[0, 0] < PW and 0 < uv[0, 1] < PH:
            r = C(eng, "add_item", layer="flat", list_name="pairs", item={"img": uv[0].tolist(), "at": [X, Y], "space": "m"})
            n += 1
    assert n >= 6
    info = C(eng, "get_layer", layer="flat", detail="stats")
    # a flat scene still gives a camera (its perspective fixes the focal length), with a warning that heights would make it trustworthy
    c = info["solve"]["camera"]
    assert info["solve"]["model"] == "pinhole" and abs(c["pitch_deg"] - TRUE["pitch_deg"]) < 3.0 and abs(c["fov_v_deg"] - TRUE["fov_v_deg"]) < 0.08 * TRUE["fov_v_deg"]
    assert any("one height" in h for h in info["solve"]["hints"])


def test_errors_are_plain(tmp_path):
    eng = mk(tmp_path)
    make_photo(eng)
    C(eng, "add_layer", type="reference", name="p", props={"path": "photo.png"})
    with pytest.raises(ModelError, match="outside the picture"):
        C(eng, "add_item", layer="p", list_name="pairs", item={"img": [5000, 10], "at": [0.5, 0.5]})
    r = C(eng, "add_item", layer="p", list_name="pairs", item={"img": [100, 100], "at": [0.2, 0.2]})
    assert not r["solved"] and "4" in r["not_solved_because"]
    with pytest.raises(ModelError, match="at least 4"):
        C(eng, "align", layer="p", op="solve_camera")
    with pytest.raises(ModelError, match="not solved"):
        C(eng, "render", view="compare", size=1100, args={"layer": "p"})
    with pytest.raises(ModelError, match="outside the generator folder"):
        C(eng, "add_layer", type="reference", props={"path": str(tmp_path.parent / "elsewhere.png")})
    (Path(eng.root) / "notes.txt").write_text("not a picture")
    with pytest.raises(ModelError, match="could not be read as a picture"):
        C(eng, "add_layer", type="reference", props={"path": "notes.txt"})
    with pytest.raises(ModelError, match="no layer"):
        C(Engine(tmp_path / "x", new_project(65, 100)), "get_layer", layer="photo", detail="stats")


# -- the document ------------------------------------------------------------------------------------------


def test_reference_roundtrip_undo_and_picture_copy(solved, tmp_path):
    eng, cam, _ = solved
    lay = next(x for x in eng.project.layers if x["type"] == "reference")
    assert lay["image"]["path"].startswith("references/") and (eng.root / lay["image"]["path"]).is_file()
    assert (lay["image"]["width"], lay["image"]["height"]) == (PW, PH) and lay["solve"]["model"] == "pinhole"
    f = tmp_path / "saved.rl.json"
    C(eng, "project", action="save", args={"path": str(f)})
    eng2 = Engine(tmp_path / "w2", new_project(65, 100), root=tmp_path)
    C(eng2, "project", action="open", args={"path": str(f)})
    lay2 = next(x for x in eng2.project.layers if x["type"] == "reference")
    assert len(lay2["pairs"]) == 8 and lay2["solve"]["camera"]["fov_v_deg"] == lay["solve"]["camera"]["fov_v_deg"]
    n = len(eng.project.layers[-1]["pairs"])
    rm = C(eng, "remove_item", layer="coast photo", path="pairs[3]")
    assert len(next(x for x in eng.project.layers if x["type"] == "reference")["pairs"]) == n - 1
    C(eng, "history", action="undo", id=rm["history_id"])
    assert len(next(x for x in eng.project.layers if x["type"] == "reference")["pairs"]) == n
    # a reference layer never changes the terrain
    h0 = eng.evaluation().height.copy()
    C(eng, "update_item", layer="coast photo", path="pairs[1]", value={"enabled": False})
    assert np.array_equal(h0, eng.evaluation().height)


def test_stale_after_terrain_change(solved):
    eng, _, _ = solved
    C(eng, "update_layer", layer="Isle", changes={"base_height_m": 150})
    info = C(eng, "get_layer", layer="coast photo", detail="stats")
    assert info["stale"] and any("run solve_camera again" in h for h in info["solve"]["hints"])
    r = C(eng, "align", layer="coast photo", op="solve_camera")
    assert not C(eng, "get_layer", layer="coast photo", detail="stats")["stale"] and r["model"] in ("pinhole", "homography")


# -- space "img" -----------------------------------------------------------------------------------------------


def test_space_img_places_picture_points_on_the_terrain(solved):
    eng, cam, _ = solved
    T = terrain_of(eng)
    x, y = 0.5 * EXT, 0.25 * EXT  # on the island, south of the mesa: nothing in front of it
    uv, _ = cam.project(np.array([[x, y, float(T.z(x, y))]]))
    r = C(eng, "markup", action="add", args={"kind": "pin", "points": [uv[0].tolist()], "space": "img", "text": "from the picture"})
    assert r["ok"]
    lay = next(l for l in eng.project.layers if l["type"] == "markup")
    px, py = lay["items"][-1]["points"][0]
    assert np.hypot(px - x, py - y) < 0.02 * EXT  # within ~2 % of the map from a picture point
    # with a height the point sits on that plane (a summit 120 m up lands a little further along the ray)
    r2 = C(eng, "markup", action="add", args={"kind": "pin", "points": [uv[0].tolist() + [float(T.z(x, y)) + 60.0]], "space": "img", "text": "elevated"})
    q = next(l for l in eng.project.layers if l["type"] == "markup")["items"][-1]["points"][0]
    assert np.hypot(q[0] - px, q[1] - py) > 5.0
    # a point in the sky is refused, plainly
    with pytest.raises(ModelError, match=r"picture point 1 \(picture px \[480, 2\]\) .*(horizon|misses the terrain)"):
        C(eng, "markup", action="add", args={"kind": "pin", "points": [[PW / 2, 2]], "space": "img", "text": "sky"})
    # the reverse
    back = C(eng, "sample", at="map_to_picture", args={"points": [[x, y]], "space": "m"})["points"][0]
    assert back["in_picture"] and back["img"] == pytest.approx(uv[0].tolist(), abs=3.0)


def test_space_img_without_a_reference_is_refused(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError, match="needs a reference"):
        C(eng, "markup", action="add", args={"kind": "pin", "points": [[10, 10]], "space": "img", "text": "x"})


# -- images -------------------------------------------------------------------------------------------------------


def test_warp_and_compare_images(solved):
    eng, cam, _ = solved
    r = C(eng, "render", view="reference_warp", size=600, args={"layer": "coast photo"})
    assert isinstance(r, ImageResult) and png_arr(r.png).std() > 5 and r.info["model"] == "pinhole"
    for mode in ("side_by_side", "blend", "split", "difference"):
        c = C(eng, "render", view="compare", size=480, args={"layer": "coast photo", "mode": mode})
        a = png_arr(c.png)
        assert a.std() > 5
        if mode == "side_by_side":
            assert a.shape[1] > a.shape[0] * 2 and c.info["camera"]["fov_v_deg"] == pytest.approx(TRUE["fov_v_deg"], rel=0.02)
    # the terrain rendered from the SOLVED camera agrees with the picture: mean abs difference is small where both cover
    cc = C(eng, "render", view="compare", size=480, args={"layer": "coast photo", "mode": "difference"})
    d = png_arr(cc.png)[..., 0] / 255.0  # red = difference
    assert d.mean() < 0.12
    m = C(eng, "render", view="compare", size=500, args={"layer": "coast photo", "view": "hillshade", "mode": "side_by_side"})
    assert png_arr(m.png).std() > 5


# -- assist: propose, never apply ------------------------------------------------------------------------------------


def terrain_state(eng):
    return [l for l in eng.project.to_dict()["layers"] if l["type"] not in ("markup", "reference")]


def test_shape_from_picture_proposes_markup_and_never_changes_terrain(solved):
    eng, cam, _ = solved
    T = terrain_of(eng)
    x, y = 0.5 * EXT, 0.5 * EXT  # the mesa's top: land colour
    C(eng, "generate", kind="rectify", layer="coast photo", args={"size": 600})
    before = terrain_state(eng)
    r = C(eng, "derive_shape", op="from_picture", args={"reference": "coast photo", "samples": [[x, y]], "space": "m", "tolerance": 22, "text": "land colour"})
    assert r["ok"] and r["markup_layer"] == "Proposals (agent)" and r["proposals"] and r["proposals"][0]["area_km2"] > 0.2 and r["pieces"] >= 1
    assert terrain_state(eng) == before
    items = C(eng, "markup", action="list", args={"layer": "Proposals (agent)", "space": "m"})
    assert items and items[-1]["kind"] == "polygon" and len(items[-1]["points"]) >= 3 and items[-1]["props"]["from_reference"] == "coast photo"
    with pytest.raises(ModelError, match="sample 1"):
        C(eng, "derive_shape", op="from_picture", args={"samples": [[PW + 50, 10]], "space": "img"})
    with pytest.raises(ModelError, match="samples"):
        C(eng, "derive_shape", op="from_picture", args={})


def test_snap_to_edge_proposes_per_vertex_shifts(solved):
    eng, _, _ = solved
    before = terrain_state(eng)
    r = C(eng, "generate", kind="reference_edge_snap", args={"target": "Isle", "max_m": 400})
    assert r["ok"] and r["markup_layer"] == "Proposals (agent)" and len(r["vertices"]) == len(ISLAND)
    assert terrain_state(eng) == before
    assert any("shift_m" in v for v in r["vertices"]) and r["largest_shift_m"] <= 400 * 1.05
    r2 = C(eng, "generate", kind="reference_edge_snap", args={"target": "Isle", "vertices": [0, 2], "max_m": 200})
    assert [v["vertex"] for v in r2["vertices"]] == [0, 2]
    with pytest.raises(ModelError, match="0\\.\\."):
        C(eng, "generate", kind="reference_edge_snap", args={"target": "Isle", "vertices": [99]})


def test_measure_in_metres(solved):
    eng, cam, _ = solved
    T = terrain_of(eng)
    a, b = (0.3 * EXT, 0.55 * EXT), (0.7 * EXT, 0.55 * EXT)
    uv, d = cam.project(np.array([[*a, float(T.z(*a))], [*b, float(T.z(*b))]]))
    assert (d > 0).all()
    m = C(eng, "sample", at="measure_reference", args={"shapes": [{"kind": "line", "points": uv.tolist(), "label": "span"}]})["shapes"][0]
    assert m["length_m"] == pytest.approx(0.4 * EXT, rel=0.05) and m["along_ground_m"] >= m["length_m"]
    sq = [[0.3, 0.4], [0.5, 0.4], [0.5, 0.6], [0.3, 0.6]]
    m2 = C(eng, "sample", at="measure_reference", args={"shapes": [{"kind": "polygon", "points": sq}], "space": "norm"})["shapes"][0]
    assert m2["area_m2"] == pytest.approx((0.2 * EXT) ** 2, rel=0.01) and m2["long_short_ratio"] == pytest.approx(1.0, abs=0.05)


# -- HTTP ---------------------------------------------------------------------------------------------------------


def test_upload_image_and_warp_endpoints(tmp_path):
    from fastapi.testclient import TestClient

    from ridgelifter.server import create_app

    eng = mk(tmp_path)
    cam, img = make_photo(eng)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=90)
    c = TestClient(create_app(eng), base_url="http://localhost")
    r = c.post("/api/reference/upload?name=my photo.jpg", content=buf.getvalue())
    assert r.status_code == 200 and r.json()["ok"], r.text
    lid = r.json()["layer_id"]
    assert c.get(f"/api/reference/{lid}/image").status_code == 200
    assert Image.open(io.BytesIO(c.get(f"/api/reference/{lid}/image").content)).size == (PW, PH)
    assert c.get(f"/api/reference/{lid}/warp.png").status_code == 400  # not solved yet, said plainly
    for px, py, x, y in good_pairs(eng, cam, 7):
        C(eng, "add_item", layer=lid, list_name="pairs", item={"img": [px, py], "at": [x, y], "space": "m"})
    w = c.get(f"/api/reference/{lid}/warp.png?size=400")
    assert w.status_code == 200
    rgba = np.asarray(Image.open(io.BytesIO(w.content)))
    assert rgba.shape[2] == 4 and 0.05 < (rgba[..., 3] > 0).mean() < 0.95
    assert len(__import__("json").loads(w.headers["x-image-extent"])) == 4
    assert c.post("/api/reference/upload?name=x.png", content=b"").status_code == 400
    assert c.post("/api/reference/upload?name=x.png", content=b"not an image").status_code == 400
    # the upload folder is left clean
    assert not any((eng.root / "references" / "_incoming").glob("*"))


def test_top_down_flat_picture_uses_the_homography_and_says_why(tmp_path):
    eng = Engine(tmp_path, new_project(RES, MPP))
    C(eng, "add_layer", type="island", name="Flat", points=ISLAND, props={"base_height_m": 40, "fill": {"type": "flat"}})
    cam = RC.Camera.look([EXT / 2, EXT / 2, 9000.0], 0, 90, 0, 40, 800, 800)
    img, _ = RC.render_from_camera(eng.project, eng.evaluation(), cam, 800)
    Image.fromarray(img).save(Path(eng.root) / "d.png")
    C(eng, "add_layer", type="reference", name="down", props={"path": "d.png"})
    for fx, fy in [(0.2, 0.2), (0.8, 0.25), (0.75, 0.8), (0.25, 0.75), (0.5, 0.5), (0.35, 0.4)]:
        X, Y = (fx - 0.5) * 6000 + EXT / 2, (0.5 - fy) * 6000 + EXT / 2
        uv, _ = cam.project(np.array([[X, Y, 40.0]]))
        C(eng, "add_item", layer="down", list_name="pairs", item={"img": uv[0].tolist(), "at": [X, Y], "space": "m"})
    s = C(eng, "get_layer", layer="down", detail="stats")["solve"]
    assert s["model"] == "homography" and any("straight down" in h for h in s["hints"])
