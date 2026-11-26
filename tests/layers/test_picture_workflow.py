"""v7.2 D: the picture workflow in metres: the camera view over the picture, rectify, shapes from picture colours (presets), loud failures for picture points that
do not land, a close-up with a metre grid, and levelling a mesh by its base. A synthetic photo is rendered from a KNOWN camera, so the truth is known."""

from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter.model import ModelError
from tests.layers.test_reference import EXT, PH, PW, TRUE, C, good_pairs, make_photo, mk, terrain_of


def _png(res) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(res.png)).convert("RGB")).astype(float)


def _solved(tmp_path, noise=0.0, markers=None, n_pairs=8):
    eng = mk(tmp_path)
    cam, img = make_photo(eng)
    if markers:  # small red squares at known ground points
        img = img.copy()
        T = terrain_of(eng)
        for (x, y) in markers:
            uv, _ = cam.project(np.array([[x, y, float(T.z(x, y))]]))
            u, v = int(round(uv[0, 0])), int(round(uv[0, 1]))
            img[v, u] = (255, 0, 255)  # one pixel: a bigger block's centroid is not its centre once the view is oblique
        Image.fromarray(img).save(Path(eng.root) / "photo.png")
    C(eng, "add_layer", type="reference", name="coast photo", props={"path": "photo.png"})
    for px, py, x, y in good_pairs(eng, cam, n_pairs, noise=noise):
        C(eng, "add_item", layer="coast photo", list_name="pairs", item={"img": [px, py], "at": [x, y], "space": "m"})
    return eng, cam, img


@pytest.fixture()
def solved(tmp_path):
    return _solved(tmp_path)


# -- D1 --------------------------------------------------------------------------------------------------------------------


def test_camera_view_lines_the_coast_up_with_the_picture_within_the_fit_error(solved):
    eng, cam, img = solved
    r = C(eng, "render", view="camera", size=PW, args={"reference": "coast photo", "base": "outlines", "overlay": 0.5})
    assert r.info["view"] == "camera" and r.info["fit_error_px"] < 3 and "warnings" not in r.info
    out = _png(r)
    assert out.shape[:2] == (PH, PW)
    red = np.nonzero((np.abs(out - np.array([220, 30, 30])) < 60).all(axis=-1) & ((out[..., 0] - out[..., 2]) > 120))
    assert len(red[0]) > 200  # the coast was drawn
    water = (img[..., 2].astype(float) - img[..., 0]) > 100
    near_water = ndimage.binary_dilation(water, iterations=4)
    near_land = ndimage.binary_dilation(~water, iterations=4)
    on_edge = (near_water & near_land)[red]
    assert on_edge.mean() > 0.9, f"only {on_edge.mean():.2f} of the coast line lies on the picture's coast"


def test_camera_view_bases_and_side_by_side(solved):
    eng, _, _ = solved
    side = C(eng, "render", view="camera", size=480, args={"reference": "coast photo", "base": "hillshade"})
    assert _png(side).shape[1] > _png(side).shape[0] * 2
    for base in ("contours", "outlines", "surface"):
        r = C(eng, "render", view="camera", size=480, args={"reference": "coast photo", "base": base, "overlay": 0.6})
        assert _png(r).std() > 5, base
    with pytest.raises(ModelError, match="base must be"):
        C(eng, "render", view="camera", args={"reference": "coast photo", "base": "wireframe"})
    with pytest.raises(ModelError, match="overlay"):
        C(eng, "render", view="camera", args={"reference": "coast photo", "overlay": 1.5})


def test_camera_view_warns_when_the_fit_is_poor(solved):
    eng, _, _ = solved
    sol = dict(eng.project.layer("coast photo")["solve"])
    sol["mean_error_px"] = 22.0  # as if the pairs disagreed with each other
    C(eng, "update_layer", layer="coast photo", changes={"solve": sol})
    r = C(eng, "render", view="camera", size=480, args={"reference": "coast photo", "overlay": 0.5})
    assert any("fit error is 22.0 px" in w for w in r.info["warnings"])


# -- D2 --------------------------------------------------------------------------------------------------------------------

MARKS = [(0.3 * EXT, 0.35 * EXT), (0.55 * EXT, 0.3 * EXT), (0.68 * EXT, 0.6 * EXT), (0.35 * EXT, 0.7 * EXT), (0.45 * EXT, 0.5 * EXT)]


def _rect_rgba(eng, name):
    rect = eng.project.layer(name)["rectified"]
    return np.asarray(Image.open(Path(eng.root) / rect["file"]).convert("RGBA")).astype(int), rect["m_per_px"]


def _marker_errors(eng, expected, clean="clean", marked="coast photo"):
    """Where the markers (the difference between the picture with and without them, rectified) are, against where they should be: the distance for each expected point."""
    a, mpp = _rect_rgba(eng, clean)
    b, _ = _rect_rgba(eng, marked)
    w = np.abs(b[..., :3] - a[..., :3]).sum(axis=-1) * (b[..., 3] > 0) * (a[..., 3] > 0)
    lbl, n = ndimage.label(ndimage.binary_dilation(w > 40, iterations=2))
    got = []
    for k in range(1, n + 1):
        rr, cc = np.nonzero(lbl == k)
        ww = w[rr, cc].astype(float)
        if ww.sum() < 300:
            continue
        got.append((((cc + 0.5) * ww).sum() / ww.sum() * mpp, EXT - ((rr + 0.5) * ww).sum() / ww.sum() * mpp))
    errs = []
    for (x, y) in expected:
        d = [math.hypot(x - gx, y - gy) for gx, gy in got]
        errs.append(min(d) if d else float("inf"))
    return errs


def _blobs(img, pts, sigma=1.6, r=5):
    """A smooth magenta spot at each (u, v) picture position (sub-pixel exact)."""
    out = img.astype(np.float64).copy()
    yy, xx = np.mgrid[-r: r + 1, -r: r + 1].astype(float)
    for (u, v) in pts:
        iu, iv = int(round(u)), int(round(v))
        g = np.exp(-((xx - (u - iu)) ** 2 + (yy - (v - iv)) ** 2) / (2 * sigma ** 2))[..., None]
        out[iv - r: iv + r + 1, iu - r: iu + r + 1] = out[iv - r: iv + r + 1, iu - r: iu + r + 1] * (1 - g) + np.array([255.0, 0.0, 255.0]) * g
    return np.clip(out, 0, 255).astype(np.uint8)


def test_rectified_fixture_points_land_within_5_m(tmp_path):
    """The fixture points are ground control points the camera was solved from: each is marked in a large photo (one picture pixel is under 8 m of ground) and after rectifying must sit within 5 m of its map position."""
    from ridgelifter import refcam as RC

    eng = mk(tmp_path)
    W2, H2 = 3600, 2250
    cam = RC.Camera.look(TRUE["position"], TRUE["heading_deg"], TRUE["pitch_deg"], TRUE["roll_deg"], TRUE["fov_v_deg"], W2, H2)
    img, _cover = RC.render_from_camera(eng.project, eng.evaluation(), cam, W2)
    T = terrain_of(eng)
    rng = np.random.default_rng(7)
    pairs = []
    while len(pairs) < 10:
        x, y = rng.uniform(0.15, 0.85) * EXT, rng.uniform(0.08, 0.3) * EXT
        uv, d = cam.project(np.array([[x, y, float(T.z(x, y))]]))
        if d[0] > 0 and 10 < uv[0, 0] < W2 - 10 and 10 < uv[0, 1] < H2 - 10:
            pairs.append((float(uv[0, 0]), float(uv[0, 1]), float(x), float(y)))
    Image.fromarray(img).save(Path(eng.root) / "clean.png")
    Image.fromarray(_blobs(img, [(a, b) for a, b, _x, _y in pairs])).save(Path(eng.root) / "marked.png")
    for name, path in (("clean", "clean.png"), ("coast photo", "marked.png")):
        C(eng, "add_layer", type="reference", name=name, props={"path": path})
        for px, py, x, y in pairs:
            C(eng, "add_item", layer=name, list_name="pairs", item={"img": [px, py], "at": [x, y], "space": "m"})
        r = C(eng, "generate", kind="rectify", layer=name, args={"size": 1800})
    assert r["ok"] and r["error_at_pairs"]["max_m"] < 5 and r["covered_share"] > 0.05 and "warnings" not in r, r
    errs = _marker_errors(eng, [(x, y) for _a, _b, x, y in pairs])
    assert max(errs) < 5.0, errs
    lay = eng.project.layer("coast photo")
    assert lay["rectified"]["width"] == 1800 and (Path(eng.root) / lay["rectified"]["file"]).is_file()
    # undo takes the stored picture away with the edit
    C(eng, "history", action="undo", id=r["history_id"])
    assert eng.project.layer("coast photo")["rectified"] is None


def test_dense_matches_correct_a_poor_camera(tmp_path):
    eng = mk(tmp_path)
    cam, img = make_photo(eng)
    T = terrain_of(eng)
    Image.fromarray(img).save(Path(eng.root) / "clean.png")
    Image.fromarray(_blobs(img, [cam.project(np.array([[x, y, float(T.z(x, y))]]))[0][0] for x, y in MARKS])).save(Path(eng.root) / "marked.png")
    pairs = good_pairs(eng, cam, 8, noise=6.0)  # a poor camera: the pairs were clicked 6 px off
    for name, path in (("clean", "clean.png"), ("coast photo", "marked.png")):
        C(eng, "add_layer", type="reference", name=name, props={"path": path})
        for px, py, x, y in pairs:
            C(eng, "add_item", layer=name, list_name="pairs", item={"img": [px, py], "at": [x, y], "space": "m"})
    plain = C(eng, "generate", kind="rectify", layer="coast photo", args={"size": 1200})
    C(eng, "generate", kind="rectify", layer="clean", args={"size": 1200})
    plain_errs = _marker_errors(eng, MARKS)
    rng = np.random.default_rng(3)
    matches = []
    while len(matches) < 40:
        x, y = rng.uniform(0.15, 0.85, 2) * EXT
        uv, d = cam.project(np.array([[x, y, float(T.z(x, y))]]))
        if d[0] > 0 and 5 < uv[0, 0] < PW - 5 and 5 < uv[0, 1] < PH - 5:
            matches.append([float(uv[0, 0]), float(uv[0, 1]), float(x), float(y)])
    fixed = C(eng, "generate", kind="rectify", layer="coast photo", args={"size": 1200, "matches": matches})
    C(eng, "generate", kind="rectify", layer="clean", args={"size": 1200, "matches": matches})
    assert fixed["error_at_matches"]["mean_m"] < 0.5 * fixed["error_at_matches_before_correction"]["mean_m"], fixed
    assert fixed["matches"] == 40
    fixed_errs = _marker_errors(eng, MARKS)
    assert max(plain_errs) < 400 and np.mean(fixed_errs) < 0.5 * np.mean(plain_errs), (plain_errs, fixed_errs)
    assert plain["error_at_pairs"]["max_m"] > 5  # the poor camera really was off


def test_terrain_changes_that_move_features_are_warned_about(tmp_path):
    eng, _, _ = _solved(tmp_path)
    C(eng, "generate", kind="rectify", layer="coast photo", args={"size": 600})
    C(eng, "update_layer", layer="Isle", changes={"base_height_m": 60.5})  # a tiny change moves nothing visible
    pic = C(eng, "render", view="picture", size=400, args={"reference": "coast photo"})
    assert "warnings" not in pic.info
    C(eng, "update_layer", layer="mesa", changes={"height_m": 900})
    pic = C(eng, "render", view="picture", size=400, args={"reference": "coast photo"})
    assert any("rectified" in w and "rectify again" in w for w in pic.info["warnings"]), pic.info
    again = C(eng, "generate", kind="rectify", layer="coast photo", args={"size": 600})
    assert any("had changed" in w for w in again["warnings"])
    pic = C(eng, "render", view="picture", size=400, args={"reference": "coast photo"})
    assert "warnings" not in pic.info


def test_picture_view_needs_a_rectified_picture_and_draws_a_metre_grid(solved):
    eng, _, _ = solved
    with pytest.raises(ModelError, match="rectify"):
        C(eng, "render", view="picture", args={"reference": "coast photo"})
    C(eng, "generate", kind="rectify", layer="coast photo", args={"size": 800})
    whole = C(eng, "render", view="picture", size=800, args={"reference": "coast photo"})
    assert whole.info["grid_step_m"] in (1000, 2000, 5000) and whole.info["region_m"] == [0.0, 0.0, EXT, EXT]
    part = C(eng, "render", view="picture", size=800, region=[0.3, 0.3, 0.5, 0.5], args={"reference": "coast photo"})
    assert part.info["region_m"] == [round(0.3 * EXT, 1), round(0.3 * EXT, 1), round(0.5 * EXT, 1), round(0.5 * EXT, 1)]
    assert part.info["grid_step_m"] < whole.info["grid_step_m"]
    bare = C(eng, "render", view="picture", size=800, grid=False, args={"reference": "coast photo"})
    assert bare.info["grid_step_m"] is None
    assert not np.array_equal(_png(whole), _png(bare))


# -- D3 / D4 ---------------------------------------------------------------------------------------------------------------


def _poly_mask(points, res, mpp):
    from PIL import ImageDraw

    im = Image.new("L", (res, res), 0)
    ImageDraw.Draw(im).polygon([(x / mpp, (res - 1) - y / mpp) for x, y in points], fill=1)
    return np.asarray(im).astype(bool)


def test_land_preset_recovers_the_island_outline_within_2_cells(solved):
    eng, _, _ = solved
    C(eng, "generate", kind="rectify", layer="coast photo", args={"size": 1500})
    r = C(eng, "derive_shape", op="from_picture", args={"reference": "coast photo", "preset": "land", "min_area_m2": 2e6})
    assert r["ok"] and r["pieces"] >= 1 and r["area_m2"] > 5e6 and r["preset"] == "land"
    items = C(eng, "markup", action="list", args={"layer": "Proposals (agent)", "space": "m"})
    poly = max((it for it in items if it["kind"] == "polygon"), key=lambda it: len(it["points"]))["points"]
    w = eng.project.world
    res, mpp = w["resolution"], w["metres_per_pixel"]
    truth = eng.evaluation().height > w["sea_level_m"]
    edge = truth & ~ndimage.binary_erosion(truth)
    dist = ndimage.distance_transform_edt(~edge) * mpp
    ij = [(int(round(res - 1 - y / mpp)), int(round(x / mpp))) for x, y in poly]
    # the outline follows the true coast wherever it IS the coast (not where the picture's frame or a hidden slope cut it)
    near = [dist[i, j] <= 2 * mpp for i, j in ij if 0 < i < res - 1 and 0 < j < res - 1]
    assert np.mean(near) > 0.8, f"{np.mean(near):.2f} of the outline vertices lie within 2 cells of the coast"
    mine = _poly_mask([(x, y) for x, y in poly], res, mpp)
    assert (mine & truth).sum() / truth.sum() > 0.75


def test_presets_sand_and_water_and_samples_with_a_preset(solved):
    eng, _, _ = solved
    C(eng, "generate", kind="rectify", layer="coast photo", args={"size": 1000})
    water = C(eng, "derive_shape", op="from_picture", args={"reference": "coast photo", "preset": "water", "min_area_m2": 1e6})
    assert water["pieces"] >= 1 and water["area_m2"] > 1e7
    both = C(eng, "derive_shape", op="from_picture", args={"reference": "coast photo", "preset": "land", "samples": [[0.5, 0.5]], "space": "norm", "min_area_m2": 1e6})
    assert both["pieces"] == 1
    with pytest.raises(ModelError, match="preset"):
        C(eng, "derive_shape", op="from_picture", args={"preset": "lava"})
    with pytest.raises(ModelError, match="not inside the water area"):
        C(eng, "derive_shape", op="from_picture", args={"preset": "water", "samples": [[0.5, 0.5]], "space": "norm"})


def test_a_picture_point_that_does_not_land_is_an_error_naming_it(solved):
    eng, _, _ = solved
    C(eng, "generate", kind="rectify", layer="coast photo", args={"size": 600})
    with pytest.raises(ModelError, match=r"sample 2 \(picture px \[480, 3\]\)"):
        C(eng, "derive_shape", op="from_picture", args={"samples": [[480, 300], [480, 3]], "space": "img"})
    with pytest.raises(ModelError, match=r"sample 1 \(picture px \[1500, 100\]\) is outside the picture"):
        C(eng, "derive_shape", op="from_picture", args={"samples": [[1500, 100]], "space": "img"})
    with pytest.raises(ModelError, match=r"point 1 \(picture px \[480, 3\]\)"):
        C(eng, "sample", at="measure_reference", args={"shapes": [{"kind": "line", "points": [[480, 3], [480, 300]]}]})
    out = C(eng, "sample", at="picture_to_map", args={"points": [[480, 3], [480, 300]], "space": "m"})["points"]
    assert out[0]["ok"] is False and "reason" in out[0] and out[1]["ok"]


def test_the_old_seed_and_flood_tracing_is_gone(solved):
    eng, _, _ = solved
    with pytest.raises(ModelError):
        C(eng, "generate", kind="reference_outline", layer="coast photo", args={"seed": [100, 100]})


# -- D5 --------------------------------------------------------------------------------------------------------------------


def _slab_obj(root: Path, tilt_deg: float, name="scan.obj") -> None:
    """A closed island-shaped solid (a flat base, a domed top) tipped by tilt_deg about the x axis, in metres, z up."""
    n = 24
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    R = 2500.0
    ring = np.c_[R * np.cos(th) * (1 + 0.1 * np.sin(3 * th)), R * np.sin(th)]
    base = np.c_[ring, np.zeros(n)]
    top = np.c_[ring * 0.6, np.full(n, 400.0)]
    apex = np.array([[0.0, 0.0, 600.0]])
    cb = np.array([[0.0, 0.0, 0.0]])
    V = np.vstack([base, top, apex, cb])
    ia, ib = 2 * n, 2 * n + 1
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, n + j), (i, n + j, n + i)]  # sides (outward, counter-clockwise from outside)
        F += [(n + i, n + j, ia)]  # dome
        F += [(j, i, ib)]  # base, facing down
    a = np.radians(tilt_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    V = V @ Rx.T
    with open(root / name, "w") as f:
        for v in V:
            f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for t in F:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")


def _mesh_project(tmp_path, tilt_deg):
    from tests.fixtures import mk as mk_island

    eng = mk_island(tmp_path)
    (Path(eng.root) / "references").mkdir(exist_ok=True)
    _slab_obj(Path(eng.root) / "references", tilt_deg)
    C(eng, "add_layer", type="mesh", name="scan", props={"path": "references/scan.obj"})
    C(eng, "align", layer="scan", op="mesh", args={"offset": [0.5, 0.5], "space": "norm"})
    return eng


def _base_lean_deg(eng) -> float:
    """How far the mesh's downward faces lean from straight down once placed (with the layer's tilt)."""
    from ridgelifter import guide as G

    lay = eng.project.layer("scan")
    V, F = G.load_mesh("obj", G._file(eng, lay["source"]))
    P = G._place(lay, G._axes(lay, V), eng.project.world["sea_level_m"])
    T = P[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    area = np.linalg.norm(n, axis=1)
    nz = n[:, 2] / np.maximum(area, 1e-12)
    down = nz < -0.5
    ang = np.degrees(np.arccos(np.clip(-nz[down], -1, 1)))
    return float((ang * area[down]).sum() / area[down].sum())


def test_level_base_on_a_mesh_tilted_20_degrees_leaves_under_1_degree(tmp_path):
    eng = _mesh_project(tmp_path, 20.0)
    assert _base_lean_deg(eng) == pytest.approx(20.0, abs=1.0)
    r = C(eng, "align", layer="scan", op="level_base")
    assert r["ok"] and r["levelled_deg"] == pytest.approx(20.0, abs=1.0) and r["residual_deg"] < 1.0
    assert r["message"].startswith("levelled 2") and "residual" in r["message"]
    assert _base_lean_deg(eng) < 1.0
    assert "coast_height_before" in r and "coast_height_after" in r


def test_level_base_refuses_a_heightmap_and_level_coast_is_the_other_way(tmp_path):
    eng = _mesh_project(tmp_path, 8.0)
    r = C(eng, "align", layer="scan", op="level_coast")
    assert r["ok"] and r["coast_spread_after_m"] <= r["coast_spread_before_m"] + 1e-6
    # an open surface has no base
    root = Path(eng.root) / "references"
    (root / "sheet.obj").write_text("v 0 0 0\nv 1000 0 0\nv 0 1000 50\nv 1000 1000 80\nf 1 2 3\nf 2 4 3\n")
    C(eng, "add_layer", type="mesh", name="sheet", props={"path": "references/sheet.obj"})
    with pytest.raises(ModelError, match="no downward-facing base"):
        C(eng, "align", layer="sheet", op="level_base")


def test_schema_mesh_documents_tilt_up_and_units_with_an_example(tmp_path):
    from ridgelifter.engine import Engine
    from ridgelifter.model import new_project

    eng = Engine(tmp_path, new_project(65, 8.0))
    s = C(eng, "schema", type="mesh")
    flat = json.dumps(s)
    assert "level_base" in flat and "units_m" in flat and "centimetres" in flat
    ex = [e for e in s["examples"] if "centimetres" in e["title"]]
    assert ex and "tilt" in json.dumps(ex[0]) and "'y'" in ex[0]["about"]
    one = C(eng, "schema", type="mesh", field="place.tilt")
    assert "TAKEN OFF" in json.dumps(one)


def test_the_editor_underlay_is_the_rectified_picture_once_there_is_one(solved):
    from fastapi.testclient import TestClient

    from ridgelifter.server import create_app

    eng, _, _ = solved
    c = TestClient(create_app(eng), base_url="http://localhost")
    lid = eng.project.layer("coast photo")["id"]
    live = c.get(f"/api/reference/{lid}/warp.png?size=400")
    assert live.status_code == 200 and Image.open(io.BytesIO(live.content)).size[0] <= 400
    C(eng, "generate", kind="rectify", layer="coast photo", args={"size": 700})
    r = c.get(f"/api/reference/{lid}/warp.png?size=400")
    assert r.status_code == 200 and Image.open(io.BytesIO(r.content)).size == (700, 700) and json.loads(r.headers["X-Image-Extent"]) == [0.0, 0.0, EXT, EXT]
