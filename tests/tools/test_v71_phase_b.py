"""v7.1 phase B: a world with no sea (B1), the height datum (B2), roads and rivers as lines (B3), the border (B4), extra export folders (B5), the mesa that rendered grey (B6), heightmaps in (B7)."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scipy import ndimage

from core.views import SURFACE_PALETTE
from core.masks import SURFACE_IDS
from ridgelifter import field_docs as FD
from ridgelifter.engine import Engine
from ridgelifter.file_access import FileAccess
from ridgelifter.model import ModelError, new_project
from ridgelifter.tools import call_tool

RES, MPP = 129, 8.0
EXT = (RES - 1) * MPP


def C(eng, tool, **a):
    return call_tool(eng, tool, a)


def inland(tmp_path) -> Engine:
    eng = Engine(tmp_path, new_project(RES, MPP))
    C(eng, "project", action="new", args={"resolution": RES, "metres_per_pixel": MPP, "preset": "inland"})
    return eng


def read_tiff(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path), dtype=np.float64)


def at(h: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return ndimage.map_coordinates(h, [(EXT - xy[:, 1]) / MPP, xy[:, 0] / MPP], order=1, mode="nearest")


# -- B1 ---------------------------------------------------------------------------------------------------------------------------


def test_the_inland_preset_has_no_sea_no_coast_and_a_surface_that_follows_the_ground(tmp_path):
    eng = inland(tmp_path)
    w = eng.project.world
    assert w["sea"] is False and w["max_elevation_m"] == 400.0
    assert [x["type"] for x in eng.project.layers] == ["land"]
    fin = eng.finished()
    assert float(fin.masks["coast"].max()) == 0.0 and C(eng, "sample", at="points", args={"points": [[0.5, 0.5]], "final": True})[0]["masks"]["coast"] == 0.0
    assert not fin.water_mask.any() and (fin.height > w["sea_level_m"]).all()
    surf = set(np.unique(fin.masks["surface"]).tolist())
    assert SURFACE_IDS["water"] not in surf and SURFACE_IDS["sand"] not in surf  # no coast, so no beach
    assert all(x["code"] != "W_NO_ISLAND" for x in eng.warnings())


def test_the_island_preset_is_the_old_new_project_and_a_bad_preset_is_refused(tmp_path):
    eng = Engine(tmp_path, new_project(65, 8.0))
    C(eng, "project", action="new", args={"resolution": 65, "metres_per_pixel": 8, "preset": "island"})
    assert eng.project.world["sea"] is True and eng.project.layers == []
    with pytest.raises(ModelError, match="preset"):
        C(eng, "project", action="new", args={"preset": "moon"})


def test_no_sea_means_no_clamp_ground_below_the_datum_stays_land(tmp_path):
    eng = inland(tmp_path)
    C(eng, "update_layer", layer="Land", changes={"base_m": -30, "amplitude_m": 5})
    fin = eng.finished()
    assert fin.height.max() < 0 and not fin.water_mask.any() and float(fin.masks["coast"].max()) == 0.0


# -- B2 ---------------------------------------------------------------------------------------------------------------------------


def test_datum_lowest_puts_the_minimum_at_zero_and_the_png_does_not_change(tmp_path):
    eng = inland(tmp_path)
    a = C(eng, "export", out_dir="sea", formats=["tiff32", "r16"])
    b = C(eng, "export", out_dir="low", formats=["tiff32", "r16"], datum="lowest")
    c = C(eng, "export", out_dir="ten", formats=["tiff32"], datum=10)
    t_sea, t_low, t_ten = (read_tiff(eng.root / d / "heightmap.tif") for d in ("sea", "low", "ten"))
    assert t_low.min() == pytest.approx(0.0, abs=1e-4)
    assert t_low == pytest.approx(t_sea - t_sea.min(), abs=1e-3)
    assert t_ten == pytest.approx(t_sea - 10.0, abs=1e-3)
    meta = json.loads((eng.root / "low" / "metadata.json").read_text())
    assert meta["datum"]["mode"] == "lowest" and meta["datum"]["offset_m"] == pytest.approx(t_sea.min(), abs=1e-3)
    assert meta["z_min_m"] == pytest.approx(0.0, abs=1e-3)
    assert np.array_equal(np.asarray(Image.open(eng.root / "sea" / "heightmap.png")), np.asarray(Image.open(eng.root / "low" / "heightmap.png")))
    assert (eng.root / "sea" / "heightmap.r16").read_bytes() == (eng.root / "low" / "heightmap.r16").read_bytes()
    with pytest.raises(ModelError, match="datum"):
        C(eng, "export", out_dir="x", datum="moon")


# -- B3 ---------------------------------------------------------------------------------------------------------------------------


def test_lines_json_follows_the_exported_surface_and_lines_csv_agrees(tmp_path):
    eng = inland(tmp_path)
    C(eng, "add_layer", type="network", name="Road", points=[[0.2, 0.2], [0.5, 0.4], [0.8, 0.3]], props={"kind": "path"})
    C(eng, "add_layer", type="network", name="Creek", points=[[0.2, 0.8], [0.5, 0.6], [0.8, 0.7]], props={"kind": "river", "defaults": {"channel_width_m": 20, "depth_m": 3}})
    C(eng, "export", out_dir="ex", formats=["tiff32"], datum="lowest", lines=True)
    out = eng.root / "ex"
    doc = json.loads((out / "lines.json").read_text())
    h = read_tiff(out / "heightmap.tif")
    assert {ln["name"] for ln in doc["lines"]} == {"Road", "Creek"} and doc["datum"]["mode"] == "lowest"
    for ln in doc["lines"]:
        pts = np.array(ln["points"])
        assert np.abs(at(h, pts[:, :2]) - pts[:, 2]).max() < 0.05
        assert len(ln["width_m"]) == len(pts)
        d = np.hypot(*np.diff(pts[:, :2], axis=0).T)
        assert d.max() <= MPP * 1.001
    road = next(ln for ln in doc["lines"] if ln["name"] == "Road")
    assert "surface_m" in road and len(road["surface_m"]) == len(road["points"])
    rows = (out / "lines.csv").read_text().splitlines()
    assert rows[0].startswith("layer,name,kind") and len(rows) == 1 + sum(len(ln["points"]) for ln in doc["lines"])
    only = C(eng, "export", out_dir="ex2", lines=["path"])
    assert {ln["kind"] for ln in json.loads((eng.root / "ex2" / "lines.json").read_text())["lines"]} == {"path"}
    with pytest.raises(ModelError, match="kind"):
        C(eng, "export", out_dir="ex3", lines=["motorway"])


# -- B4 ---------------------------------------------------------------------------------------------------------------------------


def test_the_border_strip_is_flat_after_erosion_and_fade_ends_at_the_height(tmp_path):
    eng = inland(tmp_path)
    C(eng, "project", action="world", args={"changes": {"detail": {"erosion": {"droplets": 20000}}, "border": {"width_m": 80, "mode": "flatten", "feather_m": 160}}})
    assert eng.project.world["border"]["width_m"] == 80.0 and eng.project.world["border"]["mode"] == "flatten"
    h = eng.finished().height
    k = int(80 / MPP)
    strip = np.zeros(h.shape, dtype=bool)
    strip[: k + 1] = strip[-k - 1 :] = True
    strip[:, : k + 1] = strip[:, -k - 1 :] = True
    assert float(h[strip].max() - h[strip].min()) < 0.1
    assert h[RES // 2, RES // 2] != pytest.approx(float(h[strip][0]), abs=0.5)  # the middle is still terrain
    C(eng, "project", action="world", args={"changes": {"border": {"mode": "fade", "height_m": 25.0}}})
    assert eng.project.world["border"]["width_m"] == 80.0  # a part of the border changes just that part
    h2 = eng.finished().height
    assert float(np.abs(h2[0] - 25.0).max()) < 0.01 and float(np.abs(h2[:, -1] - 25.0).max()) < 0.01
    C(eng, "project", action="world", args={"changes": {"border": {"width_m": 0}}})
    assert eng.finished().height[0, 5] != pytest.approx(25.0, abs=0.5)
    with pytest.raises(ModelError, match="mode"):
        C(eng, "project", action="world", args={"changes": {"border": {"mode": "wall"}}})


# -- B5 ---------------------------------------------------------------------------------------------------------------------------


def test_an_export_folder_outside_the_generator_folder_needs_to_be_listed_by_the_person(tmp_path):
    root, listed, other = tmp_path / "root", tmp_path / "listed", tmp_path / "other"
    for d in (root, listed, other):
        d.mkdir()
    cfgfile = tmp_path / "export_dirs.txt"
    cfgfile.write_text(f"# the game project\n{listed}\n", encoding="utf-8")
    eng = Engine(root, new_project(65, 8.0))
    eng.access = FileAccess(root, export_dirs_file=cfgfile)
    C(eng, "add_layer", type="land", name="Land")
    r = C(eng, "export", out_dir=str(listed / "terrain"))
    assert (listed / "terrain" / "heightmap.png").is_file() and r["ok"]
    with pytest.raises(ModelError) as e:
        C(eng, "export", out_dir=str(other / "terrain"))
    assert "export_dirs.txt" in str(e.value) and "only the person" in str(e.value).lower() and not (other / "terrain").exists()
    assert C(eng, "export", out_dir="inside")["ok"]  # under the generator folder: always fine


def test_no_tool_can_reach_the_file_that_lists_the_folders(tmp_path):
    cfgfile = tmp_path / "export_dirs.txt"
    cfgfile.write_text("x", encoding="utf-8")
    acc = FileAccess(tmp_path, export_dirs_file=cfgfile)
    assert not acc.ok(cfgfile) and not acc.ok(tmp_path / "data_root.txt") and acc.ok(tmp_path / "projects" / "a.rl.json")
    eng = Engine(tmp_path, new_project(65, 8.0))
    eng.access = acc
    from ridgelifter.toolkit import _resolve_path

    with pytest.raises(ModelError):
        _resolve_path(eng, str(cfgfile), False)


# -- B6 ---------------------------------------------------------------------------------------------------------------------------


def test_a_low_mesa_is_not_rock_on_top_in_the_preview_either(tmp_path):
    eng = inland(tmp_path)
    C(eng, "add_layer", type="hill", name="mesa", points=[[0.5, 0.5]], props={"radius_m": 180, "height_m": 35, "profile": {"type": "mesa"}})
    C(eng, "add_layer", type="paint", name="rock on slopes", props={"surface": "rock", "rule": {"slope_min_deg": 25, "soft_deg": 4}})
    grass, rock = SURFACE_PALETTE[SURFACE_IDS["grass"]], SURFACE_PALETTE[SURFACE_IDS["rock"]]
    for final in (False, True):
        im = np.asarray(Image.open(io.BytesIO(C(eng, "render", view="surface", size=512, final=final, grid=False, outlines=False).png)).convert("RGB"))
        assert tuple(im[256, 256]) == tuple(grass), f"the mesa top is not grass (final={final}): {im[256, 256]}"
        assert tuple(im[256, 256 + int(512 * 150 / EXT)]) == tuple(rock)  # the flank is


# -- B7 ---------------------------------------------------------------------------------------------------------------------------


def _write_png(root: Path, z_lo: float, z_hi: float) -> np.ndarray:
    (root / "references").mkdir(exist_ok=True)
    yy, xx = np.mgrid[0:RES, 0:RES].astype(np.float64)
    z = z_lo + (z_hi - z_lo) * (0.5 + 0.4 * np.sin(xx / 17.0) * np.cos(yy / 23.0))
    img = np.round((z - z_lo) / (z_hi - z_lo) * 65535.0).astype(np.uint16)
    Image.fromarray(img).save(root / "references" / "dem.png")
    return z_lo + img.astype(np.float64) / 65535.0 * (z_hi - z_lo)


def test_a_png_heightmap_as_the_base_reproduces_its_heights_within_one_16_bit_step(tmp_path):
    eng = inland(tmp_path)
    want = _write_png(eng.root, 100.0, 300.0)
    for ex in FD.EXAMPLES["relief"][:1]:
        for call in ex["calls"]:
            C(eng, call["tool"], **call["args"])
    got = eng.evaluation().height.astype(np.float64)
    assert np.abs(got - want).max() <= (300.0 - 100.0) / 65535.0 + 1e-3


def test_without_z_min_and_z_max_a_png_is_scaled_by_z_scale_and_one_alone_is_refused(tmp_path):
    eng = inland(tmp_path)
    _write_png(eng.root, 0.0, 400.0)
    C(eng, "add_layer", type="mesh", name="plain", props={"path": "references/dem.png", "units_m": MPP})
    assert eng.project.layer("plain")["place"]["z_scale"] == 400.0 and eng.project.layer("plain")["place"]["z_min_m"] is None
    with pytest.raises(ModelError, match="together"):
        C(eng, "add_layer", type="mesh", name="half", props={"path": "references/dem.png", "z_min_m": 5})


def test_the_worked_examples_run(tmp_path):
    for title, ex in [(e["title"], e) for t in ("mesh", "relief") for e in FD.EXAMPLES[t]]:
        eng = inland(tmp_path / title[:8].replace(" ", "_"))
        _write_png(eng.root, 100.0, 300.0)
        for call in ex["calls"]:
            assert C(eng, call["tool"], **call["args"])["ok"], title
        eng.evaluation()
    assert "heightmap" in C(Engine(tmp_path / "s", new_project(65, 8.0)), "schema", type="mesh")["summary"]
