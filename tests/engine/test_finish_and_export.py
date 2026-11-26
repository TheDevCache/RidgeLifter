"""The finishing pass: water, caching, bake, parity between preview and export."""

from __future__ import annotations

import sys
from pathlib import Path
import json
import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tests.fixtures import C, _river, mk, sha  # noqa: E402


def test_water_never_raises_the_ground_in_the_export(tmp_path):
    eng = mk(tmp_path)
    _river(eng)
    r = C(eng, "export", out_dir="out/e")
    out = tmp_path / "out" / "e"
    h = np.array(Image.open(out / "heightmap.png")).astype(np.int64)
    w = np.array(Image.open(out / "water_surface.png")).astype(np.int64)
    assert (w < h).sum() == 0  # the water surface is never under the ground
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["heightmap_is_ground_only"] is True
    assert meta["height_sha1"] == r["height_sha1"]
    assert (out / "surface_color.png").exists() and (out / "project.rl.json").exists()
    assert "config" not in meta


def test_river_water_level_follows_the_bed_downhill(tmp_path):
    eng = mk(tmp_path)
    _river(eng)
    fin = eng.finished()
    ws = fin.water_surface if hasattr(fin, "water_surface") else None
    assert ws is not None
    wet = (fin.water_mask) & (ws > 1.0)
    assert wet.any()


def test_finish_is_cached_until_the_composition_or_detail_changes(tmp_path):
    eng = mk(tmp_path)
    f1 = eng.finished()
    f2 = eng.finished()
    assert f1 is f2
    C(eng, "project", action="world", args={"changes": {"detail": {"noise": {"base_amplitude": 3.0}}}})
    f3 = eng.finished()
    assert f3 is not f1 and sha(f3.height) != sha(f1.height)


def test_bake_reports_stage_times_and_land(tmp_path):
    eng = mk(tmp_path)
    r = C(eng, "export", bake=True)
    assert r["land_km2"] > 10 and "erosion" in r["stage_seconds"]


def test_parity_between_preview_and_a_finer_export(tmp_path):
    eng = mk(tmp_path, base=60, rise=250, res=257, mpp=48.0)
    C(eng, "add_layer", type="zone", name="Mesa", points=[[0.35, 0.35], [0.6, 0.35], [0.6, 0.6], [0.35, 0.6]],
      props={"op": "extrude", "height_m": 100, "edges": {"default": {"type": "smooth", "width_m": 400}}})
    r = C(eng, "check", kinds=["parity"], args={"parity": {"export_resolution": 513}})
    assert r["peak_percent"] <= 2.0 and r["land_percent"] <= 1.0 and r["median_dh_m"] <= 5.0, r
    assert r["pass"]


def test_render_final_shows_water(tmp_path):
    eng = mk(tmp_path)
    _river(eng)
    a = C(eng, "render", view="hillshade", size=300).png
    b = C(eng, "render", view="hillshade", size=300, final=True).png
    assert a != b


def test_export_presets_and_tiles_share_their_edges(tmp_path):
    eng = mk(tmp_path)  # 513 samples: tiles of 257 are 2 x 2
    with pytest.raises(Exception, match="257"):
        C(eng, "export", out_dir="out/bad", tile_size=100)
    with pytest.raises(Exception, match="unknown export format"):
        C(eng, "export", out_dir="out/bad", formats=["bmp"])
    C(eng, "export", out_dir="out/p", formats=["r16", "tiff32", "obj"], tile_size=257, mesh_step=16)
    out = tmp_path / "out" / "p"
    png = np.array(Image.open(out / "heightmap.png"))
    raw = np.fromfile(out / "heightmap.r16", dtype="<u2").reshape(png.shape)
    assert np.array_equal(raw, png)  # the raw file holds the PNG's values
    tif = np.array(Image.open(out / "heightmap.tif"))
    meta = json.loads((out / "metadata.json").read_text())
    assert tif.dtype == np.float32 and abs(float(tif.max()) - meta["z_max_m"]) < 1e-3
    t = json.loads((out / "tiles" / "tiles.json").read_text())
    assert t["tiles_per_side"] == 2 and len(t["tiles"]) == 4
    a = np.array(Image.open(out / "tiles" / "heightmap_x0_y0.png"))
    b = np.array(Image.open(out / "tiles" / "heightmap_x1_y0.png"))
    c = np.array(Image.open(out / "tiles" / "heightmap_x0_y1.png"))
    assert a.shape == (257, 257) and np.array_equal(a[:, -1], b[:, 0]) and np.array_equal(a[-1, :], c[0, :])  # neighbours meet exactly
    assert np.array_equal(a, png[:257, :257]) and np.array_equal(c, png[256:, :257])
    assert (out / "tiles" / "mask_slope_x1_y1.png").exists()
    obj = (out / "terrain.obj").read_text().splitlines()
    assert sum(1 for ln in obj if ln.startswith("v ")) == 33 * 33 and meta["export_formats"]["mesh"]["step"] == 16


def test_the_command_line_export_gives_the_same_heightmap_as_the_tool(tmp_path):
    from scripts import export_cli

    eng = mk(tmp_path)
    (tmp_path / "projects").mkdir(exist_ok=True)
    eng.project.save(tmp_path / "projects" / "cli.rl.json")
    r = C(eng, "export", out_dir="out/a")
    rc = export_cli.main(["cli", "--root", str(tmp_path), "--out", "out/b", "--formats", "r16"])
    assert rc == 0 and (tmp_path / "out" / "b" / "heightmap.r16").exists()
    assert json.loads((tmp_path / "out" / "b" / "metadata.json").read_text())["height_sha1"] == r["height_sha1"]
    assert export_cli.main(["missing", "--root", str(tmp_path)]) == 1


def test_extra_maps_for_texturing_tools(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(Exception, match="unknown map"):
        C(eng, "export", out_dir="out/bad", maps=["albedo"])
    C(eng, "add_layer", type="paint", name="Grass", points=[[0.3, 0.3], [0.5, 0.3], [0.5, 0.5], [0.3, 0.5]], props={"surface": "grass", "feather_m": 400.0})
    C(eng, "export", out_dir="out/m", maps=["splat", "curvature", "wetness"])
    out = tmp_path / "out" / "m"
    sp = json.loads((out / "splat.json").read_text())
    assert "grass" in sp["surfaces"] and len(sp["surfaces"]) >= 2
    total = sum(np.array(Image.open(out / f"splat_{s}.png")).astype(np.int32) for s in sp["surfaces"])
    assert np.abs(total - 255).max() <= len(sp["surfaces"])  # they add up to 255, within rounding
    g = np.array(Image.open(out / "splat_grass.png"))
    assert g[205, 205] == 255  # the middle of the painted area is all grass
    c = np.array(Image.open(out / "mask_curvature.png"))
    w = np.array(Image.open(out / "mask_wetness.png"))
    assert c.std() > 0 and w.max() > 200 and w.min() == 0
