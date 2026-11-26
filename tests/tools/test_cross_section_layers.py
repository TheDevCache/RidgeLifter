"""v7.2 A7: the cross-section's per-layer readout includes rivers (water, ground, carve) and every other layer that changes the height."""

from __future__ import annotations

from tests.fixtures import C, _river, m, mk


def test_the_section_across_a_river_reports_its_water_and_carve_and_every_height_layer(tmp_path):
    eng = mk(tmp_path)
    _river(eng)
    C(eng, "add_layer", type="hill", name="Knoll", props={"center": m(0.3, 0.5), "radius_m": 900.0, "height_m": 40.0})
    p0, p1 = [0.25, 0.3], [0.75, 0.3]
    out = C(eng, "sample", at="line", args={"p0": p0, "p1": p1, "space": "norm", "output": "data", "samples": 400})
    assert {"Isle", "R", "Knoll"} <= set(out["layers_after"])
    rv = out["rivers"]["R"]
    water = [v for v in rv["water_m"] if v is not None]
    assert water, "the section crosses the river, so its water surface is there"
    assert max(rv["carve_m"]) > 1.0
    i = max(range(len(rv["carve_m"])), key=lambda k: rv["carve_m"][k])
    assert rv["water_m"][i] is not None and rv["water_m"][i] <= out["layers_after"]["R"][i] + 0.5 + 8.0
    ground = C(eng, "sample", at="line", args={"p0": p0, "p1": p1, "space": "norm", "output": "data", "mode": "ground"})
    assert "rivers" not in ground and "layers_after" not in ground
