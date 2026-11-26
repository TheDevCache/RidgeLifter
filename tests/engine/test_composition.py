"""Composition: determinism, the cache, ordering, relative heights, cliffs, corners, stack_at, edge numbers, derived shapes."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter.engine import Engine
from ridgelifter.model import ModelError
from tests.fixtures import C, ev_height, mk_core as mk, sha  # noqa: E402


def test_deterministic_same_process_and_cross_process(tmp_path):
    eng = mk(tmp_path)
    h1 = ev_height(eng).copy()
    eng.cache.clear()
    eng._ev = None
    h2 = ev_height(eng)
    assert h1.tobytes() == h2.tobytes()
    p = tmp_path / "proj.rl.json"
    C(eng, "project", action="save", args={"path": str(p)})
    code = (
        "import sys, hashlib, numpy as np; sys.path.insert(0, %r)\n"
        "from ridgelifter.model import Project; from ridgelifter.compose import evaluate\n"
        "ev = evaluate(Project.load(%r)); print(hashlib.sha1(np.ascontiguousarray(ev.height).tobytes()).hexdigest())"
    ) % (str(REPO), str(p))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == sha(h1)


def test_cache_recomputes_only_the_changed_layer_and_above(tmp_path):
    eng = mk(tmp_path)
    ev = eng.evaluation()
    assert ev.computed in (["Island", "Hill", "Mesa"], ["Mesa"], [])  # an agent edit evaluates at once for its report (v7.2 C), so the first look may find it done
    C(eng, "update_layer", layer="Mesa", changes={"height_m": 250})
    assert eng.evaluation().computed == ["Mesa"]
    C(eng, "update_layer", layer="Hill", changes={"height_m": 90})
    assert eng.evaluation().computed == ["Hill", "Mesa"]
    C(eng, "update_layer", layer="Island", changes={"base_height_m": 60})
    assert eng.evaluation().computed == ["Island", "Hill", "Mesa"]
    # nothing changed -> nothing computed (an evaluation straight from the cache)
    from ridgelifter.compose import evaluate

    assert evaluate(eng.project, eng.cache).computed == []
    assert eng.evaluation() is eng.evaluation()  # and the engine does not even re-walk the stack


def _two_abs_zones(tmp_path, combine=None) -> Engine:
    eng = mk(tmp_path, zones=False)
    box = lambda a, b: [[a, a], [b, a], [b, b], [a, b]]  # noqa: E731
    base = {"op": "set", "height_mode": "absolute", "edges": {"default": {"type": "smooth", "width_m": 100}}}
    C(eng, "add_layer", type="zone", name="A", points=box(0.3, 0.6), props={**base, "height_m": 200, **({"combine": combine} if combine else {})})
    C(eng, "add_layer", type="zone", name="B", points=box(0.45, 0.75), props={**base, "height_m": 320, **({"combine": combine} if combine else {})})
    return eng


def _overlap_cell(eng: Engine):
    mpp = eng.project.world["metres_per_pixel"]
    ext = eng.project.extent_m
    x, y = 0.52 * ext, 0.5 * ext  # inside both boxes (norm 0.52, y south 0.5)
    return x, y


def test_reordering_two_zones_is_predicted_by_the_combine_rule(tmp_path):
    # 'over' (the default for op set): the TOP layer wins in the overlap
    eng = _two_abs_zones(tmp_path / "over")
    x, y = _overlap_cell(eng)
    s = C(eng, "sample", at="stack", args={"x": x, "y": y, "space": "m"})
    assert s["height_m"] == pytest.approx(320.0, abs=0.5) and s["winner"] == "B"
    C(eng, "update_layer", layer="B", changes={"below": "A"})
    s = C(eng, "sample", at="stack", args={"x": x, "y": y, "space": "m"})
    assert s["height_m"] == pytest.approx(200.0, abs=0.5) and s["winner"] == "A"
    # 'max': order does not matter in the overlap
    eng = _two_abs_zones(tmp_path / "max", "max")
    a = C(eng, "sample", at="stack", args={"x": x, "y": y, "space": "m"})["height_m"]
    C(eng, "update_layer", layer="B", changes={"below": "A"})
    b = C(eng, "sample", at="stack", args={"x": x, "y": y, "space": "m"})["height_m"]
    assert a == pytest.approx(320.0, abs=0.5) and b == pytest.approx(320.0, abs=0.5)
    # 'min' picks the lower one whatever the order
    eng = _two_abs_zones(tmp_path / "min", "min")
    assert C(eng, "sample", at="stack", args={"x": x, "y": y, "space": "m"})["height_m"] == pytest.approx(40.0, abs=0.5)  # 'min' never raises: the island is at 40 m
    C(eng, "update_layer", layer="Island", changes={"base_height_m": 400})
    a = C(eng, "sample", at="stack", args={"x": x, "y": y, "space": "m"})["height_m"]
    C(eng, "update_layer", layer="B", changes={"below": "A"})
    b = C(eng, "sample", at="stack", args={"x": x, "y": y, "space": "m"})["height_m"]
    assert a == pytest.approx(200.0, abs=0.5) and b == pytest.approx(200.0, abs=0.5)


def test_relative_extrude_is_never_below_its_parent(tmp_path):
    eng = mk(tmp_path)
    for h in (30, 150, 600):
        for tilt in (0, 25):
            C(eng, "update_layer", layer="Hill", changes={"height_m": h, "tilt_deg": tilt})
            ev = eng.evaluation()
            i = eng.project.index_of(eng.project.layer("Hill")["id"])
            assert (ev.results[i].H_after >= ev.results[i - 1].H_after - 1e-4).all()


def test_relative_height_follows_the_parent_surface(tmp_path):
    eng = mk(tmp_path, zones=False)
    C(eng, "add_layer", type="zone", name="Ridge", points=[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]],
      props={"op": "extrude", "height_mode": "absolute", "height_m": 100, "edges": {"default": {"type": "smooth", "width_m": 200}}})
    C(eng, "add_layer", type="zone", name="Cap", points=[[0.45, 0.45], [0.55, 0.45], [0.55, 0.55], [0.45, 0.55]],
      props={"op": "extrude", "height_mode": "relative", "height_m": 70, "edges": {"default": {"type": "smooth", "width_m": 200}}})
    s = C(eng, "sample", at="stack", args={"x": 0.5, "y": 0.5, "space": "norm"})
    assert s["height_m"] == pytest.approx(170.0, abs=0.5)
    assert [r["layer"] for r in s["layers"]][-1] == "Cap"


def test_cliff_edge_is_steep_over_its_face_fraction(tmp_path):
    eng = mk(tmp_path, zones=False)
    C(eng, "add_layer", type="zone", name="Wall", points=[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]],
      props={"op": "extrude", "height_m": 400, "edges": {"default": {"type": "cliff", "width_m": 300, "face_fraction": 0.7, "face_slope_deg": 80, "apron_slope_deg": 35}}})
    ext = eng.project.extent_m
    y = 0.5 * ext
    xs = np.arange(0.7 * ext - 20, 0.7 * ext + 330, 2.0)
    prof = C(eng, "sample", at="points", args={"points": [[x, y] for x in xs], "space": "m"})
    h = np.array([p["height_m"] for p in prof])
    top = h[0]
    drop = top - h.min() if False else top - h[-1]
    assert drop > 300
    slopes = np.degrees(np.arctan(np.abs(np.diff(h)) / 2.0))
    steep = np.abs(np.diff(h))[slopes >= 70].sum()
    assert steep >= 0.5 * drop, (steep, drop)  # at least half the height is lost on a >=70 deg face
    assert slopes.max() >= 75.0


def test_corner_radius_removes_the_seam(tmp_path):
    def worst_jump(r):
        eng = mk(tmp_path / f"r{int(r)}", zones=False)
        C(eng, "add_layer", type="zone", name="Z", points=[[0.3, 0.7], [0.7, 0.7], [0.7, 0.3], [0.3, 0.3]],  # y north: the same footprint the old y-south list [0.3,0.3]..[0.3,0.7] drew
          props={"op": "extrude", "height_m": 300, "edges": {"default": {"type": "cliff", "width_m": 300}}})
        C(eng, "update_layer", layer="Z", changes={"edge_profile": {"edges": "0", "profile": {"type": "smooth", "width_m": 300}, "corner_radius_m": r}})
        i = eng.project.index_of(eng.project.layer("Z")["id"])
        ev = eng.evaluation()
        z = ev.results[i].H_after
        # region around the corner between e0 (smooth) and e1 (cliff): vertex 1 at (0.7, 0.3 north-south)
        mpp = eng.project.world["metres_per_pixel"]
        cx = int(0.7 * eng.project.extent_m / mpp)
        cy = int(0.3 * eng.project.extent_m / mpp)
        win = z[cy - 40 : cy + 5, cx - 5 : cx + 40]
        return float(max(np.abs(np.diff(win, axis=0)).max(), np.abs(np.diff(win, axis=1)).max())), eng.warnings()

    j0, w0 = worst_jump(0.0)
    j1, w1 = worst_jump(300.0)
    assert any(w["code"] == "W_EDGE_SEAM" for w in w0)
    assert not any(w["code"] == "W_EDGE_SEAM" for w in w1)
    assert j1 < j0 * 0.75, (j0, j1)


def test_stack_at_explains_every_pixel(tmp_path):
    eng = mk(tmp_path)
    ev = eng.evaluation()
    rng = np.random.default_rng(3)
    ext = eng.project.extent_m
    mpp = eng.project.world["metres_per_pixel"]
    for _ in range(40):
        x, y = rng.uniform(0.02, 0.98, 2) * ext
        s = C(eng, "sample", at="stack", args={"x": x, "y": y, "space": "m"})
        row, col = s["row"], s["col"]
        assert s["height_m"] == pytest.approx(float(ev.height[row, col]), abs=0.01)
        prev = None
        for r in s["layers"]:
            if prev is not None:
                assert r["before_m"] == pytest.approx(prev, abs=0.01)
            prev = r["after_m"]
        assert prev == pytest.approx(s["height_m"], abs=0.01)


def test_island_edges_and_zone_edges_have_numbers_and_profiles_validate(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError):
        C(eng, "update_layer", layer="Hill", changes={"edge_profile": {"edges": "all", "profile": "beach"}})  # coast-only profile on a zone
    with pytest.raises(ModelError):
        C(eng, "update_layer", layer="Island", changes={"edge_profile": {"edges": "all", "profile": "cliff"}})  # zone profile on the coast
    with pytest.raises(ModelError):
        C(eng, "update_layer", layer="Hill", changes={"edge_profile": {"edges": "all", "profile": {"type": "smooth", "bogus": 1}}})
    r = C(eng, "update_layer", layer="Hill", changes={"edge_profile": {"edges": "1-2", "profile": {"type": "cliff", "width_m": 250}}})
    assert r["edge_profile"]["changed"]
    lay = C(eng, "get_layer", layer="Hill")["layer"]
    assert lay["edges"]["overrides"][0]["edges"] == [1, 2]


def test_water_free_ground_and_flat_sea_floor_outside_island(tmp_path):
    eng = mk(tmp_path, zones=False)
    h = ev_height(eng)
    assert h.max() <= 40.5 + 30  # island base + beach/roughness headroom only
    assert h[0, 0] < -100  # deep sea corner


def test_derived_shape_follows_its_parent_and_inherits_edges(tmp_path):
    eng = mk(tmp_path, zones=False)
    C(eng, "add_layer", type="zone", name="Base", points=[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]], props={"op": "extrude", "height_m": 60})
    C(eng, "add_layer", type="zone", name="Top", points=[[0.4, 0.4], [0.5, 0.4], [0.5, 0.5]], props={"op": "extrude", "height_m": 90})
    C(eng, "derive_shape", layer="Top", op="inset", parents=["Base"], distance_m=300)
    assert float(C(eng, "sample", at="points", args={"points": [[0.5, 0.5]]})[0]["height_m"]) == pytest.approx(190.0, abs=1.0)  # 40 + 60 + 90
    h1 = float(C(eng, "sample", at="points", args={"points": [[0.78, 0.38]]})[0]["height_m"])  # outside the parent for now
    assert h1 < 60
    C(eng, "update_item", layer="Base", path="vertices[1].position", value=[0.95, 0.3], space="norm")  # grow the parent: the derived top follows it
    st = C(eng, "sample", at="stack", args={"x": 0.78, "y": 0.38, "space": "norm"})
    ground = st["layers"][0]["after_m"]  # the island's own height there (it falls toward the coast)
    assert st["height_m"] == pytest.approx(ground + 60 + 90, abs=1.0)  # both relative extrudes ride on it
