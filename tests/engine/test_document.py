"""The document and history layer: atomic edits, undo, ops, replay, batch, diff, save and open, sandboxed paths, export, coordinates, diagnostics."""

from __future__ import annotations

import sys
import json
from pathlib import Path
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter.engine import Engine, apply_ops, diff_ops, invert_ops, state_hash
from ridgelifter.model import ModelError, Project, from_world_points, to_world_points
from tests.fixtures import C, ev_height, mk_core as mk, sha  # noqa: E402


def test_edit_atomic_refusal_leaves_the_document_untouched(tmp_path):
    eng = mk(tmp_path)
    before = state_hash(eng.project.to_dict())
    v = eng.version
    n = len(eng.history)
    with pytest.raises(ModelError):
        C(eng, "update_layer", layer="Hill", changes={"op": "bogus"})
    with pytest.raises(ModelError):
        C(eng, "add_layer", type="zone", name="Hill", points=[[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]])  # duplicate name
    assert state_hash(eng.project.to_dict()) == before and eng.version == v and len(eng.history) == n


def test_undo_by_id_and_conflict_detection(tmp_path):
    eng = mk(tmp_path)
    C(eng, "update_layer", layer="Hill", changes={"height_m": 130})
    first = eng.history[-1]["id"]
    C(eng, "update_layer", layer="Mesa", changes={"height_m": 210})  # unrelated edit after it
    r = C(eng, "history", action="undo", id=first)
    assert r["changed"]
    assert C(eng, "get_layer", layer="Hill")["layer"]["height_m"] == 120.0
    assert C(eng, "get_layer", layer="Mesa")["layer"]["height_m"] == 210.0  # the later, unrelated edit survives
    # conflicting: edit the same key twice, undo the first
    C(eng, "update_layer", layer="Hill", changes={"height_m": 77})
    a = eng.history[-1]["id"]
    C(eng, "update_layer", layer="Hill", changes={"height_m": 88})
    with pytest.raises(ModelError):
        C(eng, "history", action="undo", id=a)
    C(eng, "history", action="undo", id=a, force=True)
    # forced: it puts back what that entry changed from (the value before it, 120), overriding the later edit
    assert C(eng, "get_layer", layer="Hill")["layer"]["height_m"] == 120.0


def test_ops_roundtrip_and_inversion(tmp_path):
    eng = mk(tmp_path)
    a = eng.project.to_dict()
    C(eng, "update_layer", layer="Hill", changes={"height_m": 55})
    C(eng, "remove_item", layer="Mesa", path="vertices[0]")
    C(eng, "update_layer", layer="Mesa", changes={"below": "Hill"})
    b = eng.project.to_dict()
    ops = diff_ops(a, b)
    assert state_hash(apply_ops(a, ops)) == state_hash(b)
    assert state_hash(apply_ops(b, invert_ops(ops))) == state_hash(a)


def test_replay_rebuilds_the_project_from_history_file(tmp_path):
    eng = mk(tmp_path)
    C(eng, "update_layer", layer="Hill", changes={"height_m": 66})
    C(eng, "add_item", layer="Mesa", list_name="vertices", item={"after": 1})
    C(eng, "update_layer", layer="Mesa", changes={"edge_profile": {"edges": "0", "profile": "linear"}})
    want = state_hash(eng.project.to_dict())
    proj, n = Engine.project_from_history(eng.history_path, eng.epoch)
    assert state_hash(proj.to_dict()) == want and n >= 5
    # a fresh engine pointed at the same project continues the same epoch
    eng2 = Engine(tmp_path, project=Project.from_dict(eng.project.to_dict()))
    assert eng2.epoch == eng.epoch and len(eng2.history) == len(eng.history)


def test_batch_is_one_entry_and_atomic(tmp_path):
    eng = mk(tmp_path)
    n = len(eng.history)
    r = C(eng, "batch", ops=[
        {"tool": "update_layer", "args": {"layer": "Hill", "changes": {"height_m": 140}}},
        {"tool": "update_layer", "args": {"layer": "Hill", "changes": {"edge_profile": {"edges": "all", "profile": "linear"}}}},
    ], reason="two moves, one decision")
    assert len(eng.history) == n + 1 and r["ops"] == 2
    before = state_hash(eng.project.to_dict())
    with pytest.raises(ModelError):
        C(eng, "batch", ops=[
            {"tool": "update_layer", "args": {"layer": "Hill", "changes": {"height_m": 1}}},
            {"tool": "update_layer", "args": {"layer": "Nope", "changes": {"height_m": 1}}},
        ])
    assert state_hash(eng.project.to_dict()) == before and len(eng.history) == n + 1
    # an edit tool is required
    with pytest.raises(ModelError):
        C(eng, "batch", ops=[{"tool": "render", "args": {}}])


def test_diff_by_layer_name(tmp_path):
    eng = mk(tmp_path)
    p = tmp_path / "a.rl.json"
    C(eng, "project", action="save", args={"path": str(p)})
    C(eng, "update_layer", layer="Hill", changes={"height_m": 99})
    C(eng, "remove_layer", layer="Mesa")
    d = C(eng, "history", action="diff", a=str(p))
    assert d["removed"] == ["Mesa"] or d["added"] == ["Mesa"]
    assert any(c["layer"] == "Hill" for c in d["changed"])


def test_save_open_roundtrip_and_validation(tmp_path):
    eng = mk(tmp_path)
    p = tmp_path / "projects" / "round.rl.json"
    C(eng, "project", action="save", args={"path": str(p)})
    h = sha(ev_height(eng))
    eng2 = Engine(tmp_path / "w2", root=tmp_path)
    C(eng2, "project", action="open", args={"path": str(p)})
    assert sha(ev_height(eng2)) == h
    bad = json.loads(p.read_text())
    bad["layers"][1]["op"] = "zzz"
    (tmp_path / "bad.rl.json").write_text(json.dumps(bad))
    with pytest.raises(ModelError):
        Project.load(tmp_path / "bad.rl.json")


def test_paths_are_sandboxed_to_the_generator_folder(tmp_path):
    eng = Engine(tmp_path / "work", root=tmp_path)
    C(eng, "project", action="new", args={"resolution": 65, "metres_per_pixel": 32.0, "name": "x"})
    for bad in ("/etc/passwd", "../outside.rl.json", str(tmp_path.parent / "z.rl.json")):
        with pytest.raises(ModelError):
            C(eng, "project", action="save", args={"path": bad})
        with pytest.raises(ModelError):
            C(eng, "project", action="open", args={"path": bad})
    with pytest.raises(ModelError):
        C(eng, "export", out_dir="/tmp/definitely_elsewhere")
    ok = C(eng, "project", action="save", args={"path": "mine"})
    assert Path(ok["saved_to"]).parent == (tmp_path / "projects").resolve()


def test_export_is_ground_only_and_deterministic(tmp_path):
    eng = mk(tmp_path)
    a = C(eng, "export", out_dir=str(tmp_path / "e1"))
    b = C(eng, "export", out_dir=str(tmp_path / "e2"))
    assert a["height_sha1"] == b["height_sha1"]
    assert (tmp_path / "e1" / "heightmap.png").read_bytes() == (tmp_path / "e2" / "heightmap.png").read_bytes()
    meta = json.loads((tmp_path / "e1" / "metadata.json").read_text())
    assert meta["heightmap_is_ground_only"] is True


def test_coordinate_conversions_round_trip():
    ext = 8192.0
    rng = np.random.default_rng(1)
    pts = rng.uniform(0, 1, (50, 2)).tolist()
    m = to_world_points(pts, "norm", ext)
    back = from_world_points(m, "norm", ext)
    assert np.abs(np.array(back) - np.array(pts)).max() < 1e-9
    # v7.1 A4: norm is x east, y NORTH, origin south-west: the same directions as metres
    assert to_world_points([[0.0, 0.0]], "norm", ext)[0] == [0.0, 0.0]
    assert to_world_points([[1.0, 1.0]], "norm", ext)[0] == [ext, ext]
    assert to_world_points([[0.25, 0.75]], "norm", ext)[0] == [0.25 * ext, 0.75 * ext]
    assert to_world_points([[100.0, 200.0]], "m", ext)[0] == [100.0, 200.0]
    with pytest.raises(ModelError):
        to_world_points([[0, 0]], "furlongs", ext)


def test_probe_and_render_agree_on_coordinates(tmp_path):
    eng = mk(tmp_path)
    ext = eng.project.extent_m
    # the top of the Hill (norm 0.45,0.45) probed in either space gives the same height
    a = C(eng, "sample", at="points", args={"points": [[0.45, 0.55]], "space": "norm"})[0]["height_m"]
    b = C(eng, "sample", at="points", args={"points": [[0.45 * ext, 0.55 * ext]], "space": "m"})[0]["height_m"]
    assert a == pytest.approx(b, abs=1e-3)


def test_diagnostics_codes(tmp_path):
    eng = mk(tmp_path, zones=False)
    assert eng.warnings() == []
    C(eng, "add_layer", type="zone", name="Bow", points=[[0.3, 0.3], [0.6, 0.6], [0.6, 0.3], [0.3, 0.6]],
      props={"op": "extrude", "height_m": 50})
    assert "W_ZONE_SELF_INTERSECT" in [w["code"] for w in eng.warnings()]
    C(eng, "remove_layer", layer="Bow")
    C(eng, "add_layer", type="zone", name="Neg", points=[[0.4, 0.4], [0.5, 0.4], [0.5, 0.5], [0.4, 0.5]],
      props={"op": "extrude", "height_m": -30})
    assert "W_RELATIVE_INVERSION" in [w["code"] for w in eng.warnings()]
    eng3 = Engine(tmp_path / "n")
    C(eng3, "project", action="new", args={"resolution": 65, "metres_per_pixel": 64.0, "name": "n"})
    C(eng3, "add_layer", type="zone", name="Z", points=[[0.4, 0.4], [0.5, 0.4], [0.5, 0.5]])
    assert "W_NO_ISLAND" in [w["code"] for w in eng3.warnings()]
    # derived shape whose parent is removed -> orphan
    eng4 = mk(tmp_path / "o")
    C(eng4, "add_layer", type="zone", name="Core", points=[[0.4, 0.4], [0.5, 0.4], [0.5, 0.5], [0.4, 0.5]], props={"op": "extrude", "height_m": 10})
    C(eng4, "derive_shape", layer="Mesa", op="inset", parents=["Core"], distance_m=100)
    C(eng4, "remove_layer", layer="Core")
    assert "W_ORPHAN_DERIVED" in [w["code"] for w in eng4.warnings()]
