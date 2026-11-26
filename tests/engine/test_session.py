"""Phase A of v7 (5.3.1f section 2): labelled groups and undo by group or by layer, named snapshots, the autosave that survives a restart, short batch results, batches as jobs."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter import session
from ridgelifter.engine import Engine, state_hash
from ridgelifter.model import ModelError
from tests.fixtures import C, mk_core as mk


def _h(eng, name):
    return C(eng, "get_layer", layer=name)["layer"]["height_m"]


# -- A5: undo by group, and by layer ----------------------------------------------------------------------------------


def test_a_label_groups_edits_and_one_undo_takes_them_all_back(tmp_path):
    eng = mk(tmp_path)
    C(eng, "update_layer", layer="Hill", changes={"height_m": 130}, label="tune")
    C(eng, "update_layer", layer="Mesa", changes={"height_m": 210}, label="tune")
    C(eng, "update_layer", layer="Hill", changes={"name": "Hill2"})  # a different field, not labelled
    assert [e.get("label") for e in eng.history[-3:]] == ["tune", "tune", None]
    r = C(eng, "history", action="undo", label="tune")
    assert len(r["undone"]) == 2
    assert _h(eng, "Hill2") == 120.0 and _h(eng, "Mesa") == 200.0
    with pytest.raises(ModelError, match="no edit labelled"):
        C(eng, "history", action="undo", label="tune")


def test_a_group_undo_is_refused_whole_when_a_later_edit_outside_it_is_in_the_way(tmp_path):
    eng = mk(tmp_path)
    C(eng, "update_layer", layer="Hill", changes={"height_m": 130}, label="g")
    C(eng, "update_layer", layer="Mesa", changes={"height_m": 210}, label="g")
    C(eng, "update_layer", layer="Hill", changes={"height_m": 99})  # same field, outside the group
    with pytest.raises(ModelError, match="nothing was undone"):
        C(eng, "history", action="undo", label="g")
    assert _h(eng, "Mesa") == 210.0  # not even the clean half was undone
    C(eng, "history", action="undo", label="g", force=True)
    assert _h(eng, "Mesa") == 200.0


def test_undo_with_a_layer_takes_back_only_that_layers_part_and_says_what_stays(tmp_path):
    eng = mk(tmp_path)
    r = C(eng, "batch", ops=[{"tool": "update_layer", "args": {"layer": "Hill", "changes": {"height_m": 130}}}, {"tool": "update_layer", "args": {"layer": "Mesa", "changes": {"height_m": 210}}}])
    hid = r["history_id"]
    out = C(eng, "history", action="undo", id=hid, layer="Hill")
    assert out["changed"] and "Mesa" in out["left_in_place"]
    assert _h(eng, "Hill") == 120.0 and _h(eng, "Mesa") == 210.0
    with pytest.raises(ModelError, match="did not change layer"):
        C(eng, "history", action="undo", id=hid, layer="Island")


def test_a_label_on_a_call_that_does_not_edit_is_refused(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError, match="only goes on a call that edits"):
        C(eng, "list_layers", label="x")


# -- A3: snapshots ----------------------------------------------------------------------------------------------------


def test_snapshots_are_named_never_overwritten_and_restore_is_one_undoable_step(tmp_path):
    eng = mk(tmp_path)
    (tmp_path / "projects").mkdir()
    C(eng, "project", action="save", args={"path": "p"})
    C(eng, "project", action="snapshot", args={"label": "before"})
    with pytest.raises(ModelError, match="never overwritten"):
        C(eng, "project", action="snapshot", args={"label": "before"})
    C(eng, "update_layer", layer="Hill", changes={"height_m": 300})
    C(eng, "update_layer", layer="Mesa", changes={"height_m": 10})
    diff = C(eng, "project", action="compare", args={"label": "before"})
    assert {c["layer"] for c in diff["changed"]} == {"Hill", "Mesa"} and diff["b"] == "current"
    assert [s["label"] for s in C(eng, "project", action="snapshots")["snapshots"]] == ["before"]
    n = len(eng.history)
    r = C(eng, "project", action="restore", args={"label": "before"})
    assert r["changed"] and len(eng.history) == n + 1 and r["restored"] == "before"
    assert _h(eng, "Hill") == 120.0 and _h(eng, "Mesa") == 200.0
    assert not C(eng, "project", action="compare", args={"label": "before"})["changed"]
    C(eng, "history", action="undo", id=r["history_id"])  # one step undoes the whole restore
    assert _h(eng, "Hill") == 300.0
    with pytest.raises(ModelError, match="no snapshot"):
        C(eng, "project", action="restore", args={"label": "nope"})
    with pytest.raises(ModelError, match="label"):
        C(eng, "project", action="snapshot", args={"label": "../escape"})


def test_two_snapshots_can_be_compared_with_each_other(tmp_path):
    eng = mk(tmp_path)
    C(eng, "project", action="snapshot", args={"label": "a"})
    C(eng, "update_layer", layer="Hill", changes={"height_m": 77})
    C(eng, "project", action="snapshot", args={"label": "b"})
    d = C(eng, "project", action="compare", args={"label": "a", "other": "b"})
    assert d["a"] == "a" and d["b"] == "b" and [c["layer"] for c in d["changed"]] == ["Hill"]


# -- A6: nothing is lost on a restart ---------------------------------------------------------------------------------


def test_unsaved_changes_are_tracked_against_the_saved_file(tmp_path):
    eng = mk(tmp_path)
    (tmp_path / "projects").mkdir()
    C(eng, "project", action="save", args={"path": "p"})
    assert not eng.unsaved
    C(eng, "update_layer", layer="Hill", changes={"height_m": 140})
    assert eng.unsaved
    C(eng, "history", action="undo", id=eng.history[-1]["id"])
    assert not eng.unsaved  # back to exactly the saved state
    C(eng, "update_layer", layer="Hill", changes={"height_m": 141})
    C(eng, "project", action="save")
    assert not eng.unsaved


def test_a_restarted_engine_gets_its_unsaved_edits_back(tmp_path):
    work = tmp_path / "work"
    eng = Engine(work)
    C(eng, "project", action="new", args={"resolution": 65, "metres_per_pixel": 40.0, "name": "t"})
    f = tmp_path / "t.rl.json"
    eng.save(f)
    C(eng, "add_layer", type="zone", name="Z", points=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6]], props={"op": "extrude", "height_m": 50})
    assert eng.unsaved
    again = Engine(work)  # the process restarted: same working folder, nothing in memory
    again.open(f)
    assert [x["name"] for x in again.project.layers] == []
    note = session.restore_autosave(again, f)
    assert "restored" in note and [x["name"] for x in again.project.layers] == ["Z"]
    assert again.unsaved  # still not saved: the editor keeps showing the dot
    again.save()
    assert not again.unsaved


def test_the_autosave_of_another_project_or_an_older_file_is_not_restored(tmp_path):
    work = tmp_path / "work"
    eng = Engine(work)
    C(eng, "project", action="new", args={"resolution": 65, "metres_per_pixel": 40.0, "name": "t"})
    f, g = tmp_path / "t.rl.json", tmp_path / "other.rl.json"
    eng.save(f)
    C(eng, "add_layer", type="zone", name="Z", points=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6]])
    other = Engine(work)
    other.new(65, 40.0, "o")
    other.save(g)
    assert session.restore_autosave(other, g) is None  # belongs to t.rl.json
    f2 = Engine(tmp_path / "w2")
    f2.open(f)
    f2.workdir.joinpath("_autosave.rl.json").write_text((work / "_autosave.rl.json").read_text())
    f2.workdir.joinpath("_autosave.json").write_text((work / "_autosave.json").read_text())
    f.write_text(f.read_text().replace('"name": "t"', '"name": "t-edited"', 1))  # the file changed since the autosave was made
    assert "older" in session.restore_autosave(f2, f)


# -- A2, A4: short results; big batches as jobs -----------------------------------------------------------------------


def test_a_batch_reports_a_summary_and_only_asks_for_detail_when_told(tmp_path):
    eng = mk(tmp_path)
    ops = [{"tool": "update_layer", "args": {"layer": "Hill", "changes": {"height_m": 131}}}, {"tool": "update_layer", "args": {"layer": "Mesa", "changes": {"height_m": 211}}}]
    r = C(eng, "batch", ops=ops)
    assert r["ops_by_tool"] == {"update_layer": 2} and sorted(r["layers_changed"]) == ["Hill", "Mesa"] and "lines" not in r and "results" not in r
    r2 = C(eng, "batch", ops=[{"tool": "update_layer", "args": {"layer": "Hill", "changes": {"height_m": 132}}}], detail="ops")
    assert len(r2["lines"]) == 1 and r2["lines"][0].startswith("0 update_layer")
    r3 = C(eng, "batch", ops=[{"tool": "update_layer", "args": {"layer": "Hill", "changes": {"height_m": 133}}}], detail="full")
    assert r3["results"][0]["tool"] == "update_layer"
    nothing = C(eng, "batch", ops=[{"tool": "update_layer", "args": {"layer": "Hill", "changes": {"height_m": 133}}}])
    assert nothing["history_id"] is None and nothing["layers_changed"] == []
    with pytest.raises(ModelError, match="op 1"):
        C(eng, "batch", ops=[ops[0], {"tool": "update_layer", "args": {"layer": "Nope", "changes": {}}}])
    assert _h(eng, "Hill") == 133.0  # the failed batch changed nothing


def _wait(eng, jid, seconds=30):
    t0 = time.time()
    while time.time() - t0 < seconds:
        st = C(eng, "job", action="status", id=jid)
        if st["state"] in ("done", "failed", "cancelled"):
            return st
        time.sleep(0.05)
    raise AssertionError("the job did not finish")


def test_a_batch_of_more_than_fifty_ops_runs_as_a_job_with_the_callers_label(tmp_path):
    eng = mk(tmp_path)
    ops = [{"tool": "update_layer", "args": {"layer": "Hill", "changes": {"height_m": 100 + i}}} for i in range(51)]
    r = C(eng, "batch", ops=ops, label="big")
    assert r["ok"] and "job" in r and "ops_by_tool" not in r
    st = _wait(eng, r["job"])
    assert st["state"] == "done" and st["result"]["ops"] == 51 and st["result"]["ops_by_tool"] == {"update_layer": 51}
    assert _h(eng, "Hill") == 150.0
    assert eng.history[-1]["label"] == "big"  # the group label survived the thread
    assert [j["job"] for j in C(eng, "job")] == [r["job"]]
    small = C(eng, "batch", ops=ops[:3], background=True)
    assert "job" in small  # forced
    _wait(eng, small["job"])
    assert "job" not in C(eng, "batch", ops=ops[:3], background=False)
    with pytest.raises(ModelError, match="no job"):
        C(eng, "job", action="status", id="nope")


def test_an_expensive_looking_batch_is_estimated_into_a_job():
    from ridgelifter import tools_flow as A

    assert A._estimate_s([{"tool": "generate"}] * 3) > A.BATCH_BIG_SECONDS
    assert A._estimate_s([{"tool": "update_layer"}] * 10) < A.BATCH_BIG_SECONDS


def test_undeclared_reads_are_grouped_not_listed_one_by_one():
    from types import SimpleNamespace

    from ridgelifter.compose import undeclared_reads

    proj = SimpleNamespace(layers=[{"name": "r", "type": "ridge"}, {"name": "a", "type": "zone"}, {"name": "b", "type": "zone"}, {"name": "n", "type": "network"}])
    reads = [(0, 1, "type"), (0, 1, "op"), (0, 2, "type"), (0, 2, "op"), (0, 3, "links"), (0, "world", "detail"), (0, "world", "seed2"), (1, 0, "type")]
    out = undeclared_reads(proj, reads)
    assert len(out) == 2  # the network read is declared and a read of a layer BELOW is covered by the cache key
    zone = next(o for o in out if o["reads"].startswith("layers of type 'zone'"))
    assert zone["keys"] == ["op", "type"] and zone["layers"] == ["a", "b"]
    assert next(o for o in out if o["reads"] == "world")["keys"] == ["detail", "seed2"]


# -- A1: a finer grid for a window ------------------------------------------------------------------------------------


def test_a_resolution_is_checked_and_the_editing_grid_means_nothing_to_do(tmp_path):
    from ridgelifter import preview

    eng = mk(tmp_path)
    own = eng.project.world["resolution"]
    assert preview.resolve(eng, None) is None and preview.resolve(eng, own) is None
    assert preview.resolve(eng, "export") == preview.EXPORT_RESOLUTION
    assert preview.resolve(eng, "1025") == 1025 and preview.resolve(eng, str(own)) is None
    for bad in ("big", 10, 100000):
        with pytest.raises(ModelError):
            preview.resolve(eng, bad)


def test_the_finer_grid_keeps_the_extent_in_metres(tmp_path):
    from ridgelifter import preview

    eng = mk(tmp_path)
    hp = preview.at_resolution(eng.project, 4 * (eng.project.world["resolution"] - 1) + 1)
    assert hp.extent_m == pytest.approx(eng.project.extent_m)
    assert [x["name"] for x in hp.layers] == [x["name"] for x in eng.project.layers]


def test_viewing_swaps_what_every_read_tool_sees_and_puts_it_back_even_after_an_error(tmp_path):
    eng = mk(tmp_path)
    mine = (eng.project, eng.cache, eng.finish_cache)
    other = {"project": eng.project.__class__.from_dict(eng.project.to_dict()), "cache": object(), "finish_cache": object(), "ev": "EV", "warnings": ["w"]}
    with eng.viewing(other):
        assert eng.project is other["project"] and eng.cache is other["cache"] and eng._ev == "EV" and eng.evaluation() == "EV"
    assert (eng.project, eng.cache, eng.finish_cache) == mine and eng._ev != "EV"
    with pytest.raises(RuntimeError):
        with eng.viewing(other):
            raise RuntimeError("boom")
    assert eng.project is mine[0]


def test_render_on_a_finer_grid_needs_a_region_so_it_is_never_taken_for_the_whole_map(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError, match="give region"):
        C(eng, "render", resolution="export")


def test_shape_modifiers_are_arguments_of_shape_points_not_fields(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError, match="go with shape_points"):
        C(eng, "update_layer", layer="Hill", changes={"shape_space": "m"})
    pts = [[3000.0, 3000.0], [4500.0, 3000.0], [4500.0, 4500.0], [3000.0, 4500.0]]
    C(eng, "update_layer", layer="Hill", changes={"shape_points": pts, "shape_space": "m", "shape_holes": []})  # the editor's whole-shape drag
    assert C(eng, "get_layer", layer="Hill")["layer"]["shape"]["points"][0] == [3000.0, 3000.0]
