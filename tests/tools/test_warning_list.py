"""v7.2 A6: one warning list. Whatever a render can draw, `check` returns (info level included); a code filter finds any code; a group carries its places."""

from __future__ import annotations

from tests.fixtures import C, _river, m, mk


def messy(tmp_path):
    eng = mk(tmp_path)
    _river(eng)
    C(eng, "add_layer", type="zone", name="PastCoast", points=[[0.8, 0.1], [1.2, 0.1], [1.2, 0.4], [0.8, 0.4]], space="norm", props={"op": "extrude", "height_m": 30})
    C(eng, "add_layer", type="zone", name="Off", points=[[0.02, 0.02], [0.08, 0.02], [0.08, 0.06], [0.02, 0.06]], space="norm", props={"op": "extrude", "height_m": 30})
    C(eng, "add_layer", type="paint", name="Nothing", points=[[0.02, 0.9], [0.05, 0.9], [0.05, 0.93]], space="norm", props={"surface": "rock"})
    return eng


def test_check_returns_every_code_the_render_draws_and_every_code_in_the_engine_list(tmp_path):
    eng = messy(tmp_path)
    codes = {w["code"] for w in eng.warnings()}
    assert len(codes) >= 2
    checked = C(eng, "check")
    assert codes <= {g["code"] for g in checked}
    pic = C(eng, "render", view="hillshade", size=256, warnings=True)
    drawn = set(pic.info.get("warnings_drawn", []))
    assert drawn and drawn <= {g["code"] for g in checked}


def test_a_code_filter_finds_an_info_level_code_and_a_group_keeps_its_places(tmp_path):
    eng = messy(tmp_path)
    info = [w for w in eng.warnings() if w["severity"] == "info"]
    assert info
    code = info[0]["code"]
    got = C(eng, "check", kinds=["warnings"], args={"warnings": {"codes": [code]}})
    assert got and {g["code"] for g in got} == {code}
    n = sum(1 for w in eng.warnings() if w["code"] == code)
    assert got[0]["count"] == n and len(got[0]["places"]) == min(n, 10) and all(len(p) == 2 for p in got[0]["places"])
    one = C(eng, "check", kinds=["warnings"], args={"warnings": {"code": code}})
    assert one == got
    assert [g["severity"] for g in C(eng, "check")] == sorted((g["severity"] for g in C(eng, "check")), key=["error", "warning", "info"].index)


def test_info_can_be_left_out_on_request(tmp_path):
    eng = messy(tmp_path)
    assert all(g["severity"] != "info" for g in C(eng, "check", kinds=["warnings"], args={"warnings": {"include_info": False}}))
