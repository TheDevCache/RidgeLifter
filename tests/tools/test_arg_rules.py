"""v7.2 A1 and A3: a position needs its `space`; an argument the action does not use is an error. Every public tool is called with a made-up key, and every public tool that takes positions is
called without a space."""

from __future__ import annotations

import pytest

from ridgelifter import arg_rules
from ridgelifter.kernel import ModelError
from ridgelifter.toolkit import TOOLS
from tests.fixtures import C, _river, mk

pytestmark = pytest.mark.strict_spaces

X = "zzz_unused"
SQUARE = [[0.3, 0.3], [0.5, 0.3], [0.5, 0.5], [0.3, 0.5]]


@pytest.fixture()
def eng(tmp_path):
    arg_rules.STRICT = False  # the fixture island is built the old way (positions without a space); the test then runs under the rules
    e = mk(tmp_path)
    _river(e)
    C(e, "add_layer", type="zone", name="Z", points=SQUARE, space="norm", props={"op": "extrude", "height_m": 10})
    arg_rules.STRICT = True
    return e


def refused(eng, tool, mention, **a):
    with pytest.raises(ModelError) as ei:
        C(eng, tool, **a)
    assert mention in str(ei.value), str(ei.value)


# -- A1: no default space ----------------------------------------------------------------------------------------------------------

NEEDS_SPACE = [
    ("add_layer", dict(type="zone", name="Z2", points=SQUARE)),
    ("add_layer", dict(type="hill", name="H", props={"center": [0.5, 0.5]})),
    ("update_layer", dict(layer="Z", changes={"shape_points": SQUARE})),
    ("update_item", dict(layer="Z", path="vertices[v1]", value={"x": 0.4, "y": 0.4})),
    ("update_item", dict(layer="Z", path="vertices[v1].position", value=[0.4, 0.4])),
    ("add_item", dict(layer="R", list_name="nodes", item={"x": 0.6, "y": 0.6})),
    ("edit_graph", dict(layer="R", op="split", from_node="n1", to_node="n2", x=0.5, y=0.45)),
    ("lock", dict(action="add", points=SQUARE, name="L")),
    ("render", dict(view="hillshade", region=[0.1, 0.1, 0.9, 0.9], size=64)),
    ("variants", dict(variants=[], region=[0.1, 0.1, 0.9, 0.9])),
    ("sample", dict(at="points", args={"points": [[0.5, 0.5]]})),
    ("sample", dict(at="stack", args={"x": 0.5, "y": 0.5})),
    ("sample", dict(at="line", args={"p0": [0.1, 0.1], "p1": [0.9, 0.9]})),
    ("sample", dict(at="region", args={"region": [0.1, 0.1, 0.9, 0.9]})),
    ("sample", dict(at="picture_to_map", args={"points": [[10, 10]]})),
    ("generate", dict(kind="traced_edges", layer="Z", args={"region": [0.1, 0.1, 0.9, 0.9]})),
    ("align", dict(layer="Z", op="mesh", args={"known_at": [0.5, 0.5]})),
    ("markup", dict(action="add", args={"kind": "note", "points": [[0.5, 0.5]], "text": "x"})),
    ("markup", dict(action="erase", args={"points": [[0.5, 0.5]]})),
    ("markup", dict(action="pins", args={"action": "add", "x": 0.5, "y": 0.5, "text": "x"})),
    ("views", dict(action="save", name="v", args={"view": "hillshade", "region": [0.1, 0.1, 0.9, 0.9]})),
]


@pytest.mark.parametrize("tool,a", NEEDS_SPACE, ids=[f"{t}-{i}" for i, (t, _) in enumerate(NEEDS_SPACE)])
def test_a_position_without_a_space_is_refused_and_the_message_names_the_three(eng, tool, a):
    with pytest.raises(ModelError) as ei:
        C(eng, tool, **a)
    msg = str(ei.value)
    assert "space is required" in msg and "'m'" in msg and "'norm'" in msg and "img:" in msg, msg


def test_the_same_calls_go_through_with_a_space(eng):
    C(eng, "add_layer", type="zone", name="Z2", points=SQUARE, space="norm")
    C(eng, "add_layer", type="hill", name="H", props={"center": [0.5, 0.5]}, space="norm")
    C(eng, "update_layer", layer="Z", changes={"shape_points": SQUARE, "shape_space": "norm"})
    C(eng, "update_item", layer="R", path="nodes[n2].position", value=[0.52, 0.5], space="norm")
    C(eng, "add_item", layer="R", list_name="nodes", item={"x": 0.6, "y": 0.6, "space": "norm"})
    assert C(eng, "sample", at="stack", args={"x": 0.5, "y": 0.5, "space": "norm"})
    C(eng, "markup", action="pins", args={"action": "add", "x": 0.5, "y": 0.5, "text": "x", "space": "norm"})


def test_the_editor_is_not_held_to_it(eng):
    out = C(eng, "sample", at="stack", args={"x": 0.5, "y": 0.5}, _who="user")
    assert out


def test_a_call_with_no_position_needs_no_space(eng):
    C(eng, "update_layer", layer="Z", changes={"height_m": 12})
    C(eng, "sample", at="river_profile", args={"layer": "R"})


# -- A3: unused arguments -----------------------------------------------------------------------------------------------------------


def test_every_public_tool_refuses_a_made_up_key(eng):
    for name, spec in TOOLS.items():
        if not spec.public:
            continue
        needed = {p.name: "Z" for p in spec.signature.parameters.values() if p.default is p.empty}
        with pytest.raises(ModelError) as ei:
            C(eng, name, **needed, **{X: 1})
        assert X in str(ei.value), (name, str(ei.value))


NESTED = [
    ("add_layer", dict(type="zone", name="Z3", points=SQUARE, space="norm", props={X: 1})),
    ("update_layer", dict(layer="Z", changes={X: 1})),
    ("update_item", dict(layer="R", path="nodes[n2]", value={"width_m": 30, X: 1})),
    ("add_item", dict(layer="R", list_name="nodes", item={"x": 0.6, "y": 0.6, "space": "norm", X: 1})),
    ("project", dict(action="info", args={X: 1})),
    ("project", dict(action="open", args={"path": "x", X: 1})),
    ("project", dict(action="world", args={"changes": {X: 1}})),
    ("project", dict(action="world", args={"changes": {"sea_level_m": 0}, X: 1})),
    ("project", dict(action="snapshot", args={"label": "a", X: 1})),
    ("project", dict(action="new", args={"resolution": 129, X: 1})),
    ("sample", dict(at="points", args={"points": [[0.5, 0.5]], "space": "norm", X: 1})),
    ("sample", dict(at="stack", args={"x": 0.5, "y": 0.5, "space": "norm", X: 1})),
    ("sample", dict(at="line", args={"p0": [0.1, 0.1], "p1": [0.9, 0.9], "space": "norm", X: 1})),
    ("sample", dict(at="line", args={"layer": "R", "node": "n2", X: 1})),
    ("sample", dict(at="region", args={"region": [0.1, 0.1, 0.9, 0.9], "space": "norm", X: 1})),
    ("sample", dict(at="river_profile", args={"layer": "R", X: 1})),
    ("sample", dict(at="river_profile", args={"layer": "R", "step_m": 80})),
    ("render", dict(view="3d", args={X: 1})),
    ("render", dict(view="hillshade", size=64, args={X: 1})),
    ("generate", dict(kind="compensate", layer="Z", args={X: 1})),
    ("generate", dict(kind="dune_crests", layer="Z", args={X: 1})),
    ("check", dict(kinds=["warnings"], args={"warnings": {X: 1}})),
    ("check", dict(kinds=["warnings"], args={"seams": {}})),
    ("markup", dict(action="add", args={"kind": "note", "points": [[0.5, 0.5]], "space": "norm", "text": "x", X: 1})),
    ("markup", dict(action="list", args={X: 1})),
    ("markup", dict(action="list", item="m1")),
    ("views", dict(action="save", name="v", args={"view": "hillshade", X: 1})),
    ("derive_shape", dict(layer="Z", op="simplify", tolerance_m=5, distance_m=3)),
    ("job", dict(action="list", id="x")),
    ("history", dict(action="list", id="x")),
    ("lock", dict(action="list", points=SQUARE, space="norm")),
    ("edit_graph", dict(layer="R", op="connect", from_node="n1", to_node="n3", x=0.3, space="norm")),
    ("variants", dict(action="list", view="3d")),
    ("weld", dict(action="list", vertices=[])),
    ("align", dict(layer="Z", op="mesh", args={X: 1})),
    ("batch", dict(ops=[{"tool": "update_layer", "args": {"layer": "Z", "changes": {"height_m": 5}}, X: 1}])),
    ("batch", dict(ops=[{"tool": "update_layer", "args": {"layer": "Z", "changes": {"height_m": 5}, X: 1}}])),
    ("export", dict(bake=True, formats=["r16"])),
]


@pytest.mark.parametrize("tool,a", NESTED, ids=[f"{t}-{i}" for i, (t, _) in enumerate(NESTED)])
def test_an_argument_the_action_does_not_use_is_refused_and_the_error_lists_what_it_accepts(eng, tool, a):
    with pytest.raises(ModelError) as ei:
        C(eng, tool, **a)
    msg = str(ei.value)
    named = [k for k in (X, "step_m", "id", "view", "points", "vertices", "x", "distance_m", "item", "outlines", "formats", "seams", "args") if k in msg]
    assert named, msg
    assert any(w in msg for w in ("accepts", "takes", "unexpected", "signature", "not used", "allowed", "fields", "one of", " has [", "keyed by kind")), msg


def test_an_edit_that_is_refused_changes_nothing(eng):
    before = eng.project.to_dict()
    refused(eng, "update_layer", X, layer="Z", changes={"height_m": 99, X: 1})
    assert eng.project.to_dict() == before


# -- v7.3 D3: a display-only argument is accepted and noted; one that picks data stays refused ------------------------------------------------


def test_a_display_argument_a_view_does_not_use_is_accepted_with_a_note(eng):
    r = C(eng, "render", view="3d", size=64, outlines=False, highlight="Z")
    assert r.info["warnings"]["W_ARG_IGNORED"] == 2
    assert any("outlines is ignored here" in n for n in r.info["notes"])
    out = C(eng, "sample", at="line", args={"layer": "R", "node": "n2", "output": "image"})
    assert any(w["code"] == "W_ARG_IGNORED" and "output is ignored here" in w["message"] for w in out["warnings"])


def test_an_argument_that_changes_the_result_is_still_refused_on_a_view_that_ignores_display_ones(eng):
    refused(eng, "render", X, view="3d", size=64, outlines=False, **{X: 1})
