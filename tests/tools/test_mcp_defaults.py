"""The MCP proxy fills in every default (fix 2026-10-29). For every public tool and each of its actions, views, kinds and `at` values: the arguments FastMCP would pass
(every parameter, defaults filled in), sent through the proxy's filter, must pass the v7.2 A1 / A3 checks. Before the fix `project(action="info")` and
`render(view="mesh_contours")` were refused for their own defaults; the tests called dispatch with only the arguments they meant, so nothing caught it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter import arg_rules, tools  # noqa: E402,F401  (tools registers every tool)
from ridgelifter.engine import Engine  # noqa: E402
from ridgelifter.mcp_args import proxy_params, to_send, without_defaults  # noqa: E402
from ridgelifter.model import ModelError, new_project  # noqa: E402
from ridgelifter.toolkit import TOOLS  # noqa: E402

VIEWS = ("hillshade", "height", "surface", "overlap", "winner", "3d", "mesh_contours", "reference_warp", "camera", "picture", "soaring:W", "compare", "saved:any")
SAMPLE_AT = (*arg_rules._REG["sample"], "river_profile")
CHECK_KINDS = (None, ["warnings"], ["heightfield"], ["stack"])


def _filled(spec) -> dict:
    """What FastMCP hands the proxy when the agent gives nothing: every parameter at its default."""
    params, _ = proxy_params(spec)
    return {p.name: (None if p.default is p.empty else p.default) for p in params}


def _cases():
    for name, spec in sorted(TOOLS.items()):
        if not spec.public:
            continue
        rule = arg_rules._USED.get(name)
        if rule is not None:
            disc, _default, table = rule
            for act in table:
                yield name, {disc: act}
        elif name == "render":
            for v in VIEWS:
                yield name, {"view": v}
        elif name == "sample":
            for at in SAMPLE_AT:
                yield name, {"at": at}
        elif name == "check":
            for k in CHECK_KINDS:
                yield name, {"kinds": k}
        elif name == "export":
            yield name, {}
            yield name, {"bake": True}
        else:
            yield name, {}


@pytest.mark.strict_spaces
@pytest.mark.parametrize("name,chosen", list(_cases()), ids=lambda x: str(x))
def test_a_call_with_every_default_filled_in_is_not_refused(name, chosen, tmp_path):
    eng = Engine(tmp_path, new_project(65, 8.0))
    spec = TOOLS[name]
    kw = {**_filled(spec), **chosen}
    sent = to_send(spec, kw)
    arg_rules.check_call(eng, name, sent, "agent")  # refuses nothing that the agent did not choose
    engine_kw = {**{p.name: (None if p.default is p.empty else p.default) for p in spec.signature.parameters.values()}, **chosen}  # an HTTP caller that fills in the ENGINE's defaults (space 'norm' included)
    arg_rules.check_used(eng, name, without_defaults(spec, engine_kw))  # the second guard: a caller that sends every default itself


def test_what_the_proxy_sends():
    p = TOOLS["project"]
    assert to_send(p, {"action": "info", "args": None, "reason": None}) == {}
    assert to_send(p, {"action": "new", "args": {"name": "x"}, "reason": None}) == {"action": "new", "args": {"name": "x"}}
    r = TOOLS["render"]
    kw = _filled(r)
    assert to_send(r, {**kw, "view": "mesh_contours", "args": {"layer": "m"}}) == {"view": "mesh_contours", "args": {"layer": "m"}}
    assert to_send(r, {**kw, "region": [0, 0, 1, 1], "space": "norm"})["space"] == "norm"  # an explicit space is sent even when it equals the engine's default (A1 must see it)
    assert "space" not in to_send(r, kw)  # left out, it is not sent
    e = TOOLS["export"]
    assert to_send(e, _filled(e))["background"] is True  # the proxy's own default differs from the engine's, so it is sent
    a = TOOLS["add_layer"]
    out = to_send(a, {**_filled(a), "type": "hill", "points": [[1, 2]], "space": "m", "label": None, "dry_run": None, "page": None})
    assert out == {"type": "hill", "points": [[1, 2]], "space": "m"}


def test_the_proxy_shows_no_default_space():
    for name, spec in TOOLS.items():
        if spec.public:
            params, doc = proxy_params(spec)
            for p in params:
                if p.name == "space":
                    assert p.default is None, name
                    assert "`space` has no default" in doc


@pytest.mark.strict_spaces
def test_a_position_without_its_space_is_still_refused_through_the_proxy(tmp_path):
    eng = Engine(tmp_path, new_project(65, 8.0))
    a = TOOLS["add_layer"]
    sent = to_send(a, {**_filled(a), "type": "hill", "points": [[0.5, 0.5]]})
    with pytest.raises(ModelError, match="space is required"):
        arg_rules.check_call(eng, "add_layer", sent, "agent")
    ok = to_send(a, {**_filled(a), "type": "hill", "points": [[0.5, 0.5]], "space": "norm"})
    arg_rules.check_call(eng, "add_layer", ok, "agent")


def test_an_argument_the_agent_chose_is_still_refused_when_the_action_does_not_use_it(tmp_path):
    eng = Engine(tmp_path, new_project(65, 8.0))
    p = TOOLS["project"]
    sent = to_send(p, {**_filled(p), "action": "info", "args": {"name": "x"}})
    with pytest.raises(ModelError, match="not used"):
        arg_rules.check_call(eng, "project", sent, "agent")
