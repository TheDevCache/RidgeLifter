"""v7.1 A1: every setting is documented once, and `schema` serves it (compact table per type, one field in full)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import pytest

from ridgelifter import registry, schema_ops as SCH
from ridgelifter.engine import Engine
from ridgelifter.model import ModelError, default_layer, new_project
from ridgelifter.tools import call_tool


def C(eng, **a):
    return call_tool(eng, "schema", a)


@pytest.fixture()
def eng(tmp_path):
    return Engine(tmp_path, new_project(65, 32.0))


def test_every_layer_field_has_a_description_a_type_and_a_default(eng):
    registry.load()
    for t in registry.TYPES:
        table = C(eng, type=t)
        assert table["fields"], t
        for name in default_layer(t):
            full = C(eng, type=t, field=name)
            assert full["desc"] != "(not documented)", f"{t}.{name} has no description"
            assert "value_type" in full and "default" in full


def test_a_documented_field_that_the_layer_does_not_have_is_a_mistake():
    registry.load()
    for t, lt in registry.TYPES.items():
        extra = set(lt.fields) - set(default_layer(t))
        assert not extra, f"{t} documents fields it does not have: {sorted(extra)}"


def test_a_field_with_a_range_and_values_is_reported_in_full(eng):
    z = C(eng, type="zone", field="op")
    assert set(z["values"]) >= {"extrude", "inset", "set", "flatten", "mask_only"}
    assert all(isinstance(v, str) and v for v in z["values"].values())
    h = C(eng, type="zone", field="height_m")
    assert h["units"] == "m" and h["range"][0] < h["range"][1]


def test_world_detail_fills_and_profiles_are_documented_too(eng):
    for topic in SCH.DOC_TOPICS:
        t = C(eng, type=topic)
        assert t["fields"]
        for name in t["fields"]:
            assert C(eng, type=topic, field=name)["desc"] != "(not documented)", f"{topic}.{name}"


def test_an_unknown_field_names_the_ones_that_exist(eng):
    with pytest.raises(ModelError, match="fields:"):
        C(eng, type="zone", field="hieght_m")
