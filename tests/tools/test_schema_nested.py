"""v7.2 A8: schema reaches the settings inside object-valued fields; none reads "(not documented)"."""

from __future__ import annotations

import pytest

from ridgelifter import registry
from ridgelifter import schema_ops as SCH
from ridgelifter.tools_project import default_layer, normalise_layer
from tests.fixtures import C, mk


def _defaults(t):
    d = default_layer(t)
    d["name"] = d["name"] or "x"
    try:
        return normalise_layer(d)
    except Exception:
        return d


@pytest.mark.parametrize("t", sorted(registry.TYPES))
def test_every_nested_setting_is_documented(t):
    bad = [p for p, (d, m) in SCH.nested_fields(t, _defaults(t)).items() if not (m or {}).get("desc")]
    assert not bad, f"{t}: not documented: {bad}"


def test_a_dotted_field_gives_one_setting_in_full(tmp_path):
    e = mk(tmp_path)
    out = C(e, "schema", type="zone", field="water.shelf_width_m")
    assert out["units"] == "m" and out["default"] == 20.0 and "(not documented)" not in out["desc"]
    assert C(e, "schema", type="network", field="defaults.depth_m")["default"] == 6.0
    assert "water.shelf_width_m" in C(e, "schema", type="zone")["nested"]


def test_a_wrong_dotted_name_lists_the_right_ones(tmp_path):
    e = mk(tmp_path)
    with pytest.raises(Exception, match="water.shelf_width_m"):
        C(e, "schema", type="zone", field="water.nope")


@pytest.mark.parametrize("topic", SCH.DOC_TOPICS)
def test_no_topic_entry_reads_not_documented(topic):
    bad = [k for k, (d, m) in SCH._topic_fields(topic).items() if not (m or {}).get("desc")]
    assert not bad, f"{topic}: {bad}"


def test_every_item_list_says_what_its_fields_are():
    for t in sorted(registry.TYPES):
        for name, il in registry.get(t).items.items():
            assert il.fields, f"{t}.{name} has no field docs"
