"""v6.2 R2: the layer-type registry knows every layer type, and exactly the evaluated ones can be evaluated."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ridgelifter import registry  # noqa: E402
from ridgelifter.model import EVALUATED_TYPES, LAYER_TYPES  # noqa: E402


def test_every_layer_type_is_registered_once():
    registry.load()
    assert sorted(registry.TYPES) == sorted(LAYER_TYPES)


def test_the_types_that_can_be_evaluated_are_the_evaluated_types():
    registry.load()
    assert {n for n, t in registry.TYPES.items() if t.evaluate is not None} == set(EVALUATED_TYPES)


def test_an_unknown_type_is_refused_by_name():
    import pytest

    with pytest.raises(Exception, match="unknown layer type"):
        registry.get("nonsense")
