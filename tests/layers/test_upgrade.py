"""v7 E4: numbered project upgrades."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter import SCHEMA_VERSION, upgrade as U  # noqa: E402
from ridgelifter.kernel import ModelError  # noqa: E402


def test_a_current_document_is_returned_unchanged_and_not_aliased():
    d = {"schema": SCHEMA_VERSION, "world": {}, "layers": []}
    out, done = U.upgrade(d)
    assert out == d and out is not d and done == []
    assert U.upgrade({"layers": []})[1] == []  # no schema: taken as current


def test_steps_run_in_order_from_the_files_own_format(monkeypatch):
    monkeypatch.setattr(U, "SCHEMA_VERSION", SCHEMA_VERSION + 2)
    monkeypatch.setattr(U, "UPGRADES", {SCHEMA_VERSION: lambda d: {**d, "a": 1}, SCHEMA_VERSION + 1: lambda d: {**d, "b": d["a"] + 1}})
    out, done = U.upgrade({"schema": SCHEMA_VERSION})
    assert done == [SCHEMA_VERSION, SCHEMA_VERSION + 1] and out["b"] == 2 and out["schema"] == SCHEMA_VERSION + 2


def test_a_newer_a_missing_step_and_a_bad_number_are_refused_with_the_reason():
    with pytest.raises(ModelError, match="newer"):
        U.upgrade({"schema": SCHEMA_VERSION + 1})
    with pytest.raises(ModelError, match="no upgrade from 1"):
        U.upgrade({"schema": 1})
    with pytest.raises(ModelError, match="whole number"):
        U.upgrade({"schema": "2"})


def test_opening_a_project_goes_through_the_upgrade():
    pytest.importorskip("shapely")
    from ridgelifter.model import Project

    assert Project.from_dict({"schema": SCHEMA_VERSION, "layers": []}).layers == []
    with pytest.raises(ModelError, match="newer"):
        Project.from_dict({"schema": SCHEMA_VERSION + 1, "layers": []})
