"""The stored format is version 2 and older files are refused, not converted (v6.2 R7)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
pytest.importorskip("shapely")
from ridgelifter.model import ModelError, Project  # noqa: E402


def test_a_project_is_written_as_format_2():
    assert Project().to_dict()["schema"] == 2


def test_an_older_format_is_refused_with_its_number():
    d = Project().to_dict()
    d["schema"] = 1
    with pytest.raises(ModelError, match="format 1"):
        Project.from_dict(d)


def test_a_current_file_round_trips():
    d = Project().to_dict()
    assert Project.from_dict(d).to_dict() == d
